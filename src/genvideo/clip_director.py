"""
大模型参与选片：策略层 + 重排层。

分工（都不改变「候选怎么来」，只改变「候选怎么排」）：
    - 策略层（1 次调用）：读全文稿、格子清单与**库容摘要**，产出每段「要什么画面 /
      不要什么画面 / 要什么素材」（素材需求驱动画面文字过滤），拼进检索文本。
    - 重排层（每 BATCH 格一次调用）：每格列出向量 Top-K 作为**参考**，候选行附带库内
      事实（内容类型 / 镜头 / 景别 / 运镜 / 光线 / 文字占比 / 源声），模型可回库内任意
      编号（含同批其它格子里出现过的）；只校验编号真实存在，编造的丢弃。

向量检索、时长惩罚、广告过滤、同片不连用等既有护栏全部保留：
模型能把任意「库里真实存在的切片」提到队首，但拿不出一个不存在的编号。
"""
from __future__ import annotations

import json
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from genvideo.audio.llm import LLMConfig, chat
from genvideo.prompts_loader import load_prompt
from genvideo.utils.clip_policy import MATERIAL_LABELS, MATERIALS
from genvideo.utils.clip_utils import (
    CONTENT_LABELS,
    PACE_LABELS,
    SHOT_LABELS,
    SOURCE_AUDIO_LABELS,
    ClipInfo,
    split_description,
)

# 每格交给模型重排的候选条数：不随上下文收缩（缩窗口实测掉分，见 _plan_blocks）
TOP_K = 8
# 一次请求的输入预算（估算 token）。装不下就分批，绝不缩每格候选数——
# 实测窗口 8→5 会让顶1 掉 0.15~0.25 分，而多批一次的代价只是多几次调用。
# 45k 是保守值：单批再大，模型漏格/串号的概率会上升（注意力问题，不是容量问题）。
INPUT_TOKEN_BUDGET = 45000
# 没有真实 tokenizer 时的估算：中文约 1.5 字符一个 token（偏保守，宁可提前缩窗口）
CHARS_PER_TOKEN = 1.5
# 每次请求带几格：0 = 一次选完（装不下才自动分批）
GRID_BATCH = 0
# 一次选失败（输出坏 / 截断）时的降级批大小：固定值，避免依赖可配置项绕成死循环
FALLBACK_BATCH = 8
# 提示词里的文本截断（太长会挤掉候选）
TEXT_LIMIT = 120
# 四段式描述的字段顺序（与 semantic-video 的写法一致）
DESCRIPTION_FIELDS: Tuple[str, ...] = ("场景", "人物", "动作", "叙事")

# 提示词载荷默认值：与 config.yaml 的 media.database.prompt 同源
DEFAULT_PROMPT: Dict[str, Any] = {
    # 描述四段各自能占多少字：动作/叙事是画面的核心，给的额度最大；
    # 「人物：无」这类空字段直接丢掉，不占篇幅
    "description_limits": {"场景": 30, "人物": 20, "动作": 40, "叙事": 30},
    # 不是四段式描述时的兜底额度
    "description_fallback_limit": 60,
    # 候选行附带哪些库内事实（列表即白名单，按这里顺序输出）
    "fields": ["type", "shot", "framing", "movement", "light", "text", "audio"],
    # 全库能力画像：纯统计，不额外调用模型；策略层据此只提库里真有的画面。
    #   combos     给多少条「标签组合」分布（夜景中景、人物夜景这类）
    #   rare_below 覆盖率低于它的标签归入「稀有」，避免把长尾当成主力
    "library_profile": {"combos": 6, "rare_below": 0.01},
}

# 角色与规则见 prompts/visual_strategy.md（改文件即可，不用动代码）
_STRATEGY_SYSTEM = load_prompt("visual_strategy.md")

# 角色与规则见 prompts/clip_rerank.md
_RERANK_SYSTEM = load_prompt("clip_rerank.md")


def direct_texts(
    texts: Sequence[str],
    script_text: str,
    llm_config: LLMConfig,
    chat_fn: Callable = partial(chat, label="视觉策略"),
    prompt_config: Optional[Mapping[str, Any]] = None,
    library: Optional[Sequence[ClipInfo]] = None,
) -> Tuple[List[str], List[Dict[str, Any]], str]:
    """
    策略层：给每格文本拼上「画面意图 / 避免」，返回 (新文本, 段落, 整片设计说明)。

    给了 ``library`` 时还要在提示词里附一份库容摘要（有哪些影片、哪些画面语汇、
    画面带字类占多少），否则模型会索要库里根本不存在的画面。

    模型给的区间越界或解析失败时，不改动任何文本（选片退回纯向量结果）。
    """
    if not texts:
        return list(texts), [], ""
    if not (script_text or "").strip():
        print("  视觉策略: 没有原文稿，跳过（选片按纯向量进行）")
        return list(texts), [], ""

    config = prompt_config or DEFAULT_PROMPT
    digest = library_profile(library, config) if library else ""
    messages = [
        {"role": "system", "content": _STRATEGY_SYSTEM},
        {
            "role": "user",
            "content": (
                f"共 {len(texts)} 个格子。\n\n格子清单：\n{_grid_list(texts)}\n\n"
                f"输出格式：{_STRATEGY_SHAPE}\n\n"
                + (f"素材库概况：\n{digest}\n\n" if digest else "")
                + f"文稿：\n{script_text.strip()}"
            ),
        },
    ]
    reply = chat_fn(messages, llm_config)
    document = _load_json(reply, "视觉策略")
    sections = _clean_sections(document.get("sections"), len(texts))
    design = str(document.get("design") or "").strip()
    if not sections:
        print("  视觉策略: 模型没给出可用区间，选片按纯向量进行")
        return list(texts), [], design

    augmented = list(texts)
    for section in sections:
        suffix = f"｜画面意图: {section['intent']}"
        if section["avoid"]:
            suffix += f"｜避免: {'、'.join(section['avoid'])}"
        for index in range(section["from"] - 1, section["to"]):
            augmented[index] = f"{texts[index]}{suffix}"
    print(f"  视觉策略: {len(sections)} 段意图，已拼进检索文本")
    return augmented, sections, design


def _estimate_tokens(chars: int) -> int:
    """按字符估算 token 数（没有 tokenizer 依赖时用，偏保守）"""
    return int(chars / CHARS_PER_TOKEN)


def _plan_blocks(
    texts: Sequence[str],
    candidates: Sequence[Sequence[Tuple[ClipInfo, float]]],
    count: int,
    top_k: int,
    batch: int,
    config: Mapping[str, Any],
) -> List[Tuple[List[int], int]]:
    """
    决定发几次请求、每次带哪些格子。

    默认一次选完；按预算估算装不下就按格切批，**每格候选数始终是 top_k**。
    早先的做法是缩窗口换取「一次选完」，但消融显示缩窗口会掉分
    （顶1 8→5 掉 0.15~0.25），而多一次调用的代价小得多，所以改成只分批。

    格子必须全选（漏一格就回退向量顺序），候选只是参考，因此调整的是「批」不是「格」。

    参数:
        texts (Sequence[str]): 每格字幕
        candidates (Sequence): 每格候选
        count (int): 要处理的格子数
        top_k (int): 每格候选上限
        batch (int): >0 时按调用方指定的分批，<=0 表示一次选完
        config (Mapping): 提示词载荷

    返回:
        list[(格子下标列表, 该批每格候选数)]: 每次请求对应一项
    """
    if batch > 0:
        return [
            (list(range(start, min(start + batch, count))), top_k)
            for start in range(0, count, batch)
        ]

    whole = list(range(count))
    fixed = len(_RERANK_SYSTEM)
    body = _rerank_body(texts, candidates, whole, top_k, config)
    tokens = _estimate_tokens(fixed + len(body))
    if tokens <= INPUT_TOKEN_BUDGET:
        print(
            f"  选片重排: 一次选完 {count} 格（每格 {top_k} 个候选，"
            f"输入约 {tokens / 1000:.1f}k tokens）"
        )
        return [(whole, top_k)]

    # 装不下就分批，绝不缩每格候选数：实测窗口 8 → 5 会让顶1 掉 0.15~0.25 分，
    # 而全局一次选相对分批在噪声内没有收益（四格消融见 evals 说明）
    ratio = INPUT_TOKEN_BUDGET / max(tokens, 1)
    size = max(1, int(count * ratio))
    batches = [
        (list(range(start, min(start + size, count))), top_k)
        for start in range(0, count, size)
    ]
    print(
        f"  选片重排: 一次装不下（{tokens / 1000:.1f}k tokens 超预算），"
        f"改分 {len(batches)} 批（每批 {size} 格，每格仍是 {top_k} 个候选）"
    )
    return batches


def rerank_candidates(
    texts: Sequence[str],
    candidates: Sequence[Sequence[Tuple[ClipInfo, float]]],
    llm_config: LLMConfig,
    chat_fn: Callable = partial(chat, label="选片重排"),
    top_k: int = TOP_K,
    batch: int = GRID_BATCH,
    library: Optional[Mapping[str, ClipInfo]] = None,
    prompt_config: Optional[Mapping[str, Any]] = None,
) -> Dict[int, str]:
    """
    重排层：每格列 Top-K 作参考，模型给一条编号，返回 {格子下标: clip_id}。

    召回结果只是参考，不再当白名单：该格全量榜单里的编号都接受，给了 ``library``
    （全库 ``clip_id → ClipInfo``）时连本格榜单之外的编号也接受；编造的不存在编号
    仍然丢弃。模型乱写或漏掉的格子不进字典，调用方据此保留向量顺序。
    """
    picks: Dict[int, str] = {}
    # 格子以文本为准；候选比文本少时只处理有候选的那几格
    count = min(len(texts), len(candidates))
    if count <= 0:
        return picks

    config = prompt_config or DEFAULT_PROMPT
    for block, window in _plan_blocks(texts, candidates, count, top_k, batch, config):
        messages = [
            {"role": "system", "content": _RERANK_SYSTEM},
            {"role": "user", "content": _rerank_body(texts, candidates, block, window, config)},
        ]
        reply = chat_fn(messages, llm_config)
        document = _load_json(reply, "选片重排")
        raw_picks = document.get("picks")
        first = block[0] + 1
        last = block[-1] + 1
        if not isinstance(raw_picks, list):
            print(f"  选片重排: 第 {first}-{last} 格没有 picks，保留向量顺序")
            continue
        # 本次请求里模型实际「看得见」的编号：每格窗口的并集。编号形如 4-145，
        # 是可枚举的，所以模型完全可能凭空写出一个库里恰好存在的编号——那种不算选择，
        # 是幻觉，必须丢掉（否则它绕过了检索，直接替我们决定用哪条）
        visible = {
            clip.clip_id for index in block for clip, _ in candidates[index][:window]
        }
        valid = 0
        borrowed = 0     # 借用了别格窗口里的候选（模型有权跨格挑选）
        dropped = 0      # 本次请求没出现过：编造或越过 Top-K 边界，一律丢弃
        for item in raw_picks:
            if not isinstance(item, dict):
                continue
            number = _to_int(item.get("grid"))
            if number is None or number < 1 or number > len(block):
                continue
            index = block[number - 1]
            choice = str(item.get("clip") or "").strip().lstrip("#＃").strip()
            own = {clip.clip_id for clip, _ in candidates[index][:window]}
            if choice not in own:
                # 只有「本次请求里真的出现过」的编号才可用：Top-K 是边界，
                # 本格榜单排第 9 条的素材没给模型看过，不因为它恰好存在就采纳
                if choice in visible:
                    borrowed += 1
                else:
                    dropped += 1
                    print(
                        f"  选片重排: 格 {index + 1} 的 {choice} 没出现在本次请求的候选里，丢弃"
                    )
                    continue
            picks[index] = choice
            valid += 1
        notes = []
        if borrowed:
            notes.append(f"跨格借用 {borrowed}")
        if dropped:
            notes.append(f"越界丢弃 {dropped}")
        print(
            f"  选片重排: 第 {first}-{last} 格，采纳 {valid}/{len(block)} 条模型选择"
            + (f"（{'，'.join(notes)}）" if notes else "")
        )

    # 一次选失败（输出坏 / 截断）时整片都没有选择，代价比分批大得多：
    # 退回分批再试一次，失败面就从「整片」缩小到「一批」
    if not picks and batch <= 0 and count > FALLBACK_BATCH:
        print(f"  选片重排: 一次选没有拿到任何选择，改按 {FALLBACK_BATCH} 格分批重试")
        return rerank_candidates(
            texts, candidates, llm_config, chat_fn=chat_fn, top_k=top_k,
            batch=FALLBACK_BATCH, library=library, prompt_config=prompt_config,
        )
    return picks


def apply_pick(
    options: Sequence[Tuple[ClipInfo, float]],
    clip_id: Optional[str],
    library: Optional[Mapping[str, ClipInfo]] = None,
) -> List[Tuple[ClipInfo, float]]:
    """
    把模型选中的切片提到队首。

    在本格候选里 → 挪到队首（保留它的分数）；不在本格候选但 ``library`` 里有
    → 直接插队首（这时没有相似度分数，记 0）；都没有 → 原样返回（回退向量顺序）。
    """
    if not clip_id:
        return list(options)
    ordered = list(options)
    for position, (clip, _) in enumerate(ordered):
        if clip.clip_id == clip_id:
            ordered.insert(0, ordered.pop(position))
            return ordered
    if library:
        clip = library.get(clip_id)
        if clip is not None:
            ordered.insert(0, (clip, 0.0))
    return ordered


_STRATEGY_SHAPE = """{"design": "整片视觉调性说明",
 "sections": [{"from": 1, "to": 6, "intent": "要什么画面", "avoid": ["不要的画面"], "material": "cinematic_broll"}]}"""


def _grid_list(texts: Sequence[str]) -> str:
    lines = []
    for index, text in enumerate(texts, start=1):
        body = (text or "").strip().replace("\n", " ")
        if len(body) > TEXT_LIMIT:
            body = body[:TEXT_LIMIT] + "…"
        lines.append(f"#{index} {body}")
    return "\n".join(lines)


def _rerank_body(
    texts: Sequence[str],
    candidates: Sequence[Sequence[Tuple[ClipInfo, float]]],
    block: Sequence[int],
    top_k: int,
    prompt_config: Optional[Mapping[str, Any]] = None,
) -> str:
    config = prompt_config or DEFAULT_PROMPT
    lines = []
    for number, index in enumerate(block, start=1):
        text = (texts[index] or "").strip().replace("\n", " ")
        if len(text) > TEXT_LIMIT:
            text = text[:TEXT_LIMIT] + "…"
        options = candidates[index][:top_k]
        duration = max((clip.duration for clip, _ in options), default=0.0)
        lines.append(f'#{number} [这一格约 {duration:.1f}s] {text}')
        lines.append("  候选：")
        for clip, _score in options:
            description = describe_for_prompt(clip, config)
            film = clip.video_name or "未知影片"
            facts = clip_facts(clip, config)
            head = f"    - {clip.clip_id} | {description} | {clip.duration:.1f}s | {film}"
            lines.append(head + (f" | {facts}" if facts else ""))
        lines.append("")
    return "\n".join(lines).strip()


def _truncate(text: str, limit: int) -> str:
    """按字数截断（limit<=0 表示不截断）"""
    flat = " ".join((text or "").split())
    if limit <= 0 or len(flat) <= limit:
        return flat
    return flat[:limit] + "…"


def describe_for_prompt(clip: ClipInfo, prompt_config: Optional[Mapping[str, Any]] = None) -> str:
    """
    候选行的画面描述：四段拆开、丢掉「人物：无」这类空字段、按字段分配额度。

    整体截断到 48 字会把「动作 / 叙事」砍掉——那正是判断画面能不能对上的关键。
    """
    config = prompt_config or DEFAULT_PROMPT
    limits = config.get("description_limits") or {}
    fallback = int(config.get("description_fallback_limit") or 60)
    fields = split_description(clip.description)
    if not fields:
        return _truncate(clip.description, fallback)

    parts = []
    for name in DESCRIPTION_FIELDS:
        value = (fields.get(name) or "").strip()
        if not value or value == "无":
            continue
        parts.append(f"{name}：{_truncate(value, int(limits.get(name) or 0))}")
    return " ".join(parts) or _truncate(clip.description, fallback)


def _tag_names(clip: ClipInfo, dimension: str) -> List[str]:
    return [tag.name for tag in clip.tag_details if tag.category == dimension]


def clip_facts(clip: ClipInfo, prompt_config: Optional[Mapping[str, Any]] = None) -> str:
    """
    候选行的库内事实：内容类型 / 镜头节奏 / 景别 / 运镜 / 光线色调 / 文字占比 / 源声。

    这些是 semantic-video 由 CV 规则标好的硬事实，比 VLM 描述可信；模型据此才能
    执行「不要带字画面」「不要口播人物」「调性统一」这些要求，而不是靠猜。
    """
    config = prompt_config or DEFAULT_PROMPT
    enabled = config.get("fields") or DEFAULT_PROMPT["fields"]
    items: List[str] = []

    for field in enabled:
        if field == "type":
            content = CONTENT_LABELS.get(clip.content or "", clip.content or "")
            parts = [part for part in (content, clip.suggested_use) if part]
            if parts:
                items.append("类型:" + "·".join(parts))
        elif field == "shot":
            parts = [
                SHOT_LABELS.get(clip.shot_type, clip.shot_type),
                PACE_LABELS.get(clip.pace, clip.pace),
            ]
            parts = [part for part in parts if part]
            if parts:
                items.append("镜头:" + "/".join(parts))
        elif field == "framing":
            names = _tag_names(clip, "景别")
            if names:
                items.append("景别:" + "、".join(dict.fromkeys(names)))
        elif field == "movement":
            names = _tag_names(clip, "运镜")
            if names:
                items.append("运镜:" + "、".join(dict.fromkeys(names)))
        elif field == "light":
            names = _tag_names(clip, "光线") + _tag_names(clip, "色调")
            if names:
                items.append("光色:" + "、".join(dict.fromkeys(names)))
        elif field == "text":
            if clip.text_score is not None:
                text = f"文字:{clip.text_score:.2f}"
                if clip.lower_text_score is not None:
                    text += f"(底部{clip.lower_text_score:.2f})"
                items.append(text)
        elif field == "audio":
            label = SOURCE_AUDIO_LABELS.get(clip.source_audio, clip.source_audio)
            if label:
                items.append("源声:" + label)
        elif field == "tags":
            names = [
                tag.name
                for tag in clip.tag_details
                if tag.category in ("内容", "动态", "情绪") and tag.name
            ]
            if names:
                items.append("标签:" + "、".join(dict.fromkeys(names)))
    return " | ".join(items)


def library_profile(
    clips: Sequence[ClipInfo],
    prompt_config: Optional[Mapping[str, Any]] = None,
) -> str:
    """
    全库能力画像：整个库实际有什么画面，纯统计（不调用模型、不受影片数影响）。

    之前给策略层的是「切片最多的 8 部片名」——库一大就代表不了整体，还会把
    「某部片镜头多」误当成「库里这类画面多」。这里换成能力维度：

        每个维度列全（景别/光线/情绪…都只有几个到十几个值），带覆盖率；
        给出标签组合分布（夜景+中景这种真正决定可检索性的组合）；
        单列稀有与缺失，避免策略层把长尾当主力写进 intent。

    参数:
        clips (Sequence[ClipInfo]): 可用切片
        prompt_config (Mapping): media.database.prompt；读 library_profile 段

    返回:
        str: 画像文本（空库返回空串）
    """
    if not clips:
        return ""
    config = prompt_config or DEFAULT_PROMPT
    profile_config = config.get("library_profile") or DEFAULT_PROMPT["library_profile"]
    combo_limit = max(int(profile_config.get("combos") or 0), 0)
    rare_below = float(profile_config.get("rare_below") or 0.0)

    total = len(clips)
    films = len({clip.video_id for clip in clips})
    lines = [f"可用切片 {total} 条，来自 {films} 部影片（以下统计覆盖全部切片）。"]

    content_counts: Dict[str, int] = {}
    for clip in clips:
        label = CONTENT_LABELS.get(clip.content or "", clip.content or "未知")
        content_counts[label] = content_counts.get(label, 0) + 1
    ranked_content = sorted(content_counts.items(), key=lambda item: -item[1])
    lines.append(
        "内容构成："
        + "、".join(f"{name} {count}({count / total:.0%})" for name, count in ranked_content)
    )

    dimension_names = ("景别", "运镜", "光线", "色调", "内容", "动态", "情绪", "字幕")
    rare: List[str] = []
    for dimension in dimension_names:
        counts: Dict[str, int] = {}
        for clip in clips:
            for name in _tag_names(clip, dimension):
                counts[name] = counts.get(name, 0) + 1
        if not counts:
            continue
        ranked = sorted(counts.items(), key=lambda item: -item[1])
        shown = []
        for name, count in ranked:
            share = count / total
            if share < rare_below:
                rare.append(f"{name}({share:.1%})")
                continue
            shown.append(f"{name} {count}({share:.0%})")
        if shown:
            lines.append(f"{dimension}：" + "、".join(shown))

    # 组合分布：单看「119 个夜景」「326 个中景」并不等于有足够的「夜景中景」
    for left, right in (("景别", "光线"), ("内容", "光线")):
        combos: Dict[str, int] = {}
        for clip in clips:
            lefts = _tag_names(clip, left)
            rights = _tag_names(clip, right)
            for one in lefts:
                for other in rights:
                    key = f"{one}{other}"
                    combos[key] = combos.get(key, 0) + 1
        if not combos or combo_limit <= 0:
            continue
        ranked = sorted(combos.items(), key=lambda item: -item[1])[:combo_limit]
        lines.append(
            f"{left}×{right}："
            + "、".join(f"{name} {count}" for name, count in ranked)
        )

    # 时长：决定一个 intent 能写成「一个长镜头」还是「一组短切」
    for need in (5.0, 15.0, 30.0):
        cover = sum(1 for clip in clips if clip.duration >= need) / total
        lines.append(f"时长：能用满 {need:.0f}s 的 {cover:.0%}")
    if rare:
        lines.append("稀有（占比很低，别当主力）：" + "、".join(rare[:12]))
    return "\n".join(lines)


def materials_of(sections: Sequence[Mapping[str, Any]]) -> str:
    """段落素材需求的简短汇总，用于控制台核对"""
    counts: Dict[str, int] = {}
    for section in sections or ():
        material = str(section.get("material") or "unspecified")
        counts[material] = counts.get(material, 0) + 1
    return "、".join(
        f"{MATERIAL_LABELS.get(name, name).split('（')[0]} {count}"
        for name, count in sorted(counts.items(), key=lambda item: -item[1])
    )


def _clean_sections(raw, total: int) -> List[Dict[str, Any]]:
    """区间校验：越界、倒序、缺字段的段直接丢掉"""
    if not isinstance(raw, list):
        return []
    sections: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        first = _to_int(item.get("from"))
        last = _to_int(item.get("to"))
        if first is None or last is None:
            continue
        if first < 1 or last > total or last < first:
            continue
        intent = str(item.get("intent") or "").strip()
        if not intent:
            continue
        avoid = item.get("avoid")
        if isinstance(avoid, str):
            avoid = [avoid]
        clean_avoid = [str(word).strip() for word in avoid if str(word).strip()] if isinstance(avoid, list) else []
        material = str(item.get("material") or "").strip()
        if material not in MATERIALS:
            material = "unspecified"
        sections.append(
            {
                "from": first,
                "to": last,
                "intent": intent,
                "avoid": clean_avoid,
                "material": material,
            }
        )
    return sections


def _load_json(text: str, what: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        print(f"  {what}: 模型回复里没有 JSON，跳过")
        return {}
    try:
        data = json.loads(raw[start : end + 1])
    except ValueError as error:
        print(f"  {what}: JSON 解析失败（{error}），跳过")
        return {}
    return data if isinstance(data, dict) else {}


def _to_int(value) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


__all__ = [
    "apply_pick",
    "clip_facts",
    "describe_for_prompt",
    "direct_texts",
    "library_profile",
    "materials_of",
    "rerank_candidates",
]
