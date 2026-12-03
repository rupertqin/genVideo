"""
大模型参与选片：策略层 + 重排层。

分工（都不改变「候选怎么来」，只改变「候选怎么排」）：
    - 策略层（1 次调用）：读全文稿、格子清单与**库容摘要**，产出每段「要什么画面 /
      不要什么画面 / 要什么素材」（素材需求驱动文字覆盖策略），拼进检索文本。
    - 重排层（每 BATCH 格一次调用）：每格列出向量 Top-K 作为**参考**，候选行附带库内
      事实（内容类型 / 镜头 / 景别 / 运镜 / 光线 / 文字占比 / 源声），模型可回库内任意
      编号（含同批其它格子里出现过的）；只校验编号真实存在，编造的丢弃。

向量检索、时长惩罚、广告过滤、同片不连用等既有护栏全部保留：
模型能把任意「库里真实存在的切片」提到队首，但拿不出一个不存在的编号。
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from genvideo.audio.llm import LLMConfig, chat
from genvideo.utils.clip_policy import MATERIAL_LABELS, MATERIALS
from genvideo.utils.clip_utils import (
    CONTENT_LABELS,
    PACE_LABELS,
    SHOT_LABELS,
    SOURCE_AUDIO_LABELS,
    ClipInfo,
    split_description,
)

# 每格交给模型重排的候选条数
TOP_K = 8
# 每次请求带几格（42 格 ≈ 6 次请求）
GRID_BATCH = 8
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
    # 库容摘要：策略层据此只提库里真有的画面
    "library_digest": {"films": 8, "tags": 6},
}

_STRATEGY_SYSTEM = """你是长篇解说视频的视觉导演。任务：读口播文稿、镜头格子清单与素材库概况，为每个格子段落定「画面意图」与「素材需求」。

规则：
1. 用格子编号区间表示段落（编号从 1 开始），区间要连续覆盖全部格子，不要重叠、不要漏。
2. intent 写这一段要什么画面（主体、环境、质感）；avoid 写不要什么画面（例如：人物特写、文字图表、屏幕录制、水印、卡通插画、室内办公）。
3. material 写这一段要什么素材，只能是这几个值之一：
   - cinematic_broll：干净的电影感空镜（不要文字、字幕、标题卡）
   - news：新闻/报道（画面可以带字幕、图表、口播）
   - poster：海报/标题/封面（要字卡或大字画面）
   - normal：普通叙事场景（干净更好，带点字也行）
   - unspecified：没想清楚，交给剪辑自己判断
4. 素材库概况里没有的画面类型不要写进 intent——检索只能从库里已有的切片里挑。
5. 整片视觉调性要统一，段落之间要有递进；抽象论述用抽象画面，具体事例用具体场景。
6. 只输出一个 JSON 对象：{"design": "整片视觉调性说明", "sections": [{"from": 1, "to": 6, "intent": "…", "avoid": ["…"], "material": "cinematic_broll"}]}
不要在 JSON 前后写任何解释。"""

_RERANK_SYSTEM = """你是资深剪辑师。给定若干格子的字幕文本与该格的候选切片（编号 | 画面描述 | 时长 | 影片 | 库内事实），为每格选一条最合适的。

规则：
1. 候选按相关度排好序，**只是参考**：候选都不合适时，可以改用同一批其它格子里出现过的编号，或你确知库里存在的编号；"clip" 必须原样抄编号，编造的编号会被丢弃。
2. 相邻格子不要用同一部影片，也不要连续选相似的画面。
3. 时长要够这一段（格子时长写在方括号里），画面要能对上文本的实际内容，别只看词面。
4. 库内事实比描述更可信：类型=画面含文字/文字标题卡 或 文字占比偏高时，除非这段本来就要字，否则别选；源声=带人声 的画面配上旁白会像两个人在说。
5. 整片镜头语言保持统一；宁可选略普通但干净的画面，也不要选带文字、水印、口播人物的画面。
6. 只输出一个 JSON 对象：{"picks": [{"grid": 1, "clip": "编号", "why": "一句话"}]}
不要在 JSON 前后写任何解释。"""


def direct_texts(
    texts: Sequence[str],
    script_text: str,
    llm_config: LLMConfig,
    chat_fn: Callable = chat,
    prompt_config: Optional[Mapping[str, Any]] = None,
    library: Optional[Sequence[ClipInfo]] = None,
) -> Tuple[List[str], List[Dict[str, Any]], str]:
    """
    策略层：给每格文本拼上「画面意图 / 避免」，返回 (新文本, 段落, 整片设计说明)。

    给了 ``library`` 时还要在提示词里附一份库容摘要（有哪些影片、哪些画面语汇、
    文字覆盖类占多少），否则模型会索要库里根本不存在的画面。

    模型给的区间越界或解析失败时，不改动任何文本（选片退回纯向量结果）。
    """
    if not texts:
        return list(texts), [], ""
    if not (script_text or "").strip():
        print("  视觉策略: 没有原文稿，跳过（选片按纯向量进行）")
        return list(texts), [], ""

    config = prompt_config or DEFAULT_PROMPT
    digest = library_digest(library, config) if library else ""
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


def rerank_candidates(
    texts: Sequence[str],
    candidates: Sequence[Sequence[Tuple[ClipInfo, float]]],
    llm_config: LLMConfig,
    chat_fn: Callable = chat,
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
    for start in range(0, count, batch):
        block = list(range(start, min(start + batch, count)))
        messages = [
            {"role": "system", "content": _RERANK_SYSTEM},
            {"role": "user", "content": _rerank_body(texts, candidates, block, top_k, config)},
        ]
        reply = chat_fn(messages, llm_config)
        document = _load_json(reply, "选片重排")
        raw_picks = document.get("picks")
        if not isinstance(raw_picks, list):
            print(f"  选片重排: 第 {start + 1}-{block[-1] + 1} 格没有 picks，保留向量顺序")
            continue
        valid = 0
        outside = 0
        for item in raw_picks:
            if not isinstance(item, dict):
                continue
            number = _to_int(item.get("grid"))
            if number is None or number < 1 or number > len(block):
                continue
            index = block[number - 1]
            choice = str(item.get("clip") or "").strip().lstrip("#＃").strip()
            ranked = candidates[index]
            known = {clip.clip_id for clip, _ in ranked}
            if choice not in known and not (library and choice in library):
                continue
            if choice not in {clip.clip_id for clip, _ in ranked[:top_k]}:
                outside += 1
            picks[index] = choice
            valid += 1
        print(
            f"  选片重排: 第 {start + 1}-{block[-1] + 1} 格，采纳 {valid}/{len(block)} 条模型选择"
            + (f"（其中 {outside} 条来自候选之外）" if outside else "")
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


def library_digest(
    clips: Sequence[ClipInfo],
    prompt_config: Optional[Mapping[str, Any]] = None,
) -> str:
    """
    库容摘要：可用切片数 / 影片数 / 内容构成 / 各维度标签 top-N / 主要影片。

    策略层看不到库的时候只能凭空写 intent，写出来的画面检索不到，白排一段。
    """
    if not clips:
        return ""
    config = prompt_config or DEFAULT_PROMPT
    digest_config = config.get("library_digest") or DEFAULT_PROMPT["library_digest"]
    films_limit = int(digest_config.get("films") or 0)
    tags_limit = int(digest_config.get("tags") or 0)

    lines = [f"可用切片 {len(clips)} 条，来自 {len({clip.video_id for clip in clips})} 部影片。"]

    content_counts: Dict[str, int] = {}
    for clip in clips:
        label = CONTENT_LABELS.get(clip.content or "", clip.content or "未知")
        content_counts[label] = content_counts.get(label, 0) + 1
    ranked_content = sorted(content_counts.items(), key=lambda item: -item[1])
    lines.append("内容构成：" + "、".join(f"{name} {count}" for name, count in ranked_content))

    for dimension in ("景别", "光线", "情绪"):
        counts: Dict[str, int] = {}
        for clip in clips:
            for name in _tag_names(clip, dimension):
                counts[name] = counts.get(name, 0) + 1
        if not counts:
            continue
        ranked = sorted(counts.items(), key=lambda item: -item[1])[: max(tags_limit, 1)]
        lines.append(f"{dimension}：" + "、".join(f"{name} {count}" for name, count in ranked))

    if films_limit > 0:
        film_counts: Dict[str, int] = {}
        for clip in clips:
            name = clip.video_name or "未知影片"
            film_counts[name] = film_counts.get(name, 0) + 1
        ranked_films = sorted(film_counts.items(), key=lambda item: -item[1])[:films_limit]
        lines.append(
            "主要影片（切片数）："
            + "、".join(f"{name} ({count})" for name, count in ranked_films)
        )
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
    "library_digest",
    "materials_of",
    "rerank_candidates",
]
