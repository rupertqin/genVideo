"""
大模型参与选片：策略层 + 重排层。

分工（都不改变「候选怎么来」，只改变「候选怎么排」）：
    - 策略层（1 次调用）：读全文稿与格子清单，产出每段「要什么画面 / 不要什么画面」，
      拼进检索文本，让向量检索的方向被文稿意图牵引。
    - 重排层（每 BATCH 格一次调用）：每格列出向量 Top-K 作为**参考**，模型可回库内
      任意编号（含同批其它格子里出现过的）；只校验编号真实存在，编造的丢弃。

向量检索、时长惩罚、广告过滤、同片不连用等既有护栏全部保留：
模型能把任意「库里真实存在的切片」提到队首，但拿不出一个不存在的编号。
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from genvideo.audio.llm import LLMConfig, chat
from genvideo.utils.clip_utils import ClipInfo

# 每格交给模型重排的候选条数
TOP_K = 8
# 每次请求带几格（42 格 ≈ 6 次请求）
GRID_BATCH = 8
# 提示词里的文本截断（太长会挤掉候选）
TEXT_LIMIT = 120
DESC_LIMIT = 48

_STRATEGY_SYSTEM = """你是长篇解说视频的视觉导演。任务：读口播文稿与镜头格子清单，为每个格子段落定「画面意图」。

规则：
1. 用格子编号区间表示段落（编号从 1 开始），区间要连续覆盖全部格子，不要重叠、不要漏。
2. intent 写这一段要什么画面（主体、环境、质感）；avoid 写不要什么画面（例如：人物特写、文字图表、屏幕录制、水印、卡通插画、室内办公）。
3. 整片视觉调性要统一，段落之间要有递进；抽象论述用抽象画面，具体事例用具体场景。
4. 只输出一个 JSON 对象：{"design": "整片视觉调性说明", "sections": [{"from": 1, "to": 6, "intent": "…", "avoid": ["…"]}]}
不要在 JSON 前后写任何解释。"""

_RERANK_SYSTEM = """你是资深剪辑师。给定若干格子的字幕文本与该格的候选切片（编号 | 画面描述 | 时长 | 影片），为每格选一条最合适的。

规则：
1. 候选按相关度排好序，**只是参考**：候选都不合适时，可以改用同一批其它格子里出现过的编号，或你确知库里存在的编号；"clip" 必须原样抄编号，编造的编号会被丢弃。
2. 相邻格子不要用同一部影片，也不要连续选相似的画面。
3. 时长要够这一段（格子时长写在方括号里），画面要能对上文本的实际内容，别只看词面。
4. 整片镜头语言保持统一；宁可选略普通但干净的画面，也不要选带文字、水印、口播人物的画面。
5. 只输出一个 JSON 对象：{"picks": [{"grid": 1, "clip": "编号", "why": "一句话"}]}
不要在 JSON 前后写任何解释。"""


def direct_texts(
    texts: Sequence[str],
    script_text: str,
    llm_config: LLMConfig,
    chat_fn: Callable = chat,
) -> Tuple[List[str], List[Dict[str, Any]], str]:
    """
    策略层：给每格文本拼上「画面意图 / 避免」，返回 (新文本, 段落, 整片设计说明)。

    模型给的区间越界或解析失败时，不改动任何文本（选片退回纯向量结果）。
    """
    if not texts:
        return list(texts), [], ""
    if not (script_text or "").strip():
        print("  视觉策略: 没有原文稿，跳过（选片按纯向量进行）")
        return list(texts), [], ""

    messages = [
        {"role": "system", "content": _STRATEGY_SYSTEM},
        {
            "role": "user",
            "content": (
                f"共 {len(texts)} 个格子。\n\n格子清单：\n{_grid_list(texts)}\n\n"
                f"输出格式：{_STRATEGY_SHAPE}\n\n文稿：\n{script_text.strip()}"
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

    for start in range(0, count, batch):
        block = list(range(start, min(start + batch, count)))
        messages = [
            {"role": "system", "content": _RERANK_SYSTEM},
            {"role": "user", "content": _rerank_body(texts, candidates, block, top_k)},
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
 "sections": [{"from": 1, "to": 6, "intent": "要什么画面", "avoid": ["不要的画面"]}]}"""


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
) -> str:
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
            description = (clip.description or "").strip().replace("\n", " ")
            if len(description) > DESC_LIMIT:
                description = description[:DESC_LIMIT] + "…"
            film = clip.video_name or "未知影片"
            lines.append(
                f"    - {clip.clip_id} | {description} | {clip.duration:.1f}s | {film}"
            )
        lines.append("")
    return "\n".join(lines).strip()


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
        sections.append({"from": first, "to": last, "intent": intent, "avoid": clean_avoid})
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


__all__ = ["apply_pick", "direct_texts", "rerank_candidates"]
