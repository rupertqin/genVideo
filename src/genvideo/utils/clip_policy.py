"""
画面文字过滤（screen_text_filter）

只管「画面里有没有字、有多少字」，不管广告——广告由 ad_guard 抽帧 OCR 判关键词，
两件事的依据与目的都不同：这里用库里的 `content` / `text_score` 判画面带字的程度，
是为了观感（解说片的背景不该满屏字幕、界面截图）。

库里 `content`（b_roll / text_overlay / title_card）与 `text_score`（文字占比）是
CV 规则标好的硬事实，但「带文字的画面」不等于坏素材：新闻、海报、标题卡本来就要字。
所以不搞一刀切，也不永远降权——由策略层给每段判一个「素材需求」，再按映射处理：

    干净的电影感 B-roll → 画面文字硬过滤 / 强降权
    新闻 / 报道         → 允许字幕
    海报 / 标题卡       → 允许甚至优先 title_card
    普通场景            → 轻度降权
    未明确要求          → 保持候选，交给重排层

`text_score` 是连续信号：扣分随占比线性增长（reference 处扣满），不设一刀切阈值。
硬过滤把某一格候选清空时**回退到未过滤候选**并打印，绝不因为策略挡住出片。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from genvideo.utils.clip_utils import ClipInfo

# 策略层可判的素材需求（顺序即提示词里的枚举顺序）
MATERIALS: Tuple[str, ...] = (
    "cinematic_broll",
    "news",
    "poster",
    "normal",
    "unspecified",
)

MATERIAL_LABELS: Dict[str, str] = {
    "cinematic_broll": "干净的电影感空镜（不要文字/字幕/标题卡）",
    "news": "新闻/报道（画面可以带字幕、图表、口播）",
    "poster": "海报/标题/封面（要字卡或大字画面）",
    "normal": "普通叙事场景（画面干净更好，但带点字也行）",
    "unspecified": "未明确要求（交给重排自己判断）",
}

MODE_LABELS: Dict[str, str] = {
    "hard_filter": "画面文字硬过滤",
    "strong_penalty": "画面文字强降权",
    "soft_penalty": "画面文字轻度降权",
    "allow": "允许画面文字",
    "prefer": "优先字卡",
    "keep": "不干预",
}

# 库里判为「画面带文字」的内容类型（talking_head 不在此列：口播是人物问题，不是文字问题）
TEXT_HEAVY_CONTENT: Tuple[str, ...] = ("text_overlay", "title_card")

# 默认策略：与 config.yaml 的 media.database.screen_text_filter 同源
DEFAULT_SCREEN_TEXT_FILTER: Dict[str, Any] = {
    # text_score 的参照值：semantic-video 库里 text_overlay 的中位数（约 0.09），
    # 扣分在参照值处到顶，避免高文字占比的切片被线性扣到负无穷
    "reference_text_score": 0.09,
    # 权重 1.0 时最多扣多少分（与时长惩罚上限 0.1 同量级）
    "max_penalty": 0.12,
    # 硬过滤时 text_score 的红线：超过它即视为「满屏文字」，即使 content 标成 b_roll 也挡
    "filter_threshold": 0.18,
    "modes": {
        "hard_filter": {"weight": 1.0, "filter": True},
        "strong_penalty": {"weight": 1.0},
        "soft_penalty": {"weight": 0.4},
        "allow": {"weight": 0.0},
        "prefer": {"weight": 0.0, "poster_boost": 0.06},
        "keep": {"weight": 0.0},
    },
    "materials": {
        "cinematic_broll": "hard_filter",
        "news": "allow",
        "poster": "prefer",
        "normal": "soft_penalty",
        "unspecified": "keep",
    },
}


def _section_policy(config: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    return config or DEFAULT_SCREEN_TEXT_FILTER


def resolve(material: str, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    素材需求 → 具体处理方式。

    参数:
        material (str): 策略层给的素材需求（不在枚举里时按 unspecified 处理）
        config (Mapping): media.database.screen_text_filter；None 用内置默认

    返回:
        dict: {material, mode, weight, filter, boost, reference, max_penalty, threshold}
    """
    policy = _section_policy(config)
    materials = policy.get("materials") or {}
    modes = policy.get("modes") or {}
    name = material if material in MATERIALS else "unspecified"
    mode = materials.get(name) or materials.get("unspecified") or "keep"
    mode_config = dict(modes.get(mode) or {})
    return {
        "material": name,
        "mode": mode,
        "weight": float(mode_config.get("weight") or 0.0),
        "filter": bool(mode_config.get("filter")),
        "boost": float(mode_config.get("poster_boost") or 0.0),
        "reference": float(policy.get("reference_text_score") or 0.09),
        "max_penalty": float(policy.get("max_penalty") or 0.0),
        "threshold": float(policy.get("filter_threshold") or 1.0),
    }


def describe(policy: Mapping[str, Any]) -> str:
    """一行中文说明，用于控制台核对（策略是否按意图生效）"""
    return (
        f"{policy['material']} → {MODE_LABELS.get(policy['mode'], policy['mode'])}"
        f"（扣分权重 {policy['weight']:.2f}"
        + (f"，硬过滤 text_score≥{policy['threshold']:.2f}" if policy["filter"] else "")
        + (f"，字卡加分 {policy['boost']:.2f}" if policy["boost"] else "")
        + "）"
    )


def materials_for_grids(
    sections: Sequence[Mapping[str, Any]],
    total: int,
    default: str = "unspecified",
) -> List[str]:
    """
    段落区间 → 每格的素材需求（未被任何段落覆盖的格子取 default）。

    段落来自策略层（clip_director.direct_texts）；embedding 模式没有段落，
    全部格子都是 default，行为与改动前完全一致。
    """
    materials = [default] * max(total, 0)
    for section in sections or ():
        material = str(section.get("material") or default)
        if material not in MATERIALS:
            material = default
        first = max(int(section.get("from") or 1) - 1, 0)
        last = min(int(section.get("to") or 0), total)
        for index in range(first, last):
            materials[index] = material
    return materials


# 文字行数达到这个数就按「满屏文字」处理：演职员表、字幕块、代码屏都属于这类。
# 像素占比（text_score）量的是「字占多大面积」，对这种细笔画画面会严重低估。
TEXT_LINES_LIMIT = 8


def is_blocked(
    clip: Optional[ClipInfo],
    policy: Mapping[str, Any],
    text_lines: int = 0,
) -> bool:
    """
    该切片在当前策略下是否不允许用（硬过滤口径）。

    三道判据互补：
        content      —— 库里已经标成「带字/字卡」的直接淘汰（最可靠）
        text_score   —— 文字像素占比达到阈值（大字、字幕条）
        text_lines   —— OCR 到的行数（演职员表这类细字满屏；需要调用方先跑预检）
    """
    if clip is None or not policy.get("filter"):
        return False
    if (clip.content or "") in TEXT_HEAVY_CONTENT:
        return True
    if (clip.text_score or 0.0) >= float(policy.get("threshold") or 1.0):
        return True
    return int(text_lines or 0) >= TEXT_LINES_LIMIT


def _score_delta(clip: ClipInfo, policy: Mapping[str, Any]) -> float:
    """连续扣分 / 字卡加分（text_score 越高扣得越多，参照值处扣满）"""
    delta = 0.0
    weight = float(policy.get("weight") or 0.0)
    text_score = clip.text_score or 0.0
    if weight > 0 and text_score > 0:
        reference = float(policy.get("reference") or 0.09)
        delta -= weight * float(policy.get("max_penalty") or 0.0) * min(
            1.0, text_score / max(reference, 1e-6)
        )
    boost = float(policy.get("boost") or 0.0)
    if boost and (clip.content or "") == "title_card":
        delta += boost
    return delta


def adjust_options(
    options: Sequence[Tuple[ClipInfo, float]],
    policy: Mapping[str, Any],
    text_lines: Optional[Mapping[str, int]] = None,
) -> Tuple[List[Tuple[ClipInfo, float]], int, bool]:
    """
    按策略过滤 / 扣分 / 加分后重排一格候选。

    参数:
        options (Sequence): 该格候选（按得分降序）
        policy (Mapping): resolve() 的结果
        text_lines (Mapping): {clip_id: OCR 文字行数}；给了才启用行数判据

    返回:
        (重排后的候选, 被过滤掉的条数, 是否因全被过滤而回退)

    全部候选都被过滤时原样返回并标记回退：宁可这一格出一点带字画面，
    也不能因为策略太严让整片失败。
    """
    if not options:
        return [], 0, False
    if policy.get("mode") in (None, "keep", "allow") and not policy.get("boost"):
        return list(options), 0, False

    kept: List[Tuple[ClipInfo, float]] = []
    dropped = 0
    lines = text_lines or {}
    for clip, score in options:
        if is_blocked(clip, policy, lines.get(clip.clip_id, 0)):
            dropped += 1
            continue
        kept.append((clip, score + _score_delta(clip, policy)))
    if not kept:
        return list(options), 0, True
    kept.sort(key=lambda item: -item[1])
    return kept, dropped, False
