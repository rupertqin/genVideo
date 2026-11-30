"""
背景音乐 / 转场音效的排布

只做「在旁白时间轴上叠音频事件」，不改动时间轴本身：
    - BGM：一条主调，循环铺满全片，首尾淡入淡出，由旁白触发闪避；
      音效区间另用时间线门控挖断口（不走 sidechain）
    - 音效：结束在切换点上（提前 duration 起播），一个切点一处
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from genvideo.utils.clip_utils import AudioUnit

# BGM 归一到的平均响度（dBFS）；成片旁白实测约 -14dB，压到 -25 相当于低 11dB
BGM_TARGET_LOUDNESS_DB = -25.0
BGM_FADE_IN = 1.5
BGM_FADE_OUT = 2.0

# 转场音效整体增益：要能"听得见"才能当转场，素材本身已是 -25dBFS 左右，抬到 0dB 才压得住旁白尾部
SFX_GAIN_DB = 0.0

# 闪避（sidechaincompress）：旁白一出现就把 BGM 压下去
# threshold 是线性幅度（0.09 ≈ -21dB）；比例 3 大约压 4~5dB，旁白全程说话时不至于把 BGM 压没
DUCK_THRESHOLD = 0.09
DUCK_RATIO = 3.0
DUCK_ATTACK_MS = 20
DUCK_RELEASE_MS = 350

# 转场「断口」：音效期间把 BGM 挖下去（用时间轴上的 volume 门控，不依赖 sidechain 对齐），
# 洞 → 画面切 → 音效，才有"停一拍"的剧场感。0.28 线性 ≈ -11dB
TRANSITION_DIP_GAIN = 0.28
# 断口在音效起播前 0.1s 开始、音效结束后再拖 0.2s，避免切点处声音断得太干净
TRANSITION_DIP_LEAD = 0.1
TRANSITION_DIP_TAIL = 0.2

# 转场音效优先用这些关键字挑素材（whoosh / 转场风声），挑不到就取最短的音效
TRANSITION_HINTS = ("whoosh", "woosh", "swish", "swoosh", "transition", "riser", "wind")


@dataclass
class AudioEvent:
    """时间轴上的一段音频（播放源文件中 [source_start, source_start + duration)）"""

    path: str
    at: float
    duration: float
    gain_db: float = 0.0
    loop: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.0
    label: str = ""
    source_start: float = 0.0


@dataclass
class AudioPlan:
    """整片的音频层：BGM（可空）+ 若干个音效事件"""

    bgm: Optional[AudioEvent] = None
    sfx: List[AudioEvent] = field(default_factory=list)


def pick_bgm(units: Sequence[AudioUnit]) -> Optional[AudioUnit]:
    """挑主调：优先最长的那条 BGM（主调通常比短提示音长得多）"""
    candidates = [unit for unit in units if unit.role == "bgm"]
    if not candidates:
        return None
    return max(candidates, key=lambda unit: unit.duration)


def pick_transition_sfx(units: Sequence[AudioUnit]) -> Optional[AudioUnit]:
    """挑转场音效：优先名字里带 whoosh/转场字样的，其次取最短的（短促不拖）"""
    candidates = [unit for unit in units if unit.role == "sfx"]
    if not candidates:
        return None
    hinted = [
        unit
        for unit in candidates
        if any(hint in unit.name.lower() for hint in TRANSITION_HINTS)
    ]
    pool = hinted or candidates
    return min(pool, key=lambda unit: unit.duration)


def build_audio_plan(
    units: Sequence[AudioUnit],
    total_duration: float,
    cut_points: Sequence[float] = (),
) -> AudioPlan:
    """
    根据库里的音频素材生成整片音频层。

    参数:
        units: load_audio_units 的结果
        total_duration: 成片时长（= 旁白时长），BGM 铺满到这里
        cut_points: 切换点（秒）。转场音效结束在这些点上，提前 duration 起播；
            太靠前（起点为负）或落在片尾的切点跳过

    返回:
        AudioPlan（库里没有对应素材时对应字段为空）
    """
    plan = AudioPlan()

    bgm_unit = pick_bgm(units)
    if bgm_unit is not None and total_duration > 0:
        gain = 0.0
        if bgm_unit.loudness_db is not None:
            gain = BGM_TARGET_LOUDNESS_DB - float(bgm_unit.loudness_db)
        plan.bgm = AudioEvent(
            path=bgm_unit.path,
            at=0.0,
            duration=bgm_unit.duration,
            gain_db=gain,
            loop=True,
            fade_in=min(BGM_FADE_IN, total_duration / 2),
            fade_out=min(BGM_FADE_OUT, total_duration / 2),
            label=bgm_unit.name,
            source_start=bgm_unit.start,
        )

    sfx_unit = pick_transition_sfx(units)
    if sfx_unit is not None:
        for point in cut_points:
            if point <= 0 or point >= total_duration:
                continue
            start = point - sfx_unit.duration
            if start < 0:
                continue
            plan.sfx.append(
                AudioEvent(
                    path=sfx_unit.path,
                    at=start,
                    duration=sfx_unit.duration,
                    gain_db=SFX_GAIN_DB,
                    label=sfx_unit.name,
                    source_start=sfx_unit.start,
                )
            )

    return plan
