"""
混音计划（AudioPlan）与混音参数：renderer 的音频入参。

分工：
    - ``audio.model``      描述故事里的声音（轨道 / 剪辑 / 自动化），是**创作数据**
    - ``audio.compile``    把创作数据编译成本模块的类型
    - 本模块                只放「怎么混」的类型与常量，不含任何素材选择逻辑

渲染图（N 条轨道）：

    旁白剪辑 → amix → [narr] ─┬─ asplit → 侧链 key
                              └─ 并入总混
    每条轨道：剪辑 → amix → 轨道增益 → 自动化 → 断口 →（旁白侧链闪避）→ [bus]
    总混：[narr][bus…] → amix → alimiter(level=0) → [aout]

混音优先级（旁白 > 环境声 > 音乐 > 音效 / 转场）用两套机制实现：

    - 音乐 / 环境声：``sidechaincompress`` 实时闪避（``DUCK_*``）
    - 音效 / 转场：编译期按「与旁白的交集」生成事件级音量包络（``SFX_DUCK_*``），
      不经过压缩器——音头不会被 attack 吃掉，重叠区间之外保持原增益
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# 闪避（sidechaincompress）：旁白一出现就把音乐 / 环境声压下去
# threshold 是线性幅度（0.09 ≈ -21dB）；比例 3 大约压 4~5dB，旁白全程说话时不至于把 BGM 压没
DUCK_THRESHOLD = 0.09
DUCK_RATIO = 3.0
DUCK_ATTACK_MS = 20
DUCK_RELEASE_MS = 350

# 转场「断口」：转场音效期间把音乐 / 环境声挖下去（用时间轴上的 volume 门控，
# 不依赖 sidechain 对齐），洞 → 画面切 → 音效，才有"停一拍"的剧场感。0.28 线性 ≈ -11dB
TRANSITION_DIP_GAIN = 0.28
# 断口在音效起播前 0.1s 开始、音效结束后再拖 0.2s，避免切点处声音断得太干净
TRANSITION_DIP_LEAD = 0.1
TRANSITION_DIP_TAIL = 0.2

# 音效 / 转场避让旁白：与旁白重叠的那几秒按时间轴降增益。
# 不走 sidechain —— 压缩器（attack 20ms / release 350ms）会把 2 秒 whoosh 的音头
# 一起压下去，听感变闷；时间轴增益是静态的、可预测的，也方便事后手改。
SFX_DUCK_DB = -6.0
SFX_DUCK_ATTACK = 0.08
SFX_DUCK_RELEASE = 0.15
# 重叠短于这个秒数就不处理，避免为几十毫秒的重叠造出一堆无意义的包络点
SFX_DUCK_MIN_OVERLAP = 0.15
# 需要避让旁白的轨道（只这三类：音乐/环境声走 sidechain，音效/转场走时间轴）
SFX_DUCK_ROLES: Tuple[str, ...] = ("sfx", "transition")


@dataclass
class AudioEvent:
    """
    时间轴上的一段音频。

    ``duration`` 是时间轴上的占用长度；``loop=True`` 时素材段
    [source_start, source_start + source_length) 循环铺满这整段。
    """

    path: str
    at: float
    duration: float
    gain_db: float = 0.0
    loop: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.0
    label: str = ""
    source_start: float = 0.0
    source_length: Optional[float] = None
    # 事件级音量自动化 [(项目时间轴秒, 分贝)]；编译期按「是否压到旁白」算出来。
    # 不用轨道级 automation：同一轨的多条音效各自重叠区间不同，轨道级会互相误伤。
    automation: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def material_length(self) -> float:
        """从素材文件里实际取多长"""
        return float(self.source_length) if self.source_length else float(self.duration)

    @property
    def source_end(self) -> float:
        """素材文件里的结束时刻"""
        return self.source_start + self.material_length


@dataclass
class AudioTrackPlan:
    """一条轨道的混音参数：若干个事件 + 轨道级增益 / 闪避 / 自动化"""

    role: str
    events: List[AudioEvent] = field(default_factory=list)
    gain_db: float = 0.0
    duck_under_narration: bool = False
    dip_under_transition: bool = False
    # 音量自动化关键点 [(时间, 分贝)]，按时间升序；相对轨道基准增益
    automation: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class AudioPlan:
    """整片的音频层：旁白剪辑 + 若干轨道"""

    narration: List[AudioEvent] = field(default_factory=list)
    tracks: List[AudioTrackPlan] = field(default_factory=list)
    duration: float = 0.0

    def transition_events(self) -> List[AudioEvent]:
        """转场轨上的事件（用来给音乐 / 环境声挖断口）"""
        events: List[AudioEvent] = []
        for track in self.tracks:
            if track.role == "transition":
                events.extend(track.events)
        return events

    def is_empty(self) -> bool:
        return not self.narration and not self.tracks

    def track(self, role: str) -> Optional[AudioTrackPlan]:
        for track in self.tracks:
            if track.role == role:
                return track
        return None
