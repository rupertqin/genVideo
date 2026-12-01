"""
音频工程的领域模型：轨道 / 剪辑 / 音量自动化。

与 ``utils/audio_mix.py`` 的分工：

    - 这里只描述「故事里有哪些声音、在项目时间轴的什么位置」，不涉及任何 ffmpeg 细节
    - ``audio_mix.AudioPlan`` 是编译产物（renderer 的入参），由 ``audio.compile`` 生成

时间语义（三个时间不要混）：

    - ``timeline_start`` 是这条剪辑在**成片时间轴**上的起点（秒）
    - ``duration`` 是它在成片时间轴上占的长度（秒）
    - ``source_start`` / ``source_length`` 是它在**素材文件**里取的片段（秒）
    - ``loop=True`` 时素材段循环播放，填满 ``duration`` 这段时长
      （背景音乐铺满全片、环境声铺满某个场景，都用这个）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# 五类轨道的叙事职责：旁白传信息、音乐保情绪、环境声保空间、音效标事件、转场连段落
ROLE_NARRATION = "narration"
ROLE_MUSIC = "music"
ROLE_AMBIENCE = "ambience"
ROLE_SFX = "sfx"
ROLE_TRANSITION = "transition"
ROLES: Tuple[str, ...] = (
    ROLE_NARRATION,
    ROLE_MUSIC,
    ROLE_AMBIENCE,
    ROLE_SFX,
    ROLE_TRANSITION,
)

# 默认会被旁白压下去的轨道（对白可听性优先）；可被轨道上的 duck_under_narration 覆盖
DUCKABLE_ROLES: Tuple[str, ...] = (ROLE_MUSIC, ROLE_AMBIENCE)


@dataclass
class AudioClip:
    """某个素材在时间轴上的一次使用（素材与实例分离：同一文件可以有多条剪辑）"""

    path: str
    duration: float
    timeline_start: float = 0.0
    source_start: float = 0.0
    # 素材段长度；None = 与 duration 相同（非循环剪辑的默认）
    source_length: Optional[float] = None
    gain_db: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    loop: bool = False
    label: str = ""
    asset_id: Optional[int] = None
    unit_id: Optional[int] = None
    # 生成期锚点：{"beat": "<叙事节拍>", "offset": 秒}；编译时解析成 timeline_start
    anchor: Optional[Dict] = None
    clip_id: Optional[int] = None
    # 选材依据（只用于追溯，不参与渲染）：
    #   {"method": "llm|clap|rule", "reason": "一句话", "score": 0.42, "model": "deepseek-chat"}
    # 旧工程文件没有这个字段时按 None 处理，序列化时省略。
    selection: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("音频剪辑缺少素材路径（path）")
        if self.duration <= 0:
            raise ValueError(f"音频剪辑时长必须大于 0（{self.path}: {self.duration}）")
        if self.timeline_start < 0 or self.source_start < 0:
            raise ValueError(f"音频剪辑时间不能为负（{self.path}）")
        if self.source_length is not None and self.source_length <= 0:
            raise ValueError(f"素材段长度必须大于 0（{self.path}: {self.source_length}）")
        if self.fade_in < 0 or self.fade_out < 0:
            raise ValueError(f"淡入淡出不能为负（{self.path}）")

    @property
    def material_length(self) -> float:
        """从素材文件里实际取多长（循环剪辑通常比 duration 短）"""
        return float(self.source_length) if self.source_length else float(self.duration)

    @property
    def end(self) -> float:
        """时间轴上的结束时刻"""
        return self.timeline_start + self.duration

    @property
    def source_end(self) -> float:
        """素材文件里的结束时刻"""
        return self.source_start + self.material_length

    def resolve_anchor(self, anchors: Dict[str, float]) -> None:
        """把 anchor 解析成 timeline_start（有 anchor 时以它为准）"""
        if not self.anchor:
            return
        beat = self.anchor.get("beat")
        if beat is None:
            if "at" in self.anchor:
                self.timeline_start = max(0.0, float(self.anchor["at"]))
                return
            raise ValueError(f"锚点缺少 beat（{self.path}）")
        if beat not in anchors:
            raise ValueError(
                f"音频剪辑引用了未定义的叙事节拍 `{beat}`（可用: "
                f"{', '.join(sorted(anchors)) or '无'}）"
            )
        self.timeline_start = max(0.0, anchors[beat] + float(self.anchor.get("offset", 0.0)))


@dataclass
class AutomationPoint:
    """轨道音量自动化的一个关键点（value 是分贝，相对轨道基准增益）"""

    t: float
    value_db: float
    shape: str = "linear"

    def __post_init__(self) -> None:
        if self.t < 0:
            raise ValueError("自动化关键点的时间不能为负")
        if self.shape not in ("linear", "hold"):
            raise ValueError(f"未知的自动化形状 `{self.shape}`（可用: linear, hold）")


@dataclass
class AudioTrack:
    """一条轨道：同一叙事职责的若干剪辑 + 轨道级增益 / 闪避 / 自动化"""

    role: str
    clips: List[AudioClip] = field(default_factory=list)
    name: str = ""
    gain_db: float = 0.0
    # None = 按角色默认（music/ambience 会被旁白压下去，旁白本身不会）
    duck_under_narration: Optional[bool] = None
    # None = 按角色默认（music/ambience 在转场音效区间挖断口）
    dip_under_transition: Optional[bool] = None
    muted: bool = False
    automation: List[AutomationPoint] = field(default_factory=list)
    track_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"未知的轨道角色 `{self.role}`（可用: {', '.join(ROLES)}）")
        if not self.name:
            self.name = self.role

    def should_duck(self) -> bool:
        if self.duck_under_narration is None:
            return self.role in DUCKABLE_ROLES
        return bool(self.duck_under_narration)

    def should_dip(self) -> bool:
        if self.dip_under_transition is None:
            return self.role in DUCKABLE_ROLES
        return bool(self.dip_under_transition)

    @property
    def end(self) -> float:
        """轨道上所有剪辑的最晚结束时刻"""
        return max((clip.end for clip in self.clips), default=0.0)


@dataclass
class AudioProject:
    """一个完整故事的音频工程（项目时间轴的主人）"""

    name: str
    tracks: List[AudioTrack] = field(default_factory=list)
    # 显式总时长；None 或 0 = 按内容算（最长剪辑 + tail_seconds）
    duration: Optional[float] = None
    tail_seconds: float = 0.0
    meta: Dict = field(default_factory=dict)
    project_id: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("音频工程必须有名字")
        if self.duration is not None and self.duration < 0:
            raise ValueError("音频工程总时长不能为负")
        if self.tail_seconds < 0:
            raise ValueError("片尾留白不能为负")

    # ---- 查询 ----

    def track(self, role: str) -> Optional[AudioTrack]:
        """取该角色的第一条轨道（没有则 None）"""
        for track in self.tracks:
            if track.role == role:
                return track
        return None

    def ensure_track(self, role: str, **kwargs) -> AudioTrack:
        """取该角色的轨道，没有就新建（同类轨道只自动建一条）"""
        existing = self.track(role)
        if existing is not None:
            return existing
        track = AudioTrack(role=role, **kwargs)
        self.tracks.append(track)
        return track

    def narration_clips(self) -> List[AudioClip]:
        """旁白剪辑（按时间轴顺序）"""
        track = self.track(ROLE_NARRATION)
        if track is None or track.muted:
            return []
        return sorted(track.clips, key=lambda clip: clip.timeline_start)

    def anchors(self) -> Dict[str, float]:
        """叙事节拍表（meta.anchors），供剪辑的 anchor 解析"""
        raw = self.meta.get("anchors") or {}
        return {str(key): float(value) for key, value in raw.items()}

    def resolve_anchors(self) -> None:
        anchors = self.anchors()
        for track in self.tracks:
            for clip in track.clips:
                clip.resolve_anchor(anchors)

    # ---- 时间轴 ----

    def with_intro(self, seconds: float) -> "AudioProject":
        """
        片头独占时间：所有剪辑、自动化点、叙事锚点整体后移 seconds。

        片头是一段只有标题卡、没有旁白的画面，音频必须跟着让位——否则标题还在
        屏幕上时旁白已经开口了。放在工程层平移一次，比在混音/字幕/画面各处分别
        打补丁可靠：三者用的是同一个偏移量。

        参数:
            seconds (float): 片头时长；<=0 时原样返回

        返回:
            AudioProject: self（便于链式调用）
        """
        offset = float(seconds or 0.0)
        if offset <= 0:
            return self
        for track in self.tracks:
            for clip in track.clips:
                clip.timeline_start = float(clip.timeline_start) + offset
            for point in track.automation:
                point.t = float(point.t) + offset
        if self.duration:
            self.duration = float(self.duration) + offset
        anchors = self.meta.get("anchors")
        if isinstance(anchors, dict) and anchors:
            self.meta["anchors"] = {
                str(key): float(value) + offset for key, value in anchors.items()
            }
        self.meta["intro_seconds"] = offset
        return self

    def resolved_duration(self) -> float:
        """项目总时长：显式值优先，否则按最长剪辑（循环剪辑按 duration 算到结尾）"""
        if self.duration and self.duration > 0:
            return float(self.duration)
        ends = [track.end for track in self.tracks if not track.muted]
        return (max(ends) if ends else 0.0) + self.tail_seconds

    def source_span(self) -> Optional[Tuple[float, float]]:
        """旁白素材的时间跨度（源时间，秒）：(起点, 终点)"""
        clips = self.narration_clips()
        if not clips:
            return None
        return (
            min(clip.source_start for clip in clips),
            max(clip.source_end for clip in clips),
        )

    def map_source_time(self, t: float) -> Optional[float]:
        """
        把「旁白素材里的时间」映射成「项目时间轴上的时间」。

        旁白可以被切成多段并放到时间轴的不同位置（中间留出无人声的场景），
        所以这个映射不是简单的加法：按剪辑的 source 区间查找。
        """
        for clip in self.narration_clips():
            if clip.source_start <= t < clip.source_end:
                return clip.timeline_start + (t - clip.source_start)
        last = None
        for clip in self.narration_clips():
            if t == clip.source_end:
                last = clip.end
        return last

    def narration_gaps(self, total: Optional[float] = None) -> List[Tuple[float, float]]:
        """
        旁白之间（以及首尾）的无人声区间，供画面在无人声段落里换镜。

        返回 [(start, end)]，已按时间排序、只保留长度 > 0 的区间。
        """
        clips = self.narration_clips()
        if not clips:
            return []
        total = float(total if total is not None else self.resolved_duration())
        gaps: List[Tuple[float, float]] = []
        if clips[0].timeline_start > 0.05:
            gaps.append((0.0, clips[0].timeline_start))
        for previous, current in zip(clips, clips[1:]):
            if current.timeline_start - previous.end > 0.05:
                gaps.append((previous.end, current.timeline_start))
        if total - clips[-1].end > 0.05:
            gaps.append((clips[-1].end, total))
        return gaps
