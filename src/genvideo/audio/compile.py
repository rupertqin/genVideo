"""
工程 → 混音计划（AudioPlan）：解析锚点、按轨道分组、派生渲染需要的参数。

这一层是「创作数据」与「ffmpeg 滤镜」之间唯一的桥：上层只认 AudioProject，
renderer 只认 AudioPlan，两边都不知道对方的结构。
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

from genvideo.audio.model import AudioClip, AudioProject, ROLE_NARRATION
from genvideo.utils.audio_mix import (
    SFX_DUCK_ATTACK,
    SFX_DUCK_DB,
    SFX_DUCK_MIN_OVERLAP,
    SFX_DUCK_RELEASE,
    SFX_DUCK_ROLES,
    AudioEvent,
    AudioPlan,
    AudioTrackPlan,
)

# 剪辑超出项目总时长的容差（秒）：超出这个值就报错，提示加长 duration / tail_seconds
OVERFLOW_TOLERANCE = 0.05


def compile_project(project: AudioProject, duration: Optional[float] = None) -> AudioPlan:
    """
    把音频工程编译成混音计划。

    参数:
        project: AudioProject（anchor 在这里解析成绝对时间）
        duration: 成片时长上限（--duration）；比工程短时按截断处理：
            起播点已越过截断点的剪辑整条丢弃，越过截断点的尾巴交给渲染层裁掉

    返回:
        AudioPlan：旁白剪辑 + 各轨道计划

    异常:
        ValueError: 项目时长无效、剪辑超出项目结尾、或锚点无法解析
    """
    project.resolve_anchors()
    full = project.resolved_duration()
    limit = float(duration) if duration and duration > 0 else None
    total = min(full, limit) if limit is not None else full
    if total <= 0:
        raise ValueError(
            f"音频工程 `{project.name}` 没有可播放内容（总时长为 0），请检查剪辑与 duration。"
        )
    truncated = limit is not None and limit < full - OVERFLOW_TOLERANCE

    plan = AudioPlan(duration=total)
    prepared = []
    for track in project.tracks:
        if track.muted:
            continue

        events = _drop_missing(track.name, [_event(clip) for clip in track.clips],
                               required=(track.role == ROLE_NARRATION))
        if truncated:
            # 截断后已经开不了口的剪辑不必进混音（否则会白开一路输入）
            events = [event for event in events if event.at < total]
        if not events:
            continue
        events.sort(key=lambda event: event.at)
        prepared.append((track, events))

    # 旁白先落位：音效 / 转场的避让要按旁白的实际发声区间算
    for track, events in prepared:
        if track.role == ROLE_NARRATION:
            plan.narration = events
    intervals = _narration_intervals(plan.narration, total)

    for track, events in prepared:
        if track.role == ROLE_NARRATION:
            continue
        if not truncated:
            _check_overflow(track.name, events, total)
        if track.role in SFX_DUCK_ROLES:
            _duck_under_narration(events, intervals)
        plan.tracks.append(
            AudioTrackPlan(
                role=track.role,
                events=events,
                gain_db=float(track.gain_db),
                duck_under_narration=track.should_duck(),
                dip_under_transition=track.should_dip(),
                automation=[(float(point.t), float(point.value_db)) for point in track.automation],
            )
        )

    if not plan.narration:
        raise ValueError(
            f"音频工程 `{project.name}` 没有旁白轨：旁白是时间轴与画面切格的基础，"
            "请在 narration 轨上放至少一条剪辑。"
        )
    return plan


def _drop_missing(track_name: str, events: List[AudioEvent], required: bool = False) -> List[AudioEvent]:
    """
    源文件已不存在的剪辑跳过并打印（素材库是外部系统，会被人重新整理目录）。

    旁白轨例外：旁白是时间轴的基础，全都找不到就没法出片，直接报错。
    """
    missing = [event for event in events if not os.path.exists(event.path)]
    if not missing:
        return events
    if required and len(missing) == len(events):
        raise ValueError(
            f"音频工程 `{track_name}` 的旁白素材全部不存在（例如 {missing[0].path}），"
            "请检查素材是不是被移动了，或删掉工程文件重新编排一次。"
        )
    print(
        f"音频工程: 轨道 `{track_name}` 有 {len(missing)} 条剪辑的源文件不存在，已跳过"
        f"（例如 {missing[0].path}）"
    )
    return [event for event in events if os.path.exists(event.path)]


def _event(clip: AudioClip) -> AudioEvent:
    return AudioEvent(
        path=clip.path,
        at=float(clip.timeline_start),
        duration=float(clip.duration),
        gain_db=float(clip.gain_db),
        loop=bool(clip.loop),
        fade_in=float(clip.fade_in),
        fade_out=float(clip.fade_out),
        label=clip.label,
        source_start=float(clip.source_start),
        source_length=float(clip.source_length) if clip.source_length else None,
    )


def _narration_intervals(events: List[AudioEvent], total: float) -> List[Tuple[float, float]]:
    """旁白实际发声区间（合并相邻 / 重叠段），音效避让的判定基准"""
    spans = sorted(
        (max(0.0, float(event.at)), min(float(event.at) + float(event.duration), total))
        for event in events
    )
    merged: List[Tuple[float, float]] = []
    for start, end in spans:
        if end - start <= 0:
            continue
        if merged and start <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            continue
        merged.append((start, end))
    return merged


def _duck_under_narration(
    events: List[AudioEvent], intervals: Sequence[Tuple[float, float]]
) -> None:
    """
    音效 / 转场与旁白重叠的区间降增益（事件级包络，不碰 BGM 的 sidechain）。

    只改重叠那几秒，前后留 ``SFX_DUCK_ATTACK`` / ``SFX_DUCK_RELEASE`` 的过渡，
    不重叠的部分保持原增益——这样音效冲击感还在，只是不会盖住人声。
    """
    if not intervals:
        return
    for event in events:
        points = _duck_points(event, intervals)
        if points:
            event.automation = points


def _duck_points(
    event: AudioEvent, intervals: Sequence[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    start = float(event.at)
    end = start + float(event.duration)
    points: List[Tuple[float, float]] = []
    for nar_start, nar_end in intervals:
        low, high = max(nar_start, start), min(nar_end, end)
        if high - low < SFX_DUCK_MIN_OVERLAP:
            continue
        if low - start > 1e-3:
            points.append((max(start, low - SFX_DUCK_ATTACK), 0.0))
        points.append((low, SFX_DUCK_DB))
        points.append((high, SFX_DUCK_DB))
        if end - high > 1e-3:
            points.append((min(end, high + SFX_DUCK_RELEASE), 0.0))
    return points


def _check_overflow(track_name: str, events: List[AudioEvent], total: float) -> None:
    """循环剪辑按项目结尾收口，其余剪辑不能越过项目结尾（否则等于静默截断）"""
    for event in events:
        if event.loop:
            continue
        end = event.at + event.duration
        if end > total + OVERFLOW_TOLERANCE:
            raise ValueError(
                f"轨道 `{track_name}` 的剪辑 {event.label or event.path} 结束于 {end:.2f}s，"
                f"超出项目总时长 {total:.2f}s。请加长工程的 duration / tail_seconds，"
                "或缩短这条剪辑。"
            )


__all__ = ["compile_project"]
