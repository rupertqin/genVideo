"""
音频工程的文本格式（YAML / JSON）：导入与导出。

这份格式是「创作意图」的载体，不是渲染命令——它只描述什么声音在什么位置、
多大音量，具体滤镜由 ``compile`` + renderer 负责。所以它既可以手写，
也可以由后续的编排脚本生成器（LLM 或向量检索）产出。

示例::

    name: forest_night
    tail_seconds: 1.0
    anchors:                 # 叙事节拍 → 项目时间（秒），剪辑可以用 anchor 定位
      door_open: 3.0
      forest_in: 8.0
    tracks:
      - role: narration
        clips:
          - {path: assets/audio/story.m4a, timeline_start: 0, duration: 60}
      - role: ambience
        name: 森林风声
        gain_db: -6
        duck_under_narration: false
        clips:
          - {path: /abs/wind.wav, timeline_start: 0, duration: 60, fade_in: 3, loop: true}
      - role: sfx
        clips:
          - {path: /abs/steps.wav, anchor: {beat: forest_in, offset: 7}, duration: 7}
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from genvideo.audio.model import (
    AudioClip,
    AudioProject,
    AudioTrack,
    AutomationPoint,
    ROLES,
)


def load_spec(path: str) -> Dict[str, Any]:
    """读取 .yaml/.yml/.json 规格文件"""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"音频工程规格文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".json":
        import json

        try:
            data = json.loads(text)
        except ValueError as error:
            raise ValueError(f"音频工程 JSON 解析失败（{path}）: {error}") from error
    else:
        import yaml

        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ValueError(f"音频工程 YAML 解析失败（{path}）: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"音频工程规格必须是映射（{path}）")
    return data


def project_from_spec(spec: Dict[str, Any]) -> AudioProject:
    """规格映射 → AudioProject（anchor 只记录，编译时才解析成时间）"""
    if not isinstance(spec, dict):
        raise ValueError("音频工程规格必须是映射")

    name = str(spec.get("name") or "").strip()
    if not name:
        raise ValueError("音频工程规格缺少 name")

    tracks_spec = spec.get("tracks")
    if not isinstance(tracks_spec, list) or not tracks_spec:
        raise ValueError(f"音频工程 `{name}` 至少要有 1 条轨道")

    project = AudioProject(
        name=name,
        duration=_optional_float(spec.get("duration"), "duration"),
        tail_seconds=float(spec.get("tail_seconds") or 0.0),
        meta={"anchors": _anchors(spec.get("anchors"))},
    )

    for index, track_spec in enumerate(tracks_spec):
        if not isinstance(track_spec, dict):
            raise ValueError(f"音频工程 `{name}` 的第 {index + 1} 条轨道不是映射")
        track = _track_from_spec(track_spec, index)
        project.tracks.append(track)

    return project


def spec_from_project(project: AudioProject) -> Dict[str, Any]:
    """AudioProject → 规格映射（用于导出可编辑文本）"""
    spec: Dict[str, Any] = {"name": project.name}
    if project.duration:
        spec["duration"] = float(project.duration)
    if project.tail_seconds:
        spec["tail_seconds"] = float(project.tail_seconds)
    anchors = project.anchors()
    if anchors:
        spec["anchors"] = dict(anchors)

    tracks = []
    for track in project.tracks:
        item: Dict[str, Any] = {"role": track.role}
        if track.name and track.name != track.role:
            item["name"] = track.name
        if track.gain_db:
            item["gain_db"] = float(track.gain_db)
        if track.duck_under_narration is not None:
            item["duck_under_narration"] = bool(track.duck_under_narration)
        if track.dip_under_transition is not None:
            item["dip_under_transition"] = bool(track.dip_under_transition)
        if track.muted:
            item["muted"] = True
        item["clips"] = [_clip_to_dict(clip) for clip in track.clips]
        if track.automation:
            item["automation"] = [
                {"t": float(point.t), "value_db": float(point.value_db), "shape": point.shape}
                for point in track.automation
            ]
        tracks.append(item)
    spec["tracks"] = tracks
    return spec


def save_spec(project: AudioProject, path: str) -> str:
    """导出成 YAML（.json 结尾则写 JSON）"""
    data = spec_from_project(project)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    if os.path.splitext(path)[1].lower() == ".json":
        import json

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
    else:
        import yaml

        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)
    return path


# ---------------------------------------------------------------------------
# 内部：逐字段校验（报错带轨道序号，手写规格时好定位）
# ---------------------------------------------------------------------------

def _track_from_spec(track_spec: Dict[str, Any], index: int) -> AudioTrack:
    role = str(track_spec.get("role") or "").strip()
    if role not in ROLES:
        raise ValueError(
            f"第 {index + 1} 条轨道角色未知 `{role}`（可用: {', '.join(ROLES)}）"
        )

    clips_spec = track_spec.get("clips") or []
    if not isinstance(clips_spec, list):
        raise ValueError(f"第 {index + 1} 条轨道（{role}）的 clips 必须是列表")

    track = AudioTrack(
        role=role,
        name=str(track_spec.get("name") or "").strip(),
        gain_db=float(track_spec.get("gain_db") or 0.0),
        duck_under_narration=_optional_bool(track_spec.get("duck_under_narration")),
        dip_under_transition=_optional_bool(track_spec.get("dip_under_transition")),
        muted=bool(track_spec.get("muted") or False),
    )

    for clip_index, clip_spec in enumerate(clips_spec):
        if not isinstance(clip_spec, dict):
            raise ValueError(
                f"第 {index + 1} 条轨道（{role}）的第 {clip_index + 1} 条剪辑不是映射"
            )
        track.clips.append(_clip_from_spec(clip_spec, role, index, clip_index))

    automation_spec = track_spec.get("automation") or []
    if not isinstance(automation_spec, list):
        raise ValueError(f"第 {index + 1} 条轨道（{role}）的 automation 必须是列表")
    for point_index, point_spec in enumerate(automation_spec):
        if not isinstance(point_spec, dict) or "t" not in point_spec:
            raise ValueError(
                f"第 {index + 1} 条轨道（{role}）的第 {point_index + 1} 个自动化点缺少 t"
            )
        if "value_db" not in point_spec:
            raise ValueError(
                f"第 {index + 1} 条轨道（{role}）的第 {point_index + 1} 个自动化点缺少 value_db"
            )
        track.automation.append(
            AutomationPoint(
                t=float(point_spec["t"]),
                value_db=float(point_spec["value_db"]),
                shape=str(point_spec.get("shape") or "linear"),
            )
        )
    track.automation.sort(key=lambda point: point.t)
    return track


def _clip_from_spec(
    clip_spec: Dict[str, Any], role: str, track_index: int, clip_index: int
) -> AudioClip:
    where = f"第 {track_index + 1} 条轨道（{role}）的第 {clip_index + 1} 条剪辑"

    path = str(clip_spec.get("path") or "").strip()
    if not path:
        raise ValueError(f"{where} 缺少 path")

    duration = clip_spec.get("duration")
    if duration is None:
        raise ValueError(f"{where} 缺少 duration（秒）")

    anchor = clip_spec.get("anchor")
    if anchor is not None and not isinstance(anchor, dict):
        raise ValueError(f"{where} 的 anchor 必须是映射（如 {{beat: forest_in, offset: 7}}）")

    selection = _selection(clip_spec.get("selection"), where)

    try:
        return AudioClip(
            path=path,
            duration=float(duration),
            timeline_start=float(clip_spec.get("timeline_start") or 0.0),
            source_start=float(clip_spec.get("source_start") or 0.0),
            source_length=_optional_float(clip_spec.get("source_length"), "source_length"),
            gain_db=float(clip_spec.get("gain_db") or 0.0),
            fade_in=float(clip_spec.get("fade_in") or 0.0),
            fade_out=float(clip_spec.get("fade_out") or 0.0),
            loop=bool(clip_spec.get("loop") or False),
            label=str(clip_spec.get("label") or ""),
            asset_id=_optional_int(clip_spec.get("asset_id")),
            unit_id=_optional_int(clip_spec.get("unit_id")),
            anchor=anchor,
            selection=selection,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where} 无效: {error}") from error


def _clip_to_dict(clip: AudioClip) -> Dict[str, Any]:
    data: Dict[str, Any] = {"path": clip.path}
    if clip.timeline_start:
        data["timeline_start"] = float(clip.timeline_start)
    if clip.source_start:
        data["source_start"] = float(clip.source_start)
    # 循环剪辑的素材段长度：不写出来的话重新导入会退化成「整段都在循环」
    if clip.source_length:
        data["source_length"] = float(clip.source_length)
    data["duration"] = float(clip.duration)
    if clip.gain_db:
        data["gain_db"] = float(clip.gain_db)
    if clip.fade_in:
        data["fade_in"] = float(clip.fade_in)
    if clip.fade_out:
        data["fade_out"] = float(clip.fade_out)
    if clip.loop:
        data["loop"] = True
    if clip.label:
        data["label"] = clip.label
    if clip.asset_id is not None:
        data["asset_id"] = int(clip.asset_id)
    if clip.unit_id is not None:
        data["unit_id"] = int(clip.unit_id)
    if clip.anchor:
        data["anchor"] = dict(clip.anchor)
    if clip.selection:
        data["selection"] = dict(clip.selection)
    return data


def _selection(raw, where: str) -> Optional[Dict[str, Any]]:
    """
    选材依据：只记录、不校验语义，缺字段就丢。

    兼容旧工程：没有 selection 返回 None；结构不认识也返回 None，
    不让追溯字段拦住渲染。
    """
    if not isinstance(raw, dict):
        return None
    method = str(raw.get("method") or "").strip()
    if not method:
        return None
    selection: Dict[str, Any] = {"method": method}
    reason = str(raw.get("reason") or "").strip()
    if reason:
        selection["reason"] = reason
    score = raw.get("score")
    if score is not None and score != "":
        try:
            selection["score"] = float(score)
        except (TypeError, ValueError):
            pass
    model = str(raw.get("model") or "").strip()
    if model:
        selection["model"] = model
    return selection


def _anchors(raw) -> Dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("anchors 必须是映射（叙事节拍 → 秒）")
    anchors: Dict[str, float] = {}
    for key, value in raw.items():
        anchors[str(key)] = float(value)
    return anchors


def _optional_float(value, field: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} 必须是数字: {value}") from error


def _optional_int(value) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)


def _optional_bool(value) -> Optional[bool]:
    if value is None:
        return None
    return bool(value)


__all__ = [
    "load_spec",
    "save_spec",
    "project_from_spec",
    "spec_from_project",
]
