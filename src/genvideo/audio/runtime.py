"""
工程运行时：准备工程、把「旁白源时间」映射到「项目时间轴」。

generate 主流程只需要这一层的四个函数：

    - prepare_project: 拿一份工程（直接用规格文件 / 模型编排 / 向量编排）
    - project_cells: 旁白切点 → 项目时间轴上的格子边界（含无人声区间）
    - shift_cues: 字幕跟着旁白挪到项目时间轴
    - narration_source: 工程里旁白用的素材文件

工程只有一个载体：``output/script.yaml``（``audio/spec.py`` 的格式）。
两种编排模式都把结果写进这个文件，改完直接用它渲染即可。
"""
from __future__ import annotations

import os
from typing import Iterable, List, Optional, Sequence

from genvideo.audio.autobuild import MAX_QUERY_CHARS, build_embedding_project
from genvideo.audio.model import AudioClip, AudioProject, ROLE_NARRATION
from genvideo.audio.spec import load_spec, project_from_spec, save_spec
from genvideo.utils.clip_utils import AudioUnit
from genvideo.utils.subtitle_utils import SubtitleCue

# 格子边界去重阈值（秒）：比这更近的两个切点合成一个，避免闪帧
CELL_EPS = 0.1
# 编排产物（两种模式都写这一个文件）
DEFAULT_PROJECT_FILE = "output/script.yaml"
# 编排模式（config.yaml 顶层 mode 的取值：embedding = 向量 + 启发式，llm = 模型编排）
PROJECT_MODES = ("embedding", "llm")


def default_project_name(narration_path: str) -> str:
    """默认工程名 = 旁白文件名"""
    return os.path.splitext(os.path.basename(narration_path))[0] or "audio"


def prepare_project(
    narration_path: str,
    narration_duration: float,
    total_duration: float,
    units: Sequence[AudioUnit] = (),
    cut_points: Sequence[float] = (),
    project_name: Optional[str] = None,
    spec_path: Optional[str] = None,
    mode: str = "llm",
    llm_config=None,
    script_text: Optional[str] = None,
    cues: Sequence[SubtitleCue] = (),
    out_path: Optional[str] = None,
    db_path: Optional[str] = None,
) -> AudioProject:
    """
    准备本次渲染要用的音频工程。

    三种来源，优先级从上到下：
        1. ``spec_path``：直接用这份 YAML/JSON，不重新编排
        2. ``mode="llm"``：模型读文稿编排，结果写到 ``out_path``
        3. ``mode="embedding"``：向量编排（文稿段落 ↔ 素材 CLAP 向量），同样写到 ``out_path``

    参数:
        narration_path: 旁白文件
        narration_duration: 旁白时长（秒）
        total_duration: 项目总时长（秒）
        units: 素材库里的音频素材
        cut_points: 旁白时间轴上的切换点（挂转场音效用）
        project_name: 工程名；None 时用旁白文件名
        spec_path: 现成的工程文件（给了就不再编排）
        mode: embedding（向量 + 启发式）| llm（模型读文稿编排）
        llm_config: 模型接口参数（mode="llm" 必填）
        script_text: 原文稿（两种编排模式都必填）
        cues: 字幕（把段落摘句定位成秒）
        out_path: 编排产物路径；None 用 DEFAULT_PROJECT_FILE
        db_path: 素材库 SQLite（mode="embedding" 必填，用于现导音频向量）

    返回:
        AudioProject
    """
    name = project_name or default_project_name(narration_path)

    if spec_path:
        project = project_from_spec(load_spec(spec_path))
        print(
            f"编排脚本: 直接用 {spec_path}"
            f"（{len(project.tracks)} 条轨道，总长 {project.resolved_duration():.2f}s）"
        )
        return project

    path = out_path or DEFAULT_PROJECT_FILE

    if mode == "llm":
        from genvideo.audio.script import generate_script

        if llm_config is None:
            raise ValueError("audio.mode=llm 需要模型接口配置（config.yaml 的 llm）")
        result = generate_script(
            units=units,
            script_text=script_text or "",
            cues=cues,
            total=float(total_duration),
            narration_path=narration_path,
            narration_duration=float(narration_duration),
            name=name,
            out_path=path,
            llm_config=llm_config,
        )
        print(f"编排脚本: 模型编排 `{name}` → {result['path']}")
        return result["project"]

    if mode != "embedding":
        raise ValueError(f"未知音频编排模式 `{mode}`（可用: {', '.join(PROJECT_MODES)}）")

    from genvideo.audio.script import paragraph_beats
    from genvideo.audio.embed import encode_texts, export_audio_vectors

    if not (script_text or "").strip():
        raise ValueError("audio.mode=embedding 需要原文稿（段落切分与文本检索都用它）")
    beats, warnings = paragraph_beats(script_text, cues, float(total_duration))
    if not beats:
        raise ValueError("文稿没有定位到任何段落（检查字幕与原文稿是否对应）")

    audio_vectors = export_audio_vectors(db_path)
    # CLAP 的文本塔是英文语料训练的：中文直接编码会落到不相关区域（实测「雨打
    # 屋檐」最像「街头人声」）。先压成英文关键词再编码，失败自动回退原文。
    from genvideo.audio.translate import to_english_keywords

    chinese_texts = [beat["text"][:MAX_QUERY_CHARS] for beat in beats]
    query_texts = to_english_keywords(chinese_texts, llm_config)
    for source, translated in zip(chinese_texts, query_texts):
        if source != translated:
            print(f"文本检索: 「{source[:24]}」→ {translated}")
            break
    text_vectors = encode_texts(query_texts, db_path=db_path)

    narration_clips = [
        AudioClip(
            path=narration_path,
            duration=narration_duration,
            timeline_start=0.0,
            label=os.path.basename(narration_path),
        )
    ]
    # cut_points 是旁白源时间；留白会把画面整体后移，映射在工程内部按 holds 做
    project, more = build_embedding_project(
        units=units,
        beats=beats,
        audio_vectors=audio_vectors,
        text_vectors=text_vectors,
        narration_clips=narration_clips,
        total_duration=total_duration,
        cut_points=cut_points,
        name=name,
    )
    warnings.extend(more)
    print(
        f"编排脚本: 向量编排 `{project.name}`"
        f"（{len(beats)} 段 → {len(project.tracks)} 条轨道，"
        f"总长 {project.resolved_duration():.2f}s）"
    )
    save_spec(project, path)
    print(f"编排脚本: 已写入 {path}（可手改后用 --script 直接渲染）")
    for line in warnings:
        print(f"警告: {line}")
    return project


def project_cells(
    project: AudioProject,
    switch_points: Iterable[float],
    total: float,
) -> List[float]:
    """
    旁白源时间轴上的切换点 → 项目时间轴上的格子边界。

    除了旁白段落切点，还会把「无人声区间」的两端加进来：留白与片头片尾也要有自己的格子，
    否则那段时间的画面会一直挂在上一段上。

    返回:
        list[float]: 升序、去重、不含首尾（首尾由调用方补 0 / total）
    """
    points: List[float] = []
    for point in switch_points:
        mapped = project.map_source_time(float(point))
        if mapped is not None:
            points.append(mapped)

    for start, end in project.narration_gaps(total):
        points.extend((start, end))

    kept: List[float] = []
    for point in sorted(p for p in points if CELL_EPS < p < total - CELL_EPS):
        if kept and point - kept[-1] < CELL_EPS:
            continue
        kept.append(point)
    return kept


def shift_cues(
    project: AudioProject,
    cues: Iterable[SubtitleCue],
    total: float,
) -> List[SubtitleCue]:
    """
    字幕跟着旁白挪到项目时间轴。

    旁白整段挪动时是平移；旁白被切成多段并留出空档时，跨空档的字幕按「起点在项目上、
    时长不变」处理，不会把空档算进显示时长。落在旁白范围外的字幕直接丢弃。
    """
    gaps = project.narration_gaps(total)
    shifted: List[SubtitleCue] = []
    for cue in cues:
        start = project.map_source_time(cue.start)
        if start is None or start >= total:
            continue
        # 时长按素材里的原时长给，绝不能把留白算进显示时间
        end = start + cue.duration
        for gap_start, _gap_end in gaps:
            if start < gap_start - 1e-6 < end:
                # 字幕跨越留白：截到留白起点，留白期间不显示任何字幕
                end = gap_start
                break
        end = min(float(end), total)
        if end <= start:
            continue
        shifted.append(SubtitleCue(start=start, end=end, text=cue.text))
    shifted.sort(key=lambda cue: cue.start)
    return shifted


def narration_source(project: AudioProject) -> Optional[str]:
    """工程里旁白用的素材文件（有多段时取第一段）"""
    clips = project.narration_clips()
    return clips[0].path if clips else None


def narration_track(project: AudioProject):
    """旁白轨（没有则 None）"""
    return project.track(ROLE_NARRATION)


__all__ = [
    "CELL_EPS",
    "DEFAULT_PROJECT_FILE",
    "PROJECT_MODES",
    "default_project_name",
    "prepare_project",
    "project_cells",
    "shift_cues",
    "narration_source",
    "narration_track",
]
