"""
semantic-video 切片背景

把 semantic-video 的 SQLite 当只读数据库使用：
    - load_clips: 查询切片（源视频路径 / 起止时间 / 语义描述 / 内容类型 / 标签）
    - segment_texts: 按切换点切出的「格子」收集落在该格内的字幕文字
    - match_clips: 格子文字与切片描述做向量相似度打分，取 top-1
    - cut_clip: 按切片起止时间从源视频截取并转码成背景片段（带缓存）

本模块只读数据库、不写对方数据；数据不满足约定（描述为空、时间无效、
源文件缺失）时只统计并跳过，同时打印汇总，由使用者去推动对方修数据。
"""
from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from genvideo.render.encoder import build_ffmpeg_encode_args, resolve_encoder
from genvideo.utils.subtitle_utils import SubtitleCue

# 需要的最小表集合（其余表用于补标签，缺失不影响主流程）
REQUIRED_TABLES = ("videos", "scenes")

EMBEDDING_CACHE_NAME = "embeddings.npz"

# 切片段缓存版本：编码参数/文件名规则变化时递增，避免复用旧片导致新参数不生效
CLIP_CACHE_VERSION = "v2"


@dataclass
class ClipInfo:
    """semantic-video 的一个切片"""

    clip_id: str
    video_path: str
    start: float
    end: float
    duration: float
    description: str
    content: Optional[str] = None
    tags: Tuple[str, ...] = ()


def load_clips(db_path: Optional[str]) -> List[ClipInfo]:
    """
    只读查询 semantic-video 的切片库。

    参数:
        db_path (str): SQLite 路径

    返回:
        list[ClipInfo]: 可用切片（源文件存在、描述非空、时间有效）

    异常:
        ValueError: 未配置数据库路径
        FileNotFoundError: 数据库文件不存在
        RuntimeError: 表结构不符 / 没有可用切片
    """
    if not db_path:
        raise ValueError(
            "未配置切片库路径（config.yaml 的 media.database.db），"
            "或把 media.type 改回 dir。"
        )
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"切片库不存在: {db_path}")

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        missing = [table for table in REQUIRED_TABLES if table not in tables]
        if missing:
            raise RuntimeError(
                f"切片库表结构不符，缺少: {', '.join(missing)}（请让 semantic-video 侧修数据）"
            )

        rows = connection.execute(
            """
            SELECT s.id AS scene_id, s.video_id, s.idx,
                   v.path, s.start, s.end, s.description, s.content
            FROM scenes s
            JOIN videos v ON v.id = s.video_id
            ORDER BY s.video_id, s.idx
            """
        ).fetchall()

        tag_map = {}
        if "scene_tags" in tables and "tags" in tables:
            for row in connection.execute(
                "SELECT st.scene_id, t.name FROM scene_tags st JOIN tags t ON t.id = st.tag_id"
            ):
                tag_map.setdefault(row[0], []).append(row[1])
    finally:
        connection.close()

    clips: List[ClipInfo] = []
    skipped = {"empty_description": 0, "bad_time": 0, "missing_file": 0}
    exists_cache = {}
    for row in rows:
        description = (row["description"] or "").strip()
        if not description:
            skipped["empty_description"] += 1
            continue

        start, end = float(row["start"]), float(row["end"])
        if end <= start:
            skipped["bad_time"] += 1
            continue

        video_path = row["path"] or ""
        if video_path not in exists_cache:
            exists_cache[video_path] = bool(video_path) and os.path.exists(video_path)
        if not exists_cache[video_path]:
            skipped["missing_file"] += 1
            continue

        clips.append(
            ClipInfo(
                clip_id=f"{row['video_id']}-{row['idx']}",
                video_path=video_path,
                start=start,
                end=end,
                duration=end - start,
                description=description,
                content=row["content"],
                tags=tuple(tag_map.get(row["scene_id"], ())),
            )
        )

    print(f"切片库: {db_path}")
    print(
        f"  记录 {len(rows)} 条，可用 {len(clips)} 条"
        f"（跳过: 描述为空 {skipped['empty_description']} / "
        f"时间无效 {skipped['bad_time']} / 源文件缺失 {skipped['missing_file']}）"
    )
    if not clips:
        raise RuntimeError(
            "切片库没有可用切片（源文件缺失或描述为空），请让 semantic-video 侧修数据后重试。"
        )
    return clips


def segment_texts(change_points: Sequence[float], cues: Sequence[SubtitleCue]) -> List[str]:
    """
    收集每个「格子」[t0, t1) 内的字幕文字。

    以字幕条目中点是否落在区间内归属；完全没有字幕的格子沿用相邻格文本
    （优先取后面一格，末尾格取前面一格）。

    参数:
        change_points (Sequence[float]): 切换点（含首尾）
        cues (Sequence[SubtitleCue]): 字幕条目

    返回:
        list[str]: 与格子一一对应的文本

    异常:
        ValueError: 切换点不足 / 所有格子都没有字幕
    """
    points = list(change_points)
    if len(points) < 2:
        raise ValueError("切换点不足，无法划分格子")

    texts: List[str] = []
    for start, end in zip(points, points[1:]):
        parts = []
        for cue in cues:
            middle = (cue.start + cue.end) / 2
            if start <= middle < end:
                text = (cue.text or "").strip()
                if text:
                    parts.append(text)
        texts.append("".join(parts))

    if not any(texts):
        raise ValueError(
            "所有格子都没有字幕文字：切片背景依赖字幕定位内容，请检查字幕文件是否与音频匹配。"
        )

    filled = list(texts)
    for index, text in enumerate(filled):
        if text:
            continue
        for later in range(index + 1, len(texts)):
            if texts[later]:
                filled[index] = texts[later]
                break
        else:
            for earlier in range(index - 1, -1, -1):
                if filled[earlier]:
                    filled[index] = filled[earlier]
                    break
    return filled


def _description_key(model_name: str, clip: ClipInfo) -> str:
    """向量缓存 key：模型 + 切片 + 描述指纹"""
    digest = hashlib.sha1(clip.description.encode("utf-8")).hexdigest()[:16]
    return f"{model_name}|{clip.clip_id}|{digest}"


def _load_encoder(model_name: str):
    """加载 sentence-transformers 编码器（缺少依赖/模型时给出可执行提示）"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            '切片背景需要 sentence-transformers，请先安装: pip install "genvideo[clips]"'
        ) from exc

    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"加载向量模型失败: {model_name}"
            f"（首次使用需联网下载，境外站点请先执行 proxy_on）: {exc}"
        ) from exc


def _encode(encoder, texts: Sequence[str]) -> np.ndarray:
    """统一编码入口（归一化向量，便于点积当余弦）"""
    vectors = encoder.encode(
        list(texts),
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _load_cache(cache_path: Optional[str]) -> dict:
    """读取 npz 向量缓存；文件损坏时按空缓存处理"""
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        data = np.load(cache_path, allow_pickle=False)
        return {str(key): vec for key, vec in zip(data["keys"], data["vecs"])}
    except Exception:
        return {}


def _save_cache(cache_path: Optional[str], cache: dict) -> None:
    """写回 npz 向量缓存"""
    if not cache_path or not cache:
        return
    directory = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(directory, exist_ok=True)
    keys = np.array(list(cache.keys()))
    vectors = np.vstack([cache[key] for key in keys])
    np.savez_compressed(cache_path, keys=keys, vecs=vectors)


# 时长不足的惩罚上限（相似度分数量级 0~1）：缺口越大扣得越多，
# 但最多只扣这么多，内容匹配明显更好时仍可胜出
DURATION_PENALTY_MAX = 0.1


def _similarity_scores(
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    model_name: str,
    cache_path: Optional[str],
    encoder,
) -> np.ndarray:
    """格子文本 × 切片描述的余弦相似度矩阵（切片向量走 npz 缓存）"""
    encoder = encoder or _load_encoder(model_name)
    cache = _load_cache(cache_path)

    missing = [
        (index, clip)
        for index, clip in enumerate(clips)
        if _description_key(model_name, clip) not in cache
    ]
    if missing:
        vectors = _encode(encoder, [clip.description for _, clip in missing])
        for (_, clip), vector in zip(missing, vectors):
            cache[_description_key(model_name, clip)] = vector
        _save_cache(cache_path, cache)

    clip_vectors = np.vstack([cache[_description_key(model_name, clip)] for clip in clips])
    segment_vectors = _encode(encoder, texts)
    return segment_vectors @ clip_vectors.T


def rank_clips(
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    model_name: str,
    cache_path: Optional[str] = None,
    needs: Optional[Sequence[float]] = None,
    encoder=None,
) -> List[List[Tuple[ClipInfo, float]]]:
    """
    每个格子按「内容相似度 - 时长不足惩罚」排序候选切片。

    时长项：cover = min(clip.duration / need, 1)，得分减去
    DURATION_PENALTY_MAX × (1 - cover)——够长的候选不扣分，越短扣得越多。
    这样时长够用的切片优先，但内容匹配明显更好时仍可胜出。

    参数:
        texts (Sequence[str]): 每个格子的文本
        clips (Sequence[ClipInfo]): 候选切片
        model_name (str): 向量模型名称或本地路径
        cache_path (str): 切片向量缓存（npz）；None 表示不缓存
        needs (Sequence[float]): 每个格子需要的时长（秒）；None 表示不考虑时长
        encoder: 可注入的编码器（测试用），需支持 encode(texts, ...) 返回二维数组

    返回:
        list[list[tuple[ClipInfo, float]]]: 与 texts 一一对应，每格是按得分降序的候选
    """
    if not clips:
        raise ValueError("候选切片为空")
    if not texts:
        return []
    if needs is not None and len(needs) != len(texts):
        raise ValueError(f"needs 数量({len(needs)})与格子数({len(texts)})不一致")

    scores = _similarity_scores(texts, clips, model_name, cache_path, encoder)
    if needs is not None:
        durations = np.array([clip.duration for clip in clips], dtype=np.float32)
        need_array = np.array(needs, dtype=np.float32)
        safe_needs = np.where(need_array > 0, need_array, 1.0)
        cover = np.clip(durations[None, :] / safe_needs[:, None], 0.0, 1.0)
        # need <= 0 的格子不考察时长
        cover = np.where(need_array[:, None] > 0, cover, 1.0)
        scores = scores - DURATION_PENALTY_MAX * (1.0 - cover)

    ranked: List[List[Tuple[ClipInfo, float]]] = []
    for row in scores:
        order = np.argsort(-row)
        ranked.append([(clips[int(index)], float(row[int(index)])) for index in order])
    return ranked


def match_clips(
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    model_name: str,
    cache_path: Optional[str] = None,
    encoder=None,
) -> List[Tuple[ClipInfo, float]]:
    """
    每个格子文本与切片描述做向量相似度打分，取分数最高的切片。

    参数:
        texts (Sequence[str]): 每个格子的文本
        clips (Sequence[ClipInfo]): 候选切片
        model_name (str): 向量模型名称或本地路径
        cache_path (str): 切片向量缓存（npz）；None 表示不缓存
        encoder: 可注入的编码器（测试用），需支持 encode(texts, ...) 返回二维数组

    返回:
        list[tuple[ClipInfo, float]]: 与 texts 一一对应（切片, 相似度）

    需要按时长挑选候选（避免循环填充）时用 rank_clips。
    """
    return [
        options[0]
        for options in rank_clips(texts, clips, model_name, cache_path, encoder=encoder)
    ]


def _ffmpeg_exe() -> str:
    """优先用 imageio-ffmpeg 自带的 ffmpeg"""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def clip_cache_path(
    cache_dir: str,
    clip: ClipInfo,
    duration: float,
    stage_size: Tuple[int, int],
    fps: int,
) -> str:
    """片段缓存路径（同一格、同尺寸、同帧率重复渲染直接复用）"""
    width, height = stage_size
    name = (
        f"{CLIP_CACHE_VERSION}_{clip.clip_id}_{clip.start:.2f}_{clip.end:.2f}"
        f"_{duration:.2f}_{width}x{height}_{int(fps)}.mp4"
    )
    return os.path.join(cache_dir, name)


_ENCODER_CACHE: dict = {}


def _resolve_encoder(encoder: str) -> str:
    """解析编码器：``auto`` 时探测硬件编码器，结果缓存避免每个片段都探测一次"""
    if encoder != "auto":
        return encoder
    if "auto" not in _ENCODER_CACHE:
        _ENCODER_CACHE["auto"] = resolve_encoder("auto")
    return _ENCODER_CACHE["auto"]


def _probe_video(path: str) -> Optional[Tuple[int, int, float]]:
    """
    探测源视频 (宽, 高, 帧率)；读不到时返回 None。

    用 PyAV 而不是 ffprobe：imageio-ffmpeg 只带 ffmpeg，没有 ffprobe。
    """
    try:
        import av

        with av.open(path) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 0.0
            return int(stream.width or 0), int(stream.height or 0), fps
    except Exception:
        return None


def _matches_stage(path: str, stage_size: Tuple[int, int], fps: int) -> bool:
    """源视频是否已是目标分辨率与帧率（可直接复制码流，无需缩放/转帧）"""
    probe = _probe_video(path)
    if not probe:
        return False
    width, height, source_fps = probe
    return (width, height) == (int(stage_size[0]), int(stage_size[1])) and abs(
        source_fps - float(fps)
    ) <= 0.01


def _encode_args(encoder: str, fps: int) -> List[str]:
    """转码参数：只留主视频流、统一帧率、去音轨；编码器可用硬件加速"""
    args = [
        "-map", "0:v:0",
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-sn", "-dn",
        "-r", str(int(fps)),
        "-an",
    ]
    args += build_ffmpeg_encode_args(encoder, "veryfast", None)
    args += ["-pix_fmt", "yuv420p"]
    return args


def _run_ffmpeg(cmd: Sequence[str], tip: str) -> None:
    """执行 ffmpeg，失败时抛出带 stderr 摘要的异常"""
    process = subprocess.run(cmd, capture_output=True, text=True)
    if process.returncode != 0:
        detail = (process.stderr or "").strip().splitlines()
        tail = " / ".join(detail[-3:]) if detail else "无输出"
        raise RuntimeError(f"{tip}: {tail}")


def cut_clip(
    clip: ClipInfo,
    dst_path: str,
    duration: float,
    stage_size: Tuple[int, int],
    fps: int,
    ffmpeg: Optional[str] = None,
    encoder: str = "auto",
) -> str:
    """
    从源视频按 [start, end) 截取片段，转码到目标尺寸并去掉音轨。

    片段短于 duration 时循环填满；目标文件已存在则直接复用。

    参数:
        clip (ClipInfo): 切片
        dst_path (str): 输出文件
        duration (float): 需要的时长（秒）
        stage_size (tuple[int, int]): 目标分辨率 (宽, 高)
        fps (int): 目标帧率
        ffmpeg (str): ffmpeg 可执行文件；None 时自动查找
        encoder (str): 编码器；``auto`` 表示探测硬件编码器（探测不到回退 libx264）

    返回:
        str: dst_path
    """
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return dst_path

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    exe = ffmpeg or _ffmpeg_exe()
    width, height = stage_size

    # 源已是目标分辨率/帧率：直接复制码流，省掉一次全片解码 + 转码
    if clip.duration >= duration and _matches_stage(clip.video_path, stage_size, fps):
        _run_ffmpeg(
            [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{clip.start:.3f}",
                "-i", clip.video_path,
                "-t", f"{duration:.3f}",
                "-map", "0:v:0",
                "-map_metadata", "-1",
                "-map_chapters", "-1",
                "-sn", "-dn",
                "-an",
                "-c", "copy",
                dst_path,
            ],
            f"复制切片失败（{clip.clip_id}）",
        )
        return dst_path

    video_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    # 只保留主视频流：源片常带章节与字幕/数据流，MoviePy 解析章节会报错
    encode_args = _encode_args(_resolve_encoder(encoder), fps)

    if clip.duration >= duration:
        # 片段够长：一次截取到位
        _run_ffmpeg(
            [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{clip.start:.3f}",
                "-i", clip.video_path,
                "-t", f"{duration:.3f}",
                "-vf", video_filter,
                *encode_args,
                dst_path,
            ],
            f"截取切片失败（{clip.clip_id}）",
        )
        return dst_path

    # 片段偏短：先精确切出整段，再按需重复拼接（-stream_loop 会对整个文件循环，起点会错）
    segment_path = dst_path + ".seg.mp4"
    _run_ffmpeg(
        [
            exe, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{clip.start:.3f}",
            "-i", clip.video_path,
            "-t", f"{clip.duration:.3f}",
            "-vf", video_filter,
            *encode_args,
            segment_path,
        ],
        f"截取切片失败（{clip.clip_id}）",
    )

    repeats = max(1, math.ceil(duration / max(clip.duration, 0.1)) + 1)
    list_path = dst_path + ".txt"
    with open(list_path, "w", encoding="utf-8") as handle:
        for _ in range(repeats):
            handle.write(f"file '{os.path.abspath(segment_path)}'\n")
    try:
        _run_ffmpeg(
            [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0",
                "-i", list_path,
                "-t", f"{duration:.3f}",
                "-map", "0:v:0",
                "-map_metadata", "-1",
                "-map_chapters", "-1",
                "-c", "copy",
                dst_path,
            ],
            f"拼接循环片段失败（{clip.clip_id}）",
        )
    finally:
        for path in (list_path, segment_path):
            if os.path.exists(path):
                os.remove(path)
    return dst_path


def cut_clip_from_master(
    master_path: str,
    dst_path: str,
    duration: float,
    fps: int,
    ffmpeg: Optional[str] = None,
) -> str:
    """
    从母版片段（已是目标尺寸/帧率）截出更短的片段，供同一 clip 的其它格子复用。

    母版由 ``cut_clip`` 按该 clip 的最长需求生成；这里只做解码 + 重新编码，
    不再解码 4K 源片，也不做缩放。

    参数:
        master_path (str): 母版文件（长度 >= duration）
        dst_path (str): 输出文件
        duration (float): 需要的时长（秒）
        fps (int): 目标帧率
        ffmpeg (str): ffmpeg 可执行文件；None 时自动查找

    返回:
        str: dst_path
    """
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return dst_path

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    exe = ffmpeg or _ffmpeg_exe()
    _run_ffmpeg(
        [
            exe, "-hide_banner", "-loglevel", "error", "-y",
            "-i", master_path,
            "-t", f"{duration:.3f}",
            "-map", "0:v:0",
            "-map_metadata", "-1",
            "-map_chapters", "-1",
            "-sn", "-dn",
            "-r", str(int(fps)),
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            dst_path,
        ],
        f"从母版截取片段失败（{os.path.basename(master_path)}）",
    )
    return dst_path
