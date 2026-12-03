"""
选片预览

在渲染成片之前，把「最终会进视频的切片」摊开看：

    - build_preview: 一页 HTML（每格一张卡片：影片/描述/标签/得分/3 张缩略图/可播片段）
    - build_preview_video: 每格取开头 1.5 秒硬切拼成一条快剪预览片

两者都只读已经切好的片段（output/.clips 里现成的 1080p 文件），不重新解码源片。
"""
from __future__ import annotations

import html
import os
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from genvideo.utils.clip_utils import _ffmpeg_exe

PREVIEW_HTML_NAME = "index.html"
PREVIEW_VIDEO_NAME = "clips_preview.mp4"

THUMBNAIL_FRACTIONS = (0.1, 0.5, 0.9)
THUMBNAIL_QUALITY = 85

# 快剪预览：每格取开头多少秒
PREVIEW_SECONDS = 1.5


@dataclass
class PreviewItem:
    """一个格子最终选中的切片"""

    index: int                       # 0 起
    total: int
    start: float                     # 在成片中的起点（秒）
    end: float                       # 在成片中的终点（秒）
    clip_path: str                   # 已切好的片段文件（绝对路径）
    clip_id: str
    score: float
    film: str                        # 源影片名
    content: str
    source_duration: float
    looped: bool
    description: str
    text: str = ""                    # 该格的字幕文字（匹配用的那段）
    tags: Tuple[str, ...] = field(default_factory=tuple)
    thumbnails: List[str] = field(default_factory=list)   # 相对 HTML 的图片路径
    clip_href: str = ""                                   # 相对 HTML 的片段路径
    # 接续换镜时，除主片段外还用了哪些（clip_id, 影片名）——一格可能跨多部影片
    extra_shots: Tuple[Tuple[str, str], ...] = ()


@dataclass
class PreviewSkipped:
    """被画面预检（广告 / 文字卡）跳过的候选"""

    index: int
    clip_id: str
    film: str
    hits: Tuple[str, ...]
    start: float
    end: float
    reason: str = "疑似广告"


def _save_frame(video_path: str, moment: float, dst_path: str) -> bool:
    """解出 moment 之后的第一帧存成 jpg（PyAV）"""
    import av

    try:
        with av.open(video_path) as container:
            if not container.streams.video:
                return False
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            container.seek(int(moment * 1_000_000), backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                if float(frame.pts * time_base) >= moment:
                    frame.to_image().save(dst_path, "JPEG", quality=THUMBNAIL_QUALITY)
                    return True
    except Exception:
        return False
    return False


def _grab_thumbnails(item: PreviewItem, thumb_dir: str) -> List[str]:
    """按 10%/50%/90% 各取一帧，返回相对 HTML 的图片路径"""
    paths = []
    length = item.end - item.start
    for order, fraction in enumerate(THUMBNAIL_FRACTIONS):
        name = f"{item.index + 1:02d}_{order}.jpg"
        dst = os.path.join(thumb_dir, name)
        # 片段文件从 0 开始计时，取的是片段内部的相对位置
        if _save_frame(item.clip_path, length * fraction, dst):
            paths.append(os.path.join("thumbs", name))
    return paths


def build_preview_video(
    items: Sequence[PreviewItem],
    out_path: str,
    stage_size: Tuple[int, int],
    seconds: float = PREVIEW_SECONDS,
) -> Optional[str]:
    """
    每格取开头 seconds 秒硬切拼成一条预览片（无转场、无字幕、无音轨）。

    参数:
        items (Sequence[PreviewItem]): 各格选中的切片
        out_path (str): 输出 mp4
        stage_size (tuple[int, int]): 输出分辨率
        seconds (float): 每格取多长

    返回:
        str: out_path；没有可用的片段时返回 None
    """
    paths = [item.clip_path for item in items if item.clip_path and os.path.exists(item.clip_path)]
    if not paths:
        return None

    width, height = stage_size
    command = [_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
    for path in paths:
        command += ["-i", path]

    filters = []
    for index in range(len(paths)):
        filters.append(
            f"[{index}:v]trim=0:{seconds:.3f},setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,format=yuv420p[v{index}]"
        )
    joined = "".join(f"[v{index}]" for index in range(len(paths)))
    filters.append(f"{joined}concat=n={len(paths)}:v=1:a=0[out]")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    command += [
        "-filter_complex", ";".join(filters),
        "-map", "[out]", "-an",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p",
        out_path,
    ]
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode != 0:
        detail = (process.stderr or "").strip().splitlines()
        tail = " / ".join(detail[-3:]) if detail else "无输出"
        raise RuntimeError(f"生成预览视频失败: {tail}")
    return out_path


_CSS = """
:root { color-scheme: dark; }
body { margin: 0; padding: 24px; background: #14171a; color: #e8eaed;
       font: 14px/1.6 -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }
h1 { font-size: 20px; margin: 0 0 6px; }
.summary { color: #9aa0a6; margin-bottom: 20px; }
.summary code { color: #d7d9dd; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; }
.card { background: #1e2226; border: 1px solid #2c3238; border-radius: 10px; overflow: hidden; }
.card header { padding: 10px 12px 0; }
.slot { color: #8ab4f8; font-weight: 600; }
.clip { color: #e8eaed; }
.meta { color: #9aa0a6; font-size: 13px; margin-top: 2px; }
.meta b { color: #cfd3d8; font-weight: 600; }
.tags { margin: 6px 0 0; }
.tag { display: inline-block; padding: 1px 7px; margin: 0 4px 4px 0; border-radius: 10px;
       background: #2c3238; color: #b9bec4; font-size: 12px; }
.desc { padding: 8px 12px; color: #b9bec4; font-size: 13px; white-space: pre-wrap; }
.srt { padding: 8px 12px; color: #d7d9dd; font-size: 13px; white-space: pre-wrap;
       border-top: 1px solid #2c3238; }
.srt .label { color: #8ab4f8; margin-right: 6px; }
.thumbs { display: flex; gap: 2px; }
.thumbs img { width: 33.33%; display: block; aspect-ratio: 16 / 9; object-fit: cover; background: #000; }
.card video { width: 100%; display: block; background: #000; }
.usage { margin: 0 0 20px; padding: 10px 14px; background: #1e2226;
         border: 1px solid #2c3238; border-radius: 10px; color: #cfd3d8; }
.usage ul { margin: 6px 0 0; padding-left: 20px; }
.usage li { margin: 2px 0; }
.skipped { margin-top: 24px; color: #f28b82; }
.skipped ul { margin: 6px 0 0; padding-left: 20px; color: #cfd3d8; }
"""


def _escape(value) -> str:
    return html.escape(str(value or ""))


def _card(item: PreviewItem) -> str:
    tags = "".join(f'<span class="tag">{_escape(tag)}</span>' for tag in item.tags)
    thumbs = "".join(
        f'<img src="{_escape(path)}" alt="格 {item.index + 1} 缩略图">' for path in item.thumbnails
    )
    looped = " · 循环填充" if item.looped else ""
    extra = ""
    if item.extra_shots:
        parts = " → ".join(
            f'clip {_escape(clip_id)} · <b>{_escape(film)}</b>'
            for clip_id, film in item.extra_shots
        )
        extra = f'\n        <div class="meta">接续：{parts}</div>'
    return f"""
    <div class="card">
      <header>
        <div><span class="slot">格 {item.index + 1}/{item.total}</span>
             <span class="meta">{item.start:.2f}–{item.end:.2f}s</span></div>
        <div class="clip">clip {_escape(item.clip_id)} · 得分 {item.score:.3f}</div>
        <div class="meta">影片：<b>{_escape(item.film)}</b> · 内容：{_escape(item.content or '-')}
             · 源 {item.source_duration:.1f}s{looped}</div>{extra}
        <div class="tags">{tags}</div>
      </header>
      <div class="srt"><span class="label">字幕</span>{_escape(item.text) or '（这一格没有字幕）'}</div>
      <div class="desc">{_escape(item.description)}</div>
      <div class="thumbs">{thumbs}</div>
      <video controls preload="none" src="{_escape(item.clip_href)}"></video>
    </div>"""


def _style_composition(items: Sequence[PreviewItem], out_dir: str) -> str:
    """从预览缩略图统计风格构成：实拍 / 黑白 / 动画感（读不到图就跳过）"""
    try:
        from PIL import Image

        from genvideo.utils import visual_similarity as vs
    except ImportError:
        return ""
    buckets: Counter = Counter()
    for item in items:
        if not item.thumbnails:
            continue
        path = os.path.join(out_dir, item.thumbnails[0])
        try:
            profile = vs.frame_profile(Image.open(path).convert("RGB"))
        except (OSError, ValueError):
            continue
        buckets[vs.style_bucket(profile)] += 1
    if not buckets:
        return ""
    parts = "、".join(
        f"{vs.STYLE_LABELS.get(name, name)} {count}" for name, count in buckets.most_common()
    )
    return f"风格构成：{parts}"


def _summary_block(items: Sequence[PreviewItem], out_dir: str = "") -> str:
    """
    页面底部的一段素材使用总结：用了多少条不同切片、谁被复用、风格构成。

    直接读 items 现算，不落盘、不调模型——目的是让人一眼看出「这次是不是又用了那几个」。
    """
    if not items:
        return ""
    usage: Counter = Counter()
    film_of = {}
    films = set()
    for item in items:
        usage[item.clip_id] += 1
        film_of.setdefault(item.clip_id, item.film)
        films.add(item.film)
        for clip_id, film in item.extra_shots:   # 接续换镜可能跨影片，一并统计
            usage[clip_id] += 1
            film_of.setdefault(clip_id, film)
            films.add(film)

    reused = {clip_id: n for clip_id, n in usage.items() if n > 1}
    repeats = sum(n - 1 for n in reused.values())
    shots = sum(usage.values())

    rows = [
        f"片段使用：{len(items)} 格 {shots} 镜，用了 {len(usage)} 条不同切片、"
        f"{len(films)} 部影片",
    ]
    if reused:
        hot = "、".join(
            f"{clip_id} × {n}（{film_of.get(clip_id, '未知')}）"
            for clip_id, n in sorted(reused.items(), key=lambda kv: -kv[1])[:5]
        )
        rows.append(f"复用：{len(reused)} 条切片被用过多次，重复 {repeats} 处 —— {hot}")
    else:
        rows.append("复用：没有切片被重复使用")
    style = _style_composition(items, out_dir) if out_dir else ""
    if style:
        rows.append(style)
    body = "".join(f"<li>{_escape(row)}</li>" for row in rows)
    return f'<div class="usage"><b>本片素材使用</b><ul>{body}</ul></div>'


def write_preview_page(
    items: Sequence[PreviewItem],
    out_dir: str,
    skipped: Sequence[PreviewSkipped] = (),
    audio_path: str = "",
    duration: float = 0.0,
) -> str:
    """
    写 index.html（缩略图与片段都用相对路径）。

    参数:
        items (Sequence[PreviewItem]): 各格选中的切片
        out_dir (str): 预览目录
        skipped (Sequence[PreviewSkipped]): 被广告过滤跳过的候选
        audio_path (str): 音频文件名（写进页头）
        duration (float): 成片时长（秒）

    返回:
        str: index.html 路径
    """
    os.makedirs(out_dir, exist_ok=True)
    cards = "".join(_card(item) for item in items)
    skipped_block = ""
    if skipped:
        lines = "".join(
            f"<li>格 {entry.index + 1}: clip {_escape(entry.clip_id)}"
            f"（{_escape(entry.film)}，{entry.start:.1f}-{entry.end:.1f}s）"
            f" {_escape(entry.reason)}"
            + (f"：命中 {'/'.join(_escape(hit) for hit in entry.hits)}" if entry.hits else "")
            + "</li>"
            for entry in skipped
        )
        skipped_block = f'<div class="skipped">被跳过（广告 / 文字卡）<ul>{lines}</ul></div>'

    page = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<title>切片预览</title>
<style>{_CSS}</style>
<body>
<h1>切片预览</h1>
<div class="summary">
  共 {len(items)} 格 · 总时长 {duration:.1f}s · 音频 <code>{_escape(os.path.basename(audio_path))}</code>
  {f' · 跳过 {len(skipped)} 个候选（广告 / 文字卡）' if skipped else ''}
</div>
{_summary_block(items, out_dir)}
<div class="grid">{cards}</div>
{skipped_block}
</body>
</html>
"""
    path = os.path.join(out_dir, PREVIEW_HTML_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(page)
    return path


def build_preview(
    items: Sequence[PreviewItem],
    out_dir: str,
    stage_size: Tuple[int, int],
    skipped: Sequence[PreviewSkipped] = (),
    audio_path: str = "",
    duration: float = 0.0,
) -> Tuple[str, Optional[str]]:
    """
    生成缩略图 + HTML + 快剪预览片。

    参数:
        items (Sequence[PreviewItem]): 各格选中的切片
        out_dir (str): 预览目录（默认 output/preview）
        stage_size (tuple[int, int]): 预览视频分辨率
        skipped (Sequence[PreviewSkipped]): 被跳过的候选
        audio_path (str): 音频路径（页头显示文件名）
        duration (float): 成片时长

    返回:
        tuple[str, str|None]: (index.html 路径, 预览视频路径或 None)
    """
    thumb_dir = os.path.join(out_dir, "thumbs")
    os.makedirs(thumb_dir, exist_ok=True)

    for item in items:
        # HTML 里用相对路径，页面可以单独打开，也可以整个目录拷走
        item.clip_href = os.path.relpath(item.clip_path, out_dir) if item.clip_path else ""
        item.thumbnails = _grab_thumbnails(item, thumb_dir) if item.clip_path else []

    page_path = write_preview_page(items, out_dir, skipped, audio_path, duration)
    video_path = build_preview_video(items, os.path.join(out_dir, PREVIEW_VIDEO_NAME), stage_size)
    return page_path, video_path
