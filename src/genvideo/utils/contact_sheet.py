"""
选片核对图（contact sheet）：把文字评分看不见的东西摆到眼前。

两件事分开做，因为回答的是两个不同问题：

    总览（overview）：整片按文稿顺序排一遍 → 视觉风格是否单调、色调是否跳、构图是否重复
    逐格（grids）  ：每格 Top-K 全部候选 → 是「召回里就没有好画面」还是「模型没挑中」

有了第二张，才算能把「召回问题」和「选择问题」分开。只看得分无法区分这两件事，
这也是纯文字评测的盲区。

缩略图优先用 semantic-video 已生成的 thumbnail_path（通常是相对路径，按库文件位置
反推项目根目录再找），找不到就画占位块，不为了出一张核对图去解码 4K 源。
"""
from __future__ import annotations

import os
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from genvideo.utils.clip_utils import ClipInfo

# 缩略图尺寸与排版
THUMB = (240, 135)
PADDING = 10
LABEL_HEIGHT = 26
BACKGROUND = (18, 18, 18)
FOREGROUND = (235, 235, 235)
MUTED = (150, 150, 150)
PICK_COLOR = (255, 92, 92)

# 每张图最多放几行：太高会超出看图工具的缩放范围
ROWS_PER_SHEET = 12

_FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)


def _font(size: int = 16) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _db_root(db_path: Optional[str]) -> Optional[str]:
    """库文件所在项目的根目录：thumbnail_path 是相对它的（如 output/thumbs/x.jpg）"""
    if not db_path:
        return None
    return os.path.dirname(os.path.dirname(os.path.abspath(db_path)))


def resolve_thumbnail(clip: ClipInfo, db_root: Optional[str] = None) -> Optional[str]:
    """
    找到切片的缩略图文件；找不到返回 None（调用方画占位块）。

    参数:
        clip (ClipInfo): 切片
        db_root (str): 库所在项目根目录，用于解析相对路径

    返回:
        str|None: 存在的文件路径
    """
    raw = (clip.thumbnail_path or "").strip()
    if not raw:
        return None
    candidates = [raw]
    if not os.path.isabs(raw) and db_root:
        candidates.append(os.path.join(db_root, raw))
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _thumb_image(
    clip: ClipInfo,
    db_root: Optional[str],
    size: Tuple[int, int],
    frame_cache_dir: Optional[str] = None,
) -> Image.Image:
    """
    取缩略图并等比装进 size（不拉伸）。

    库里只有约三分之一的切片带 thumbnail_path，所以缺的时候直接从源视频抽一帧
    （抽到的帧缓存在 frame_cache_dir，第二次跑就只读文件）。抽不到才画占位块。
    """
    image = None
    path = resolve_thumbnail(clip, db_root)
    if path:
        try:
            image = Image.open(path).convert("RGB")
        except OSError:
            image = None
    if image is None and frame_cache_dir:
        image = _frame_from_source(clip, frame_cache_dir)
    if image is None:
        return Image.new("RGB", size, (44, 44, 44))
    image.thumbnail(size)
    canvas = Image.new("RGB", size, (0, 0, 0))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def _frame_from_source(clip: ClipInfo, cache_dir: str) -> Optional[Image.Image]:
    """从源视频抽一帧当缩略图（带磁盘缓存）；失败返回 None"""
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in clip.clip_id)
    cached = os.path.join(cache_dir, f"{safe}.jpg")
    if os.path.exists(cached):
        try:
            return Image.open(cached).convert("RGB")
        except OSError:
            return None
    if not clip.video_path or not os.path.isfile(clip.video_path):
        return None
    from genvideo.render.title_card import grab_frame

    # 取片段中段：开头常是转场或黑场，中段更能代表这个镜头
    at = clip.start + max(0.0, min(clip.duration / 2, 1.0))
    try:
        frame = grab_frame(clip.video_path, at=at)
    except (OSError, RuntimeError):
        return None
    if frame is None:
        return None
    try:
        os.makedirs(cache_dir, exist_ok=True)
        frame.save(cached, quality=85)
    except OSError:
        pass
    return frame


def _clip_line(clip: ClipInfo, limit: int = 34) -> str:
    film = clip.video_name or os.path.basename(clip.video_path or "")
    film = film[:limit]
    return f"{clip.clip_id} · {film} · {clip.duration:.1f}s"


def _draw_text(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, color=FOREGROUND, size=14):
    draw.text(xy, text, fill=color, font=_font(size))


def build_overview(
    cells: Sequence[Mapping[str, Any]],
    out_path: str,
    db_path: Optional[str] = None,
    columns: int = 5,
    subtitle: str = "",
    frame_cache_dir: Optional[str] = None,
) -> str:
    """
    总览图：按文稿顺序排列最终选中的镜头，每格最多一行。

    用来判断整片观感——是否单调、色调是否跳、是否连续几镜都是同一类构图。

    参数:
        cells (Sequence): 每格 {"index": int, "text": str, "shots": [{"clip": ClipInfo}]}
        out_path (str): 输出图片路径
        db_path (str): 语义库路径（解析缩略图相对路径）
        columns (int): 每行几张
        subtitle (str): 图顶说明

    返回:
        str: out_path
    """
    db_root = _db_root(db_path)
    shots: List[Tuple[str, ClipInfo]] = []
    for cell in cells:
        for shot in cell.get("shots") or ():
            shots.append((f"#{cell['index'] + 1}", shot["clip"]))
    if not shots:
        raise ValueError("没有选中的镜头，无法生成总览图")

    columns = max(1, columns)
    rows = (len(shots) + columns - 1) // columns
    cell_w = THUMB[0] + PADDING
    cell_h = THUMB[1] + LABEL_HEIGHT + PADDING
    header = 46 if subtitle else 0
    width = PADDING + columns * cell_w
    height = header + PADDING + rows * cell_h
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    if subtitle:
        _draw_text(draw, (PADDING, 14), subtitle, MUTED, 16)

    for position, (grid, clip) in enumerate(shots):
        row, column = divmod(position, columns)
        x = PADDING + column * cell_w
        y = header + PADDING + row * cell_h
        sheet.paste(_thumb_image(clip, db_root, THUMB, frame_cache_dir), (x, y))
        _draw_text(draw, (x, y + THUMB[1] + 3), f"{grid} {_clip_line(clip)}", FOREGROUND, 13)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, quality=88)
    return out_path


def build_grids(
    cells: Sequence[Mapping[str, Any]],
    candidates: Sequence[Sequence[Tuple[ClipInfo, float]]],
    picks: Mapping[int, str],
    out_dir: str,
    db_path: Optional[str] = None,
    window: int = 8,
    rows_per_sheet: int = ROWS_PER_SHEET,
    frame_cache_dir: Optional[str] = None,
) -> List[str]:
    """
    逐格对比图：每格一行，列出该格全部候选（含排名），标出模型选中哪一条。

    有了这张图才能区分「召回里没有好画面」和「模型没挑中」——只看得分无法区分。

    参数:
        cells (Sequence): 与 candidates 同序的格子
        candidates (Sequence): 每格候选（按分数降序）
        picks (Mapping): {格子下标: 选中的 clip_id}
        out_dir (str): 输出目录（按行数自动分多张）
        db_path (str): 语义库路径
        window (int): 每格展示几个候选
        rows_per_sheet (int): 每张图放几行

    返回:
        list[str]: 生成的文件路径
    """
    db_root = _db_root(db_path)
    rows = []
    for index, cell in enumerate(cells):
        options = list(candidates[index][:window]) if index < len(candidates) else []
        if not options:
            continue
        rows.append((cell, options))
    if not rows:
        raise ValueError("没有候选，无法生成逐格对比图")

    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    for start in range(0, len(rows), max(1, rows_per_sheet)):
        chunk = rows[start : start + max(1, rows_per_sheet)]
        paths.append(
            _render_grid_chunk(
                chunk, picks, out_dir, db_root, window, start, len(rows), frame_cache_dir
            )
        )
    return paths


def _render_grid_chunk(
    chunk: Sequence[Tuple[Mapping[str, Any], Sequence[Tuple[ClipInfo, float]]]],
    picks: Mapping[int, str],
    out_dir: str,
    db_root: Optional[str],
    window: int,
    start: int,
    total: int,
    frame_cache_dir: Optional[str] = None,
) -> str:
    columns = max(1, window)
    cell_w = THUMB[0] + PADDING
    cell_h = THUMB[1] + LABEL_HEIGHT
    text_h = 22
    row_h = text_h + cell_h + PADDING
    width = PADDING * 2 + columns * cell_w
    height = PADDING * 2 + 30 + len(chunk) * row_h
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    _draw_text(
        draw,
        (PADDING, 10),
        f"第 {start + 1}-{start + len(chunk)} 格 / 共 {total} 格；每格前 {window} 个候选，红框=模型选中",
        MUTED,
        15,
    )

    for row, (cell, options) in enumerate(chunk):
        y = PADDING + 30 + row * row_h
        text = " ".join(str(cell.get("text") or "").split())[:96]
        _draw_text(draw, (PADDING, y), f"#{cell['index'] + 1} {text}", FOREGROUND, 14)
        picked = picks.get(cell["index"])
        for column, (clip, score) in enumerate(options):
            x = PADDING + column * cell_w
            yy = y + text_h
            sheet.paste(_thumb_image(clip, db_root, THUMB, frame_cache_dir), (x, yy))
            if clip.clip_id == picked:
                draw.rectangle(
                    [x - 2, yy - 2, x + THUMB[0] + 1, yy + THUMB[1] + 1],
                    outline=PICK_COLOR, width=3,
                )
            mark = "✓ " if clip.clip_id == picked else ""
            _draw_text(
                draw, (x, yy + THUMB[1] + 2), f"{mark}{column + 1}. {clip.clip_id}", FOREGROUND, 12
            )
            _draw_text(draw, (x, yy + THUMB[1] + 15), f"{score:.3f}", MUTED, 11)

    path = os.path.join(out_dir, f"grids_{start + 1:03d}.jpg")
    sheet.save(path, quality=88)
    return path
