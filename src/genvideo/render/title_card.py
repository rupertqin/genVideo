"""
片头标题卡：一张完整画面的 PNG，居中大字标题。

为什么不直接交给 libass 画：标题要独占整段画面（0.5~1s）、字比字幕大得多，
还要按最大宽度自动选行数/缩字号，PIL 出图更好控制，也不干扰字幕轨。
"""
from __future__ import annotations

import os
import subprocess
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from genvideo.utils.subtitle_utils import (
    find_default_font,
    resolve_font_face,
    resolve_font_size,
)

# 标题最多几行：两行已经能放下绝大多数标题，三行会显得碎
MAX_TITLE_LINES = 2
LINE_SPACING = 1.28
# 标题字号下限（占视频高度）：再小就失去「大字标题」的意义，改为折行处理
MIN_SIZE_RATIO = 0.035
# 这些标点之后可以断行（断点留前不留后）
BREAK_AFTER = "，。、；：！？,;:!? "
# 这些标点不能出现在行首
NO_LINE_START = "，。、；：！？）」』,.;:!?)"
# 片头第一帧的亮度。渐变的主角是**模糊度**（见 render_title_clip），亮度只做轻微提亮：
# 模糊后画面本身会发闷，起点给 0.8 让它立刻有画面，末尾回到 1.0 与正文亮度对齐。
TITLE_START_BRIGHTNESS = 0.8
# 渐变在片头时长的这个比例处收敛（剩下的时间保持「清晰背景 + 标题、无字幕」，
# 供直接截帧做封面）
FOCUS_SETTLE = 0.75
# 片尾终点的模糊混合比例：0.7 = 留三分清晰末帧 + 混七分全模糊画面（不是全糊）
OUTRO_BLUR_MIX = 0.7
# 片尾标题渐现的收敛点：进度到这里标题已全不透明，最后这点时间留给完整标题定格
OUTRO_TITLE_SETTLE = 0.8


def _load_title_font(options: dict, pixel_size: int) -> ImageFont.FreeTypeFont:
    """
    按配置加载标题字体。

    写法与字幕一致（路径 / 文件名 / 字体名 / 字体名+字重 / #序号），解析不到时
    退回系统默认中文字体，再不行才用 PIL 内置字体。
    """
    face = resolve_font_face(options.get("font_path"))
    if face:
        try:
            return ImageFont.truetype(face.path, pixel_size, index=face.index)
        except Exception:
            pass
    default = find_default_font()
    if default:
        try:
            return ImageFont.truetype(default, pixel_size)
        except Exception:
            pass
    return ImageFont.load_default()


def grab_frame(video_path: str, at: float = 0.5) -> Optional[Image.Image]:
    """
    从视频里抽一帧当片头背景。

    片头如果只有纯黑底，观众看到的是「先黑 0.8 秒再出画面」，很生硬；拿正片第一镜
    的一帧做底（压暗 + 模糊），标题就像浮在画面上，入场自然得多。

    参数:
        video_path: 视频文件（切片素材已是成片尺寸）
        at: 取哪一秒的画面

    异常:
        不抛异常：抽帧失败返回 None，调用方退回纯色底。
    """
    path = str(video_path or "")
    if not path or not os.path.isfile(path):
        return None
    try:
        import subprocess
        import tempfile

        import imageio_ffmpeg

        out = os.path.join(tempfile.mkdtemp(prefix="genvideo-intro-frame-"), "frame.png")
        for seek in (float(at), 0.0):
            result = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{max(0.0, seek):.3f}",
                    "-i",
                    path,
                    "-frames:v",
                    "1",
                    out,
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0 and os.path.isfile(out):
                return Image.open(out).convert("RGB")
    except Exception:  # noqa: BLE001 - 抽帧只是锦上添花
        return None
    return None


def grab_last_frame(video_path: str) -> Optional[Image.Image]:
    """抽视频的**最后一帧**（片尾从那帧出发做失焦，避免画面跳一下）"""
    path = str(video_path or "")
    if not path or not os.path.isfile(path):
        return None
    try:
        import tempfile

        out = os.path.join(tempfile.mkdtemp(prefix="genvideo-outro-frame-"), "frame.png")
        result = subprocess.run(
            [
                _ffmpeg_exe(), "-y", "-v", "error",
                "-sseof", "-0.2", "-i", path,
                "-frames:v", "1", out,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and os.path.isfile(out):
            return Image.open(out).convert("RGB")
    except Exception:  # noqa: BLE001 - 抽帧失败就不加片尾段
        return None
    return None


def render_outro_clip(
    size: Tuple[int, int],
    options: Optional[dict],
    path: str,
    fps: int = 30,
) -> Optional[str]:
    """
    渲染片尾视频：**从清晰渐变到模糊 + 压暗，标题逐渐显现**（与片头的对焦相反）。

    与片头共用同一套「清晰版 ↔ 模糊版」线性混合，而不是逐帧调 radius：
    高斯模糊的视觉强度是幂律的，逐帧递减会显得前段不动、末尾突然糊掉。
    终点不是全黑：只混合 ``OUTRO_BLUR_MIX``（0.7）的模糊层，压暗到
    ``background_dim``；标题按同一条进度曲线从透明渐到全不透明，最后停在
    「模糊 + 压暗的画面 + 完整标题」，不再收成黑场。

    参数:
        size: 画布 (宽, 高)
        options: duration（片尾时长）/ background_image（末帧）/ background_blur（终点模糊）/
            background_dim（终点压暗）/ title（标题选项，含 text / font_path / font_size /
            color / max_width_ratio）
        path: 输出 mp4
        fps: 帧率

    返回:
        str: 输出路径；时长为 0 或没有底图时返回 None
    """
    options = options or {}
    duration = max(0.0, float(options.get("duration") or 0.0))
    source = options.get("background_image")
    if duration <= 0 or not isinstance(source, Image.Image):
        return None

    width, height = int(size[0]), int(size[1])
    fps = max(1, int(fps))
    frames = max(2, int(round(duration * fps)))

    base = _title_background((width, height), options, blur=0.0, dim=0.0)
    start_blur = max(0.0, float(options.get("background_blur") or 0.0))
    blurred = base.filter(ImageFilter.GaussianBlur(start_blur)) if start_blur > 0 else base
    base_pixels = np.asarray(base, dtype=np.float32)
    blur_pixels = np.asarray(blurred, dtype=np.float32)
    # 终点的压暗强度：与片头背景同档（generate 传 title.background_dim），0 = 不压暗
    dim = max(0.0, min(1.0, float(options.get("background_dim") or 0.0)))
    # 片尾标题：白字叠在压暗后的画面上，透明度随时间上升
    title_options = options.get("title") or {}
    title_text = str(title_options.get("text") or "").strip()
    title_layer = (
        _title_layer(title_text, (width, height), title_options) if title_text else None
    )
    title_alpha = title_layer.getchannel("A") if title_layer is not None else None

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    command = [
        _ffmpeg_exe(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
        path,
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        for index in range(frames):
            progress = index / float(frames - 1)
            # 前 70% 完成失焦，只混到 OUTRO_BLUR_MIX（留一部分清晰底，不是全糊）
            focus = min(1.0, progress / 0.7) * OUTRO_BLUR_MIX
            pixels = base_pixels + (blur_pixels - base_pixels) * focus
            # 后 70% 完成压暗，终点是 background_dim（0.25 = 仍看得见画面，不全黑）
            dim_progress = min(1.0, max(0.0, (progress - 0.3) / 0.7))
            if dim > 0:
                pixels = pixels * (1.0 - dim * dim_progress)
            frame = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
            if title_layer is not None:
                # 标题从透明渐到全不透明，在 OUTRO_TITLE_SETTLE 处收敛后保持完整
                opacity = (
                    min(1.0, progress / OUTRO_TITLE_SETTLE)
                    if OUTRO_TITLE_SETTLE > 0 else 1.0
                )
                if opacity > 0:
                    mask = (
                        title_alpha if opacity >= 1.0
                        else title_alpha.point(lambda value: int(value * opacity + 0.5))
                    )
                    frame.paste(title_layer, (0, 0), mask)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
    except Exception:
        process.kill()
        raise
    finally:
        error = process.stderr.read().decode("utf-8", "ignore")

    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg 编码片尾失败: {error[:200]}")
    return path


def _frame_background(
    size: Tuple[int, int],
    options: dict,
    blur: Optional[float] = None,
    dim: Optional[float] = None,
) -> Optional[Image.Image]:
    """
    把抽出来的帧裁成画布大小，模糊后压暗一层。

    参数:
        blur: 覆盖 ``background_blur`` 的模糊半径；0 = 不模糊
        dim: 覆盖 ``background_dim`` 的压暗强度；0 = 不压暗
    """
    source = options.get("background_image")
    image = source if isinstance(source, Image.Image) else None
    if image is None:
        return None
    canvas = ImageOps.fit(image, (int(size[0]), int(size[1])), Image.LANCZOS)
    radius = float((options.get("background_blur") if blur is None else blur) or 0.0)
    if radius > 0:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius))
    strength = options.get("background_dim") if dim is None else dim
    strength = max(0.0, min(1.0, float(strength or 0.0)))
    if strength > 0:
        shade = Image.new("RGB", canvas.size, (0, 0, 0))
        canvas = Image.blend(canvas, shade, strength)
    return canvas


def _measure(font: ImageFont.FreeTypeFont, text: str) -> float:
    """文本宽度（像素）；老版本 PIL 没有 getlength 时退回 getbbox"""
    try:
        return float(font.getlength(text))
    except AttributeError:  # pragma: no cover - 兼容极老版本
        box = font.getbbox(text)
        return float(box[2] - box[0])


def _split_balanced(text: str, count: int) -> List[str]:
    """
    把标题尽量均衡地切成 count 段，切点优先落在标点之后。

    ``刻奇与幻想，昆德拉与拉康`` → 2 段时是 ``刻奇与幻想，`` / ``昆德拉与拉康``，
    而不是按字数硬切到「昆德拉」中间。
    """
    if count <= 1 or not text:
        return [text] if text else []
    length = len(text)
    cuts = [index + 1 for index, char in enumerate(text[:-1]) if char in BREAK_AFTER]
    chosen: List[int] = []
    for part in range(1, count):
        ideal = round(length * part / count)
        if cuts:
            pick = min(cuts, key=lambda point: abs(point - ideal))
            cuts.remove(pick)
            chosen.append(pick)
        else:
            chosen.append(ideal)
    chosen = sorted({point for point in chosen if 0 < point < length})
    pieces: List[str] = []
    prev = 0
    for point in chosen:
        pieces.append(text[prev:point])
        prev = point
    pieces.append(text[prev:])
    return [piece for piece in pieces if piece]


def _wrap_by_width(
    text: str, font: ImageFont.FreeTypeFont, max_width: float, limit: int
) -> List[str]:
    """逐字折行（没有可用标点时的兜底），行首不留标点"""
    lines: List[str] = []
    current = ""
    for char in text:
        if current and _measure(font, current + char) > max_width and len(lines) < limit - 1:
            if char in NO_LINE_START and _measure(font, current + char) <= max_width * 1.15:
                current += char  # 标点允许略微出界，别单独占一行
                continue
            lines.append(current)
            current = char
        else:
            current += char
    if current:
        lines.append(current)
    return lines


def _plan_layout(
    text: str, options: dict, width: int, height: int
) -> Tuple[List[str], ImageFont.FreeTypeFont, int]:
    """
    选行数与字号：在 1~2 行里挑能给出最大字号的那一种。

    字号上限来自配置（``size``），切分优先落在标点后；任何一行超出最大宽度都
    按比例缩字号重算，缩到下限仍放不下才逐字折行。
    """
    max_width = width * float(options.get("max_width_ratio") or 0.86)
    cap = resolve_font_size(width, height, options.get("font_size"))
    floor = max(16, int(round(height * MIN_SIZE_RATIO)))
    probe = _load_title_font(options, 100)

    best: Optional[Tuple[List[str], int]] = None
    for count in range(1, MAX_TITLE_LINES + 1):
        parts = _split_balanced(text, count)
        if not parts:
            continue
        widest = max(_measure(probe, part) for part in parts)
        if widest <= 0:
            continue
        size = int(max_width / widest * 100)  # 100px 是探测字号
        size = min(size, cap)
        if size < floor:
            continue
        if best is None or size > best[1]:
            best = (parts, size)

    if best is None:
        # 极端长标题：用下限字号逐字折行
        font = _load_title_font(options, floor)
        return _wrap_by_width(text, font, max_width, MAX_TITLE_LINES), font, floor

    parts, size = best
    font = _load_title_font(options, size)
    # 取整后可能差几像素，收到不超宽为止
    while size > floor and max(_measure(font, part) for part in parts) > max_width:
        size -= 2
        font = _load_title_font(options, size)
    return parts, font, size


def _ffmpeg_exe() -> str:
    """ffmpeg 可执行文件（imageio 自带的那个）"""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _title_layer(
    text: str, size: Tuple[int, int], options: dict
) -> Image.Image:
    """透明底 + 居中标题（RGBA）；叠在任何背景上都不会盖掉背景"""
    width, height = int(size[0]), int(size[1])
    color = options.get("color") or (255, 255, 255, 255)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    lines, font, pixel_size = _plan_layout(text, options, width, height)
    line_height = max(1, int(pixel_size * LINE_SPACING))
    total_height = line_height * len(lines)
    top = (height - total_height) // 2

    for index, line in enumerate(lines):
        line_width = _measure(font, line)
        draw.text(
            ((width - line_width) / 2, top + index * line_height),
            line,
            font=font,
            fill=(color[0], color[1], color[2], 255),
        )
    return layer


def _title_background(
    size: Tuple[int, int],
    options: dict,
    blur: Optional[float] = None,
    dim: Optional[float] = None,
) -> Image.Image:
    """片头底图：有真实画面就压暗模糊，没有才用纯色（纯黑底像「开场黑屏」）"""
    image = _frame_background(size, options, blur=blur, dim=dim)
    if image is not None:
        return image
    background = options.get("background") or (0, 0, 0, 255)
    return Image.new("RGB", size, background[:3])


def render_title_card(
    text: str,
    size: Tuple[int, int],
    options: Optional[dict] = None,
) -> Optional[Image.Image]:
    """
    渲染静态标题卡（一张 RGB 图）。

    参数:
        text (str): 标题文字；空字符串返回 None（调用方据此跳过片头）
        size (tuple): 画布 (宽, 高)
        options (dict): title_options() 的结果，含 font_path / font_size /
            color / background / background_image / max_width_ratio

    返回:
        PIL.Image.Image: RGB 图；文字为空时返回 None
    """
    options = options or {}
    content = (text or "").strip()
    if not content:
        return None

    image = _title_background((int(size[0]), int(size[1])), options)
    layer = _title_layer(content, size, options)
    image.paste(layer, (0, 0), layer)
    return image


def render_title_clip(
    text: str,
    size: Tuple[int, int],
    options: Optional[dict],
    path: str,
    fps: int = 30,
) -> Optional[str]:
    """
    渲染片头**视频**：整段匀速变亮，标题全程清晰。

    为什么不做成「静态图 + ffmpeg fade」：`fade=t=in` 作用在整幅画面上，标题会跟着
    一起由暗变亮，整段都看不清。这里逐帧调节**背景**亮度，标题单独叠在最上层，
    所以 0→duration 全程在变，标题从第一帧就是清楚的。

    片尾多渲染 ``fade_out`` 秒的静止画面，供调用方与正片做交叉淡化（xfade 会用掉
    后一段的开头，前一段必须够长）。

    参数:
        text: 标题文字
        size: 画布 (宽, 高)
        options: title_options() 的结果（duration / fade_in / fade_out 都要有）
        path: 输出 mp4 路径
        fps: 帧率

    返回:
        str: 输出路径；文字为空或时长为 0 时返回 None

    异常:
        RuntimeError: ffmpeg 编码失败
    """
    options = options or {}
    content = (text or "").strip()
    duration = max(0.0, float(options.get("duration") or 0.0))
    if not content or duration <= 0:
        return None

    width, height = int(size[0]), int(size[1])
    fps = max(1, int(fps))
    fade_in = float(options.get("fade_in") or 0.0) or duration
    fade_in = min(fade_in, duration)
    tail = max(0.0, float(options.get("fade_out") or 0.0))
    total = duration + tail
    frames = max(1, int(round(total * fps)))

    # 片头的主渐变是「对焦」：从 background_blur 的模糊一路收到清晰，最后一帧与
    # 正文第一镜几乎完全一致，衔接时只有标题在淡出。
    # 不能逐帧递减模糊半径——高斯模糊的视觉强度是幂律的，半径 24→6 几乎看不出变化，
    # 6→0 才突然锐利，观感就是「一直不动，最后闪一下」。这里改为在两幅图之间做
    # 线性插值（模糊版 → 清晰版），清晰度随时间均匀上升。
    # base = 完全不处理的画面（= 正文首帧）；模糊/压暗/亮度都随进度收敛到「不处理」，
    # 于是最后一帧与正文首帧逐像素一致，交叉淡化时画面不跳，只有标题在淡出。
    base = _title_background((width, height), options, blur=0.0, dim=0.0)
    layer = _title_layer(content, (width, height), options)
    start_blur = max(0.0, float(options.get("background_blur") or 0.0))
    start_dim = max(0.0, min(1.0, float(options.get("background_dim") or 0.0)))
    blurred = (
        base.filter(ImageFilter.GaussianBlur(start_blur)) if start_blur > 0 else None
    )
    base_pixels = np.asarray(base, dtype=np.float32)
    blur_pixels = (
        np.asarray(blurred, dtype=np.float32) if blurred is not None else None
    )

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    command = [
        _ffmpeg_exe(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
        path,
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        for index in range(frames):
            moment = index / float(fps)
            progress = min(1.0, moment / fade_in) if fade_in > 0 else 1.0

            # 渐变在 FOCUS_SETTLE 处就收敛到「完全清晰」，最后那一段是稳定的
            # 「背景清晰 + 标题完整 + 没有字幕」画面——可以直接截一帧当封面。
            # 收敛点不能太晚：0.8s 片头里字幕从 0.8s 开始，交叉淡化也从那时开始，
            # 再晚就截不到干净的画面了。
            settle = min(1.0, progress / FOCUS_SETTLE)
            # 清晰度（边缘能量）对混合比例是幂律的，人眼对「清晰成分」的感知又是凸的：
            # 1.5 次幂让清晰成分慢些进场，整段的变化才均匀，不会末尾闪一下。
            focus = settle ** 1.5
            if blur_pixels is not None and focus < 1.0:
                pixels = blur_pixels + (base_pixels - blur_pixels) * focus
            else:
                pixels = base_pixels
            # 压暗与亮度用同一个收敛点，保证「完全清晰」那一刻亮度也已经到位
            gain = (
                TITLE_START_BRIGHTNESS + (1.0 - TITLE_START_BRIGHTNESS) * settle
            ) * (1.0 - start_dim * (1.0 - settle))
            if gain != 1.0:
                pixels = pixels * gain
            frame = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
            frame.paste(layer, (0, 0), layer)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
    except Exception:
        process.kill()
        raise
    finally:
        error = process.stderr.read().decode("utf-8", "ignore")

    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg 编码片头失败: {error[:200]}")
    return path


def save_title_card(
    text: str, size: Tuple[int, int], options: Optional[dict], path: str
) -> Optional[str]:
    """
    渲染并保存标题卡 PNG。

    返回:
        str: 图片路径；文字为空时返回 None（不生成文件）
    """
    image = render_title_card(text, size, options)
    if image is None:
        return None
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    image.save(path, "PNG")
    return path


def title_card_layout(
    text: str, size: Tuple[int, int], options: Optional[dict]
) -> Tuple[List[str], int]:
    """调试/测试用：返回（实际折出的行, 字号像素），不画图"""
    options = options or {}
    lines, _font, pixel_size = _plan_layout(
        (text or "").strip(), options, int(size[0]), int(size[1])
    )
    return lines, pixel_size
