"""
ASS 字幕构建（供 ffmpeg 的 libass 滤镜烧录）。

与逐帧后端（MoviePy + Pillow）的区别：
    逐帧后端每条字幕渲染成 RGBA 图再混合，样式可以画圆角；
    这里把整轨字幕写成一份 .ass，交给 ffmpeg 的 ``ass`` 滤镜一次性渲染，
    因此底色框是直角（libass 的 BorderStyle=4），没有圆角。

样式映射：
    text_color        -> PrimaryColour
    box_color(alpha>0)-> BackColour + BorderStyle=4（每行一个方框，Outline 作内边距；
                         描边色设全透明，否则方框里会叠一圈实色描边）
    box_color(alpha=0)-> BorderStyle=1，Outline/Shadow 由 stroke_width 控制
    bottom_ratio      -> MarginV（距底部像素）
    max_width_ratio   -> MarginL / MarginR，配合 WrapStyle=0 自动折行
    font_size         -> Fontsize（PlayResX/Y 取画布像素，字号即像素）
    strip_punct       -> 生成前用 normalize_punctuation 处理文本

无法一一对应、有意舍弃的项：
    line_spacing（ASS 没有行距属性）、圆角、文字的右下偏移柔和阴影
    （用方框底色的下沿/上沿自然留白近似）。
"""
from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

from genvideo.utils.subtitle_utils import (
    NO_LINE_END,
    NO_LINE_START,
    SubtitleCue,
    find_default_font,
    normalize_punctuation,
)

# 底色框的内边距占字号比例（与逐帧后端的 pad_x/pad_y 观感接近）
BOX_PADDING_RATIO = 0.18
# 没有底色框时的柔和阴影：黑色、与原 Pillow 实现的 150 alpha 一致
SHADOW_RGBA = (0, 0, 0, 150)
# 方框模式下把描边色设为全透明：BorderStyle=4 仍会按 Outline 宽度给字形描边，
# 留着实色会在方框里多出一圈深色描边（观感是脏的，不是干净的方框）
TRANSPARENT = (0, 0, 0, 0)

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{fontname},{fontsize},{primary},{primary},{outline_color},{back_color},0,0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,{margin_l},{margin_r},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_color(rgba: Tuple[int, int, int, int]) -> str:
    """
    把 RGBA 转成 ASS 的 ``&HAABBGGRR``。

    注意 ASS 的 alpha 与 RGBA 相反：0 = 完全不透明，255 = 完全透明。
    """
    red, green, blue, alpha = (int(channel) for channel in rgba)
    ass_alpha = 255 - max(0, min(255, alpha))
    return f"&H{ass_alpha:02X}{blue:02X}{green:02X}{red:02X}"


def format_ass_time(seconds: float) -> str:
    """秒 -> ASS 时间戳 ``h:mm:ss.cc``（厘秒精度）。"""
    centi = int(round(max(0.0, float(seconds)) * 100))
    hours, remainder = divmod(centi, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centis = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def resolve_font(options: Optional[dict]) -> Tuple[str, Optional[str]]:
    """
    解析字幕字体。

    返回:
        (fontname, fontsdir)：fontname 为 libass 用的 family 名，
        fontsdir 为字体所在目录（None 表示交给 libass 自己找）。
    """
    options = options or {}
    font_path = options.get("font_path") or find_default_font()
    if not font_path or not os.path.exists(font_path):
        return "Sans", None

    family = "Sans"
    try:
        from PIL import ImageFont

        family = ImageFont.truetype(font_path, 20).getname()[0] or family
    except Exception:
        family = os.path.splitext(os.path.basename(font_path))[0]

    return family, os.path.dirname(os.path.abspath(font_path))


def resolve_metrics(size: Tuple[int, int], options: Optional[dict]) -> dict:
    """
    计算 WRAP/字号/边距等由画布尺寸决定的样式量。

    参数:
        size (tuple): 画布 (宽, 高) 像素
        options (dict): 与 ``config.subtitle_options`` 同名的样式参数

    返回:
        dict: fontname/fontsize/border_style/outline/shadow/margins 等
    """
    options = options or {}
    width, height = int(size[0]), int(size[1])
    landscape = width > height

    font_size = None
    if landscape and options.get("font_size_landscape"):
        font_size = options["font_size_landscape"]
    elif options.get("font_size"):
        font_size = options["font_size"]
    font_size = int(font_size) if font_size else max(16, int(round(height * 0.05)))

    bottom_ratio = options.get("bottom_ratio") or 0.08
    if landscape and options.get("bottom_ratio_landscape") is not None:
        bottom_ratio = options["bottom_ratio_landscape"]

    max_width_ratio = float(options.get("max_width_ratio") or 0.9)
    stroke_width = int(options.get("stroke_width") or 0)

    text_color = tuple(options.get("text_color") or (255, 255, 255, 255))
    box_color = tuple(options.get("box_color") or (0, 0, 0, 0))

    if box_color[3] > 0:
        # 方框底色：Outline 在 BorderStyle=4 下表示框内边距；描边色透明，只留方框
        border_style = 4
        outline = max(2, int(round(font_size * BOX_PADDING_RATIO)))
        shadow = 0
        back_color = ass_color(box_color)
        outline_color = ass_color(TRANSPARENT)
    else:
        # 无底色：只有右下偏移的柔和阴影
        border_style = 1
        outline = 0
        shadow = max(1, stroke_width) if stroke_width > 0 else 0
        back_color = ass_color(SHADOW_RGBA)
        outline_color = back_color

    fontname, fontsdir = resolve_font(options)
    return {
        "width": width,
        "height": height,
        "fontname": fontname,
        "fontsdir": fontsdir,
        "fontsize": font_size,
        "primary": ass_color(text_color),
        "outline": outline,
        "shadow": shadow,
        "border_style": border_style,
        "outline_color": outline_color,
        "back_color": back_color,
        "margin_l": int(round(width * (1.0 - max_width_ratio) / 2)),
        "margin_r": int(round(width * (1.0 - max_width_ratio) / 2)),
        "margin_v": int(round(height * float(bottom_ratio))),
    }


def _escape_text(text: str) -> str:
    """转义 ASS 的保留字符（``{`` ``}`` 与反斜杠）。"""
    text = (text or "").replace("\\", "\\\\")
    text = text.replace("{", "\\{").replace("}", "\\}")
    return text.strip()


def _font_for_measure(font_path: Optional[str], font_size: int):
    """取一个可度量的 PIL 字体对象（度量失败时退回默认字体）。"""
    from PIL import ImageFont

    try:
        if font_path:
            return ImageFont.truetype(font_path, font_size)
    except Exception:
        pass
    return ImageFont.load_default()


def _wrap_text(text: str, font, max_width: float) -> List[str]:
    """
    按像素宽度折行（中文逐字折、英文整词尽力折），与逐帧后端的观感保持一致。

    libass 对中文的自动折行在不同版本上表现不一致，这里显式折好再用 ``\\N`` 换行，
    保证任何画布宽度下都不会横向溢出。

    遵守行首禁则（:data:`NO_LINE_START`）：标点不另起一行，否则刚好卡在行宽
    边界时会看到「！」这类标点独自占一行。
    遵守行尾禁则（:data:`NO_LINE_END`）：开引号/开括号不留在行末，提前一位断行。
    """
    lines: List[str] = []
    for paragraph in (text or "").split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        current = ""
        for char in paragraph:
            if not current or font.getlength(current + char) <= max_width:
                current += char
            elif char in NO_LINE_START:
                # 行首禁则：标点挂在当前行末（允许略微超出行宽），不单独起行
                current += char
            elif len(current) > 1 and current[-1] in NO_LINE_END:
                # 行尾禁则：把行末的开引号/开括号一起挪到下一行行首
                lines.append(current[:-1])
                current = current[-1] + char
            else:
                lines.append(current)
                current = char
        if current:
            lines.append(current)
    return lines


def build_ass(
    cues: Sequence[SubtitleCue],
    size: Tuple[int, int],
    options: Optional[dict],
    path: str,
) -> bool:
    """
    把字幕写成 .ass 文件。

    参数:
        cues (Sequence[SubtitleCue]): 字幕条目（已按时间过滤）
        size (tuple): 画布 (宽, 高)
        options (dict): 样式参数，见 ``resolve_metrics``
        path (str): 输出 .ass 路径

    返回:
        bool: 是否写入了至少一条字幕（False 时不生成文件）
    """
    options = options or {}
    metrics = resolve_metrics(size, options)
    strip_punct = bool(options.get("strip_punct"))

    max_width_px = int(size[0]) * float(options.get("max_width_ratio") or 0.9)
    font_path = options.get("font_path") or find_default_font()
    measure_font = _font_for_measure(font_path, int(metrics["fontsize"]))

    dialogues = []
    for cue in cues:
        text = cue.text if not strip_punct else normalize_punctuation(cue.text)
        lines = [_escape_text(line) for line in _wrap_text(text, measure_font, max_width_px)]
        lines = [line for line in lines if line]
        if not lines:
            continue
        dialogues.append(
            "Dialogue: 0,{start},{end},Default,,0,0,0,,{text}".format(
                start=format_ass_time(cue.start),
                end=format_ass_time(cue.end),
                text="\\N".join(lines),
            )
        )

    if not dialogues:
        return False

    header = HEADER.format(**metrics)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header)
        handle.write("\n".join(dialogues))
        handle.write("\n")
    return True


def escape_filter_path(path: str) -> str:
    """转义 ffmpeg 滤镜参数里的路径（反斜杠、冒号、单引号）。"""
    return (
        str(path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )
