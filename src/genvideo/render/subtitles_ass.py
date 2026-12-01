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
    font_size         -> Fontsize（<=1 视为占视频高度的比例，>1 视为像素）
    strip_punct       -> 生成前用 normalize_punctuation 处理文本

无法一一对应、有意舍弃的项：
    line_spacing（ASS 没有行距属性）、圆角、文字的右下偏移柔和阴影
    （用方框底色的下沿/上沿自然留白近似）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from genvideo.utils.subtitle_utils import (
    NO_LINE_END,
    NO_LINE_START,
    SubtitleCue,
    is_bold_face,
    looks_like_path,
    normalize_punctuation,
    REGULAR_STYLES,
    resolve_font_face,
    resolve_font_size,
    resolve_shadow_offset,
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
Style: Default,{fontname},{fontsize},{primary},{primary},{outline_color},{back_color},{bold},0,0,0,100,100,0,0,{border_style},{outline},{shadow},2,{margin_l},{margin_r},{margin_v},1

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


@dataclass(frozen=True)
class FontSpec:
    """libass 的字体选择结果（family + 目录 + 粗体标记）"""

    fontname: str
    fontsdir: Optional[str] = None
    bold: int = 0


def resolve_font(options: Optional[dict]) -> "FontSpec":
    """
    解析字幕字体。

    ``font`` 可以写路径 / 文件名 / 字体名 / 「字体名 + 字重」（详见
    ``utils.subtitle_utils.resolve_font_face``）。字重靠 ASS 的 Bold 标志传给
    libass：它只按 family 找字体，再带一个 weight 请求，700 才会挑中 .ttc 里的
    半粗/粗体，否则永远拿第 0 个（实测 ``Hiragino Sans GB`` 只会拿到 W3）。

    返回:
        FontSpec：fontname（libass 用的 family 名）、fontsdir（字体目录）、
        bold（写进 Style 的 Bold 字段，0 / -1）
    """
    options = options or {}
    requested = options.get("font_path")
    face = resolve_font_face(requested)
    if not face:
        if not requested:
            return FontSpec(fontname="Sans")
        if not looks_like_path(str(requested)):
            # 纯字体名无法从文件系统确认时，交给 libass 的字体提供者（macOS 的
            # coretext 认得按需下载的字体，例如 Baoli SC）；至少不强行改成 Sans
            return FontSpec(fontname=str(requested).strip())
        print(
            f"警告: 找不到字体「{requested}」，字幕回退到默认 Sans"
            "（可以填绝对路径，或系统字体目录里的文件名 / 字体名 / 字体名+字重）"
        )
        return FontSpec(fontname="Sans")
    family = face.family or os.path.splitext(os.path.basename(face.path))[0]
    bold = -1 if is_bold_face(face) else 0
    fontname = family
    style = (face.style or "").strip()
    if not bold and style and style.lower().replace(" ", "") not in REGULAR_STYLES:
        # 非粗体的特殊字重（Medium / Light / Black 之外的）：coretext 认「family + 字重」
        # 这种整名，能精确命中那一个字面；常规字重仍写 family，跨平台更稳
        fontname = f"{family} {style}"
    return FontSpec(
        fontname=fontname,
        fontsdir=os.path.dirname(os.path.abspath(face.path)),
        bold=bold,
    )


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

    font_size = resolve_font_size(
        width, height, options.get("font_size"), options.get("font_size_landscape")
    )

    bottom_ratio = options.get("bottom_ratio") or 0.08
    if landscape and options.get("bottom_ratio_landscape") is not None:
        bottom_ratio = options["bottom_ratio_landscape"]

    max_width_ratio = float(options.get("max_width_ratio") or 0.9)
    shadow_offset = resolve_shadow_offset(options.get("stroke_width"), font_size)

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
        shadow = shadow_offset
        back_color = ass_color(SHADOW_RGBA)
        outline_color = back_color

    font = resolve_font(options)
    return {
        "width": width,
        "height": height,
        "fontname": font.fontname,
        "fontsdir": font.fontsdir,
        "bold": font.bold,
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


def _font_for_measure(face, font_size: int):
    """取一个可度量的 PIL 字体对象（度量失败时退回默认字体）。"""
    from PIL import ImageFont

    try:
        if face:
            return ImageFont.truetype(face.path, font_size, index=face.index)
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
    measure_font = _font_for_measure(
        resolve_font_face(options.get("font_path")), int(metrics["fontsize"])
    )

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
