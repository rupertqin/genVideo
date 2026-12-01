"""
字幕处理工具模块

字幕解析基于 PyAV 的 Subtitle API（av.subtitles）：
    - 将 SRT/ASS 等字幕文件解复用为 SubtitleSet，再读取每个 rect 的
      AssSubtitle.dialogue 得到文本，配合 SubtitleSet.pts /
      start_display_time / end_display_time 得到时间轴。
渲染部分使用 Pillow 把每条字幕画成带描边与半透明底色的 RGBA 图，
再由 MoviePy 叠加到成片上去（硬字幕 / 烧录字幕）。
"""
from __future__ import annotations

import bisect
import glob
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import av
import numpy as np

# 支持的字幕文件后缀（按优先级）
SUBTITLE_EXTS = (".srt", ".ass", ".ssa", ".vtt")

# 常见中文字体候选（按平台顺序查找，取第一个存在的）
FONT_CANDIDATES = (
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

# 配置里只写「字体名」或「文件名」时，去这些目录里找（按顺序）
FONT_SEARCH_DIRS: Tuple[str, ...] = (
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "C:/Windows/Fonts",
)

# 字体文件后缀（扫描目录时只认这些）
FONT_EXTS = (".ttc", ".ttf", ".otf", ".otc")

# macOS 把用户在「系统设置 → 字体」里下载的字体放在 AssetsV2 下，路径带随机哈希，
# 不在标准字体目录里（例如报隶书 Baoli SC 就在这儿）。不补进来就永远查不到。
ASSET_FONT_GLOBS = (
    "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*.asset/AssetData",
)


@lru_cache(maxsize=1)
def _font_dirs() -> Tuple[str, ...]:
    """实际搜索目录：固定列表 + 按需下载字体目录"""
    dirs = list(FONT_SEARCH_DIRS)
    for pattern in ASSET_FONT_GLOBS:
        dirs.extend(sorted(glob.glob(pattern)))
    return tuple(dirs)


def looks_like_path(value: str) -> bool:
    """值是路径（而不是字体名）：含分隔符或以字体后缀结尾"""
    return "/" in value or "\\" in value or value.lower().endswith(FONT_EXTS)


@dataclass
class SubtitleCue:
    """单条字幕：起止时间（秒）与文本"""

    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        """字幕显示时长（秒），不会为负"""
        return max(0.0, self.end - self.start)


def _ass_tail(ass) -> Optional[bytes]:
    """
    从 ASS dialogue 行中取出正文部分。

    形如 ``0,0,Default,,0,0,0,,文本`` 或
    ``0,0:00:00.00,0:00:02.00,Default,,0,0,0,,文本``，
    正文是最后一个字段（最多切 10 段，正文内的逗号会被保留）。
    """
    if not ass:
        return None
    if isinstance(ass, (bytes, bytearray)):
        return bytes(ass).split(b",", 9)[-1]
    return str(ass).split(",", 9)[-1].encode("utf-8")


def _rect_to_text(rect) -> str:
    """
    从 PyAV 的 Subtitle rect 中取出可读文本。

    优先用 ``AssSubtitle.dialogue``；部分 PyAV 版本（如 16.x）该属性对
    非 ASCII 文本会抛 ``ValueError``，因此再回退到 ``ass`` 行解析、
    最后才用 ``text``。文本中的 ASS ``\\N`` 换行符会被归一为空格。
    """
    raw = None
    try:
        raw = getattr(rect, "dialogue", None)
    except Exception:
        raw = None

    if not raw:
        try:
            ass = getattr(rect, "ass", None)
        except Exception:
            ass = None
        raw = _ass_tail(ass)

    if not raw:
        try:
            raw = getattr(rect, "text", None)
        except Exception:
            raw = None

    if not raw:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        text = bytes(raw).decode("utf-8", "replace")
    else:
        text = str(raw)
    text = text.replace("\\N", " ").replace("\\n", " ")
    text = text.replace("\r", " ").replace("\n", " ")
    return " ".join(text.split()).strip()


def load_subtitles(path: str) -> List[SubtitleCue]:
    """
    使用 PyAV 解析字幕文件，返回按开始时间排序的字幕列表。

    参数:
        path (str): 字幕文件路径（通常为 .srt）

    返回:
        list[SubtitleCue]: 字幕条目；文件为空或无有效字幕时返回空列表

    异常:
        FileNotFoundError: 字幕文件不存在时抛出
    """
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"字幕文件不存在: {path}")

    cues: List[SubtitleCue] = []
    try:
        container = av.open(path)
    except av.FFmpegError:
        # 空文件 / 无有效字幕流时 PyAV 会抛错，视为「无字幕」
        return cues

    with container:
        streams = list(container.streams.subtitles)
        if not streams:
            return cues

        stream = streams[0]
        for packet in container.demux(stream):
            # 结尾的 flush 包没有时间戳，跳过
            if packet.dts is None:
                continue
            subtitle_set = stream.decode2(packet)
            if subtitle_set is None:
                continue

            # pts 以 av.time_base 为单位；display_time 以毫秒为单位
            base = (subtitle_set.pts or 0) / av.time_base
            start = base + (subtitle_set.start_display_time or 0) / 1000.0
            end = base + (subtitle_set.end_display_time or 0) / 1000.0

            for rect in subtitle_set.rects:
                text = _rect_to_text(rect)
                if text:
                    cues.append(SubtitleCue(max(0.0, start), max(start, end), text))

    cues.sort(key=lambda cue: cue.start)
    return cues


def format_timestamp(seconds: float, sep: str = ",") -> str:
    """
    将秒数格式化为 SRT 时间戳 ``HH:MM:SS,mmm``。

    参数:
        seconds (float): 秒数（负值按 0 处理）
        sep (str): 秒与毫秒的分隔符（SRT 为 ``,``，VTT 为 ``.``）

    返回:
        str: 时间戳字符串
    """
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def cues_to_srt(cues: Sequence[SubtitleCue]) -> str:
    """
    将字幕列表序列化为 SRT 文本（便于回写与校验）。
    """
    blocks = []
    for index, cue in enumerate(cues, start=1):
        blocks.append(
            f"{index}\n"
            f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}\n"
            f"{cue.text}\n"
        )
    return "\n".join(blocks)


def filter_cues(
    cues: Sequence[SubtitleCue],
    duration: Optional[float] = None,
) -> List[SubtitleCue]:
    """
    过滤出真正会显示的字幕：丢弃零时长、以及起点已在片尾之后的条目。

    参数:
        cues (Sequence[SubtitleCue]): 全部字幕
        duration (float): 成片时长（秒）；None 表示不限制

    返回:
        list[SubtitleCue]: 可用字幕
    """
    return [
        cue
        for cue in cues
        if cue.end > cue.start and not (duration and cue.start >= duration)
    ]


def find_subtitle_path(media_path: str) -> Optional[str]:
    """
    查找与给定媒体文件同名的字幕文件（audio.wav -> audio.srt）。

    参数:
        media_path (str): 音频/视频文件路径

    返回:
        str or None: 找到的字幕文件路径，否则 None
    """
    if not media_path:
        return None
    base, _ = os.path.splitext(media_path)
    for ext in SUBTITLE_EXTS:
        candidate = base + ext
        if os.path.exists(candidate):
            return candidate
    return None


def find_default_font() -> Optional[str]:
    """
    返回系统上第一个可用的中文字体路径，找不到时返回 None。
    """
    for font_path in FONT_CANDIDATES:
        if os.path.exists(font_path):
            return font_path
    return None


# 一个字体文件里的「字面」（face）：.ttc / .otc 是集合，index 指定取第几个字重
@dataclass(frozen=True)
class FontFace:
    path: str
    index: int = 0
    family: str = ""
    style: str = ""

    @property
    def label(self) -> str:
        name = " ".join(part for part in (self.family, self.style) if part).strip()
        return name or os.path.basename(self.path)


# 字重名 → ASS 的粗体标记。libass 只按 family 找字体，再带一个 weight 请求
# （Bold=-1 → weight 700），实测 coretext 会因此挑中 .ttc 里的 W6，而不是固定取第 0 个。
BOLD_STYLES = ("bold", "black", "heavy", "semibold", "demibold", "extrabold", "ultrabold")
# Hiragino 的 W6 及以上在系统里就是半粗 / 粗体
BOLD_WEIGHT_PREFIX = ("w6", "w7", "w8", "w9")
# 这些字重名等于「常规」，ASS 的 Fontname 直接写 family 就行
REGULAR_STYLES = ("regular", "normal", "book", "roman", "w3", "w4")


def _font_faces(path: str, limit: int = 32) -> List[Tuple[int, str, str]]:
    """枚举一个字体文件里的所有 face（.ttf 通常 1 个，.ttc 可能有十几个）"""
    from PIL import ImageFont

    faces: List[Tuple[int, str, str]] = []
    for index in range(limit):
        try:
            family, style = ImageFont.truetype(path, 12, index=index).getname()
        except Exception:
            break
        faces.append((index, (family or "").strip(), (style or "").strip()))
    return faces


@lru_cache(maxsize=8)
def _font_index(search_dirs: Tuple[str, ...]) -> Dict[str, Tuple[str, int]]:
    """
    字体目录索引：文件名 / family / 「family + 字重」都映射到 (路径, face 序号)。

    必须扫每个 face，而不是只开第 0 个：``STHeiti Medium.ttc`` 的第 0 个 face 是
    ``Heiti TC``（繁体），``Songti.ttc`` 的第 0 个是 ``Songti SC Black``，
    只认第 0 个就会把「宋体」解析成最粗的那一档，也查不到 ``Heiti SC``。
    """
    index: Dict[str, Tuple[str, int]] = {}
    entries: List[Tuple[str, str, str, int]] = []
    file_names: Dict[str, str] = {}
    for directory in search_dirs:
        if not directory or not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if not name.lower().endswith(FONT_EXTS):
                continue
            path = os.path.join(directory, name)
            stem = os.path.splitext(name)[0].strip().lower()
            if stem:
                file_names.setdefault(stem, path)
            for face_index, family, style in _font_faces(path):
                if family:
                    entries.append((family, (style or "").strip(), path, face_index))

    def _priority(entry: Tuple[str, str, str, int]) -> int:
        """只写 family 名时优先常规字重，其次 Medium，最后其它"""
        style = entry[1].lower().replace(" ", "")
        if style in REGULAR_STYLES:
            return 0
        if style == "medium":
            return 1
        return 2

    # sorted 是稳定排序：同优先级保持「目录 → 文件 → face」的顺序
    by_path: Dict[str, List[Tuple[str, str, int]]] = {}
    for family, style, path, face_index in sorted(entries, key=_priority):
        index.setdefault(family.lower(), (path, face_index))
        if style:
            index.setdefault(f"{family} {style}".strip().lower(), (path, face_index))
        by_path.setdefault(path, []).append((family, style, face_index))

    # 文件名走同一套优先级，并挑与该文件名最像的 family：写 ``songti.ttc`` 得到的是
    # ``Songti SC Regular``，而不是第 0 个 face（Songti.ttc 第 0 个是 Black），
    # 也不会错挑同一文件里的 ``STSong``
    for stem, path in file_names.items():
        faces = by_path.get(path) or []
        if not faces:
            index.setdefault(stem, (path, 0))
            continue

        def resembles(face: Tuple[str, str, int]) -> int:
            compact = face[0].replace(" ", "").lower()
            return 0 if (stem in compact or compact in stem) else 1

        # faces 已按「常规字重优先」排好序，min 在同分时返回第一个，正好是 Regular
        best = min(faces, key=resembles)
        index.setdefault(stem, (path, best[2]))
    return index


def _split_face_index(raw: str) -> Tuple[str, Optional[int]]:
    """``xxx.ttc#6`` → ("xxx.ttc", 6)；没有 #序号 时返回 (原值, None)"""
    head, sep, tail = raw.rpartition("#")
    if sep and tail.strip().isdigit():
        return head.strip(), int(tail.strip())
    return raw, None


def _path_candidates(raw: str) -> List[str]:
    """把一个值当路径试：原值、展开 ~、补常见后缀"""
    candidates = [raw, os.path.expanduser(raw)]
    if not raw.lower().endswith(FONT_EXTS):
        candidates.extend(raw + ext for ext in FONT_EXTS)
    return candidates


def _face_at(path: str, index: int = 0) -> Optional[FontFace]:
    """读某个字体文件的指定 face；index 超范围时退回第 0 个"""
    if not path or not os.path.isfile(path):
        return None
    from PIL import ImageFont

    try:
        family, style = ImageFont.truetype(path, 12, index=index).getname()
    except Exception:
        if index != 0:
            return _face_at(path, 0)
        family, style = os.path.splitext(os.path.basename(path))[0], ""
    return FontFace(
        path=os.path.abspath(path),
        index=index,
        family=(family or "").strip(),
        style=(style or "").strip(),
    )


def resolve_font_face(
    value=None, search_dirs: Optional[Sequence[str]] = None
) -> Optional[FontFace]:
    """
    把配置里的 ``font`` 解析成具体 font face（路径 + 字重）。

    支持的写法（都不区分大小写）：
        1. 绝对 / 相对路径：``/System/Library/Fonts/Hiragino Sans GB.ttc``、``assets/fonts/x.otf``
        2. 路径 + 显式字重：``/System/Library/Fonts/Supplemental/Songti.ttc#6``
        3. 文件名：``Hiragino Sans GB.ttc``、``Hiragino Sans GB``
        4. 字体名：``Hiragino Sans GB``
        5. 字体名 + 字重：``Hiragino Sans GB W6``、``Songti SC Regular``、``Heiti SC Medium``

    参数:
        value: 配置里的 font 值；空值表示自动选
        search_dirs: 覆盖默认搜索目录（测试用）

    返回:
        FontFace；找不到返回 None
    """
    raw = str(value or "").strip()
    if not raw:
        default = find_default_font()
        return _face_at(default, 0) if default else None

    path_part, explicit_index = _split_face_index(raw)

    # 1) 先按路径试
    for candidate in _path_candidates(path_part):
        if os.path.isfile(candidate):
            return _face_at(candidate, explicit_index if explicit_index is not None else 0)

    # 2) 再按「文件名 / family / family+字重」在系统字体目录里查
    dirs = tuple(search_dirs) if search_dirs is not None else _font_dirs()
    key = os.path.splitext(os.path.basename(path_part))[0].strip().lower()
    if not key:
        return None
    hit = _font_index(dirs).get(key)
    if not hit:
        return None
    path, found_index = hit
    return _face_at(path, explicit_index if explicit_index is not None else found_index)


def resolve_font_path(
    value=None, search_dirs: Optional[Sequence[str]] = None
) -> Optional[str]:
    """只取路径的便捷封装（字重信息用 ``resolve_font_face``）"""
    face = resolve_font_face(value, search_dirs)
    return face.path if face else None


def is_bold_face(face: Optional[FontFace]) -> bool:
    """这个 face 该不该让 libass 以粗体（weight 700）去请求"""
    if not face:
        return False
    style = (face.style or "").strip().lower().replace(" ", "")
    if not style:
        return False
    if any(word in style for word in BOLD_STYLES):
        return True
    return style.startswith(BOLD_WEIGHT_PREFIX)


# 需要处理的标点：逗号和句号（含中英文），其余（？ ！ 等）保留
PUNCT_COMMA_PERIOD = "，,。."

# 行首禁则：这些字符不能出现在一行开头（否则「！」这类标点会独自占一行）
NO_LINE_START = frozenset(
    "，。、；：？！）］｝」』】》〉”’…—·,.;:?!)]}%"
)

# 行尾禁则：开引号/开括号不能留在一行末尾（否则内容换行了、引号还挂在上一行）
NO_LINE_END = frozenset(
    "（［｛「『【《〈“‘([{<"
)


def normalize_punctuation(text: str) -> str:
    """
    把逗号/句号替换为空格：句尾的因此被删掉，句中的变成空格。

    只处理 ``，`` ``。`` ``,`` ``.`` 四个字符，问号/感叹号等保留。
    """
    for char in PUNCT_COMMA_PERIOD:
        text = text.replace(char, " ")
    return " ".join(text.split()).strip()


def _wrap_text(text: str, font, max_width: float) -> List[str]:
    """
    按像素宽度把文本折行（中文按字符折，英文按整词尽力折）。

    遵守行首禁则（:data:`NO_LINE_START`）：标点不另起一行，否则刚好卡在行宽
    边界时会看到「！」这类标点独自占一行。
    遵守行尾禁则（:data:`NO_LINE_END`）：开引号/开括号不留在行末，提前一位断行。
    """
    lines: List[str] = []
    for paragraph in text.split("\n"):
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


def resolve_font_size(
    width: int,
    height: int,
    font_size=None,
    font_size_landscape=None,
) -> int:
    """
    字号（像素）：单位随值大小切换，保证换分辨率时按比例缩放。

    - ``None``  → 按视频高度自适应（高度 5%）
    - ``<= 1``  → 占视频高度的**比例**（0.021 = 2.1%），推荐写法
    - ``> 1``   → 直接当**像素**（老配置 ``size: 40`` 仍然有效）

    横屏且给了横屏专属值时优先生效。
    """
    value = font_size_landscape if (width > height and font_size_landscape is not None) else font_size
    if value is None or value == "":
        return max(16, int(round(height * 0.05)))
    value = float(value)
    if value <= 1.0:
        return max(16, int(round(height * value)))
    return max(8, int(round(value)))


def resolve_shadow_offset(stroke_width, font_size: int) -> int:
    """
    阴影偏移（像素）：与字号同单位约定。

    - ``<= 1`` → 字号的比例（0.055 ≈ 56px 字号下的 3px）
    - ``> 1``  → 直接当像素
    """
    value = float(stroke_width or 0)
    if value <= 0:
        return 0
    if value <= 1.0:
        return max(1, int(round(font_size * value)))
    return max(1, int(round(value)))


def render_subtitle_frame(
    text: str,
    size: Tuple[int, int],
    font_path: Optional[str] = None,
    font_size: Optional[float] = None,
    bottom_ratio: float = 0.08,
    max_width_ratio: float = 0.9,
    line_spacing: float = 1.25,
    stroke_width: int = 3,
    strip_punct: bool = False,
    text_color: Tuple[int, int, int, int] = (255, 255, 255, 255),
    box_color: Tuple[int, int, int, int] = (0, 0, 0, 150),
    shadow: bool = True,
    bottom_ratio_landscape: Optional[float] = None,
    font_size_landscape: Optional[int] = None,
) -> np.ndarray:
    """
    把一条字幕渲染成全屏 RGBA 图（背景透明），供叠加到视频帧。

    参数:
        text (str): 字幕文本
        size (tuple): 视频尺寸 (width, height)
        font_path (str): 字体文件路径，None 时自动查找
        font_size (int): 字号（像素），None 时按视频高度自适应
        font_size_landscape (int): 横屏时的字号（None 时沿用 font_size）
        bottom_ratio (float): 字幕底部留白占视频高度的比例（竖屏 / 默认）
        bottom_ratio_landscape (float): 横屏时的底部留白比例（None 时沿用 bottom_ratio）
        max_width_ratio (float): 单行最大宽度占视频宽度的比例
        line_spacing (float): 行距倍数
        stroke_width (int): 阴影偏移量（像素，0 = 无阴影）
        strip_punct (bool): 去掉逗号/句号（句尾删除、句中替换为空格）
        text_color (tuple): 文字颜色 RGBA
        box_color (tuple): 文字底色 RGBA（alpha 为 0 时不画底色）
        shadow (bool): 是否用柔和阴影（右下偏移半透明黑）替代硬描边

    返回:
        numpy.ndarray: 形状 (height, width, 4) 的 uint8 RGBA 数组
    """
    from PIL import Image, ImageDraw, ImageFont

    width, height = int(size[0]), int(size[1])
    frame = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    text = (text or "").strip()
    if strip_punct:
        text = normalize_punctuation(text)
    if not text:
        return np.asarray(frame, dtype=np.uint8)

    # 字号随画布等比缩放（比例单位），老配置的像素值仍然兼容
    font_size = resolve_font_size(width, height, font_size, font_size_landscape)

    face = resolve_font_face(font_path)
    try:
        font = (
            ImageFont.truetype(face.path, font_size, index=face.index)
            if face
            else ImageFont.load_default()
        )
    except OSError:
        font = ImageFont.load_default()

    max_width = width * max_width_ratio
    lines = _wrap_text(text, font, max_width)
    if not lines:
        return np.asarray(frame, dtype=np.uint8)

    ascent, descent = font.getmetrics()
    line_height = ascent + descent
    line_gap = int(round(line_height * (line_spacing - 1.0)))
    total_height = line_height * len(lines) + line_gap * (len(lines) - 1)

    # 横屏时字幕更靠底部（若指定了横屏专属比例）
    ratio = bottom_ratio
    if width > height and bottom_ratio_landscape is not None:
        ratio = bottom_ratio_landscape
    bottom_margin = height * ratio
    top = height - bottom_margin - total_height
    if top < 0:
        top = 0.0

    draw = ImageDraw.Draw(frame)
    pad_x, pad_y = int(font_size * 0.35), int(font_size * 0.18)
    y = top
    for line in lines:
        line_width = font.getlength(line)
        x = (width - line_width) / 2.0
        if box_color[3] > 0:
            draw.rounded_rectangle(
                [
                    x - pad_x,
                    y - pad_y,
                    x + line_width + pad_x,
                    y + line_height + pad_y,
                ],
                radius=int(font_size * 0.25),
                fill=box_color,
            )
        # 柔和阴影（替代硬描边）：右下偏移的半透明黑，先画阴影再画主文字
        offset = resolve_shadow_offset(stroke_width, font_size) if shadow else 0
        if offset > 0:
            draw.text((x + offset, y + offset), line, font=font, fill=(0, 0, 0, 150))
        draw.text((x, y), line, font=font, fill=text_color)
        y += line_height + line_gap

    return np.asarray(frame, dtype=np.uint8)


class _SubtitleOverlay:
    """
    按时间定位当前字幕，并按需渲染成 RGBA 图层。

    只缓存当前这一条字幕的图，因此数百条字幕也只占一张图的内存，
    避免为每条字幕预先生成全尺寸图层导致内存暴涨。
    """

    def __init__(self, cues: Sequence[SubtitleCue], size: Tuple[int, int], render_kwargs):
        self.cues = sorted(cues, key=lambda cue: cue.start)
        self.starts = [cue.start for cue in self.cues]
        self.size = (int(size[0]), int(size[1]))
        self.render_kwargs = render_kwargs
        self._current_index: Optional[int] = None
        self._frame = self._blank()

    def _blank(self) -> np.ndarray:
        return np.zeros((self.size[1], self.size[0], 4), dtype=np.uint8)

    def locate(self, t: float) -> Optional[int]:
        """返回 t 时刻命中字幕的下标，无字幕时返回 None"""
        index = bisect.bisect_right(self.starts, t) - 1
        if index >= 0 and t < self.cues[index].end:
            return index
        return None

    def frame_at(self, t: float):
        """返回 ``(RGBA 图层, 当前字幕下标)``，命中同一条时复用缓存"""
        index = self.locate(t)
        if index != self._current_index:
            self._current_index = index
            if index is None:
                self._frame = self._blank()
            else:
                self._frame = render_subtitle_frame(
                    self.cues[index].text, self.size, **self.render_kwargs
                )
        return self._frame, index

    def rgba(self, t: float) -> np.ndarray:
        """返回 t 时刻的字幕 RGBA 图层（命中同一条时复用缓存）"""
        return self.frame_at(t)[0]


def burn_subtitles(
    clip,
    cues: Sequence[SubtitleCue],
    video_size: Optional[Tuple[int, int]] = None,
    **render_kwargs,
):
    """
    把字幕烧录（硬字幕）到 MoviePy 视频片段上。

    直接用 numpy 把字幕图层混合到帧上，并且：
      - 每帧只渲染/缓存当前这一条字幕（成本与字幕条数无关）；
      - 无字幕的帧原样返回，零额外开销；
      - 有字幕的帧只在文字包围盒内做混合（避免整帧运算）。

    不用 ``CompositeVideoClip``：它每帧都要经 PIL 转换与粘贴，
    1080p 下会把编码吞吐拉低数倍（实测 35 fps -> 5.8 fps）。

    参数:
        clip: MoviePy 视频片段
        cues (list[SubtitleCue]): 字幕列表
        video_size (tuple): 视频尺寸，None 时取片段自身的 (w, h)
        **render_kwargs: 透传给 render_subtitle_frame 的参数

    返回:
        叠加字幕后新的 MoviePy 片段（无有效字幕时返回原片段）
    """
    from moviepy import VideoClip

    duration = getattr(clip, "duration", None)
    valid = filter_cues(cues, duration)
    if not valid:
        return clip

    width, height = video_size or (clip.w, clip.h)
    overlay = _SubtitleOverlay(valid, (width, height), render_kwargs)
    boxes: dict = {}  # 字幕下标 -> 文字包围盒 (y0, y1, x0, x1)，每条只算一次

    def frame_function(t):
        base = clip.get_frame(t)
        rgba, index = overlay.frame_at(t)
        if index is None:
            return base  # 无字幕帧：不做任何额外计算

        alpha = rgba[:, :, 3]
        box = boxes.get(index)
        if box is None:
            rows = np.flatnonzero(alpha.any(axis=1))
            cols = np.flatnonzero(alpha.any(axis=0))
            if not rows.size or not cols.size:
                boxes[index] = box = (0, 0, 0, 0)
            else:
                box = boxes[index] = (
                    int(rows[0]),
                    min(int(rows[-1]) + 1, base.shape[0]),
                    int(cols[0]),
                    min(int(cols[-1]) + 1, base.shape[1]),
                )
        y0, y1, x0, x1 = box
        if y1 <= y0 or x1 <= x0:
            return base

        out = base.copy()
        sub_alpha = rgba[y0:y1, x0:x1, 3:4].astype(np.float32) / 255.0
        out[y0:y1, x0:x1] = (
            base[y0:y1, x0:x1] * (1.0 - sub_alpha)
            + rgba[y0:y1, x0:x1, :3] * sub_alpha
        ).astype(out.dtype)
        return out

    result = VideoClip(frame_function, duration=duration)
    audio = getattr(clip, "audio", None)
    if audio is not None:
        result = result.with_audio(audio)
    return result
