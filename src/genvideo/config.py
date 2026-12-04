"""
视频配置工具模块
提供常用视频尺寸预设、config.yaml 读取与配置管理
"""
import copy
import os
import re

from genvideo.clip_director import DEFAULT_PROMPT
from genvideo.utils.ad_guard import DEFAULT_AD_CHECK
from genvideo.utils.clip_policy import DEFAULT_SCREEN_TEXT_FILTER
from genvideo.utils.clip_utils import DEFAULT_RETRIEVAL


class VideoSize:
    """视频尺寸预设类"""

    # 测试尺寸（快速预览）
    TEST_TINY = (320, 240)          # 极小测试尺寸
    TEST_SMALL = (480, 360)         # 小测试尺寸
    TEST_MEDIUM = (640, 480)        # 中等测试尺寸

    # 横屏尺寸
    HD_720P = (1280, 720)           # 720P 高清
    HD_1080P = (1920, 1080)         # 1080P 全高清
    UHD_4K = (3840, 2160)           # 4K 超高清

    # 竖屏尺寸（适合抖音、快手等短视频平台）
    PORTRAIT_SMALL = (180, 320)      # 竖屏测试尺寸
    PORTRAIT_TEST = (360, 640)      # 竖屏测试尺寸
    PORTRAIT_720P = (720, 1280)     # 竖屏 720P
    PORTRAIT_1080P = (1080, 1920)   # 竖屏 1080P

    # 方形尺寸（适合 Instagram 等）
    SQUARE_TEST = (480, 480)        # 方形测试尺寸
    SQUARE_720 = (720, 720)         # 方形 720
    SQUARE_1080 = (1080, 1080)      # 方形 1080

    # 宽屏尺寸
    WIDESCREEN_2K = (2560, 1440)    # 2K 宽屏
    CINEMA_4K = (4096, 2160)        # 电影 4K

    @classmethod
    def get_size(cls, preset_name):
        """
        根据预设名称获取视频尺寸

        参数:
            preset_name (str): 预设名称，如 'HD_720P', 'PORTRAIT_1080P' 等

        返回:
            tuple: (width, height) 或 None（如果预设不存在）
        """
        return getattr(cls, preset_name.upper(), None)

    @classmethod
    def list_presets(cls):
        """
        列出所有可用的预设

        返回:
            dict: {预设名称: (width, height)}
        """
        presets = {}
        for attr in dir(cls):
            if attr.isupper() and not attr.startswith('_'):
                value = getattr(cls, attr)
                if isinstance(value, tuple) and len(value) == 2:
                    presets[attr] = value
        return presets


def parse_video_size(size_input):
    """
    解析视频尺寸输入

    参数:
        size_input: 可以是以下几种形式：
            - tuple: (width, height) 直接指定宽高
            - str: 预设名称，如 'HD_720P', 'PORTRAIT_1080P'
            - str: 格式 'WIDTHxHEIGHT'，如 '1280x720'

    返回:
        tuple: (width, height)

    异常:
        ValueError: 无法解析输入时抛出
    """
    # 如果是 tuple，直接返回
    if isinstance(size_input, tuple) and len(size_input) == 2:
        return size_input

    # 如果是字符串
    if isinstance(size_input, str):
        # 尝试作为预设名称
        preset_size = VideoSize.get_size(size_input)
        if preset_size:
            return preset_size

        # 尝试解析 'WIDTHxHEIGHT' 格式
        if 'x' in size_input.lower():
            try:
                parts = size_input.lower().split('x')
                width = int(parts[0].strip())
                height = int(parts[1].strip())
                return (width, height)
            except (ValueError, IndexError):
                pass

    raise ValueError(
        f"无法解析视频尺寸: {size_input}\n"
        f"支持的格式:\n"
        f"  - tuple: (width, height)\n"
        f"  - 预设名称: {', '.join(VideoSize.list_presets().keys())}\n"
        f"  - 字符串格式: 'WIDTHxHEIGHT'，如 '1280x720'"
    )


def print_available_sizes():
    """打印所有可用的视频尺寸预设"""
    print("可用的视频尺寸预设:")
    print("-" * 50)

    presets = VideoSize.list_presets()

    # 分类显示
    categories = {
        "测试尺寸": ["TEST_TINY", "TEST_SMALL", "TEST_MEDIUM"],
        "横屏尺寸": ["HD_720P", "HD_1080P", "UHD_4K", "WIDESCREEN_2K", "CINEMA_4K"],
        "竖屏尺寸": ["PORTRAIT_TEST", "PORTRAIT_720P", "PORTRAIT_1080P"],
        "方形尺寸": ["SQUARE_TEST", "SQUARE_720", "SQUARE_1080"],
    }

    for category, preset_names in categories.items():
        print(f"\n{category}:")
        for name in preset_names:
            if name in presets:
                width, height = presets[name]
                print(f"  {name:20s} -> {width} x {height}")

    print("\n" + "-" * 50)
    print("使用方法:")
    print("  1. 使用预设: img_size='HD_720P' 或 img_size=VideoSize.HD_720P")
    print("  2. 自定义尺寸: img_size=(1280, 720)")
    print("  3. 字符串格式: img_size='1280x720'")


# ==============================================================
# config.yaml 配置
# ==============================================================

CONFIG_FILENAME = "config.yaml"

# 内置默认值：config.yaml 里没写的键都会回落到这里
DEFAULT_CONFIG = {
    # ---- 编排模式（选片与音频共用同一个开关）----
    # embedding = 向量 + 启发式 | llm = 模型编排（选片：策略层 + 重排；音频：读文稿切节拍挑素材）
    "mode": "llm",
    # 编排产物（工程文件）：整片编排的唯一载体；--script 直接消费它
    "script": "output/script.yaml",
    # ---- 素材输入 ----
    "media": {
        # 素材目录（图片与视频混放，按文件名排序参与轮播）
        "dir": "assets/images",
        "audio": "assets/audio/audio.wav",
        "output": "output/generated.mp4",
        # 素材来源：dir=本地图片/视频轮播（默认）| database=semantic-video 切片库
        "type": "dir",
        "database": {
            # semantic-video 的 SQLite（只读）；设为 null 时 media.type=database 会明确报错
            "db": None,
            # 向量模型（sentence-transformers 名称或本地路径）
            "model": "BAAI/bge-base-zh-v1.5",
            # 截取片段与向量缓存目录（相对项目根目录）
            "cache_dir": "output/.clips",
            # 开头几格优先用的影片（videos.id），按格序一一对应：
            # [7, 8] = 第 1 格优先影片 7、第 2 格优先影片 8；取不到就退回正常匹配
            "priority_videos": [],
            # 检索：v2 完整检索文本向量 + FTS 词汇召回（两套索引互不耦合）
            "retrieval": copy.deepcopy(DEFAULT_RETRIEVAL),
            # 提示词载荷：描述四段额度、候选行附带哪些库内事实、库容摘要
            "prompt": copy.deepcopy(DEFAULT_PROMPT),
            # 画面文字过滤：素材需求 → 过滤 / 降权 / 提权（不负责广告识别）
            "screen_text_filter": copy.deepcopy(DEFAULT_SCREEN_TEXT_FILTER),
            # 画面预检抽帧预算：干净空镜少抽，广告关键词检测照跑
            "ad_check": copy.deepcopy(DEFAULT_AD_CHECK),
        },
    },
    # ---- 视频输出 ----
    "size": "HD_720P",
    "fps": 24,
    "duration": None,
    "transition": 1.0,
    "encoder": "auto",
    "preset": "veryfast",
    "bitrate": "5000k",
    "animation": False,
    "backend": "frame",
    # 画面布局：layout 选组件名，layouts 是各组件的参数
    "layout": "fullscreen",
    "layouts": {
        "fullscreen": {"position": "center", "fit": "cover"},
        "card": {
            "inset": 0.07,
            "radius": 40,
            "shadow": 24,
            "background_blur": 24,
            "background_darken": 0.35,
            "title": None,
            "title_size": 60,
            "title_color": "#FFFFFF",
            "title_position": "top",
        },
        "hero": {
            "bg_color": "#EDF2F4",
            "hero_top": 0.0,
            "hero_h": 0.60,
            "hero_w": 0.60,
            "hero_position": None,
            "fade": True,
            "grid": True,
            "grid_size": None,
            "grid_color": "#1E2528",
            "grid_alpha": 0.05,
            "marks": True,
            "accent": "#5E8C7A",
            "title": None,
            "title_size": None,
            "title_color": "#1E252861",
            "title_font": None,
            "title_max_width": 0.8,
        },
    },
    # 图片切换时机：paragraph=原文稿段落末尾 | silence=音频静音段
    "switch": {
        "mode": "paragraph",
        "min_pause": 0.3,
        "noise_threshold": -35,
        "min_interval": 5.0,
        "min_chars": 40,
    },
    # ---- 字幕 ----
    "subtitle": {
        "enabled": True,
        "path": None,
        "font": None,
        "size": None,
        "size_landscape": None,
        "bottom": 0.08,
        "bottom_landscape": 0.06,
        "max_width": 0.9,
        "line_spacing": 1.25,
        "stroke_width": 0.055,
        "strip_punct": False,
        "text_color": "#FFFFFF",
        "box_color": [0, 0, 0],
        "box_alpha": 150,
    },
    # ---- 片头：独立标题卡（独占 0.5~1s，整体时间轴后移）----
    "title": {
        "enabled": True,
        # 标题文字；null = media.title → 文稿文件名（去扩展名）
        "text": None,
        # 独占时长（秒）；用户可接受 0.5~1s
        "duration": 0.8,
        # 字体：与字幕同一套写法（路径 / 文件名 / 字体名 / 字体名+字重 / #序号）
        "font": None,
        # 字号：占视频高度的比例（<=1 比例，>1 像素）
        "size": 0.09,
        "color": "#FFFFFF",
        # 底色：frame = 用正片第一镜的一帧（压暗 + 模糊）做背景，标题像浮在画面上；
        # color = 纯色（background）。纯黑底看起来像「开场黑屏」，所以默认 frame。
        "background_mode": "frame",
        "background": "#000000",
        # 压暗强度：太暗会让「片头 → 正文」交叉时亮度猛跳，太亮标题又不够突出。
        # 0.35 时片头全亮与正文亮度接近，两段的变化速率才一致（观感丝滑）。
        "background_dim": 0.25,
        "background_blur": 36,    # 片头起始模糊半径（像素），越大对焦渐变越明显
        # 淡入时长；null = 整段匀速渐变（片头多长就渐入多久）；数字 = 指定秒数；0 = 直接出现
        "fade_in": None,
        # 片头到正文的交叉淡化（秒）；0 = 硬切。超过片头时长的 60% 会被截断。
        # 拉长到 0.4s 是为了让这段的变化速率与片头内部接近（否则结尾会「突然一亮」）
        "fade_out": 0.4,
        # 标题最大宽度占画布比例，超出自动缩字号
        "max_width": 0.86,
    },
    # ---- 片尾：失焦 + 压暗 + 标题渐现（不收成黑场）+ 音频淡出 ----
    "outro": {
        "enabled": True,
        # 画面片尾时长（秒）；0 = 不延长
        "fade": 1.5,
        # 音乐/环境声/音效的淡出时长（秒）；null = 与画面一致。
        # 旁白不参与淡化——结尾被压低会听不清最后一句
        "audio_fade": None,
    },
    # ---- 大模型接口（编排脚本与视频选片共用）----
    "llm": {
        "base_url": None,
        "model": None,
        "api_key_env": "OPENAI_API_KEY",
        "timeout": 120,
        "temperature": 0.2,
        "retries": 3,
    },
}


def default_config_path():
    """默认配置文件路径（与本模块同目录的 config.yaml）"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_FILENAME)


def merge_config(base, override):
    """
    递归合并配置字典（override 覆盖 base），返回新字典，不修改入参。
    """
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path=None):
    """
    读取 config.yaml 并与内置默认值合并。

    参数:
        path (str): 配置文件路径，None 时取本模块同目录下的 config.yaml

    返回:
        dict: 完整配置字典；配置文件不存在时返回内置默认配置

    异常:
        RuntimeError: 缺少 PyYAML 或 YAML 解析失败时抛出（附带文件路径）
    """
    config = copy.deepcopy(DEFAULT_CONFIG)

    config_file = path or default_config_path()
    if not os.path.exists(config_file):
        return config

    try:
        import yaml  # type: ignore[import-untyped]  # PyYAML 不带类型信息
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise RuntimeError(
            f"读取 {os.path.basename(config_file)} 需要 PyYAML，请先执行: pip install pyyaml"
        ) from exc

    try:
        with open(config_file, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except Exception as exc:
        raise RuntimeError(f"解析配置文件失败: {config_file}: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"配置文件格式错误（顶层应为键值对）: {config_file}")

    return merge_config(config, data)


# 时长单位换算
_DURATION_UNITS = {
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
}

# 编排模式（选片与音频共用）：embedding = 向量 + 启发式 | llm = 模型编排
MODE_CHOICES = ("embedding", "llm")

# 画面填充方式（类比 CSS background-size），fullscreen 布局与切片背景共用
FIT_MODES = ("cover", "contain", "fill")

FIT_DESCRIPTIONS = {
    "cover": "裁剪铺满（默认，无黑边）",
    "contain": "完整显示，多余部分补黑边",
    "fill": "拉伸铺满（不保持比例）",
}


def parse_fit(value):
    """
    校验画面填充方式。

    参数:
        value (str): cover / contain / fill；None 视为 cover

    返回:
        str: 规范化后的取值

    异常:
        ValueError: 取值不在允许范围内
    """
    if value is None:
        return "cover"
    fit = str(value).strip().lower()
    if fit not in FIT_MODES:
        options = " / ".join(f"{mode}（{FIT_DESCRIPTIONS[mode]}）" for mode in FIT_MODES)
        raise ValueError(f"未知的 fit 取值 `{value}`，可用: {options}")
    return fit


_DURATION_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z]+)")


def parse_duration(value):
    """
    解析时长配置，统一返回秒数（float）。

    支持的写法:
        180 / 180.5        数字 -> 秒
        "180" / "180.5"    字符串数字 -> 秒
        "180s" / "3m" / "1.5h"   带单位（s/sec/m/min/h/hr 等）
        "3:00" / "03:00"         分:秒
        "00:03:00"               时:分:秒
        "00:03:00.250"           精确到毫秒
        "1:02:03.456"            时:分:秒.毫秒
        None / ""                不限制，返回 None

    参数:
        value: 时长配置值

    返回:
        float or None: 秒数（>= 0）

    异常:
        ValueError: 无法解析或为负数时抛出
    """
    if value is None:
        return None
    if isinstance(value, bool):  # bool 是 int 子类，先挡掉避免 True/False 被当成 1/0
        raise ValueError(f"无法解析时长: {value!r}")

    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in ("null", "none", "off"):
            return None

        unit_match = _DURATION_UNIT_RE.fullmatch(text.lower())
        if unit_match:
            unit = unit_match.group(2)
            if unit not in _DURATION_UNITS:
                raise ValueError(f"无法解析时长: {value!r}（未知单位 {unit}）")
            seconds = float(unit_match.group(1)) * _DURATION_UNITS[unit]
        elif ":" in text:
            parts = text.split(":")
            if len(parts) > 3:
                raise ValueError(f"无法解析时长: {value!r}（最多 时:分:秒）")
            try:
                numbers = [float(part) for part in parts]
            except ValueError:
                raise ValueError(f"无法解析时长: {value!r}") from None
            seconds = 0.0
            for number in numbers:
                seconds = seconds * 60 + number
        else:
            try:
                seconds = float(text)
            except ValueError:
                raise ValueError(f"无法解析时长: {value!r}") from None

    if seconds < 0:
        raise ValueError(f"时长不能为负数: {value!r}")
    return seconds


def parse_color(value, alpha=None):
    """
    把配置里的颜色解析成 RGBA 元组。

    参数:
        value: "#RRGGBB" / "#RRGGBBAA" / [r, g, b] / [r, g, b, a] / None
        alpha (int): 只给出 RGB 时使用的透明度（0-255），None 表示 255

    返回:
        tuple or None: (r, g, b, a)；value 为 None 时返回 None

    异常:
        ValueError: 无法解析时抛出
    """
    if value is None:
        return None

    default_alpha = 255 if alpha is None else int(alpha)

    if isinstance(value, str):
        digits = value.strip().lstrip("#")
        if len(digits) == 6:
            rgb = tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4))
            return rgb + (default_alpha,)
        if len(digits) == 8:
            return tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4, 6))
        raise ValueError(f"无法解析颜色: {value!r}")

    if isinstance(value, (list, tuple)) and len(value) in (3, 4):
        channels = tuple(int(v) for v in value)
        return channels if len(channels) == 4 else channels + (default_alpha,)

    raise ValueError(f"无法解析颜色: {value!r}")


def subtitle_options(config=None):
    """
    从完整配置中取出字幕渲染参数（可直接传给 burn_subtitles）。

    参数:
        config (dict): load_config 的结果；None 时使用内置默认值

    返回:
        dict: 含 font_path / font_size / bottom_ratio / max_width_ratio /
              line_spacing / stroke_width / strip_punct / text_color / box_color
    """
    section = merge_config(DEFAULT_CONFIG["subtitle"], (config or {}).get("subtitle", {}))

    font_size = section.get("size")
    font_size_landscape = section.get("size_landscape")
    return {
        "font_path": section.get("font"),
        # 字号：<=1 是「占视频高度的比例」，>1 是像素；这里保留原值，换算在渲染层做
        "font_size": float(font_size) if font_size is not None and font_size != "" else None,
        "font_size_landscape": (
            float(font_size_landscape)
            if font_size_landscape is not None and font_size_landscape != ""
            else None
        ),
        "bottom_ratio": float(section.get("bottom", 0.08)),
        "bottom_ratio_landscape": float(section.get("bottom_landscape", section.get("bottom", 0.08))),
        "max_width_ratio": float(section.get("max_width", 0.9)),
        "line_spacing": float(section.get("line_spacing", 1.25)),
        "stroke_width": float(section.get("stroke_width", 0.055)),
        "strip_punct": bool(section.get("strip_punct", False)),
        "text_color": parse_color(section.get("text_color"), 255),
        "box_color": parse_color(section.get("box_color"), section.get("box_alpha", 150)),
    }

# 「audio.m4a」这类通用文件名不适合当标题，回退时跳过
GENERIC_AUDIO_STEMS = frozenset(
    {
        "audio",
        "audio1",
        "narration",
        "voice",
        "voiceover",
        "bgm",
        "music",
        "track",
        "sound",
        "vocal",
        "音频",
        "旁白",
    }
)


def _stem_or_empty(path):
    """音频文件名（去扩展名）；通用名（audio / narration …）返回空"""
    stem = os.path.splitext(os.path.basename(str(path or "")))[0].strip()
    return "" if stem.lower() in GENERIC_AUDIO_STEMS else stem


def resolve_title(config=None, audio_path=None, fallback=None):
    """
    全片统一的标题文字：片头、`card` 布局、`hero` 布局都从这里取。

    优先级：``title.text`` → ``media.title`` → 文稿文件名（去扩展名）→ ``fallback``
    （一般是工程名）。

    这就是全片的**默认标题**：片头用它，`card` / `hero` 等布局的 ``title`` 缺省时
    也用它——改一处（``title.text``）全片生效，不用每个布局各填一遍。

    参数:
        config (dict): load_config 的结果
        audio_path (str): 旁白音频路径，用来兜底取文件名
        fallback (str): 最后一级兜底

    返回:
        str: 标题文字；全都为空时返回空字符串
    """
    cfg = config or {}
    section = merge_config(DEFAULT_CONFIG["title"], cfg.get("title", {}))
    candidates = [
        section.get("text"),
        (cfg.get("media") or {}).get("title"),
        _stem_or_empty(audio_path),
        fallback,
    ]
    for value in candidates:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def _fade_in_seconds(section):
    """淡入时长：null = 整段（跟随 duration），数字按秒，0 = 直接出现"""
    duration = max(0.0, float(section.get("duration") or 0.0))
    raw = section.get("fade_in")
    if raw is None or raw == "":
        return duration
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return duration


def title_options(config=None, audio_path=None):
    """
    片头标题卡的渲染参数。

    参数:
        config (dict): load_config 的结果
        audio_path (str): 旁白音频路径（标题兜底用文件名）

    返回:
        dict: enabled / text / font_path / font_size / color / background /
              duration / fade_in / max_width_ratio
    """
    cfg = config or {}
    section = merge_config(DEFAULT_CONFIG["title"], cfg.get("title", {}))
    size = section.get("size")
    return {
        "enabled": bool(section.get("enabled", True)),
        "text": resolve_title(cfg, audio_path),
        "font_path": section.get("font"),
        # 与字幕同单位：0~1 是占视频高度的比例，>1 是像素
        "font_size": float(size) if size not in (None, "") else 0.09,
        "color": parse_color(section.get("color"), 255) or (255, 255, 255, 255),
        "background_mode": str(section.get("background_mode") or "frame").strip().lower(),
        "background": parse_color(section.get("background"), 255) or (0, 0, 0, 255),
        "background_dim": max(0.0, min(1.0, float(section.get("background_dim") or 0.0))),
        "background_blur": max(0.0, float(section.get("background_blur") or 0.0)),
        "duration": max(0.0, float(section.get("duration") or 0.0)),
        # null = 整段渐变：入场画面从第一帧到最后一帧一直在变亮，
        # 而不是淡入 0.2s 就定格（用户要的是「整个时间段都平均渐变」）
        "fade_in": _fade_in_seconds(section),
        "fade_out": max(0.0, float(section.get("fade_out") or 0.0)),
        "max_width_ratio": float(section.get("max_width") or 0.86),
    }


def _parse_scalar(raw):
    """把命令行里的值转成 YAML 标量；转不了就当字符串"""
    import yaml  # type: ignore[import-untyped]

    text = str(raw).strip()
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    # yaml 把 ``#FFFFFF`` 当注释、把空串当 None，这两种要按原文字符串处理
    if value is None and text.lower() not in ("null", "~", "none", ""):
        return text
    return value


def parse_overrides(items):
    """
    把 ``["title.duration=0.6", "outro.fade=0.8"]`` 解析成嵌套 dict。

    只允许覆盖 ``DEFAULT_CONFIG`` 里已经存在的键：拼错立刻报错，而不是静默不生效
    （配置文件里的键名是可以自查的，命令行拼错则很难发现）。多级用点号，
    值按 YAML 标量解析（``0.6`` → float、``false`` → bool、``#FFFFFF`` → 字符串）。

    参数:
        items (Sequence[str]): ``KEY=VALUE`` 列表

    返回:
        dict: 可以直接喂给 ``merge_config`` 的嵌套字典

    异常:
        ValueError: 缺少 ``=``、键为空，或层级在默认配置里不存在
    """
    result = {}
    for item in items or []:
        text = str(item or "").strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"--set 需要 KEY=VALUE 形式，收到 `{text}`")
        key, _, raw = text.partition("=")
        path = [part.strip() for part in key.split(".") if part.strip()]
        if not path:
            raise ValueError(f"--set 的键不能为空：`{text}`")

        node = DEFAULT_CONFIG
        cursor = result
        for depth, part in enumerate(path):
            if not isinstance(node, dict) or part not in node:
                available = ", ".join(sorted(node)) if isinstance(node, dict) else "无"
                raise ValueError(
                    f"--set 未知配置项 `{'.'.join(path[: depth + 1])}`（这一层可用: {available}）"
                )
            if depth == len(path) - 1:
                cursor[part] = _parse_scalar(raw)
            else:
                cursor = cursor.setdefault(part, {})
                node = node[part]
    return result


def intro_transition(options=None, intro_seconds=0.0):
    """
    片头 → 正文的交叉淡化时长（秒）。

    xfade 是从「前一段的某个时刻」开始重叠的，所以这个值越大，标题消失得越慢。
    但超过片头时长的 60% 就没时间看清标题了（0.8s 片头配 0.5s 转场，等于刚出现就在淡出），
    因此在这里截断，而不是让调用方各写一遍 ``min``。

    参数:
        options (dict): title_options() 的结果
        intro_seconds (float): 片头时长

    返回:
        float: 交叉淡化秒数；0 表示硬切
    """
    if intro_seconds <= 0:
        return 0.0
    fade = max(0.0, float((options or {}).get("fade_out") or 0.0))
    return min(fade, float(intro_seconds) * 0.6)


def outro_options(config=None):
    """
    片尾参数：画面淡出与音频淡出。

    返回:
        dict or None: {"fade": 画面秒数, "audio_fade": 音频秒数}；关闭或全为 0 时返回 None
    """
    section = merge_config(DEFAULT_CONFIG["outro"], (config or {}).get("outro", {}))
    if not section.get("enabled", True):
        return None
    fade = max(0.0, float(section.get("fade") or 0.0))
    audio = section.get("audio_fade")
    audio_fade = max(0.0, float(audio if audio is not None else fade))
    if fade <= 0 and audio_fade <= 0:
        return None
    return {"fade": fade, "audio_fade": audio_fade}
