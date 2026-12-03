"""
切片画面预检（广告 / 文字卡）

对最终要进视频的切片抽帧做 OCR，一次识别同时判两件事，供选片环节跳过：

    - sample_frames: 在切片时间段内抽帧（PyAV 只解关键帧，避开 4K 源的全帧解码）
    - ocr_lines: macOS Vision OCR（pyobjc-framework-Vision），带每行的归一化位置
    - AdScanner: 抽帧 → OCR → 判定，判定结果按切片缓存到 json，重复渲染不重复识别

广告命中规则（任一）：
    - 强关键词：博彩专用词（娱乐城 / 百家乐 / 投注 / 彩金 …）出现一个即算
    - 弱关键词：通用推广词（立即下载 / 免费注册 / 扫码 …），同一片段内出现 ≥2 个不同词才算

文字卡（片头/片尾演职员表、章节标题卡）：画面几乎只有居中文字，当背景很违和。
判据见 is_text_card——按 OCR 行的位置判断，比"画面暗、文字占比小"这类像素阈值稳，
普通夜景里的亮点不会被误判成文字。

底部字幕带：同一批 OCR 行还能量出「贴底文字从画面哪个高度开始」，供渲染时裁掉
烧进画面的硬字幕（见 AdVerdict.subtitle_band）。库里的 lower_text_score 只说明
「底部有字」，说不出字占多高；同一部电影里有的镜头有字幕、有的没有，也只能逐镜头测。

只做判定，不做替换：命中后如何改选、要不要裁字幕，由调用方决定
（见 generate._pick_candidate 与 generate._subtitle_trim）。
"""
from __future__ import annotations

import json
import os
import re
import statistics
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from genvideo.utils.clip_utils import ClipInfo

AD_CACHE_NAME = "ad_checks.json"

# 关键词表 / 判定规则版本：改动时递增，让旧缓存失效
#   v3 起抽帧预算随库内事实变化；v4 起缓存里多带底部字幕带高度；
#   v5 起关键帧稀疏的切片改为整段解码补样（旧缓存是单帧结论，必须重算）；
#   v6 起缓存里多带 OCR 文字行数（演职员表这类画面的判据）
KEYWORD_VERSION = "6"

# 单切片最多抽多少帧（关键帧过多时抽稀）
MAX_FRAMES = 40

# 关键帧少于这个数就整段解码补样：一帧既判不了广告，也量不准字幕带
SPARSE_SAMPLES = 4
# 补样时取几帧（时间等距，覆盖整段而不是集中在开头）
SPREAD_TARGET = 6

# 抽帧预算默认值：与 config.yaml 的 media.database.ad_check 同源。
# 库内已判定「干净空镜」的切片（content=b_roll 且文字占比很低）不需要 40 帧去查文字卡，
# 但广告关键词检测照跑——画面文字检测与广告识别是两件事。
DEFAULT_AD_CHECK: Dict[str, Any] = {
    "clean_broll_frames": 8,
    "default_frames": MAX_FRAMES,
    "clean_text_score": 0.04,
}

# 博彩专用词：命中任意一个直接判广告
STRONG_KEYWORDS: Tuple[str, ...] = (
    "博彩", "娱乐城", "赌场", "赌博", "彩票", "投注", "下注", "押注",
    "百家乐", "老虎机", "六合彩", "时时彩", "棋牌", "真人视讯", "电子游艺",
    "返水", "首存", "彩金", "爆分", "洗码", "包赢", "高赔率",
    "葡京", "威尼斯人", "银河娱乐", "太阳城", "免费开户", "注册送",
)

# 通用推广词：同一片段内命中 ≥2 个不同词才判广告
# 注意不要放互为子串的词（如「注册」在「免费注册」里），否则一个词就能凑成两个
WEAK_KEYWORDS: Tuple[str, ...] = (
    "立即下载", "立即访问", "免费注册", "扫码", "充值", "提现",
    "首充", "优惠", "领取", "试玩", "官网", "网址", "下载app", "点击",
    "日赚", "导师", "包赔",
)


# 文字卡（演职员表 / 标题卡）判据：OCR 行都短、都靠近画面中线，且不在底部字幕区
CARD_LINE_MAX_WIDTH = 0.75            # 单行宽度上限（占画面宽），再宽就是正文/字幕
CARD_LINES_CENTER_X = (0.15, 0.85)    # 多行卡：每行中心 x 的范围
CARD_LINES_CENTER_Y = (0.12, 0.86)    # 多行卡：每行中心 y 的范围（底部字幕在 0.9 以下）
CARD_SINGLE_CENTER_X = 0.18           # 单行卡：中心离中线不超过该比例
CARD_SINGLE_CENTER_Y = (0.25, 0.75)

# (文字, 中心 x, 中心 y, 宽度, 高度)：按画面宽高归一化，y 从上往下
OcrLine = Tuple[str, float, float, float, float]

# 底部字幕判定：文字中心落在这条线以下就算「贴底」
SUBTITLE_ZONE_TOP = 0.78
# 命中帧不足这个比例不裁（偶尔闪一行说明不是对白字幕）
SUBTITLE_MIN_SHARE = 0.5
# 裁切上限：再高就切到画面主体了
SUBTITLE_MAX_BAND = 0.25
# 小于这个比例不值得裁（0.02 = 1080p 的 22px）
SUBTITLE_MIN_BAND = 0.02


@dataclass
class AdVerdict:
    """一个切片的画面判定结果"""

    is_ad: bool
    hits: Tuple[str, ...] = ()
    frames: int = 0
    is_card: bool = False
    # 底部字幕带高度占画面高度的比例（0 = 没测到贴底文字）
    subtitle_band: float = 0.0
    # OCR 到的文字行数：演职员表这类「字多但笔画细、像素占比很低」的画面靠它识别
    text_lines: int = 0


def normalize_text(text: str) -> str:
    """OCR 文本归一化：去空白、转小写（中文不受影响，英文关键词按小写匹配）"""
    return re.sub(r"\s+", "", text or "").lower()


def match_ad_words(texts: Iterable[str]) -> Tuple[str, ...]:
    """
    在若干帧的 OCR 文本里找广告关键词。

    参数:
        texts (Iterable[str]): 各帧 OCR 文本

    返回:
        tuple[str, ...]: 命中词；空表示未命中
    """
    merged = normalize_text("\n".join(texts))
    if not merged:
        return ()
    strong = tuple(word for word in STRONG_KEYWORDS if word in merged)
    if strong:
        return strong
    weak = tuple(word for word in WEAK_KEYWORDS if word in merged)
    return weak if len(weak) >= 2 else ()


def is_text_card(lines: Sequence[OcrLine]) -> bool:
    """
    这一帧的 OCR 行是否「只有居中文字」（片头/片尾演职员表、章节标题卡）。

    规则：
      - 行数 ≥2：每行都不宽于 CARD_LINE_MAX_WIDTH，且每行中心都落在画面中部
        （横向 0.15~0.85、纵向 0.12~0.86——贴底的台词字幕在 0.9 以下，会被排除）
      - 行数 =1：文字短且几乎正中（单行标题卡）

    参数:
        lines (Sequence[OcrLine]): ocr_lines 的结果

    返回:
        bool: 是否为文字卡
    """
    if not lines:
        return False
    single = len(lines) == 1
    for _, center_x, center_y, width, _height in lines:
        if width > CARD_LINE_MAX_WIDTH:
            return False
        if not CARD_LINES_CENTER_Y[0] <= center_y <= CARD_LINES_CENTER_Y[1]:
            return False
        if not CARD_LINES_CENTER_X[0] <= center_x <= CARD_LINES_CENTER_X[1]:
            return False
        if single:
            if abs(center_x - 0.5) > CARD_SINGLE_CENTER_X:
                return False
            if not CARD_SINGLE_CENTER_Y[0] <= center_y <= CARD_SINGLE_CENTER_Y[1]:
                return False
    return True


def frame_subtitle_band(lines: Sequence[OcrLine]) -> float:
    """
    这一帧要裁掉多少才盖住贴底文字：贴底行里最靠上的那条，其顶边距画面底部的比例。

    参数:
        lines (Sequence[OcrLine]): ocr_lines 的结果

    返回:
        float: 0~1；0 表示这一帧底部没有文字
    """
    tops = [
        center_y - height / 2
        for _, _center_x, center_y, _width, height in lines
        if center_y >= SUBTITLE_ZONE_TOP
    ]
    if not tops:
        return 0.0
    return min(1.0, max(0.0, 1.0 - min(tops)))


def subtitle_band(bands: Sequence[float]) -> float:
    """
    多帧的字幕带比例 → 该切片的值。

    命中帧不足 SUBTITLE_MIN_SHARE 就当没有：偶尔一帧的贴底字（片名、地点条）不值得
    为整段裁画面；命中够多时取中位数，避免某一帧的误识别（底部招牌）把画面裁穿。

    参数:
        bands (Sequence[float]): 每帧的比例（0 = 该帧没有贴底文字）

    返回:
        float: 0 或 0.02~0.25 之间的比例
    """
    if not bands:
        return 0.0
    hits = [band for band in bands if band > 0]
    if not hits or len(hits) < len(bands) * SUBTITLE_MIN_SHARE:
        return 0.0
    band = statistics.median(hits)
    if band < SUBTITLE_MIN_BAND:
        return 0.0
    return min(band, SUBTITLE_MAX_BAND)


def _thin_frames(frames: list, max_frames: int) -> list:
    """帧数超过上限时按等间隔抽稀"""
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    return [frames[int(index * step)] for index in range(max_frames)]


def _decode_at(video_path: str, moment: float) -> list:
    """解出 moment 之后的第一帧（片段比一个 GOP 还短时兜底用）"""
    import av

    try:
        with av.open(video_path) as container:
            if not container.streams.video:
                return []
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            container.seek(int(moment * 1_000_000), backward=True)
            for frame in container.decode(stream):
                if frame.pts is not None and float(frame.pts * time_base) >= moment:
                    return [frame.to_image()]
    except Exception:
        return []
    return []


def sample_frames(
    clip: ClipInfo,
    max_frames: int = MAX_FRAMES,
    end: Optional[float] = None,
) -> list:
    """
    从源视频的 [clip.start, end) 抽帧：优先只解关键帧，关键帧太稀时整段解码补样。

    广告插播一般自带独立关键帧，按关键帧取样既能覆盖广告，又省掉 4K 源的全帧解码
    （每秒 24~30 帧里只解 1 帧）。但 x265 的长 GOP 会让一个 7 秒镜头只有 1 个关键帧，
    单帧既判不了广告也量不出字幕带（一帧碰巧在字幕间隙就会漏判），所以关键帧少于
    ``SPARSE_SAMPLES`` 时改为整段解码、按时间等距取 ``SPREAD_TARGET`` 帧。

    参数:
        clip (ClipInfo): 切片
        max_frames (int): 单切片最多取多少帧（关键帧过多时抽稀）
        end (float): 取样区间终点；None 表示到 clip.end

    返回:
        list[PIL.Image.Image]: 抽到的帧（源文件读不到时为空）
    """
    stop = clip.end if end is None else min(end, clip.end)
    if stop <= clip.start or max_frames <= 0:
        return []

    frames = _key_frames(clip.video_path, clip.start, stop)
    if len(frames) < SPARSE_SAMPLES:
        spread = _spread_frames(
            clip.video_path, clip.start, stop, min(max_frames, SPREAD_TARGET)
        )
        if spread:
            return spread
    if not frames:
        frames = _decode_at(clip.video_path, clip.start + (stop - clip.start) / 2)
    return _thin_frames(frames, max_frames)


def _key_frames(video_path: str, start: float, stop: float) -> list:
    """只解关键帧（最快的取样方式）"""
    import av

    frames: list = []
    try:
        with av.open(video_path) as container:
            if not container.streams.video:
                return []
            stream = container.streams.video[0]
            stream.codec_context.skip_frame = "NONKEY"
            time_base = float(stream.time_base)
            container.seek(int(start * 1_000_000), backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                moment = float(frame.pts * time_base)
                if moment < start:
                    continue
                if moment >= stop:
                    break
                frames.append(frame.to_image())
    except Exception:
        return []
    return frames


def _spread_frames(video_path: str, start: float, stop: float, count: int) -> list:
    """
    整段解码后按时间等距取 ``count`` 帧（关键帧稀疏时的补样）。

    单遍解码：每帧只在跨过下一个目标时间点时才转成图片，避免 4K 源反复 seek。
    """
    if count <= 0 or stop <= start:
        return []
    import av

    span = stop - start
    targets = [start + span * (index + 0.5) / count for index in range(count)]
    cursor = 0
    picked: list = []
    try:
        with av.open(video_path) as container:
            if not container.streams.video:
                return []
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            container.seek(int(start * 1_000_000), backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                moment = float(frame.pts * time_base)
                if moment < start:
                    continue
                if moment >= stop:
                    break
                while cursor < len(targets) and moment >= targets[cursor]:
                    picked.append(frame.to_image())
                    cursor += 1
    except Exception:
        return picked
    return picked


def ocr_lines(image) -> Tuple[OcrLine, ...]:
    """
    对单帧图片做 OCR（macOS Vision，识别中文 + 英文），返回每行的文字与位置。

    位置按画面宽高归一化，y 从上往下（Vision 的 boundingBox 原点在左下，这里翻过来）。

    参数:
        image (PIL.Image.Image): 待识别帧

    返回:
        tuple[OcrLine, ...]: (文字, 中心 x, 中心 y, 宽度, 高度)

    异常:
        RuntimeError: 未安装 pyobjc-framework-Vision
    """
    try:
        import Vision
        from Foundation import NSURL
    except ImportError as exc:
        raise RuntimeError(
            '切片画面预检需要 macOS Vision OCR，请先安装: pip install "genvideo[ocr]"'
        ) from exc

    handle = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    path = handle.name
    handle.close()
    try:
        image.save(path, "JPEG", quality=92)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        # 快速级别：准确级别（1）在本机对风格化大字输出乱码，快速级别反而读得准
        request.setRecognitionLevel_(0)
        request.setRecognitionLanguages_(["zh-Hans", "en-US"])
        request.setUsesLanguageCorrection_(True)
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
            NSURL.fileURLWithPath_(path), {}
        )
        handler.performRequests_error_([request], None)
        lines = []
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if not candidates.count():
                continue
            box = observation.boundingBox()
            origin, size = box.origin, box.size
            lines.append(
                (
                    candidates[0].string(),
                    float(origin.x + size.width / 2),
                    float(1.0 - (origin.y + size.height / 2)),
                    float(size.width),
                    float(size.height),
                )
            )
        return tuple(lines)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def ocr_frame(image) -> str:
    """对单帧图片做 OCR，返回按行拼接的文本（广告词匹配用）"""
    return "\n".join(line[0] for line in ocr_lines(image))


def _clip_key(clip: ClipInfo, end: float) -> str:
    """缓存 key：关键词版本 + 切片 + 实际取样区间"""
    return f"{KEYWORD_VERSION}|{clip.clip_id}|{clip.start:.2f}-{end:.2f}"


def _load_cache(cache_path: Optional[str]) -> dict:
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache_path: Optional[str], cache: dict) -> None:
    if not cache_path or not cache:
        return
    directory = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(cache, handle, ensure_ascii=False)
    os.replace(tmp_path, cache_path)


class AdScanner:
    """切片广告识别：抽帧 → OCR → 关键词判定，结果缓存复用"""

    def __init__(
        self,
        cache_path: Optional[str] = None,
        max_frames: int = MAX_FRAMES,
        budget_config: Optional[dict] = None,
    ):
        self.cache_path = cache_path
        self.max_frames = max_frames
        self.budget_config = budget_config or DEFAULT_AD_CHECK
        self.checked = 0
        self.cached = 0
        self.frames = 0
        self.saved_frames = 0
        self._save_warned = False
        self._cache = _load_cache(cache_path)

    def _frame_budget(self, clip: ClipInfo) -> int:
        """
        抽帧预算：库里已判定为「干净空镜」的切片少抽几帧。

        判据只用库内事实（content + text_score），不需要额外探测；词汇/文字密集的
        切片保持默认预算，因为广告词就藏在这些文字里。
        """
        default = int(self.budget_config.get("default_frames") or self.max_frames)
        clean = int(self.budget_config.get("clean_broll_frames") or default)
        threshold = float(self.budget_config.get("clean_text_score") or 0.0)
        text_score = clip.text_score or 0.0
        if (clip.content or "") == "b_roll" and text_score < threshold:
            return max(1, min(clean, default))
        return default

    def check(self, clip: ClipInfo, need: Optional[float] = None) -> AdVerdict:
        """
        判定切片是否含广告文字 / 是不是只有居中文字的文字卡 / 底部字幕带多高。

        文字卡判定优先用库内事实（content=title_card 直接算卡；content=b_roll 且
        文字占比很低直接不算卡），省掉无谓的位置判定；**广告关键词检测照常执行**。

        参数:
            clip (ClipInfo): 切片
            need (float): 实际要用的时长（秒）；给定时只检查要进视频的那段，
                避免因片段尾部的广告丢掉可用的长切片

        返回:
            AdVerdict: 判定结果（抽帧数为 0 表示没读到画面，不写缓存）
        """
        end = clip.start + need if need and 0 < need < clip.duration else clip.end
        key = _clip_key(clip, end)
        cached = self._cache.get(key)
        if cached is not None:
            self.cached += 1
            return AdVerdict(
                bool(cached.get("ad")),
                tuple(cached.get("hits") or ()),
                int(cached.get("frames") or 0),
                bool(cached.get("card")),
                float(cached.get("band") or 0.0),
                int(cached.get("lines") or 0),
            )

        budget = self._frame_budget(clip)
        self.saved_frames += max(0, self.max_frames - budget)
        frames = sample_frames(clip, budget, end=end)
        texts = []
        card_frames = 0
        bands: List[float] = []
        most_lines = 0
        # 库内事实能直接下结论时不再逐帧判卡（广告词仍逐帧 OCR）
        known_card = (clip.content or "") == "title_card"
        known_clean = (clip.content or "") == "b_roll" and (
            clip.text_score or 0.0
        ) < float(self.budget_config.get("clean_text_score") or 0.0)
        for frame in frames:
            lines = ocr_lines(frame)
            texts.append("\n".join(line[0] for line in lines))
            if not known_clean and not known_card and is_text_card(lines):
                card_frames += 1
            # 字幕带要逐帧量：库内 lower_text_score 只说「底部有字」，说不出多高
            bands.append(frame_subtitle_band(lines))
            most_lines = max(most_lines, len(lines))
        hits = match_ad_words(texts)
        # 过半画面都是文字卡才算：片段里偶尔闪一下标题卡不影响使用
        is_card = known_card or (bool(frames) and card_frames * 2 >= len(frames))
        band = subtitle_band(bands)
        self.frames += len(frames)
        self.checked += 1
        if frames:
            self._cache[key] = {
                "ad": bool(hits),
                "card": is_card,
                "hits": list(hits),
                "frames": len(frames),
                "band": round(band, 4),
                "lines": most_lines,
            }
            try:
                _save_cache(self.cache_path, self._cache)
            except OSError as exc:
                # 缓存只是省时间，写不进去不能中断生成（如磁盘满）
                if not self._save_warned:
                    print(f"提示: 广告判定缓存写入失败（{exc}），本次不缓存，继续生成")
                    self._save_warned = True
        return AdVerdict(bool(hits), hits, len(frames), is_card, band, most_lines)
