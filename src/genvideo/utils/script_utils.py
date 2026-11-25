"""
原文稿（CosyVoice 合成文本）解析

只处理项目内 assets/ 下的素材；项目外素材由 scripts/cp-audio.sh 拷贝进来。

用于按「原文稿段落」决定图片切换时机：
    - parse_paragraphs: 按空行切段落
    - paragraph_switch_points: 段落末尾（且该段字数超过阈值）对应的字幕结束时间
"""
import os
from typing import List, Optional, Sequence

from genvideo.utils.subtitle_utils import SubtitleCue

# 原文稿与音频同名的扩展名（cp-audio.sh 会把原文稿存成 <音频名>.txt）
SCRIPT_EXTS = (".txt", ".md")


def read_text(path: str) -> str:
    """读取文本文件（UTF-8）"""
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def find_script_path(media_path: str) -> Optional[str]:
    """
    查找与音频同名的原文稿（audio.m4a -> audio.txt），用于本地素材目录。

    参数:
        media_path (str): 音频文件路径

    返回:
        str or None: 原文稿路径，未找到时返回 None
    """
    if not media_path:
        return None
    base, _ = os.path.splitext(media_path)
    for ext in SCRIPT_EXTS:
        candidate = base + ext
        if os.path.exists(candidate):
            return candidate
    return None


def parse_paragraphs(text: str) -> List[str]:
    """
    把原文稿按空行切分成段落（段落内部的换行拼回同一段）。

    参数:
        text (str): 原文稿全文

    返回:
        list[str]: 段落列表（已去掉首尾空白，不含空段）
    """
    paragraphs: List[str] = []
    buffer: List[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if line:
            buffer.append(line)
        elif buffer:
            paragraphs.append("".join(buffer))
            buffer = []
    if buffer:
        paragraphs.append("".join(buffer))
    return paragraphs


def paragraph_length(text: str) -> int:
    """
    段落字数：只统计文字与数字，忽略空白、标点、符号。

    参数:
        text (str): 段落文本

    返回:
        int: 有效字数
    """
    return len(normalize_text(text))


def normalize_text(text: str) -> str:
    """归一化文本用于比对：只保留文字与数字（含中文），英文转小写"""
    return "".join(ch for ch in (text or "") if ch.isalnum()).lower()


def paragraph_switch_points(
    paragraphs: Sequence[str],
    cues: Sequence[SubtitleCue],
    min_chars: int = 0,
    silences: Optional[Sequence[tuple]] = None,
    min_pause: float = 0.0,
) -> List[float]:
    """
    计算图片切换时间点：段落末尾，且该段字数 > min_chars。

    做法：把所有字幕文本拼成一条字符流，逐段在流中顺序定位；命中段落的
    最后一个字所在字幕条目的结束时间即为切换时间点。

    参数:
        paragraphs (Sequence[str]): 原文稿段落
        cues (Sequence[SubtitleCue]): 字幕条目（按开始时间升序）
        min_chars (int): 段落字数阈值；字数 <= 该值的段落不切（0 = 每段都切）
        silences (Sequence[tuple]): 静音区间 [(开始时间, 时长)]；配合 min_pause 使用
        min_pause (float): 段末处静音时长须 >= 该值才切（0 = 不校验）

    返回:
        list[float]: 升序、去重后的切换时间点（秒）
    """
    ordered = sorted(cues, key=lambda cue: cue.start)
    if not ordered or not paragraphs:
        return []

    stream_parts: List[str] = []
    cue_ends: List[int] = []  # 每条字幕在字符流中的结束位置（不含）
    cursor = 0
    for cue in ordered:
        piece = normalize_text(cue.text)
        if not piece:
            continue
        cursor += len(piece)
        stream_parts.append(piece)
        cue_ends.append(cursor)

    stream = "".join(stream_parts)
    if not stream:
        return []

    points: List[float] = []
    search_from = 0
    for paragraph in paragraphs:
        target = normalize_text(paragraph)
        if not target or len(target) <= min_chars:
            continue
        index = stream.find(target, search_from)
        if index < 0:
            # 字幕与原文稿不一致（漏字/改写）时跳过该段，不影响其它段
            continue
        end_pos = index + len(target)
        search_from = end_pos

        # 覆盖 end_pos-1 的下标所在条目：cue_ends[i] >= end_pos
        cue_index = _first_end_at_least(cue_ends, end_pos)
        if cue_index >= len(ordered):
            continue
        point = float(ordered[cue_index].end)
        # 段末要落在真正的停顿（气口）上；停顿不够长就跳过该段
        if min_pause > 0 and silences is not None:
            if pause_duration_at(silences, point) < min_pause:
                continue
        if not points or point > points[-1]:
            points.append(point)

    return points


def pause_duration_at(silences: Sequence[tuple], point: float, tolerance: float = 0.3) -> float:
    """
    取 point 附近的静音时长（秒）。

    参数:
        silences (Sequence[tuple]): [(静音开始时间, 时长)]
        point (float): 待判定的时间点（秒）
        tolerance (float): 静音区间与 point 的对齐容差（秒）

    返回:
        float: 附近最长的静音时长；没有则 0.0
    """
    best = 0.0
    for start, duration in silences:
        end = start + duration
        if start - tolerance <= point <= end + tolerance:
            best = max(best, float(duration))
    return best


def _first_end_at_least(cue_ends: Sequence[int], pos: int) -> int:
    """二分查找第一个 cue_ends[i] >= pos 的下标（找不到返回 len）"""
    low, high = 0, len(cue_ends)
    while low < high:
        mid = (low + high) // 2
        if cue_ends[mid] < pos:
            low = mid + 1
        else:
            high = mid
    return low
