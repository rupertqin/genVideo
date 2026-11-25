"""
script_utils.py 模块的单元测试（原文稿段落切图时机）
"""
import pytest

from genvideo.utils.script_utils import (
    find_script_path,
    paragraph_length,
    paragraph_switch_points,
    parse_paragraphs,
    pause_duration_at,
    read_text,
)
from genvideo.utils.subtitle_utils import SubtitleCue


class TestParseParagraphs:
    """parse_paragraphs：按空行切段落"""

    def test_blank_line_separates(self):
        """空行分段，段落内部换行拼回一段"""
        text = "第一段第一行\n第一段第二行\n\n第二段\n\n\n第三段\n"
        assert parse_paragraphs(text) == ["第一段第一行第一段第二行", "第二段", "第三段"]

    def test_empty_text(self):
        """空文本返回空列表"""
        assert parse_paragraphs("") == []
        assert parse_paragraphs("   \n\n  ") == []

    def test_single_paragraph(self):
        """没有空行时整篇是一段"""
        assert parse_paragraphs("只有一段文字\n没有空行\n") == ["只有一段文字没有空行"]


class TestParagraphLength:
    """paragraph_length：只数文字与数字"""

    def test_ignores_spaces_and_punctuation(self):
        """空白、标点、符号不计入字数"""
        assert paragraph_length("你好，世界！ abc 123") == 10  # 你好世界abc123

    def test_empty(self):
        """空段落字数 0"""
        assert paragraph_length("，。！ \n") == 0


class TestParagraphSwitchPoints:
    """paragraph_switch_points：段落末尾 + 字数阈值"""

    @staticmethod
    def _cues():
        # 三个段落，分别落在 3 条字幕里
        return [
            SubtitleCue(0.0, 2.0, "第一段的文字内容比较长"),
            SubtitleCue(2.0, 4.0, "第二段短"),
            SubtitleCue(4.0, 6.0, "第三段的文字内容也很长"),
        ]

    def test_cut_at_paragraph_ends(self):
        """阈值 0 时每段末尾都切，时间点取该段最后一个字所在字幕的结束时间"""
        paragraphs = ["第一段的文字内容比较长。", "第二段短。", "第三段的文字内容也很长。"]
        points = paragraph_switch_points(paragraphs, self._cues(), min_chars=0)
        assert points == [2.0, 4.0, 6.0]

    def test_min_chars_filters_short_paragraph(self):
        """字数不足阈值的段落不切"""
        paragraphs = ["第一段的文字内容比较长。", "第二段短。", "第三段的文字内容也很长。"]
        points = paragraph_switch_points(paragraphs, self._cues(), min_chars=5)
        assert points == [2.0, 6.0]

    def test_paragraph_spanning_multiple_cues(self):
        """段落跨多条字幕时取最后一条的结束时间"""
        cues = [
            SubtitleCue(0.0, 1.0, "前半句文字"),
            SubtitleCue(1.0, 2.5, "后半句文字"),
        ]
        paragraphs = ["前半句文字后半句文字。"]
        assert paragraph_switch_points(paragraphs, cues, min_chars=0) == [2.5]

    def test_unmatched_paragraph_skipped(self):
        """字幕里找不到的段落跳过，不影响后面的段落"""
        paragraphs = ["这句话字幕里没有。", "第一段的文字内容比较长。"]
        points = paragraph_switch_points(paragraphs, self._cues(), min_chars=0)
        assert points == [2.0]

    def test_no_cues_or_no_paragraphs(self):
        """没有字幕或没有段落时返回空列表"""
        assert paragraph_switch_points(["一段"], [], min_chars=0) == []
        assert paragraph_switch_points([], self._cues(), min_chars=0) == []


class TestPauseDurationAt:
    """pause_duration_at：取时间点附近的静音时长"""

    def test_point_inside_silence(self):
        """点落在静音区间内，返回该静音时长"""
        assert pause_duration_at([(1.8, 0.6)], 2.0) == pytest.approx(0.6)

    def test_point_at_boundary_tolerance(self):
        """点与静音区间相距在容差内也算命中"""
        assert pause_duration_at([(1.8, 0.6)], 2.5) == pytest.approx(0.6)

    def test_point_far_away(self):
        """距离超出容差时返回 0"""
        assert pause_duration_at([(1.8, 0.6)], 3.0) == 0.0

    def test_takes_longest_nearby(self):
        """多条静音都命中附近时取最长的一条"""
        assert pause_duration_at([(1.9, 0.2), (1.6, 0.9)], 2.0) == pytest.approx(0.9)


class TestParagraphEndPauseRequirement:
    """paragraph 模式：段末停顿须 >= min_pause"""

    @staticmethod
    def _cues():
        return [
            SubtitleCue(0.0, 2.0, "第一段的文字内容比较长"),
            SubtitleCue(2.0, 4.0, "第二段短"),
            SubtitleCue(4.0, 6.0, "第三段的文字内容也很长"),
        ]

    def _paragraphs(self):
        return ["第一段的文字内容比较长。", "第二段短。", "第三段的文字内容也很长。"]

    def test_requires_long_enough_pause(self):
        """段末停顿不够长的段被跳过"""
        silences = [(1.8, 0.6), (3.9, 0.1), (5.7, 1.0)]
        points = paragraph_switch_points(
            self._paragraphs(), self._cues(), min_chars=0,
            silences=silences, min_pause=0.5,
        )
        assert points == [2.0, 6.0]

    def test_zero_min_pause_ignores_silences(self):
        """min_pause=0 时不校验停顿（保持原行为）"""
        points = paragraph_switch_points(
            self._paragraphs(), self._cues(), min_chars=0,
            silences=[], min_pause=0,
        )
        assert points == [2.0, 4.0, 6.0]

    def test_no_silence_data_skips_all(self):
        """min_pause>0 但没给静音数据时，不产生切换点（宁可不切也不切在说话中间）"""
        points = paragraph_switch_points(
            self._paragraphs(), self._cues(), min_chars=0,
            silences=[], min_pause=0.5,
        )
        assert points == []


class TestFindScriptPath:
    """find_script_path：音频旁的原文稿"""

    def test_finds_same_stem_txt(self, tmp_path):
        """audio.m4a 旁边有 audio.txt"""
        audio = tmp_path / "audio.m4a"
        audio.write_bytes(b"")
        (tmp_path / "audio.txt").write_text("原文稿", encoding="utf-8")

        assert find_script_path(str(audio)) == str(tmp_path / "audio.txt")

    def test_returns_none_when_missing(self, tmp_path):
        """没有同名文本时返回 None"""
        audio = tmp_path / "audio.m4a"
        audio.write_bytes(b"")

        assert find_script_path(str(audio)) is None
        assert find_script_path("") is None


class TestReadText:
    """read_text：UTF-8 读取"""

    def test_reads_utf8(self, tmp_path):
        """中文内容正常读出"""
        path = tmp_path / "speech.txt"
        path.write_text("中文原文稿\n", encoding="utf-8")

        assert read_text(str(path)) == "中文原文稿\n"
