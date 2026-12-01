"""
subtitle_utils.py 模块的单元测试

覆盖：
- PyAV 字幕解析（load_subtitles）
- 时间戳格式化与 SRT 序列化
- 同名字幕查找与字体查找
- 字幕图渲染（PIL）
- 字幕叠加（moviepy，使用假模块注入避免依赖）
"""
import os
import sys
import types

import numpy as np
import pytest

from genvideo.utils.subtitle_utils import (
    SubtitleCue,
    _ass_tail,
    _rect_to_text,
    _SubtitleOverlay,
    burn_subtitles,
    cues_to_srt,
    filter_cues,
    find_default_font,
    find_subtitle_path,
    format_timestamp,
    load_subtitles,
    normalize_punctuation,
    render_subtitle_frame,
)

SAMPLE_SRT = """1
00:00:00,500 --> 00:00:02,000
第一条字幕

2
00:00:02,000 --> 00:00:03,500
第二条字幕
"""


def _write(path, content):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


class TestLoadSubtitles:
    """load_subtitles 函数的测试"""

    def test_reads_timing_and_text(self, temp_dir):
        """正确解析起止时间与文本"""
        path = _write(os.path.join(temp_dir, "a.srt"), SAMPLE_SRT)
        cues = load_subtitles(path)

        assert len(cues) == 2
        assert cues[0].text == "第一条字幕"
        assert cues[0].start == pytest.approx(0.5, abs=1e-3)
        assert cues[0].end == pytest.approx(2.0, abs=1e-3)
        assert cues[1].text == "第二条字幕"
        assert cues[1].start == pytest.approx(2.0, abs=1e-3)
        assert cues[1].end == pytest.approx(3.5, abs=1e-3)

    def test_cue_duration(self, temp_dir):
        """duration 属性等于 end - start"""
        path = _write(os.path.join(temp_dir, "a.srt"), SAMPLE_SRT)
        cues = load_subtitles(path)
        assert cues[0].duration == pytest.approx(1.5, abs=1e-3)

    def test_multiline_text_joined(self, temp_dir):
        """多行字幕合并为单行（便于后续折行渲染）"""
        content = "1\n00:00:00,000 --> 00:00:01,000\n第一行\n第二行\n"
        path = _write(os.path.join(temp_dir, "m.srt"), content)
        cues = load_subtitles(path)
        assert len(cues) == 1
        assert cues[0].text == "第一行 第二行"

    def test_sorted_by_start(self, temp_dir):
        """结果按开始时间升序"""
        path = _write(os.path.join(temp_dir, "a.srt"), SAMPLE_SRT)
        cues = load_subtitles(path)
        starts = [cue.start for cue in cues]
        assert starts == sorted(starts)

    def test_missing_file_raises(self):
        """文件不存在时抛 FileNotFoundError"""
        with pytest.raises(FileNotFoundError):
            load_subtitles(os.path.join("not", "exist.srt"))

    def test_empty_file_returns_empty(self, temp_dir):
        """空字幕文件返回空列表而不报错"""
        path = os.path.join(temp_dir, "empty.srt")
        open(path, "w").close()
        assert load_subtitles(path) == []


class _StubRect:
    """模拟 PyAV 的 Subtitle rect（只关心取文本的逻辑）"""

    def __init__(self, dialogue=None, ass=None, text=None, dialogue_raises=False):
        self._dialogue = dialogue
        self._ass = ass
        self._text = text
        self._dialogue_raises = dialogue_raises

    @property
    def dialogue(self):
        if self._dialogue_raises:
            # 复现 PyAV 16.x 对非 ASCII 文本的报错
            raise ValueError("byte must be in range(0, 256)")
        return self._dialogue

    @property
    def ass(self):
        return self._ass

    @property
    def text(self):
        return self._text


class TestAssTail:
    """_ass_tail 函数的测试"""

    def test_srt_style_line(self):
        """简洁形态 0,0,Default,,0,0,0,,文本"""
        assert _ass_tail(b"0,0,Default,,0,0,0,,\xe4\xbd\xa0\xe5\xa5\xbd") == "你好".encode()

    def test_full_ass_line(self):
        """完整 ASS 形态（含时间字段）"""
        line = b"0,0:00:00.00,0:00:02.00,Default,,0,0,0,,\xe4\xbd\xa0\xe5\xa5\xbd"
        assert _ass_tail(line) == "你好".encode()

    def test_preserves_commas_in_text(self):
        """正文里的逗号不会被截断"""
        line = "0,0,Default,,0,0,0,,你好，世界，再见".encode()
        assert _ass_tail(line) == "你好，世界，再见".encode()

    def test_empty_returns_none(self):
        """空值返回 None"""
        assert _ass_tail(None) is None
        assert _ass_tail(b"") is None


class TestRectToText:
    """_rect_to_text 函数的测试"""

    def test_prefers_dialogue(self):
        """优先使用 dialogue"""
        rect = _StubRect(dialogue="第一句".encode(), ass="0,0,Default,,0,0,0,,第二句".encode())
        assert _rect_to_text(rect) == "第一句"

    def test_falls_back_to_ass_when_dialogue_raises(self):
        """dialogue 抛错时回退到 ass（PyAV 16.x 兼容）"""
        rect = _StubRect(
            dialogue_raises=True,
            ass=b"0,0,Default,,0,0,0,,\xe7\xac\xac\xe4\xba\x8c\xe5\x8f\xa5",
        )
        assert _rect_to_text(rect) == "第二句"

    def test_falls_back_to_text(self):
        """没有 dialogue/ass 时用 text"""
        assert _rect_to_text(_StubRect(text="第三句".encode())) == "第三句"

    def test_no_content_returns_empty(self):
        """全部为空时返回空字符串"""
        assert _rect_to_text(_StubRect()) == ""

    def test_normalizes_whitespace_and_ass_break(self):
        """ASS 换行符与空白被归一为单个空格"""
        rect = _StubRect(dialogue=b"a\\Nb \xc2\xa0c")
        assert _rect_to_text(rect) == "a b c"


class TestFormatTimestamp:
    """format_timestamp 函数的测试"""

    @pytest.mark.parametrize(
        "seconds,expected",
        [
            (0, "00:00:00,000"),
            (1.5, "00:00:01,500"),
            (61.25, "00:01:01,250"),
            (3661.234, "01:01:01,234"),
            (-3, "00:00:00,000"),
        ],
    )
    def test_format(self, seconds, expected):
        """按 HH:MM:SS,mmm 格式化，负数归零"""
        assert format_timestamp(seconds) == expected

    def test_custom_separator(self):
        """支持 WebVTT 风格的 '.' 分隔符"""
        assert format_timestamp(1.5, sep=".") == "00:00:01.500"


class TestCuesToSrt:
    """cues_to_srt 函数的测试"""

    def test_round_trip(self, temp_dir):
        """序列化后再解析，内容与时间保持一致"""
        path = _write(os.path.join(temp_dir, "a.srt"), SAMPLE_SRT)
        cues = load_subtitles(path)

        srt_text = cues_to_srt(cues)
        assert srt_text.startswith("1\n00:00:00,500 --> 00:00:02,000\n第一条字幕")

        round_trip = _write(os.path.join(temp_dir, "b.srt"), srt_text)
        reparsed = load_subtitles(round_trip)
        assert [c.text for c in reparsed] == [c.text for c in cues]
        for original, again in zip(cues, reparsed):
            assert again.start == pytest.approx(original.start, abs=1e-3)
            assert again.end == pytest.approx(original.end, abs=1e-3)

    def test_empty_list(self):
        """空列表序列化为空字符串"""
        assert cues_to_srt([]) == ""


class TestFindSubtitlePath:
    """find_subtitle_path 函数的测试"""

    def test_finds_same_name_srt(self, temp_dir):
        """audio.wav -> audio.srt"""
        _write(os.path.join(temp_dir, "audio.srt"), SAMPLE_SRT)
        assert find_subtitle_path(os.path.join(temp_dir, "audio.wav")) == os.path.join(
            temp_dir, "audio.srt"
        )

    def test_returns_none_when_absent(self, temp_dir):
        """无同名字幕时返回 None"""
        assert find_subtitle_path(os.path.join(temp_dir, "audio.wav")) is None

    def test_empty_input(self):
        """空路径返回 None"""
        assert find_subtitle_path("") is None

    def test_prefers_srt(self, temp_dir):
        """同时存在多种格式时优先 srt"""
        _write(os.path.join(temp_dir, "audio.srt"), SAMPLE_SRT)
        _write(os.path.join(temp_dir, "audio.ass"), "[Script Info]")
        assert find_subtitle_path(os.path.join(temp_dir, "audio.wav")).endswith(".srt")


class TestFindDefaultFont:
    """find_default_font 函数的测试"""

    def test_returns_existing_path_or_none(self):
        """返回 None 或一个真实存在的字体文件"""
        font = find_default_font()
        if font is not None:
            assert os.path.exists(font)


class TestRenderSubtitleFrame:
    """render_subtitle_frame 函数的测试"""

    def test_shape_and_dtype(self):
        """输出为 (H, W, 4) 的 uint8 RGBA 数组"""
        frame = render_subtitle_frame("你好世界", (720, 1280))
        assert frame.shape == (1280, 720, 4)
        assert frame.dtype == np.uint8

    def test_text_is_drawn(self):
        """有文本时存在不透明像素"""
        frame = render_subtitle_frame("这是一条字幕", (640, 360))
        assert (frame[..., 3] > 0).sum() > 0

    def test_empty_text_is_transparent(self):
        """空文本返回全透明图"""
        frame = render_subtitle_frame("   ", (320, 240))
        assert (frame[..., 3] > 0).sum() == 0

    def test_long_text_wraps_without_error(self):
        """超长文本自动折行且能画出内容"""
        text = "理解别人的欲望和防御，处理复杂的人际关系，同时保留自己的内部距离" * 2
        frame = render_subtitle_frame(text, (720, 1280))
        assert frame.shape == (1280, 720, 4)
        assert (frame[..., 3] > 0).sum() > 0

    def test_font_size_affects_coverage(self):
        """字号越大，绘制像素越多"""
        text = "字幕大小测试"
        small = render_subtitle_frame(text, (640, 360), font_size=20)
        large = render_subtitle_frame(text, (640, 360), font_size=40)
        assert (large[..., 3] > 0).sum() > (small[..., 3] > 0).sum()

    def test_ratio_font_size_scales_with_canvas(self):
        """同一比例在不同分辨率下占画布高度一致（换分辨率不会变小/变大）"""
        text = "字幕等比缩放"

        def height_ratio(size, ratio):
            frame = render_subtitle_frame(text, size, font_size=ratio, box_color=(0, 0, 0, 0))
            rows = np.where((frame[..., 3] > 0).any(axis=1))[0]
            assert len(rows) > 0
            return (rows[-1] - rows[0] + 1) / size[1]

        small = height_ratio((640, 360), 0.08)
        large = height_ratio((1280, 720), 0.08)
        assert small == pytest.approx(large, rel=0.12)

    def test_pixel_font_size_does_not_scale(self):
        """老写法（像素）保持像素，不随分辨率放大"""
        text = "像素字号"

        def glyph_height(size):
            frame = render_subtitle_frame(text, size, font_size=20, box_color=(0, 0, 0, 0))
            rows = np.where((frame[..., 3] > 0).any(axis=1))[0]
            return rows[-1] - rows[0] + 1

        assert glyph_height((640, 360)) == glyph_height((1280, 720))

    def test_no_box_color(self):
        """底色 alpha 为 0 时不画底色"""
        frame = render_subtitle_frame("字幕", (640, 360), box_color=(0, 0, 0, 0))
        assert (frame[..., 3] > 0).sum() > 0

    def test_strip_punct_still_renders(self):
        """strip_punct=True 时正常渲染且有内容"""
        frame = render_subtitle_frame("你好，世界。", (640, 360), strip_punct=True)
        assert frame.shape == (360, 640, 4)
        assert (frame[..., 3] > 0).sum() > 0


class TestNormalizePunctuation:
    """normalize_punctuation 函数的测试"""

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("你好。", "你好"),                      # 句尾句号删除
            ("你好，", "你好"),                      # 句尾逗号删除
            ("你好，世界", "你好 世界"),             # 句中逗号 -> 空格
            ("你好，世界。", "你好 世界"),           # 句中逗号 + 句尾句号
            ("大家好，我们现在开始。", "大家好 我们现在开始"),
            ("这个公式是什么呢？60比40", "这个公式是什么呢？60比40"),  # 问号保留
            ("你好！", "你好！"),                    # 感叹号保留
            ("a,b.c", "a b c"),                     # 英文逗号句号
            ("好.吧", "好 吧"),
            ("  你好， 世界。 ", "你好 世界"),       # 空白一并归一
            ("", ""),
            ("就到这里", "就到这里"),
        ],
    )
    def test_normalize(self, text, expected):
        """逗号/句号：句尾删除、句中替换为空格；其余标点保留"""
        assert normalize_punctuation(text) == expected

    def test_only_comma_and_period_affected(self):
        """分号/冒号/问号/感叹号一律不动"""
        text = "你好；这个：怎么样？！"
        assert normalize_punctuation(text) == text


class _FakeVideoClip:
    """模拟 moviepy.VideoClip"""

    def __init__(self, frame_function=None, is_mask=False, duration=None, **kwargs):
        self.frame_function = frame_function
        self.is_mask = is_mask
        self.duration = duration
        self.audio = None
        self.size = None

    def with_audio(self, audio):
        self.audio = audio
        return self


class _FakeBaseClip:
    """模拟待叠加字幕的 MoviePy 片段（get_frame 返回同一块缓存，便于验证不被就地改写）"""

    def __init__(self, width=200, height=120, duration=10.0, audio=None):
        self.w = width
        self.h = height
        self.duration = duration
        self.audio = audio
        self.image = np.zeros((height, width, 3), dtype=np.uint8)

    def get_frame(self, t):
        return self.image


@pytest.fixture
def fake_moviepy(monkeypatch):
    """注入假的 moviepy 模块，避免测试依赖真实 MoviePy"""
    module = types.ModuleType("moviepy")
    module.VideoClip = _FakeVideoClip
    monkeypatch.setitem(sys.modules, "moviepy", module)
    return module


class TestFilterCues:
    """filter_cues 函数的测试"""

    def _cues(self):
        return [
            SubtitleCue(0.0, 2.0, "第一句"),
            SubtitleCue(2.0, 4.0, "第二句"),
            SubtitleCue(4.0, 99.0, "跨到片尾"),
            SubtitleCue(100.0, 105.0, "超出时长"),
            SubtitleCue(7.0, 7.0, "零时长"),
        ]

    def test_no_duration_only_drops_zero_length(self):
        """不限制时长时只丢弃零时长字幕"""
        result = filter_cues(self._cues())
        assert [c.text for c in result] == ["第一句", "第二句", "跨到片尾", "超出时长"]

    def test_duration_drops_cues_after_end(self):
        """起点在片尾之后的字幕被丢弃"""
        result = filter_cues(self._cues(), duration=50.0)
        assert [c.text for c in result] == ["第一句", "第二句", "跨到片尾"]

    def test_cue_straddling_end_is_kept(self):
        """起点在片内、结尾超出时长的字幕保留（渲染时会裁剪）"""
        result = filter_cues([SubtitleCue(45.0, 60.0, "跨片尾")], duration=50.0)
        assert len(result) == 1

    def test_cue_at_start_is_kept_even_if_end_exceeds(self):
        """起点在片内就保留（结束时间超出片尾由渲染层裁剪）"""
        assert len(filter_cues([SubtitleCue(0.0, 2.0, "开头")], duration=0.5)) == 1

    def test_all_filtered_out(self):
        """全部超出时长时返回空列表"""
        cues = [SubtitleCue(100.0, 105.0, "晚"), SubtitleCue(200.0, 201.0, "更晚")]
        assert filter_cues(cues, duration=50.0) == []

    def test_empty_input(self):
        """空输入返回空列表"""
        assert filter_cues([]) == []


class TestSubtitleOverlay:
    """_SubtitleOverlay 的按时间定位与缓存"""

    def _overlay(self):
        cues = [SubtitleCue(0.5, 2.0, "第一句"), SubtitleCue(3.0, 5.0, "第二句")]
        return _SubtitleOverlay(cues, (64, 48), {})

    @pytest.mark.parametrize(
        "t,expected",
        [(0.0, None), (0.4, None), (0.5, 0), (1.9, 0), (2.0, None), (3.5, 1), (5.0, None)],
    )
    def test_locate(self, t, expected):
        """按时间正确定位当前字幕（左闭右开）"""
        assert self._overlay().locate(t) == expected

    def test_blank_outside_cues(self):
        """无字幕时返回全透明图层"""
        overlay = self._overlay()
        assert overlay.rgba(0.0).shape == (48, 64, 4)
        assert overlay.rgba(0.0)[..., 3].sum() == 0
        assert overlay.rgba(2.5)[..., 3].sum() == 0

    def test_renders_active_cue(self):
        """命中字幕时图层有不透明像素"""
        overlay = self._overlay()
        assert overlay.rgba(1.0)[..., 3].sum() > 0

    def test_caches_same_cue(self):
        """同一字幕内复用同一张图，跨条后重新渲染"""
        overlay = self._overlay()
        first = overlay.rgba(1.0)
        assert overlay.rgba(1.2) is first
        assert overlay.rgba(3.5) is not first

    def test_frame_at_returns_index(self):
        """frame_at 同时给出当前字幕下标（供包围盒缓存使用）"""
        overlay = self._overlay()
        assert overlay.frame_at(1.0)[1] == 0
        assert overlay.frame_at(3.5)[1] == 1
        assert overlay.frame_at(0.0)[1] is None


class TestBurnSubtitles:
    """burn_subtitles 函数的测试"""

    def test_no_cues_returns_original(self, fake_moviepy):
        """无字幕时原样返回"""
        clip = _FakeBaseClip()
        assert burn_subtitles(clip, []) is clip

    def test_cues_outside_duration_skipped(self, fake_moviepy):
        """完全落在片尾之后的字幕被丢弃"""
        clip = _FakeBaseClip()
        assert burn_subtitles(clip, [SubtitleCue(20.0, 25.0, "太靠后")]) is clip

    def test_zero_length_cue_skipped(self, fake_moviepy):
        """零时长字幕被忽略"""
        clip = _FakeBaseClip()
        assert burn_subtitles(clip, [SubtitleCue(1.0, 1.0, "空")]) is clip

    def test_returns_video_clip_with_duration(self, fake_moviepy):
        """返回带 frame_function 与时长的新片段"""
        result = burn_subtitles(_FakeBaseClip(), [SubtitleCue(0.0, 2.0, "第一句")])
        assert isinstance(result, _FakeVideoClip)
        assert result.duration == pytest.approx(10.0)
        assert callable(result.frame_function)

    def test_audio_preserved(self, fake_moviepy):
        """原片段音频被保留（否则成片会静音）"""
        audio = object()
        clip = _FakeBaseClip(audio=audio)
        assert burn_subtitles(clip, [SubtitleCue(0.0, 2.0, "字幕")]).audio is audio

    def test_no_audio_when_source_has_none(self, fake_moviepy):
        """原片段无音频时不额外添加"""
        assert burn_subtitles(_FakeBaseClip(), [SubtitleCue(0.0, 2.0, "字幕")]).audio is None

    def test_frame_untouched_outside_cues(self, fake_moviepy):
        """无字幕时刻返回原始帧（内容与形状都不变）"""
        clip = _FakeBaseClip()
        result = burn_subtitles(clip, [SubtitleCue(1.0, 2.0, "字幕")])
        frame = result.frame_function(0.0)
        assert frame.shape == (120, 200, 3)
        assert frame.sum() == 0
        assert frame is clip.image  # 零开销路径：直接复用原帧

    def test_frame_blended_inside_cue(self, fake_moviepy):
        """字幕时间内把白字混入帧"""
        clip = _FakeBaseClip()
        result = burn_subtitles(clip, [SubtitleCue(1.0, 2.0, "字幕")])
        frame = result.frame_function(1.5)
        assert frame.shape == (120, 200, 3)
        assert frame.dtype == np.uint8
        assert frame.sum() > 0

    def test_source_frame_not_mutated(self, fake_moviepy):
        """混合时不就地改写源帧（ImageClip 会复用同一块内存）"""
        clip = _FakeBaseClip()
        result = burn_subtitles(clip, [SubtitleCue(1.0, 2.0, "字幕")])
        blended = result.frame_function(1.5)
        assert blended is not clip.image
        assert clip.image.sum() == 0

    def test_render_kwargs_passthrough(self, fake_moviepy):
        """渲染参数透传到渲染函数（字号影响绘制结果）"""
        cues = [SubtitleCue(1.0, 2.0, "字幕")]
        small = burn_subtitles(_FakeBaseClip(width=320, height=240), cues, font_size=10)
        large = burn_subtitles(_FakeBaseClip(width=320, height=240), cues, font_size=30)
        assert (
            large.frame_function(1.5).sum() > small.frame_function(1.5).sum()
        )


class _FixedWidthFont:
    """每个字符等宽的假字体：折行逻辑与系统字体无关，测试才能稳定复现"""

    def __init__(self, char_width=10):
        self.char_width = char_width

    def getlength(self, text):
        return len(text) * self.char_width


class TestWrapText:
    """_wrap_text：按宽度折行，且遵守行首禁则（标点不独自占一行）"""

    FONT = _FixedWidthFont(10)
    WIDTH = 220  # 22 个字

    @staticmethod
    def _ass_wrap():
        from genvideo.render.subtitles_ass import _wrap_text as wrap
        return wrap

    @staticmethod
    def _frame_wrap():
        from genvideo.utils.subtitle_utils import _wrap_text as wrap
        return wrap

    @pytest.mark.parametrize("char", ["！", "？", "，", "。", "、"])
    def test_punctuation_never_starts_a_line(self, char):
        """第 23 个字符是标点时，它挂在第一行末尾，不单独占一行"""
        text = "字" * 22 + char

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            lines = wrap(text, self.FONT, self.WIDTH)
            assert lines == ["字" * 22 + char]

    def test_consecutive_punctuation_stays_together(self):
        """连续标点（？！）一起挂行末，不会被拆到两行"""
        text = "字" * 22 + "？！"

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            assert wrap(text, self.FONT, self.WIDTH) == ["字" * 22 + "？！"]

    def test_normal_break_still_by_width(self):
        """普通字符照常按宽度折行，行首禁则不影响正常断行"""
        text = "字" * 45

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            lines = wrap(text, self.FONT, self.WIDTH)
            assert [len(line) for line in lines] == [22, 22, 1]

    def test_no_line_starts_with_punctuation_in_real_text(self):
        """整句真实文本里每一行的首字符都不是禁则标点"""
        from genvideo.utils.subtitle_utils import NO_LINE_START

        text = "我们需要让理想接受现实检验而不是服从预定理想！这就是关键所在。"

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            lines = wrap(text, self.FONT, self.WIDTH)
            assert all(line[0] not in NO_LINE_START for line in lines)
            assert "".join(lines) == text

    @pytest.mark.parametrize("char", ["「", "“", "（", "《"])
    def test_opening_quote_never_ends_a_line(self, char):
        """行尾禁则：第 22 个字是开引号时，它连同一个字一起挪到下一行"""
        text = "字" * 21 + char + "内容"

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            lines = wrap(text, self.FONT, self.WIDTH)
            assert all(line[-1] not in "「“（《" for line in lines)
            assert lines == ["字" * 21, char + "内容"]

    def test_opening_quote_moved_keeps_text_intact(self):
        """把开引号挪到下一行不会丢字、也不会产生空行"""
        text = "他说" + "字" * 19 + "「“刻奇”这个词"

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            lines = wrap(text, self.FONT, self.WIDTH)
            assert "".join(lines) == text
            assert all(line.strip() for line in lines)
            assert all(line[-1] not in "「“（《" for line in lines)

    def test_both_rules_on_real_text(self):
        """真实长句里既没有行首标点、也没有行尾开引号"""
        from genvideo.utils.subtitle_utils import NO_LINE_END, NO_LINE_START

        text = ("回到“刻奇”与非“刻奇”，我觉得最值得保留的是从「非如此不可」"
                "到「也可不如此」的转变！这才是关键。")

        for wrap in (self._frame_wrap(), self._ass_wrap()):
            lines = wrap(text, self.FONT, self.WIDTH)
            assert all(line[0] not in NO_LINE_START for line in lines)
            assert all(line[-1] not in NO_LINE_END for line in lines)
            assert "".join(lines) == text


class TestFontScaleUnits:
    def test_ratio_uses_canvas_height(self):
        from genvideo.utils.subtitle_utils import resolve_font_size

        assert resolve_font_size(1920, 1080, 0.05) == 54
        assert resolve_font_size(1080, 1920, 0.021) == 40

    def test_pixel_passthrough(self):
        from genvideo.utils.subtitle_utils import resolve_font_size

        assert resolve_font_size(1920, 1080, 40) == 40
        assert resolve_font_size(3840, 2160, 40) == 40

    def test_none_falls_back_to_height_ratio(self):
        from genvideo.utils.subtitle_utils import resolve_font_size

        assert resolve_font_size(1080, 1920, None) == 96
        assert resolve_font_size(1920, 1080, None) == 54

    def test_landscape_value_preferred(self):
        from genvideo.utils.subtitle_utils import resolve_font_size

        assert resolve_font_size(1920, 1080, 0.021, 0.052) == 56
        assert resolve_font_size(1080, 1920, 0.021, 0.052) == 40

    def test_shadow_offset_units(self):
        from genvideo.utils.subtitle_utils import resolve_shadow_offset

        assert resolve_shadow_offset(0.055, 56) == 3
        assert resolve_shadow_offset(3, 56) == 3
        assert resolve_shadow_offset(0, 56) == 0


class TestFontPathResolve:
    """font 配置的三种写法：路径 / 文件名 / 字体名"""

    def _source_font(self):
        from genvideo.utils.subtitle_utils import find_default_font

        source = find_default_font()
        if not source:
            pytest.skip("系统里没有可用字体")
        return source

    def test_family_name_found_in_search_dir(self, tmp_path):
        """文件名和字体名不同时，按 family 名也能找到"""
        import shutil

        from PIL import ImageFont

        from genvideo.utils.subtitle_utils import resolve_font_path

        target = tmp_path / "renamed-file.ttf"
        shutil.copy(self._source_font(), target)
        family = ImageFont.truetype(str(target), 12).getname()[0]
        assert family != "renamed-file"
        assert resolve_font_path(family, search_dirs=[str(tmp_path)]) == str(target)

    def test_file_name_found_in_search_dir(self, tmp_path):
        import shutil

        from genvideo.utils.subtitle_utils import resolve_font_path

        target = tmp_path / "My Demo.ttf"
        shutil.copy(self._source_font(), target)
        assert resolve_font_path("My Demo.ttf", search_dirs=[str(tmp_path)]) == str(target)

    def test_file_name_without_extension_in_search_dir(self, tmp_path):
        import shutil

        from genvideo.utils.subtitle_utils import resolve_font_path

        target = tmp_path / "My Demo.ttf"
        shutil.copy(self._source_font(), target)
        assert resolve_font_path("my demo", search_dirs=[str(tmp_path)]) == str(target)
        assert resolve_font_path("MY DEMO.TTF", search_dirs=[str(tmp_path)]) == str(target)

    def test_absolute_path(self):
        from genvideo.utils.subtitle_utils import resolve_font_path

        source = self._source_font()
        assert resolve_font_path(source) == os.path.abspath(source)

    def test_relative_path(self, tmp_path, monkeypatch):
        import shutil

        from genvideo.utils.subtitle_utils import resolve_font_path

        folder = tmp_path / "assets" / "fonts"
        folder.mkdir(parents=True)
        target = folder / "custom.otf"
        shutil.copy(self._source_font(), target)
        monkeypatch.chdir(tmp_path)
        assert resolve_font_path("assets/fonts/custom.otf") == str(target)

    def test_name_resolution_is_case_insensitive(self):
        """family 名 / 文件名的大小写不影响解析结果"""
        from genvideo.utils.subtitle_utils import resolve_font_face

        base = resolve_font_face("Songti SC")
        if base is None:
            pytest.skip("本机没有 Songti SC")
        for variant in ("songti sc", "SONGTI SC", "SoNgTi sC", "songti.ttc", "SONGTI.TTC"):
            face = resolve_font_face(variant)
            assert face is not None, variant
            assert (face.family, face.index) == (base.family, base.index), variant

    def test_file_name_picks_regular_weight(self):
        """写文件名也要拿常规字重，而不是文件里第 0 个 face（Songti.ttc 第 0 个是 Black）"""
        from genvideo.utils.subtitle_utils import resolve_font_face

        face = resolve_font_face("Songti.ttc")
        if face is None:
            pytest.skip("本机没有 Songti.ttc")
        assert face.family == "Songti SC"
        assert face.style == "Regular"

    def test_empty_value_falls_back_to_default(self):
        from genvideo.utils.subtitle_utils import find_default_font, resolve_font_path

        assert resolve_font_path(None) == find_default_font()
        assert resolve_font_path("") == find_default_font()

    def test_unknown_name_returns_none(self, tmp_path):
        from genvideo.utils.subtitle_utils import resolve_font_path

        assert resolve_font_path("完全没有这个字体", search_dirs=[str(tmp_path)]) is None

    def test_ass_warns_when_font_path_missing(self, capsys):
        """写的是路径却不存在：告警并回退 Sans"""
        from genvideo.render.subtitles_ass import resolve_font

        spec = resolve_font({"font_path": "/nope/missing.ttf"})
        assert (spec.fontname, spec.fontsdir) == ("Sans", None)
        assert "找不到字体" in capsys.readouterr().out

    def test_unknown_font_name_passed_to_libass(self, capsys):
        """纯字体名找不到文件时不回退 Sans：交给系统字体服务（如 macOS 按需下载的字体）"""
        from genvideo.render.subtitles_ass import resolve_font

        spec = resolve_font({"font_path": "Some Unknown Font"})
        assert spec.fontname == "Some Unknown Font"
        assert spec.fontsdir is None
        assert "找不到字体" not in capsys.readouterr().out

    def test_looks_like_path(self):
        from genvideo.utils.subtitle_utils import looks_like_path

        assert looks_like_path("/System/Library/Fonts/Hiragino Sans GB.ttc")
        assert looks_like_path("assets/fonts/x.otf")
        assert looks_like_path("Songti.ttc")
        assert not looks_like_path("Baoli SC")
        assert not looks_like_path("Hiragino Sans GB W6")

    def test_asset_font_dirs_included(self):
        """macOS 按需下载的字体在 AssetsV2 里，必须进搜索目录"""
        import os

        from genvideo.utils.subtitle_utils import _font_dirs

        dirs = _font_dirs()
        asset_dirs = [d for d in dirs if "AssetsV2" in d]
        if not asset_dirs:
            pytest.skip("本机没有 AssetsV2 字体")
        assert all(os.path.isdir(d) for d in asset_dirs)

    def test_asset_only_font_resolves(self):
        """报隶书这类只在 AssetsV2 里的字体也能解析到具体 face"""
        from genvideo.utils.subtitle_utils import resolve_font_face

        face = resolve_font_face("Baoli SC")
        if face is None:
            pytest.skip("本机没有 Baoli SC")
        assert face.family == "Baoli SC"
        assert "AssetsV2" in face.path
