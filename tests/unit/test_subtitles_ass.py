"""render/subtitles_ass.py 的单元测试（libass 用的 ASS 字幕构建）"""
import os

import pytest

from genvideo.render import subtitles_ass as ass_mod
from genvideo.utils.subtitle_utils import SubtitleCue


class TestAssColor:
    def test_white_opaque(self):
        # ASS 的 alpha 与 RGBA 相反：不透明 -> 00
        assert ass_mod.ass_color((255, 255, 255, 255)) == "&H00FFFFFF"

    def test_channel_order_is_bgr(self):
        # 红 (255,0,0) 在 ASS 里是 BBGGRR = 0000FF
        assert ass_mod.ass_color((255, 0, 0, 255)) == "&H000000FF"

    def test_alpha_is_inverted(self):
        # 150 alpha -> 255-150 = 105 = 0x69
        assert ass_mod.ass_color((0, 0, 0, 150)) == "&H69000000"


class TestFormatAssTime:
    def test_zero(self):
        assert ass_mod.format_ass_time(0) == "0:00:00.00"

    def test_with_hours(self):
        assert ass_mod.format_ass_time(3661.25) == "1:01:01.25"

    def test_negative_clamped(self):
        assert ass_mod.format_ass_time(-2) == "0:00:00.00"


class TestResolveMetrics:
    @staticmethod
    def _options(**overrides):
        options = dict(
            font_size=40,
            bottom_ratio=0.18,
            max_width_ratio=0.9,
            stroke_width=3,
            text_color=(255, 255, 255, 255),
            box_color=(0, 0, 0, 150),
        )
        options.update(overrides)
        return options

    def test_box_color_uses_border_style_4(self):
        metrics = ass_mod.resolve_metrics((1080, 1920), self._options())
        assert metrics["border_style"] == 4
        assert metrics["shadow"] == 0
        assert metrics["outline"] >= 2
        assert metrics["back_color"] == ass_mod.ass_color((0, 0, 0, 150))
        # 描边必须透明：BorderStyle=4 仍按 Outline 描边，实色会在方框里留一圈深边
        assert metrics["outline_color"] == ass_mod.ass_color((0, 0, 0, 0))

    def test_no_box_falls_back_to_shadow(self):
        metrics = ass_mod.resolve_metrics(
            (1080, 1920), self._options(box_color=(0, 0, 0, 0), stroke_width=4)
        )
        assert metrics["border_style"] == 1
        assert metrics["shadow"] == 4
        assert metrics["outline"] == 0

    def test_margins_follow_canvas_and_ratio(self):
        metrics = ass_mod.resolve_metrics((1080, 1920), self._options())
        assert metrics["margin_v"] == round(1920 * 0.18)
        assert metrics["margin_l"] == round(1080 * 0.05)
        assert metrics["margin_r"] == metrics["margin_l"]

    def test_landscape_overrides_size_and_bottom(self):
        metrics = ass_mod.resolve_metrics(
            (1920, 1080),
            self._options(font_size_landscape=56, bottom_ratio_landscape=0.06),
        )
        assert metrics["fontsize"] == 56
        assert metrics["margin_v"] == round(1080 * 0.06)

    def test_default_font_size_when_missing(self):
        metrics = ass_mod.resolve_metrics((1080, 1920), {"bottom_ratio": 0.1})
        assert metrics["fontsize"] == round(1920 * 0.05)


class TestBuildAss:
    def _options(self):
        return dict(
            font_size=40,
            bottom_ratio=0.18,
            max_width_ratio=0.9,
            stroke_width=3,
            strip_punct=True,
            text_color=(255, 255, 255, 255),
            box_color=(0, 0, 0, 150),
        )

    @staticmethod
    def _dialogue(path):
        with open(path, encoding="utf-8") as handle:
            lines = [line for line in handle.read().splitlines() if line.startswith("Dialogue")]
        return lines[0] if lines else ""

    def test_writes_style_and_dialogue(self, tmp_path):
        path = str(tmp_path / "sub.ass")
        ok = ass_mod.build_ass(
            [SubtitleCue(1.0, 3.5, "第一句字幕")], (1080, 1920), self._options(), path
        )
        assert ok
        content = open(path, encoding="utf-8").read()
        assert "[Script Info]" in content and "[V4+ Styles]" in content
        assert "PlayResX: 1080" in content and "PlayResY: 1920" in content
        assert "Style: Default," in content
        assert "Dialogue: 0,0:00:01.00,0:00:03.50,Default,,0,0,0,,第一句字幕" in content

    def test_strip_punct_removes_comma_and_period(self, tmp_path):
        path = str(tmp_path / "sub.ass")
        ass_mod.build_ass(
            [SubtitleCue(0, 2, "你好。世界，再见")], (1080, 1920), self._options(), path
        )
        dialogue = self._dialogue(path)
        assert "。" not in dialogue and "，" not in dialogue
        assert "你好" in dialogue and "世界" in dialogue

    def test_long_text_is_wrapped(self, tmp_path):
        path = str(tmp_path / "sub.ass")
        text = "昆德拉则从中欧文学传统出发"
        ass_mod.build_ass([SubtitleCue(0, 2, text)], (360, 640), self._options(), path)
        dialogue = self._dialogue(path)
        newline = chr(92) + "N"
        assert newline in dialogue
        # 折行后每行都短于原文，且文本总量不变
        joined = dialogue.split(",,")[-1].replace(newline, "")
        assert joined == text

    def test_empty_cues_returns_false(self, tmp_path):
        path = str(tmp_path / "sub.ass")
        assert ass_mod.build_ass([], (1080, 1920), self._options(), path) is False
        assert not os.path.exists(path)

    def test_blank_text_skipped(self, tmp_path):
        path = str(tmp_path / "sub.ass")
        assert ass_mod.build_ass([SubtitleCue(0, 2, "   ")], (1080, 1920), self._options(), path) is False


class TestResolveFont:
    def test_explicit_font_returns_family_and_dir(self, tmp_path):
        from PIL import ImageFont

        from genvideo.utils.subtitle_utils import find_default_font

        font_path = find_default_font()
        if not font_path:
            pytest.skip("系统没有可用中文字体")
        family, fontsdir = ass_mod.resolve_font({"font_path": font_path})
        assert family == ImageFont.truetype(font_path, 20).getname()[0]
        assert fontsdir == os.path.dirname(os.path.abspath(font_path))

    def test_missing_font_falls_back(self):
        family, fontsdir = ass_mod.resolve_font({"font_path": "/nope/missing.ttf"})
        assert family == "Sans"
        assert fontsdir is None
