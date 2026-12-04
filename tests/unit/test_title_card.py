"""
片头标题卡的单元测试：排版、字号自适应、字体回退。

只测出图与排版参数，不碰 ffmpeg。
"""

import os

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from genvideo.render.title_card import (
    MAX_TITLE_LINES,
    _frame_background,
    grab_frame,
    render_outro_clip,
    render_title_card,
    render_title_clip,
    save_title_card,
    title_card_layout,
)

PORTRAIT = (1080, 1920)
LANDSCAPE = (1920, 1080)


def _options(text_font=None, size=0.09, max_width=0.86):
    return {
        "font_path": text_font,
        "font_size": size,
        "color": (255, 255, 255, 255),
        "background": (0, 0, 0, 255),
        "max_width_ratio": max_width,
    }


class TestTitleCardLayout:
    def test_empty_text_returns_none(self):
        assert render_title_card("", PORTRAIT, _options()) is None
        assert render_title_card("   ", PORTRAIT, _options()) is None

    def test_long_title_wraps_at_punctuation(self):
        """长标题按标点断成两行，不会切到词中间"""
        lines, _px = title_card_layout("刻奇与幻想，昆德拉与拉康", PORTRAIT, _options())
        assert len(lines) == 2
        assert lines[0].endswith("，")
        assert "".join(lines) == "刻奇与幻想，昆德拉与拉康"

    def test_landscape_short_title_stays_one_line(self):
        lines, _px = title_card_layout("刻奇与幻想", LANDSCAPE, _options())
        assert lines == ["刻奇与幻想"]

    def test_lines_never_exceed_max_width(self):
        text = "这是一个相当长的片头标题用来验证自动缩字号与折行逻辑"
        for size in (PORTRAIT, LANDSCAPE):
            lines, px = title_card_layout(text, size, _options())
            assert len(lines) <= MAX_TITLE_LINES
            font = ImageFont.truetype(_font_path(), px)
            max_width = size[0] * 0.86
            for line in lines:
                assert font.getlength(line) <= max_width + 1

    def test_huge_size_is_capped(self):
        """配置的字号是上限：标题再短也不会超过它"""
        lines, px = title_card_layout("短", PORTRAIT, _options(size=0.05))
        assert len(lines) == 1
        assert px <= int(1920 * 0.05)

    def test_missing_font_falls_back(self):
        """字体名解析不到也要出图，不能抛异常"""
        image = render_title_card("回退测试", PORTRAIT, _options("不存在的字体"))
        assert image is not None
        assert image.size == PORTRAIT

    def test_render_returns_rgb_image(self):
        image = render_title_card("标题", PORTRAIT, _options())
        assert image.mode == "RGB"
        assert image.size == PORTRAIT

    def test_custom_background_color(self):
        options = _options()
        options["background"] = (10, 20, 30, 255)
        image = render_title_card("底色", (200, 200), options)
        assert image.getpixel((2, 2)) == (10, 20, 30)


class TestSaveTitleCard:
    def test_writes_png(self, tmp_path):
        target = tmp_path / "sub" / "title.png"
        path = save_title_card("保存测试", (320, 480), _options(), str(target))
        assert path == str(target)
        assert os.path.isfile(path)

    def test_empty_text_writes_nothing(self, tmp_path):
        target = tmp_path / "title.png"
        assert save_title_card("", (320, 480), _options(), str(target)) is None
        assert not target.exists()


def _font_path():
    from genvideo.utils.subtitle_utils import find_default_font

    path = find_default_font()
    if not path:
        pytest.skip("系统没有可用中文字体")
    return path

class TestFrameBackground:
    """片头底色取正片第一帧（压暗 + 模糊），避免开场黑屏"""

    def test_no_image_returns_none(self):
        assert _frame_background((320, 480), {}) is None

    def test_dim_darkens_uniform_color(self):
        source = Image.new("RGB", (100, 100), (200, 200, 200))
        out = _frame_background(
            (50, 50),
            {"background_image": source, "background_dim": 0.5, "background_blur": 0},
        )
        assert out.size == (50, 50)
        assert out.getpixel((10, 10)) == (100, 100, 100)

    def test_dim_zero_keeps_brightness(self):
        source = Image.new("RGB", (100, 100), (180, 180, 180))
        out = _frame_background(
            (40, 40),
            {"background_image": source, "background_dim": 0.0, "background_blur": 0},
        )
        assert out.getpixel((5, 5)) == (180, 180, 180)

    def test_blur_softens_edges(self):
        source = Image.new("RGB", (100, 100), (0, 0, 0))
        source.paste((255, 255, 255), (50, 0, 100, 100))
        out = _frame_background(
            (100, 100),
            {"background_image": source, "background_dim": 0.0, "background_blur": 12},
        )
        # 原来的硬边界被抹开：紧贴分界线的像素不再是纯黑或纯白
        edge = out.getpixel((50, 50))[0]
        assert 0 < edge < 255

    def test_render_uses_image_background(self):
        """传了背景图就不再是纯黑底"""
        source = Image.new("RGB", (200, 300), (120, 140, 160))
        options = _options()
        options["background_image"] = source
        options["background_dim"] = 0.0
        image = render_title_card("标题", (200, 300), options)
        assert image.getpixel((3, 3)) == (120, 140, 160)

    def test_color_mode_ignores_image(self):
        """background_mode=color 时不传图，走纯色底"""
        options = _options()
        options["background"] = (12, 34, 56, 255)
        image = render_title_card("标题", (200, 300), options)
        assert image.getpixel((3, 3)) == (12, 34, 56)


class TestGrabFrame:
    def test_missing_file_returns_none(self):
        assert grab_frame("/nope/missing.mp4") is None

    def test_extracts_frame_from_video(self, tmp_path):
        import subprocess

        import imageio_ffmpeg

        clip = tmp_path / "clip.mp4"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x3366AA:s=160x90:d=1",
                "-pix_fmt", "yuv420p", str(clip),
            ],
            check=True,
        )
        frame = grab_frame(str(clip))
        assert frame is not None
        assert frame.size == (160, 90)

class TestRenderTitleClip:
    """片头视频：背景整段匀速变亮，标题全程清晰"""

    @staticmethod
    def _options(duration=0.6, fade_out=0.2):
        # 背景要有纹理：纯色图模糊前后没有边缘差异，测不出「对焦」
        background = Image.new("RGB", (240, 400), (60, 60, 60))
        draw = ImageDraw.Draw(background)
        for y in range(0, 400, 4):  # 细密条纹：blur=24 会把它整片抹平
            draw.rectangle([0, y, 240, y + 2], fill=(200, 200, 200))
        return {
            "duration": duration,
            "fade_in": duration,
            "fade_out": fade_out,
            "font_path": None,
            "font_size": 0.09,
            "color": (255, 255, 255, 255),
            "background": (0, 0, 0, 255),
            "background_image": background,
            "background_dim": 0.0,
            "background_blur": 24,  # 起始模糊：对焦渐变的起点
            "max_width_ratio": 0.86,
        }

    def test_empty_text_returns_none(self, tmp_path):
        target = tmp_path / "t.mp4"
        assert render_title_clip("", (240, 400), self._options(), str(target)) is None
        assert not target.exists()

    def test_zero_duration_returns_none(self, tmp_path):
        target = tmp_path / "t.mp4"
        assert render_title_clip("标题", (240, 400), self._options(0.0), str(target)) is None

    def test_background_brightens_over_time(self, tmp_path):
        """整段都在变亮，但首帧就有画面（不是从纯黑起步）"""
        target = tmp_path / "clip.mp4"
        path = render_title_clip(
            "标题", (240, 400), self._options(0.6, 0.2), str(target), fps=20
        )
        assert path == str(target) and target.stat().st_size > 0

        first = grab_frame(str(target), at=0.02)
        last = grab_frame(str(target), at=0.55)
        assert first is not None and last is not None

        def brightness(image):
            gray = image.convert("L")
            return sum(gray.getdata()) / (gray.width * gray.height)

        start, end = brightness(first), brightness(last)
        assert start > 5, "首帧不该是纯黑"
        # 起点常量是 0.45，实测比值约 0.5（标题层会拉高终值）
        assert start > end * 0.4, "首帧亮度不应低于终值的 40%"
        assert end > start, "整段仍在变亮"

    def test_background_focuses_over_time(self, tmp_path):
        """模糊是渐变主轴：首帧模糊、末帧清晰（边缘能量显著上升）"""
        target = tmp_path / "clip.mp4"
        path = render_title_clip(
            "标题", (240, 400), self._options(0.6, 0.2), str(target), fps=20
        )
        assert path == str(target)

        def sharpness(image):
            arr = np.asarray(image.convert("L"), dtype=np.float32)
            arr = arr[int(arr.shape[0] * 0.72):, :]  # 避开居中的标题
            lap = np.abs(
                4 * arr[1:-1, 1:-1] - arr[:-2, 1:-1] - arr[2:, 1:-1]
                - arr[1:-1, :-2] - arr[1:-1, 2:]
            )
            return float(lap.var())

        first = grab_frame(str(target), at=0.0)
        last = grab_frame(str(target), at=0.5)
        assert first is not None and last is not None
        assert sharpness(last) > sharpness(first) * 5

    def test_tail_extends_beyond_duration(self, tmp_path):
        """多渲染 fade_out 秒静止画面，供交叉淡化使用"""
        target = tmp_path / "clip.mp4"
        render_title_clip("标题", (240, 400), self._options(0.4, 0.3), str(target), fps=10)
        # 0.4 + 0.3 = 0.7s；取 0.65s 的帧仍然要拿得到
        assert grab_frame(str(target), at=0.65) is not None

class TestRenderOutroClip:
    """片尾：从清晰渐变到「70% 模糊 + 压暗 25%」，标题逐渐显现（不再收成黑场）"""

    @staticmethod
    def _background():
        image = Image.new("RGB", (240, 400), (60, 60, 60))
        draw = ImageDraw.Draw(image)
        for y in range(0, 400, 4):
            draw.rectangle([0, y, 240, y + 2], fill=(200, 200, 200))
        return image

    def _options(self, duration=0.8, title="标题"):
        return {
            "duration": duration,
            "background_blur": 24,
            "background_dim": 0.25,
            "background_image": self._background(),
            "title": {
                "text": title,
                "font_path": None,
                "font_size": 0.09,
                "color": (255, 255, 255, 255),
                "max_width_ratio": 0.86,
            },
        }

    def test_no_image_returns_none(self, tmp_path):
        target = tmp_path / "o.mp4"
        options = self._options()
        options["background_image"] = None
        assert render_outro_clip((240, 400), options, str(target)) is None
        assert not target.exists()

    def test_zero_duration_returns_none(self, tmp_path):
        target = tmp_path / "o.mp4"
        assert render_outro_clip((240, 400), self._options(0.0), str(target)) is None

    def test_blurs_and_dims_without_going_black(self, tmp_path):
        target = tmp_path / "o.mp4"
        path = render_outro_clip((240, 400), self._options(0.8), str(target), fps=20)
        assert path == str(target)

        def stats(image):
            arr = np.asarray(image.convert("L"), dtype=np.float32)
            lap = np.abs(
                4 * arr[1:-1, 1:-1] - arr[:-2, 1:-1] - arr[2:, 1:-1]
                - arr[1:-1, :-2] - arr[1:-1, 2:]
            )
            return float(arr.mean()), float(lap.var())

        first_lum, first_sharp = stats(grab_frame(str(target), at=0.0))
        last_lum, last_sharp = stats(grab_frame(str(target), at=0.7))
        assert first_sharp > 100, "首帧还应该是清晰的"
        assert last_sharp < first_sharp * 0.5, "片尾应该越来越糊"
        # 终点只压暗 25%，不是全黑：亮度落在首帧的 55%~95% 之间
        assert last_lum > first_lum * 0.55, "片尾不该收成黑场"
        assert last_lum < first_lum * 0.95, "片尾应该比首帧暗"

    def test_title_fades_in(self, tmp_path):
        """标题逐渐显现：首帧没有标题，末帧出现白色标题"""
        target = tmp_path / "o.mp4"
        render_outro_clip((240, 400), self._options(0.8), str(target), fps=20)

        def brightest(image):
            return float(np.asarray(image.convert("L"), dtype=np.float32).max())

        first = grab_frame(str(target), at=0.0)
        last = grab_frame(str(target), at=0.7)
        assert first is not None and last is not None
        assert brightest(first) < 220, "首帧不该有标题"
        assert brightest(last) >= 240, "末帧应该出现白色标题"
