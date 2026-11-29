"""
画面填充方式（cover / contain / fill）的单元测试

覆盖：
- config.parse_fit：取值校验与默认值
- fit_utils.fit_filter：三档 ffmpeg 滤镜串
- video_utils.fit_frame：三档几何结果（裁剪 / 补黑边 / 拉伸）
"""
import numpy as np
import pytest

from genvideo.config import FIT_DESCRIPTIONS, FIT_MODES, parse_fit
from genvideo.utils.fit_utils import fit_filter
from genvideo.utils.video_utils import fit_frame


def _solid(width, height, color=(255, 0, 0)):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class TestParseFit:
    def test_valid_modes(self):
        for mode in FIT_MODES:
            assert parse_fit(mode) == mode
            assert parse_fit(mode.upper()) == mode
            assert FIT_DESCRIPTIONS[mode]

    def test_none_defaults_to_cover(self):
        assert parse_fit(None) == "cover"

    def test_invalid_raises_with_options(self):
        with pytest.raises(ValueError, match="未知的 fit"):
            parse_fit("zoom")


class TestFitFilter:
    def test_cover_crops(self):
        filt = fit_filter(1920, 1080)
        assert "force_original_aspect_ratio=increase" in filt
        assert "crop=1920:1080" in filt

    def test_contain_pads(self):
        filt = fit_filter(1920, 1080, "contain")
        assert "force_original_aspect_ratio=decrease" in filt
        assert "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black" in filt
        assert "crop=" not in filt

    def test_fill_stretches(self):
        assert fit_filter(1920, 1080, "fill") == "scale=1920:1080,setsar=1"

    def test_src_crop_precedes_scale(self):
        """源片自带黑边：先裁掉再缩放，黑边不会被等比放大后留在画面里"""
        filt = fit_filter(1920, 1080, "cover", src_crop=(3840, 1636, 0, 262))
        assert filt.startswith("crop=3840:1636:0:262,")
        assert "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080" in filt

    def test_no_src_crop_keeps_single_scale(self):
        assert fit_filter(1920, 1080, "cover", src_crop=None).startswith("scale=1920:1080:")


class TestFitFrame:
    def test_cover_crops_to_target(self):
        frame = fit_frame(_solid(400, 100), (200, 200), fit="cover")
        assert frame.shape == (200, 200, 3)
        assert tuple(frame[100, 100]) == (255, 0, 0)

    def test_contain_letterboxes(self):
        frame = fit_frame(_solid(400, 100), (200, 200), fit="contain")
        assert frame.shape == (200, 200, 3)
        assert tuple(frame[5, 100]) == (0, 0, 0)      # 上方黑边
        assert tuple(frame[195, 100]) == (0, 0, 0)    # 下方黑边
        assert tuple(frame[100, 100]) == (255, 0, 0)  # 中间是原图

    def test_fill_stretches_without_bars(self):
        frame = fit_frame(_solid(400, 100), (200, 200), fit="fill")
        assert frame.shape == (200, 200, 3)
        assert tuple(frame[5, 5]) == (255, 0, 0)
        assert tuple(frame[195, 195]) == (255, 0, 0)
