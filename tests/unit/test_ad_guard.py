"""
ad_guard.AdScanner 的单元测试：抽帧预算随库内事实变化，但广告关键词检测照跑。

抽帧 / OCR / 关键词匹配全部用假实现注入，不依赖视频文件与 macOS Vision。
"""
import pytest

from genvideo.utils import ad_guard
from genvideo.utils.ad_guard import AdScanner
from genvideo.utils.clip_utils import ClipInfo


def _clip(content="b_roll", text_score=None, duration=8.0):
    return ClipInfo(
        "1-0",
        "/v.mp4",
        0.0,
        duration,
        duration,
        "画面",
        content=content,
        text_score=text_score,
    )


def _patch(monkeypatch, frames=3, card=False, lines=None):
    """把抽帧 / OCR / 关键词 / 文字卡判定换成可观测的假实现"""
    calls = {}
    payload = (("提示文字", 0.5, 0.5, 0.2, 0.04),) if lines is None else lines

    def fake_sample(clip, max_frames, end=None):
        calls["max_frames"] = max_frames
        return [object()] * frames

    def fake_ocr(image):
        return payload

    monkeypatch.setattr(ad_guard, "sample_frames", fake_sample)
    monkeypatch.setattr(ad_guard, "ocr_lines", fake_ocr)
    monkeypatch.setattr(ad_guard, "is_text_card", lambda lines: card)
    monkeypatch.setattr(ad_guard, "match_ad_words", lambda texts: ("博彩",))
    return calls


class TestFrameBudget:
    def test_clean_broll_uses_small_budget(self, monkeypatch):
        calls = _patch(monkeypatch)
        scanner = AdScanner(cache_path=None, max_frames=40)

        scanner.check(_clip(content="b_roll", text_score=0.01))

        assert calls["max_frames"] == 8
        assert scanner.saved_frames == 32

    def test_text_heavy_clip_keeps_default_budget(self, monkeypatch):
        calls = _patch(monkeypatch)
        scanner = AdScanner(cache_path=None, max_frames=40)

        scanner.check(_clip(content="text_overlay", text_score=0.09))

        assert calls["max_frames"] == 40
        assert scanner.saved_frames == 0

    def test_broll_with_high_text_score_keeps_default(self, monkeypatch):
        """content 标成 b_roll 但文字占比高：仍按默认预算抽帧查广告"""
        calls = _patch(monkeypatch)
        scanner = AdScanner(cache_path=None, max_frames=40)

        scanner.check(_clip(content="b_roll", text_score=0.2))

        assert calls["max_frames"] == 40

    def test_missing_text_score_counts_as_clean_but_budget_capped(self, monkeypatch):
        calls = _patch(monkeypatch)
        scanner = AdScanner(cache_path=None, max_frames=4, budget_config={"clean_broll_frames": 8})

        scanner.check(_clip(content="b_roll", text_score=None))

        assert calls["max_frames"] == 4   # 不超过调用方的 max_frames


class TestVerdicts:
    def test_ad_keywords_still_checked_with_small_budget(self, monkeypatch):
        """减少抽帧不等于放弃广告识别：关键词命中照样判广告"""
        _patch(monkeypatch)
        verdict = AdScanner(cache_path=None, max_frames=40).check(
            _clip(content="b_roll", text_score=0.0)
        )

        assert verdict.is_ad is True
        assert verdict.hits == ("博彩",)

    def test_title_card_from_db_without_ocr_heuristics(self, monkeypatch):
        """库内 content=title_card 直接判卡，不依赖 OCR 行位置"""
        _patch(monkeypatch, card=False)
        verdict = AdScanner(cache_path=None, max_frames=40).check(_clip(content="title_card"))

        assert verdict.is_card is True

    def test_clean_broll_skips_card_verdict(self, monkeypatch):
        _patch(monkeypatch, card=True)   # OCR 行看起来像居中文字，但库内是干净空镜
        verdict = AdScanner(cache_path=None, max_frames=40).check(
            _clip(content="b_roll", text_score=0.0)
        )

        assert verdict.is_card is False

    def test_unknown_content_uses_ocr_heuristics(self, monkeypatch):
        _patch(monkeypatch, card=True)
        verdict = AdScanner(cache_path=None, max_frames=40).check(_clip(content=None))

        assert verdict.is_card is True


class TestSubtitleBand:
    """底部字幕带：用 OCR 行位置量「该裁掉多高」，库里的 lower_text_score 说不出这个"""

    @staticmethod
    def _line(center_y, height=0.04, text="对白"):
        return (text, 0.5, center_y, 0.6, height)

    def test_frame_band_measures_top_edge(self):
        # 贴底字幕：中心 0.92、高 0.04 → 顶边 0.90 → 要裁掉 10%
        assert ad_guard.frame_subtitle_band([self._line(0.92)]) == pytest.approx(0.10)

    def test_frame_without_bottom_text(self):
        assert ad_guard.frame_subtitle_band([self._line(0.5)]) == 0.0

    def test_frame_band_takes_highest_bottom_line(self):
        band = ad_guard.frame_subtitle_band(
            [self._line(0.90), self._line(0.96)]
        )
        assert band == pytest.approx(0.12)   # 0.90 - 0.02 = 0.88 → 裁 12%

    def test_majority_required(self):
        """只有零星一帧有贴底字（片名/地点条），不裁"""
        assert ad_guard.subtitle_band([0.10, 0.0, 0.0, 0.0]) == 0.0

    def test_majority_uses_median(self):
        assert ad_guard.subtitle_band([0.10, 0.12, 0.14, 0.0]) == pytest.approx(0.12)

    def test_capped(self):
        assert ad_guard.subtitle_band([0.4, 0.45, 0.5]) == pytest.approx(
            ad_guard.SUBTITLE_MAX_BAND
        )

    def test_tiny_band_ignored(self):
        assert ad_guard.subtitle_band([0.005, 0.006, 0.007]) == 0.0

    def test_scanner_reports_band(self, monkeypatch):
        _patch(monkeypatch, lines=(self._line(0.92),))
        verdict = AdScanner(cache_path=None, max_frames=40).check(
            _clip(content="b_roll", text_score=0.01)
        )
        assert verdict.subtitle_band == pytest.approx(0.10)

    def test_scanner_keeps_crop_when_no_bottom_text(self, monkeypatch):
        _patch(monkeypatch, lines=(self._line(0.5),))
        verdict = AdScanner(cache_path=None, max_frames=40).check(_clip(content="b_roll"))
        assert verdict.subtitle_band == 0.0


class TestTextLines:
    """演职员表这类「字多但笔画细」的画面：像素占比很低，只能靠 OCR 行数识别"""

    def test_reports_line_count(self, monkeypatch):
        lines = tuple((f"演职员{i}", 0.5, 0.5 + i * 0.01, 0.8, 0.01) for i in range(12))
        _patch(monkeypatch, lines=lines)
        verdict = AdScanner(cache_path=None, max_frames=40).check(
            _clip(content="b_roll", text_score=0.03)
        )
        assert verdict.text_lines == 12

    def test_clean_frame_has_no_lines(self, monkeypatch):
        _patch(monkeypatch, lines=())
        verdict = AdScanner(cache_path=None, max_frames=40).check(_clip(content="b_roll"))
        assert verdict.text_lines == 0

    def test_lines_survive_cache(self, monkeypatch, tmp_path):
        lines = tuple((f"字幕{i}", 0.5, 0.5, 0.8, 0.02) for i in range(9))
        _patch(monkeypatch, lines=lines)
        AdScanner(cache_path=str(tmp_path / "ad.json"), max_frames=40).check(
            _clip(content="b_roll", text_score=0.01)
        )
        again = AdScanner(cache_path=str(tmp_path / "ad.json"), max_frames=40)
        assert again.check(_clip(content="b_roll", text_score=0.01)).text_lines == 9


class TestCache:
    def test_second_check_reuses_cache(self, monkeypatch, tmp_path):
        calls = _patch(monkeypatch)
        scanner = AdScanner(cache_path=str(tmp_path / "ad.json"), max_frames=40)
        scanner.check(_clip(content="b_roll", text_score=0.01))

        again = AdScanner(cache_path=str(tmp_path / "ad.json"), max_frames=40)
        verdict = again.check(_clip(content="b_roll", text_score=0.01))

        assert again.cached == 1
        assert verdict.is_ad is True
        assert "max_frames" in calls

    def test_band_survives_cache(self, monkeypatch, tmp_path):
        _patch(monkeypatch, lines=(("对白", 0.5, 0.92, 0.6, 0.04),))
        AdScanner(cache_path=str(tmp_path / "ad.json"), max_frames=40).check(
            _clip(content="b_roll", text_score=0.01)
        )

        again = AdScanner(cache_path=str(tmp_path / "ad.json"), max_frames=40)
        verdict = again.check(_clip(content="b_roll", text_score=0.01))

        assert again.cached == 1
        assert verdict.subtitle_band == pytest.approx(0.10)
