"""
ad_guard.py 的单元测试（切片广告过滤）

覆盖：
- match_ad_words：强关键词、弱关键词需成对命中、正常画面文字不误判
- is_text_card：居中多行/单行文字判成文字卡，贴底字幕、宽行、偏心行不误判
- AdScanner：抽帧区间只取实际要用的那段、判定结果写缓存、二次调用不重复识别
- _pick_candidate：跳过广告/文字卡改选次选、全候选都是广告时退回最高分不中断
- _extend_chain：一格时长不够时按得分接续下一镜，跳过广告/文字卡/用过的片段
- _prioritize_options：开头几格把指定影片（videos.id）的切片提到候选最前面
- _prefer_orientation：横版成片优先挑横版切片、竖版成片优先挑竖版切片
"""
import json

import pytest

from genvideo.utils import ad_guard
from genvideo.utils.ad_guard import AdScanner, AdVerdict, is_text_card, match_ad_words
from genvideo.utils.clip_utils import ClipInfo
from genvideo.generate import (
    _extend_chain,
    _pick_candidate,
    _prefer_orientation,
    _prefer_unused_films,
    _prioritize_options,
)


def _clip(clip_id="1-37", start=589.12, end=612.53, video_id=1, size=(1920, 1080)):
    return ClipInfo(
        clip_id=clip_id,
        video_path="/tmp/x.mp4",
        start=start,
        end=end,
        duration=end - start,
        description="女性在说话",
        video_id=video_id,
        video_width=size[0],
        video_height=size[1],
    )


class _FakeScanner:
    """按 clip_id 返回固定判定，记录调用次数"""

    def __init__(self, ad_ids=(), card_ids=(), frames=3):
        self.ad_ids = set(ad_ids)
        self.card_ids = set(card_ids)
        self.frames = frames
        self.calls = []

    def check(self, clip, need=None):
        self.calls.append(clip.clip_id)
        if clip.clip_id in self.ad_ids:
            return AdVerdict(True, ("娱乐城",), self.frames)
        if clip.clip_id in self.card_ids:
            return AdVerdict(False, (), self.frames, True)
        return AdVerdict(False, (), self.frames)


class TestMatchAdWords:
    def test_strong_keyword_hits(self):
        hits = match_ad_words(["澳门新葡京娱乐城", "尊享娱乐体验"])
        assert "娱乐城" in hits and "葡京" in hits

    def test_weak_keywords_need_pair(self):
        assert match_ad_words(["立即下载"]) == ()
        hits = match_ad_words(["立即下载", "免费注册"])
        assert set(hits) == {"立即下载", "免费注册"}

    def test_normal_text_no_hit(self):
        assert match_ad_words(["前一句意味着主体保留修改判断的可能"]) == ()
        assert match_ad_words([]) == ()

    def test_whitespace_and_case_insensitive(self):
        hits = match_ad_words(["立即 下载", "免费\n注册", "DOWNLOAD APP"])
        assert set(hits) == {"立即下载", "免费注册"}


class TestThinFrames:
    def test_keeps_all_when_under_limit(self):
        frames = list(range(5))
        assert ad_guard._thin_frames(frames, 10) == frames
        assert ad_guard._thin_frames(frames, 0) == frames

    def test_thins_evenly(self):
        frames = list(range(100))
        thinned = ad_guard._thin_frames(frames, 4)
        assert len(thinned) == 4
        assert thinned == sorted(thinned) and thinned[0] == 0


class TestTextCard:
    """is_text_card：按 OCR 行的位置判断「画面只有居中文字」"""

    def test_centered_multi_lines_is_card(self):
        """演职员表：多行、都不宽、都靠近中线（坐标来自 百年孤独 片尾帧）"""
        lines = (
            ("PRODUCTORES DE POSTPRODUCCION", 0.499, 0.394, 0.298),
            ("Sebastian Bueno", 0.497, 0.448, 0.122),
            ("Claudia Roca Bravo", 0.500, 0.483, 0.141),
            ("SUPERVISOR DE POSTPRODUCCION", 0.500, 0.549, 0.282),
        )

        assert is_text_card(lines)

    def test_single_centered_line_is_card(self):
        """单行标题卡：短且几乎正中"""
        assert is_text_card((("Здравствуй, господин", 0.575, 0.531, 0.242),))

    def test_bottom_subtitle_is_not_card(self):
        """贴底的台词字幕不算文字卡"""
        assert not is_text_card((("日常台词在画面底部", 0.5, 0.93, 0.5),))

    def test_wide_line_is_not_card(self):
        """铺满版心的宽行是正文，不是文字卡"""
        assert not is_text_card((("一行很长的正文铺满版心", 0.5, 0.5, 0.9),))

    def test_off_center_line_is_not_card(self):
        """右下角台标/水印"""
        assert not is_text_card((("ina", 0.81, 0.07, 0.045),))

    def test_one_stray_line_breaks_multi_line_card(self):
        lines = (("CAST NAME", 0.5, 0.40, 0.20), ("台标", 0.95, 0.50, 0.03))

        assert not is_text_card(lines)

    def test_no_lines_is_not_card(self):
        assert not is_text_card(())


class TestAdScanner:
    def _patch(self, monkeypatch, texts, recorder):
        def fake_frames(clip, max_frames=40, end=None):
            recorder.append(end if end is not None else clip.end)
            return [object() for _ in texts]

        monkeypatch.setattr(ad_guard, "sample_frames", fake_frames)

        def fake_ocr(image):
            text = texts.pop(0) if texts else ""
            # 贴底一行（台词字幕），不会被判成文字卡
            return ((text, 0.5, 0.95, 0.4),) if text else ()

        monkeypatch.setattr(ad_guard, "ocr_lines", fake_ocr)

    def test_detects_ad_and_caches(self, monkeypatch, tmp_path):
        recorder = []
        texts = ["澳门新葡京娱乐城", "尊享娱乐体验"]
        self._patch(monkeypatch, texts, recorder)
        cache_path = tmp_path / ad_guard.AD_CACHE_NAME
        scanner = AdScanner(cache_path=str(cache_path))

        verdict = scanner.check(_clip())
        assert verdict.is_ad and "娱乐城" in verdict.hits
        assert scanner.checked == 1 and scanner.cached == 0
        assert json.loads(cache_path.read_text(encoding="utf-8"))

        again = scanner.check(_clip())
        assert again.is_ad
        assert scanner.checked == 1 and scanner.cached == 1
        assert len(recorder) == 1

    def test_cache_survives_new_scanner(self, monkeypatch, tmp_path):
        recorder = []
        self._patch(monkeypatch, ["前一句意味着主体保留修改判断的可能"], recorder)
        cache_path = str(tmp_path / ad_guard.AD_CACHE_NAME)
        assert AdScanner(cache_path=cache_path).check(_clip()).is_ad is False

        fresh = AdScanner(cache_path=cache_path)
        assert fresh.check(_clip()).is_ad is False
        assert fresh.cached == 1 and fresh.checked == 0

    def test_samples_only_needed_span(self, monkeypatch, tmp_path):
        recorder = []
        self._patch(monkeypatch, [], recorder)
        scanner = AdScanner(cache_path=str(tmp_path / ad_guard.AD_CACHE_NAME))

        scanner.check(_clip(start=100.0, end=200.0), need=20.0)
        assert recorder == [120.0]

        scanner.check(_clip(start=100.0, end=200.0), need=150.0)
        assert recorder[-1] == 200.0

    def test_no_frames_not_cached(self, monkeypatch, tmp_path):
        calls = []
        monkeypatch.setattr(ad_guard, "sample_frames", lambda *a, **k: calls.append(1) or [])
        scanner = AdScanner(cache_path=str(tmp_path / ad_guard.AD_CACHE_NAME))
        verdict = scanner.check(_clip())
        assert verdict.frames == 0 and verdict.is_ad is False
        scanner.check(_clip())
        assert len(calls) == 2

    def test_detects_text_card_and_caches(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ad_guard, "sample_frames", lambda *a, **k: [object() for _ in range(3)])
        monkeypatch.setattr(
            ad_guard, "ocr_lines", lambda image: (("CAST NAME", 0.5, 0.45, 0.2),)
        )
        cache_path = str(tmp_path / ad_guard.AD_CACHE_NAME)

        verdict = AdScanner(cache_path=cache_path).check(_clip())
        assert verdict.is_card and verdict.is_ad is False

        fresh = AdScanner(cache_path=cache_path)
        assert fresh.check(_clip()).is_card
        assert fresh.cached == 1 and fresh.checked == 0

    def test_card_needs_majority_of_frames(self, monkeypatch, tmp_path):
        """偶尔闪一下标题卡的片段不算文字卡"""
        monkeypatch.setattr(ad_guard, "sample_frames", lambda *a, **k: [object() for _ in range(3)])
        flags = [True, False, False]

        def fake_ocr(image):
            if flags.pop(0):
                return (("CAST NAME", 0.5, 0.45, 0.2),)
            return (("台词贴在底部", 0.5, 0.93, 0.5),)

        monkeypatch.setattr(ad_guard, "ocr_lines", fake_ocr)
        verdict = AdScanner(cache_path=str(tmp_path / ad_guard.AD_CACHE_NAME)).check(_clip())

        assert verdict.is_card is False

    def test_cache_write_failure_keeps_running(self, monkeypatch, tmp_path, capsys):
        self._patch(monkeypatch, ["澳门新葡京娱乐城"], [])

        def boom(*args, **kwargs):
            raise OSError("No space left on device")

        monkeypatch.setattr(ad_guard, "_save_cache", boom)
        scanner = AdScanner(cache_path=str(tmp_path / ad_guard.AD_CACHE_NAME))

        verdict = scanner.check(_clip())
        assert verdict.is_ad
        assert "继续生成" in capsys.readouterr().out


class TestPickCandidate:
    def test_skips_ad_and_takes_next(self, capsys):
        ad, good = _clip("1-37"), _clip("2-91", 100.0, 140.0)
        scanner = _FakeScanner(ad_ids={"1-37"})
        (clip, score), skipped, fallback = _pick_candidate(
            [(ad, 0.92), (good, 0.81)], scanner, 0, 3
        )
        assert clip.clip_id == "2-91" and score == 0.81
        assert [c.clip_id for c, _ in skipped] == ["1-37"]
        assert fallback is False
        assert "疑似广告" in capsys.readouterr().out

    def test_skips_text_card_and_takes_next(self, capsys):
        """文字卡（演职员表）和广告一样被跳过，改选后面的干净候选"""
        card, good = _clip("6-275", 3481.0, 3817.0), _clip("6-100", 1000.0, 1040.0)
        (clip, score), skipped, fallback = _pick_candidate(
            [(card, 0.90), (good, 0.51)], _FakeScanner(card_ids={"6-275"}), 0, 3
        )

        assert clip.clip_id == "6-100" and score == 0.51
        assert [c.clip_id for c, _ in skipped] == ["6-275"] and fallback is False
        assert "文字卡" in capsys.readouterr().out

    def test_takes_top_candidate_regardless_of_length(self):
        """第一镜按内容相关度取，不再优先「够长」的候选（长度不够由接续补）"""
        clean_short = _clip("3-1", 0.0, 5.0)
        clean_long = _clip("3-2", 0.0, 20.0)
        (clip, score), _, _ = _pick_candidate(
            [(clean_short, 0.9), (clean_long, 0.8)], _FakeScanner(), 0, 1
        )

        assert clip.clip_id == "3-1" and score == 0.9

    def test_skips_blip_clip_when_longer_available(self):
        """不到 MIN_SHOT_SECONDS 的切片单独成镜会闪帧，有够长的候选就不选它"""
        blip = _clip("5-1", 0.0, 0.4)
        normal = _clip("5-2", 0.0, 8.0)
        (clip, _), _, _ = _pick_candidate([(blip, 0.9), (normal, 0.8)], _FakeScanner(), 0, 1)

        assert clip.clip_id == "5-2"

    def test_avoids_already_used_clip(self):
        used_clip = _clip("2-51", 100.0, 140.0)
        fresh = _clip("4-109", 10.0, 30.0)
        (clip, score), skipped, fallback = _pick_candidate(
            [(used_clip, 0.9), (fresh, 0.8)], _FakeScanner(), 0, 3, used_ids={"2-51"}
        )
        assert clip.clip_id == "4-109" and score == 0.8
        assert skipped == [] and fallback is False

    def test_reuses_when_no_fresh_candidate(self, capsys):
        used_clip = _clip("2-51", 100.0, 140.0)
        (clip, _), _, _ = _pick_candidate(
            [(used_clip, 0.9)], _FakeScanner(), 0, 3, used_ids={"2-51"}
        )
        assert clip.clip_id == "2-51"
        assert "复用 clip 2-51" in capsys.readouterr().out

    def test_unused_short_beats_reused_long(self):
        used_long = _clip("2-51", 100.0, 160.0)
        fresh_short = _clip("4-109", 10.0, 20.0)
        (clip, _), _, _ = _pick_candidate(
            [(used_long, 0.9), (fresh_short, 0.8)], _FakeScanner(), 0, 3,
            used_ids={"2-51"},
        )
        assert clip.clip_id == "4-109"

    def test_all_ads_falls_back_to_top(self, capsys):
        a, b = _clip("4-1"), _clip("4-2")
        (clip, score), skipped, fallback = _pick_candidate(
            [(a, 0.9), (b, 0.8)], _FakeScanner(ad_ids={"4-1", "4-2"}), 0, 1
        )
        assert clip.clip_id == "4-1" and score == 0.9
        assert fallback is True and len(skipped) == 2
        assert "保持生成进度" in capsys.readouterr().out


class TestExtendChain:
    """_extend_chain：一格时长不够时按得分接续下一镜，而不是循环同一段画面"""

    def test_fills_with_next_candidates(self):
        a, b, c = _clip("1-1", 0.0, 8.0), _clip("2-1", 0.0, 8.0), _clip("3-1", 0.0, 8.0)
        shots, skipped = _extend_chain(
            [(a, 0.9), (b, 0.8), (c, 0.7)], 12.0, _FakeScanner(), 0, 3
        )

        assert [s["clip"].clip_id for s in shots] == ["1-1", "2-1"]
        assert sum(s["duration"] for s in shots) == pytest.approx(12.0)
        assert skipped == []

    def test_skips_ad_and_text_card(self):
        ad, card, good = _clip("1-1", 0.0, 10.0), _clip("2-1", 0.0, 10.0), _clip("3-1", 0.0, 10.0)
        shots, skipped = _extend_chain(
            [(ad, 0.9), (card, 0.8), (good, 0.7)],
            6.0,
            _FakeScanner(ad_ids={"1-1"}, card_ids={"2-1"}),
            0,
            1,
        )

        assert [s["clip"].clip_id for s in shots] == ["3-1"]
        assert {clip.clip_id for clip, _ in skipped} == {"1-1", "2-1"}

    def test_prefers_unused_then_reuses_used(self):
        used, fresh = _clip("1-1", 0.0, 6.0), _clip("2-1", 0.0, 6.0)
        shots, _ = _extend_chain(
            [(used, 0.9), (fresh, 0.8)], 9.0, _FakeScanner(), 0, 2, used_ids={"1-1"}
        )

        assert [s["clip"].clip_id for s in shots] == ["2-1", "1-1"]

    def test_stops_when_candidates_run_out(self):
        """候选全用完就停：差额留给调用方并进最后一镜，由 cut_clip 循环补足"""
        only = _clip("1-1", 0.0, 3.0)
        shots, _ = _extend_chain([(only, 0.9)], 10.0, _FakeScanner(), 0, 1)

        assert [s["clip"].clip_id for s in shots] == ["1-1"]
        assert sum(s["duration"] for s in shots) == pytest.approx(3.0)

    def test_short_remainder_is_left_to_caller(self):
        """剩不到一镜的余量不单独切镜（会闪帧），交回调用方并进最后一镜"""
        a = _clip("1-1", 0.0, 10.0)
        shots, _ = _extend_chain([(a, 0.9)], 1.0, _FakeScanner(), 0, 1)

        assert shots == []


class TestPrioritizeOptions:
    """_prioritize_options：开头几格把指定影片（videos.id）的切片提到候选最前面"""

    def test_preferred_video_moves_to_front(self, capsys):
        options = [
            (_clip("9-3", video_id=9), 0.90),
            (_clip("1-0", video_id=1), 0.85),
            (_clip("7-1", video_id=7), 0.50),
            (_clip("7-2", video_id=7), 0.40),
        ]

        result = _prioritize_options(options, [7, 8], 0, 43)

        assert [clip.clip_id for clip, _ in result] == ["7-1", "7-2", "9-3", "1-0"]
        assert "优先影片 7" in capsys.readouterr().out

    def test_second_grid_uses_second_video(self):
        options = [
            (_clip("7-1", video_id=7), 0.90),
            (_clip("8-5", video_id=8), 0.30),
        ]

        result = _prioritize_options(options, [7, 8], 1, 43)

        assert [clip.clip_id for clip, _ in result] == ["8-5", "7-1"]

    def test_grids_after_priority_keep_order(self):
        options = [(_clip("7-1", video_id=7), 0.5), (_clip("9-3", video_id=9), 0.9)]

        assert _prioritize_options(options, [7, 8], 2, 43) == options

    def test_missing_video_falls_back(self, capsys):
        """该影片没有可用切片时原样返回，由正常匹配决定"""
        options = [(_clip("9-3", video_id=9), 0.9), (_clip("1-0", video_id=1), 0.8)]

        assert _prioritize_options(options, [7], 0, 43) == options
        assert "退回正常匹配" in capsys.readouterr().out

    def test_no_priority_configured(self):
        options = [(_clip("9-3", video_id=9), 0.9)]

        assert _prioritize_options(options, (), 0, 43) == options

    def test_pick_candidate_then_prefers_video_clip(self):
        """重排后 _pick_candidate 选中的就是优先影片的切片（得分更低也行）"""
        options = [
            (_clip("9-3", 0.0, 30.0, video_id=9), 0.90),
            (_clip("7-1", 100.0, 140.0, video_id=7), 0.50),
        ]

        reordered = _prioritize_options(options, [7], 0, 2)
        (clip, score), _, _ = _pick_candidate(reordered, _FakeScanner(), 0, 2)

        assert clip.clip_id == "7-1" and score == 0.50


class TestPreferOrientation:
    """_prefer_orientation：横版成片优先挑横版切片、竖版成片优先挑竖版切片"""

    @staticmethod
    def _options(*specs):
        return [(_clip(clip_id=clip_id, size=size), score) for clip_id, size, score in specs]

    def test_landscape_stage_prefers_landscape(self):
        options = self._options(
            ("8-1", (1080, 1920), 0.90),   # 竖版，得分更高
            ("9-3", (1920, 1080), 0.50),   # 横版
        )

        result = _prefer_orientation([options], (1920, 1080))

        assert [clip.clip_id for clip, _ in result[0]] == ["9-3", "8-1"]

    def test_portrait_stage_prefers_portrait(self):
        options = self._options(
            ("9-3", (1920, 1080), 0.90),
            ("8-1", (1080, 1920), 0.50),
        )

        result = _prefer_orientation([options], (1080, 1920))

        assert [clip.clip_id for clip, _ in result[0]] == ["8-1", "9-3"]

    def test_all_same_orientation_keeps_order(self):
        options = self._options(
            ("9-3", (1920, 1080), 0.90),
            ("4-1", (3832, 1384), 0.80),
        )

        assert _prefer_orientation([options], (1920, 1080))[0] == options

    def test_unknown_size_not_moved_out(self):
        """尺寸未知的切片当作同向，留在同向组的得分位置"""
        options = self._options(
            ("8-1", (1080, 1920), 0.90),
            ("1-0", (0, 0), 0.80),
            ("9-3", (1920, 1080), 0.70),
        )

        result = _prefer_orientation([options], (1920, 1080))

        assert [clip.clip_id for clip, _ in result[0]] == ["1-0", "9-3", "8-1"]

    def test_each_grid_reordered_independently(self):
        grid_a = self._options(("8-1", (1080, 1920), 0.90), ("9-3", (1920, 1080), 0.10))
        grid_b = self._options(("7-1", (1920, 1080), 0.90))

        result = _prefer_orientation([grid_a, grid_b], (1920, 1080))

        assert [clip.clip_id for clip, _ in result[0]] == ["9-3", "8-1"]
        assert [clip.clip_id for clip, _ in result[1]] == ["7-1"]
        assert len(result[0]) == 2  # 异向切片不淘汰，只往后排


class TestPreferUnusedFilms:
    """_prefer_unused_films：已经用过的影片让位给没用过的，宁可牺牲相关性"""

    @staticmethod
    def _options(*specs):
        return [(_clip(clip_id=clip_id, video_id=video_id), score)
                for clip_id, video_id, score in specs]

    def test_unused_film_jumps_ahead(self):
        options = self._options(
            ("7-2", 7, 0.90),   # 同一部片，得分高
            ("9-3", 9, 0.40),   # 没出现过的影片，得分低
        )

        reordered = _prefer_unused_films(options, {7})

        assert [clip.clip_id for clip, _ in reordered] == ["9-3", "7-2"]

    def test_no_used_videos_keeps_order(self):
        options = self._options(("7-2", 7, 0.90), ("9-3", 9, 0.40))

        assert _prefer_unused_films(options, set()) == options

    def test_all_films_used_keeps_order(self):
        """所有影片都用过时不淘汰也不乱序，照常按得分挑"""
        options = self._options(("7-2", 7, 0.90), ("7-3", 7, 0.40))

        assert _prefer_unused_films(options, {7, 9}) == options

    def test_keeps_score_order_inside_groups(self):
        options = self._options(
            ("7-2", 7, 0.90),
            ("8-1", 8, 0.80),
            ("9-3", 9, 0.70),
            ("7-4", 7, 0.60),
        )

        reordered = _prefer_unused_films(options, {7})

        assert [clip.clip_id for clip, _ in reordered] == ["8-1", "9-3", "7-2", "7-4"]

    def test_pick_candidate_takes_unused_film(self):
        """重排后 _pick_candidate 选的是未用影片的切片，得分低也要"""
        options = [
            (_clip("7-2", 0.0, 30.0, video_id=7), 0.90),
            (_clip("9-3", 100.0, 140.0, video_id=9), 0.40),
        ]

        reordered = _prefer_unused_films(options, {7})
        (clip, score), _, _ = _pick_candidate(reordered, _FakeScanner(), 0, 2)

        assert clip.clip_id == "9-3" and score == 0.40
