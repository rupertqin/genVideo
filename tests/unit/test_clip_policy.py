"""
clip_policy.py 的单元测试：意图 → 策略映射、硬过滤 / 连续扣分 / 字卡提权、清空回退。

纯函数，不依赖数据库与模型。
"""
import pytest

from genvideo.utils import clip_policy
from genvideo.utils.clip_utils import ClipInfo


def _clip(clip_id, content="b_roll", text_score=None, duration=8.0):
    return ClipInfo(
        clip_id,
        "/v.mp4",
        0.0,
        duration,
        duration,
        "画面",
        content=content,
        text_score=text_score,
    )


class TestResolve:
    def test_default_mapping(self):
        policy = clip_policy.resolve("cinematic_broll")
        assert policy["mode"] == "hard_filter"
        assert policy["filter"] is True

    def test_unknown_material_falls_back_to_unspecified(self):
        policy = clip_policy.resolve("whatever")
        assert policy["material"] == "unspecified"
        assert policy["mode"] == "keep"
        assert policy["filter"] is False

    def test_config_override(self):
        config = {
            "reference_text_score": 0.1,
            "max_penalty": 0.2,
            "filter_threshold": 0.3,
            "modes": {"hard_filter": {"weight": 1.0, "filter": True}},
            "materials": {"cinematic_broll": "hard_filter"},
        }
        policy = clip_policy.resolve("cinematic_broll", config)
        assert policy["max_penalty"] == pytest.approx(0.2)
        assert policy["threshold"] == pytest.approx(0.3)

    def test_describe_mentions_mode(self):
        text = clip_policy.describe(clip_policy.resolve("poster"))
        assert "优先字卡" in text

    @pytest.mark.parametrize(
        "material,expected",
        [
            ("cinematic_broll", "hard_filter"),
            ("news", "allow"),
            ("poster", "prefer"),
            ("normal", "soft_penalty"),
            ("unspecified", "keep"),
        ],
    )
    def test_user_mapping_table(self, material, expected):
        """用户点名的映射：干净空镜硬过滤 / 新闻允许 / 海报优先 / 普通轻降 / 未明确不干预"""
        assert clip_policy.resolve(material)["mode"] == expected


class TestMaterialsForGrids:
    def test_covers_ranges(self):
        sections = [
            {"from": 1, "to": 2, "material": "cinematic_broll"},
            {"from": 3, "to": 4, "material": "news"},
        ]
        assert clip_policy.materials_for_grids(sections, 4) == [
            "cinematic_broll",
            "cinematic_broll",
            "news",
            "news",
        ]

    def test_uncovered_grids_default(self):
        assert clip_policy.materials_for_grids([], 3) == ["unspecified"] * 3

    def test_invalid_material_normalized(self):
        sections = [{"from": 1, "to": 1, "material": "科幻"}]
        assert clip_policy.materials_for_grids(sections, 1) == ["unspecified"]

    def test_out_of_range_clipped(self):
        sections = [{"from": 2, "to": 99, "material": "normal"}]
        assert clip_policy.materials_for_grids(sections, 3) == [
            "unspecified",
            "normal",
            "normal",
        ]


class TestIsBlocked:
    def test_text_heavy_content_blocked(self):
        policy = clip_policy.resolve("cinematic_broll")
        assert clip_policy.is_blocked(_clip("1", content="text_overlay"), policy)
        assert clip_policy.is_blocked(_clip("2", content="title_card"), policy)

    def test_high_text_score_blocked_even_if_broll(self):
        policy = clip_policy.resolve("cinematic_broll")
        assert clip_policy.is_blocked(_clip("3", text_score=0.2), policy)

    def test_clean_broll_allowed(self):
        policy = clip_policy.resolve("cinematic_broll")
        assert not clip_policy.is_blocked(_clip("4", text_score=0.01), policy)

    def test_keep_and_allow_never_block(self):
        for material in ("unspecified", "news"):
            policy = clip_policy.resolve(material)
            assert not clip_policy.is_blocked(_clip("5", content="text_overlay"), policy)


class TestAdjustOptions:
    def _options(self):
        return [
            (_clip("a", text_score=0.0), 0.90),
            (_clip("b", content="text_overlay", text_score=0.09), 0.88),
            (_clip("c", text_score=0.05), 0.86),
        ]

    def test_hard_filter_drops_text_heavy(self):
        kept, dropped, fallback = clip_policy.adjust_options(
            self._options(), clip_policy.resolve("cinematic_broll")
        )
        assert [clip.clip_id for clip, _ in kept] == ["a", "c"]
        assert dropped == 1
        assert fallback is False

    def test_fallback_when_all_filtered(self):
        """全部候选都是带字画面时回退，不能因策略太严让整格没候选"""
        options = [
            (_clip("x", content="text_overlay"), 0.9),
            (_clip("y", content="title_card"), 0.8),
        ]
        kept, dropped, fallback = clip_policy.adjust_options(
            options, clip_policy.resolve("cinematic_broll")
        )
        assert [clip.clip_id for clip, _ in kept] == ["x", "y"]
        assert dropped == 0
        assert fallback is True

    def test_soft_penalty_is_monotonic_in_text_score(self):
        policy = clip_policy.resolve("normal")
        low = clip_policy.adjust_options([(_clip("l", text_score=0.02), 0.5)], policy)[0][0][1]
        high = clip_policy.adjust_options([(_clip("h", text_score=0.09), 0.5)], policy)[0][0][1]
        assert low > high

    def test_penalty_capped_at_max(self):
        """超过参照值后不再继续扣（避免高文字占比被扣到离谱）"""
        policy = clip_policy.resolve("normal")
        at_ref = clip_policy.adjust_options([(_clip("a", text_score=0.09), 0.5)], policy)[0][0][1]
        way_over = clip_policy.adjust_options([(_clip("b", text_score=0.5), 0.5)], policy)[0][0][1]
        assert at_ref == pytest.approx(way_over)

    def test_poster_prefers_title_card(self):
        options = [
            (_clip("plain", text_score=0.0), 0.80),
            (_clip("card", content="title_card"), 0.75),
        ]
        kept, dropped, _ = clip_policy.adjust_options(
            options, clip_policy.resolve("poster")
        )
        assert [clip.clip_id for clip, _ in kept] == ["card", "plain"]
        assert dropped == 0

    def test_allow_and_keep_do_not_reorder(self):
        for material in ("news", "unspecified"):
            kept, dropped, fallback = clip_policy.adjust_options(
                self._options(), clip_policy.resolve(material)
            )
            assert [clip.clip_id for clip, _ in kept] == ["a", "b", "c"]
            assert dropped == 0 and fallback is False

    def test_empty_options(self):
        assert clip_policy.adjust_options([], clip_policy.resolve("normal")) == ([], 0, False)


class TestTextLinesRule:
    """像素占比拦不住的满屏细字（演职员表），用 OCR 行数兜住"""

    @staticmethod
    def _policy():
        return clip_policy.resolve("cinematic_broll", {})

    def test_many_lines_blocked_even_with_low_coverage(self):
        clip = _clip("1-0", content="b_roll", text_score=0.03)
        assert clip_policy.is_blocked(clip, self._policy(), text_lines=12) is True

    def test_few_lines_allowed(self):
        clip = _clip("1-0", content="b_roll", text_score=0.03)
        assert clip_policy.is_blocked(clip, self._policy(), text_lines=1) is False

    def test_no_verdict_keeps_old_behaviour(self):
        clip = _clip("1-0", content="b_roll", text_score=0.03)
        assert clip_policy.is_blocked(clip, self._policy()) is False

    def test_adjust_options_uses_line_map(self):
        options = [
            (_clip("1-0", content="b_roll", text_score=0.03), 0.9),
            (_clip("1-1", content="b_roll", text_score=0.02), 0.8),
        ]
        kept, dropped, _ = clip_policy.adjust_options(
            options, self._policy(), {"1-0": 20}
        )
        assert dropped == 1
        assert [clip.clip_id for clip, _ in kept] == ["1-1"]
