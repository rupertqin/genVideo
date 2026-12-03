"""
大模型选片（策略层 + 重排层）的单元测试：不联网，模型回复用假实现注入。
"""
import json

import pytest

from genvideo.audio.llm import LLMConfig
from genvideo import clip_director
from genvideo.clip_director import (
    apply_pick,
    clip_facts,
    describe_for_prompt,
    direct_texts,
    library_profile,
    rerank_candidates,
)
from genvideo.utils.clip_utils import ClipInfo, TagDetail


def _clip(clip_id, description="画面", duration=8.0, film="影片A"):
    return ClipInfo(
        clip_id=clip_id,
        video_path=f"/tmp/{film}.mp4",
        start=0.0,
        end=duration,
        duration=duration,
        description=description,
        video_name=film,
    )


def _config():
    return LLMConfig(base_url="https://example/v1", model="fake", api_key_env="FAKE_KEY")


def _reply(payload):
    return "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"


# ---------------------------------------------------------------------------
# 策略层
# ---------------------------------------------------------------------------

class TestDirectTexts:
    def test_intent_appended_to_grid_texts(self):
        texts = ["开头讲人物", "中段讲理论", "结尾总结"]
        reply = _reply(
            {
                "design": "整体冷色调实拍",
                "sections": [
                    {"from": 1, "to": 2, "intent": "人物环境空镜", "avoid": ["文字图表"]},
                    {"from": 3, "to": 3, "intent": "抽象几何", "avoid": []},
                ],
            }
        )
        new_texts, sections, design = direct_texts(texts, "完整文稿", _config(), chat_fn=lambda *a: reply)

        assert design == "整体冷色调实拍"
        assert len(sections) == 2
        assert new_texts[0].startswith("开头讲人物")
        assert "画面意图: 人物环境空镜" in new_texts[0]
        assert "避免: 文字图表" in new_texts[1]
        assert "画面意图: 抽象几何" in new_texts[2]
        assert "避免" not in new_texts[2]

    def test_invalid_sections_dropped(self):
        texts = ["一", "二", "三"]
        reply = _reply(
            {
                "sections": [
                    {"from": 1, "to": 99, "intent": "越界"},      # 越界
                    {"from": 3, "to": 2, "intent": "倒序"},        # 倒序
                    {"from": 1, "to": 1},                          # 缺 intent
                    {"from": 2, "to": 2, "intent": "有效"},
                ]
            }
        )
        new_texts, sections, _ = direct_texts(texts, "文稿", _config(), chat_fn=lambda *a: reply)
        assert [section["intent"] for section in sections] == ["有效"]
        assert new_texts[0] == "一"
        assert "画面意图: 有效" in new_texts[1]

    def test_no_script_skips_model(self):
        def boom(*_args, **_kwargs):
            raise AssertionError("没有文稿时不该请求模型")

        texts = ["一", "二"]
        new_texts, sections, design = direct_texts(texts, "  ", _config(), chat_fn=boom)
        assert new_texts == texts
        assert sections == []
        assert design == ""

    def test_broken_json_falls_back(self):
        texts = ["一"]
        new_texts, sections, _ = direct_texts(
            texts, "文稿", _config(), chat_fn=lambda *a: "模型胡言乱语"
        )
        assert new_texts == texts
        assert sections == []


# ---------------------------------------------------------------------------
# 重排层
# ---------------------------------------------------------------------------

class TestOverlapReport:
    """相邻格候选池重合度：重合高说明两格拿到同一批素材，问题在召回不在选择"""

    @staticmethod
    def _candidates(ids_per_grid):
        return [[(_clip(cid), 0.9) for cid in ids] for ids in ids_per_grid]

    def test_identical_pools_score_one(self):
        from genvideo.generate import _overlap_report

        same = ["a", "b", "c"]
        mean, top, heavy, n = _overlap_report(self._candidates([same, same]), window=3)
        assert mean == 1.0 and top == 1.0 and heavy == 1 and n == 2

    def test_disjoint_pools_score_zero(self):
        from genvideo.generate import _overlap_report

        mean, top, heavy, _ = _overlap_report(
            self._candidates([["a", "b"], ["c", "d"]]), window=2
        )
        assert mean == 0.0 and top == 0.0 and heavy == 0

    def test_partial_overlap(self):
        from genvideo.generate import _overlap_report

        mean, _top, _heavy, _ = _overlap_report(
            self._candidates([["a", "b", "c"], ["b", "c", "d"]]), window=3
        )
        assert mean == pytest.approx(0.5)   # {b,c} / {a,b,c,d}

    def test_single_grid_is_safe(self):
        from genvideo.generate import _overlap_report

        mean, top, heavy, n = _overlap_report(self._candidates([["a"]]), window=1)
        assert (mean, top, heavy, n) == (0.0, 0.0, 0, 1)


class TestDiversifyWindows:
    """相邻格候选去重：只改顺序不改集合，重合度必须下降"""

    @staticmethod
    def _candidates():
        from genvideo.utils.clip_utils import ClipInfo

        def clip(cid):
            return ClipInfo(cid, "/v.mp4", 0.0, 5.0, 5.0, "描述")

        shared = [f"s{i}" for i in range(8)]
        first = [(clip(cid), 0.9 - i * 0.01) for i, cid in enumerate(shared)]
        second = [(clip(cid), 0.9 - i * 0.01) for i, cid in enumerate(shared)]
        second += [(clip(f"u{i}"), 0.7 - i * 0.01) for i in range(10)]
        return [first, second]

    def test_overlap_drops(self):
        from genvideo.generate import _diversify_windows, _overlap_report

        candidates = self._candidates()
        before, _, _, _ = _overlap_report(candidates, window=8)
        diversified, moved, _ranks = _diversify_windows(candidates, window=8, pool=30)
        after, _, _, _ = _overlap_report(diversified, window=8)
        assert before == 1.0
        assert after < before
        assert moved > 0

    def test_no_candidate_is_dropped(self):
        from genvideo.generate import _diversify_windows

        candidates = self._candidates()
        diversified, _, _ranks = _diversify_windows(candidates, window=8, pool=30)
        assert [len(options) for options in diversified] == [len(o) for o in candidates]
        ids_before = {clip.clip_id for clip, _ in candidates[1]}
        ids_after = {clip.clip_id for clip, _ in diversified[1]}
        assert ids_before == ids_after

    def test_same_topic_pair_not_deduplicated(self):
        """相邻两格是同一句话时，强行去重等于给同个意思配两个不相干的画面"""
        from genvideo.generate import _diversify_windows

        candidates = self._candidates()
        texts = ["实事求是与刻奇：两种相反的认识机制", "实事求是与刻奇：两种相反的认识机制"]
        diversified, moved, _ranks = _diversify_windows(
            candidates, window=8, pool=30, texts=texts
        )
        assert moved == 0
        assert [c.clip_id for c, _ in diversified[1][:8]] == [
            c.clip_id for c, _ in candidates[1][:8]
        ]

    def test_different_topic_pair_deduplicated(self):
        from genvideo.generate import _diversify_windows

        candidates = self._candidates()
        texts = ["拉康的想象界与象征界", "田忌赛马与博弈策略"]
        diversified, moved, _ranks = _diversify_windows(
            candidates, window=8, pool=30, texts=texts
        )
        assert moved > 0

    def test_first_grid_untouched(self):
        from genvideo.generate import _diversify_windows

        candidates = self._candidates()
        diversified, moved, _ranks = _diversify_windows(candidates, window=8, pool=30)
        assert [c.clip_id for c, _ in diversified[0]] == [c.clip_id for c, _ in candidates[0]]
        assert moved > 0


class TestPlanBlocks:
    """一次选得下就一次选完；装不下才缩窗口，缩到最小仍不行才分批"""

    @staticmethod
    def _data(count, per_cell=3):
        texts = [f"第 {i} 段旁白" * 5 for i in range(count)]
        candidates = [
            [(_clip(f"{i}-{j}"), 0.9 - j * 0.01) for j in range(per_cell)]
            for i in range(count)
        ]
        return texts, candidates

    def test_explicit_batch_kept(self):
        texts, candidates = self._data(20)
        blocks = clip_director._plan_blocks(texts, candidates, 20, 8, 8, {})
        assert [len(block) for block, _ in blocks] == [8, 8, 4]
        assert all(window == 8 for _, window in blocks)

    def test_small_input_is_one_call(self, monkeypatch):
        monkeypatch.setattr(clip_director, "INPUT_TOKEN_BUDGET", 10 ** 9)
        texts, candidates = self._data(20)
        blocks = clip_director._plan_blocks(texts, candidates, 20, 8, 0, {})
        assert len(blocks) == 1
        assert blocks[0][1] == 8          # 装得下就不缩
        assert blocks[0][0] == list(range(20))

    def test_budget_never_shrinks_window(self, monkeypatch):
        """装不下也不缩每格候选：实测 8 → 5 会让顶1 掉 0.15~0.25 分"""
        texts, candidates = self._data(20, per_cell=8)
        tight = clip_director._rerank_body(texts, candidates, list(range(20)), 4, {})
        monkeypatch.setattr(
            clip_director, "INPUT_TOKEN_BUDGET",
            clip_director._estimate_tokens(len(tight) + 10),
        )
        blocks = clip_director._plan_blocks(texts, candidates, 20, 8, 0, {})
        assert len(blocks) > 1
        assert all(window == 8 for _, window in blocks)

    def test_unsplittable_still_keeps_window(self, monkeypatch):
        texts, candidates = self._data(20, per_cell=8)
        monkeypatch.setattr(clip_director, "INPUT_TOKEN_BUDGET", 1)
        blocks = clip_director._plan_blocks(texts, candidates, 20, 8, 0, {})
        assert len(blocks) == 20          # 一批一格，但仍然给满 8 个候选
        assert all(window == 8 for _, window in blocks)
        assert sum(len(block) for block, _ in blocks) == 20

    def test_one_shot_still_accepts_picks(self, monkeypatch):
        """一次选完之后，格子编号仍按整片编号解析（1..N）"""
        monkeypatch.setattr(clip_director, "INPUT_TOKEN_BUDGET", 10 ** 9)
        texts, candidates = self._data(3)
        reply = _reply({"picks": [{"grid": 3, "clip": "2-0"}]})
        picks = rerank_candidates(
            texts, candidates, _config(), chat_fn=lambda *a: reply, batch=0
        )
        assert picks == {2: "2-0"}


class TestRerankCandidates:
    def _candidates(self):
        return [
            [(_clip("a1"), 0.9), (_clip("a2"), 0.8), (_clip("a3"), 0.7)],
            [(_clip("b1"), 0.9), (_clip("b2"), 0.8)],
            [(_clip("c1"), 0.9), (_clip("c2"), 0.8)],
        ]

    def test_valid_picks_collected(self):
        calls = []

        def fake(messages, config):
            calls.append(messages)
            return _reply({"picks": [{"grid": 1, "clip": "a2", "why": "更贴题"}]})

        picks = rerank_candidates(["文本一", "文本二", "文本三"], self._candidates(),
                                  _config(), chat_fn=fake, batch=2)
        assert picks == {0: "a2"}
        assert len(calls) == 2  # 3 格分两批

    def test_invalid_picks_ignored(self):
        def fake(messages, config):
            # 第一格给了不存在的编号，第二格编号越界
            return _reply({"picks": [{"grid": 1, "clip": "zzz"}, {"grid": 9, "clip": "b1"}]})

        picks = rerank_candidates(["一", "二"], self._candidates(), _config(), chat_fn=fake, batch=2)
        assert picks == {}

    def test_hash_prefix_and_second_batch(self):
        def fake(messages, config):
            # 第二批的候选是 c1/c2（每批格子编号从 1 重新开始）
            if "c1" in messages[1]["content"]:
                return _reply({"picks": [{"grid": 1, "clip": "#c2"}]})
            return _reply({"picks": [{"grid": 1, "clip": "a1"}]})

        picks = rerank_candidates(["一", "二", "三"], self._candidates(), _config(),
                                  chat_fn=fake, batch=2)
        assert picks[0] == "a1"
        assert picks[2] == "c2"

    def test_prompt_contains_candidates(self):
        captured = {}

        def fake(messages, config):
            captured["body"] = messages[1]["content"]
            return _reply({"picks": []})

        rerank_candidates(["这段讲理论"], self._candidates(), _config(), chat_fn=fake, batch=8, top_k=2)
        body = captured["body"]
        assert "这段讲理论" in body
        assert "a1" in body and "a2" in body
        assert "a3" not in body  # top_k=2，第三条不进候选

    def test_empty_candidates(self):
        assert rerank_candidates(["一"], [], _config(), chat_fn=lambda *a: _reply({})) == {}

    def test_pick_outside_top_k_is_rejected(self):
        """
        Top-K 是硬边界：本格榜单排第 3 的编号没给模型看过，不能因为「它在召回里」
        就采纳——否则等于模型可以越过窗口自己决定看什么。
        """
        def fake(messages, config):
            return _reply({"picks": [{"grid": 1, "clip": "a3"}]})

        picks = rerank_candidates(
            ["一", "二", "三"], self._candidates(), _config(), chat_fn=fake, batch=8, top_k=1
        )
        assert picks == {}

    def test_pick_not_in_request_is_dropped_as_fabricated(self):
        """
        编号是可枚举的（4-145 这种），模型完全可能凭空写一个库里恰好存在的编号。
        没在本次请求里出现过的编号一律丢弃：它绕过了检索，等于替我们决定素材。
        """
        library = {"z9": _clip("z9")}

        def fake(messages, config):
            return _reply({"picks": [{"grid": 1, "clip": "z9"}]})

        picks = rerank_candidates(
            ["一", "二", "三"], self._candidates(), _config(), chat_fn=fake, batch=8,
            library=library,
        )
        assert picks == {}

    def test_borrow_from_another_grid_window_accepted(self):
        """跨格借用：编号在别格的窗口里出现过，模型有权挑它"""
        def fake(messages, config):
            # 第 1 格借用第 2 格窗口里的 b2
            return _reply({"picks": [{"grid": 1, "clip": "b2"}]})

        picks = rerank_candidates(
            ["一", "二", "三"], self._candidates(), _config(), chat_fn=fake, batch=8, top_k=2
        )
        assert picks == {0: "b2"}

    def test_unknown_pick_dropped_even_with_library(self):
        """编造的编号（库里也没有）照样丢弃"""
        library = {"z9": _clip("z9")}

        def fake(messages, config):
            return _reply({"picks": [{"grid": 1, "clip": "zzz"}]})

        picks = rerank_candidates(
            ["一", "二", "三"], self._candidates(), _config(), chat_fn=fake, batch=8,
            library=library,
        )
        assert picks == {}

    def test_system_prompt_says_candidates_are_reference(self):
        captured = {}

        def fake(messages, config):
            captured["system"] = messages[0]["content"]
            return _reply({"picks": []})

        rerank_candidates(["一"], self._candidates(), _config(), chat_fn=fake, batch=8)
        assert "只是参考" in captured["system"]
        assert "其它格子" in captured["system"]


# ---------------------------------------------------------------------------
# 把模型选择挪到队首
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 提示词载荷：描述按字段给额度、候选附库内事实、策略层看库容
# ---------------------------------------------------------------------------

def _rich_clip(clip_id="1-0", film="影片A", video_id=1):
    return ClipInfo(
        clip_id=clip_id,
        video_path=f"/tmp/{film}.mp4",
        start=0.0,
        end=10.0,
        duration=10.0,
        video_id=video_id,
        description=(
            "场景：一片开阔的田野，远处有烟雾缭绕的村庄和低垂的云层\n"
            "人物：无\n"
            "动作：火焰在田野里缓慢蔓延，浓烟顺着风向飘散到很远的地方\n"
            "叙事：一场无法控制的山火正在逼近村庄"
        ),
        content="b_roll",
        video_name=film,
        unit_id=1,
        shot_type="dynamic",
        pace="long_take",
        source_audio="silence",
        suggested_use="静音片段(可配音/字幕)",
        text_score=0.012,
        lower_text_score=0.004,
        tag_details=(
            TagDetail("全景", "景别"),
            TagDetail("摇移", "运镜"),
            TagDetail("夜晚", "光线"),
            TagDetail("孤独", "情绪"),
        ),
    )


class TestDescribeForPrompt:
    def test_keeps_late_fields_within_budget(self):
        """整体截断到 48 字会把「动作/叙事」砍掉，按字段给额度就不会"""
        text = describe_for_prompt(_rich_clip())

        assert text.startswith("场景：")
        assert "动作：" in text and "叙事：" in text
        assert "人物" not in text            # 「人物：无」被丢掉

    def test_respects_per_field_limits(self):
        config = {
            "description_limits": {"场景": 5, "人物": 5, "动作": 5, "叙事": 5},
            "description_fallback_limit": 20,
        }
        text = describe_for_prompt(_rich_clip(), config)
        for part in text.split(" "):
            name, _, value = part.partition("：")
            assert len(value) <= 6, part   # 5 字 + 省略号

    def test_plain_description_uses_fallback_limit(self):
        clip = _clip("1-1", description="一匹马在雾中拉车的超长描述" * 5)
        text = describe_for_prompt(clip, {"description_fallback_limit": 10})
        assert len(text) <= 11


class TestClipFacts:
    def test_includes_core_facts(self):
        facts = clip_facts(_rich_clip())

        assert "类型:空镜/叙事画面" in facts
        assert "静音片段(可配音/字幕)" in facts
        assert "视频" not in facts
        assert "镜头:动态镜头/长镜头" in facts
        assert "景别:全景" in facts and "运镜:摇移" in facts
        assert "光色:夜晚" in facts
        assert "文字:0.01" in facts and "底部0.00" in facts
        assert "源声:静音" in facts

    def test_fields_whitelist(self):
        facts = clip_facts(_rich_clip(), {"fields": ["text"]})
        assert facts.startswith("文字:")
        assert "类型" not in facts

    def test_missing_values_do_not_produce_empty_slots(self):
        clip = ClipInfo("1-2", "/v.mp4", 0.0, 5.0, 5.0, "画面")
        assert clip_facts(clip) == ""


class TestLibraryProfile:
    """全库能力画像：按能力维度统计，不按片名抽样"""

    @staticmethod
    def _clips():
        return [
            _rich_clip("1-0", "影片A", 1),
            _rich_clip("1-1", "影片A", 1),
            _rich_clip("2-0", "影片B", 2),
        ]

    def test_reports_capabilities_not_film_names(self):
        profile = library_profile(self._clips())

        assert "可用切片 3 条" in profile and "2 部影片" in profile
        assert "空镜/叙事画面" in profile
        # 片名不再是画像的一部分：库变大时片名抽样没有代表性
        assert "影片A" not in profile
        assert "景别" in profile and "全景" in profile

    def test_coverage_share(self):
        """每个标签都带覆盖率，策略层才知道「这类画面到底多不多」"""
        profile = library_profile(self._clips())
        assert "全景 3(100%)" in profile

    def test_combination_and_duration(self):
        profile = library_profile(self._clips())
        assert "景别×光线" in profile
        assert "时长" in profile and "5s" in profile

    def test_rare_tags_are_separated(self):
        """覆盖率低的标签单列，避免策略层把长尾当主力写进 intent"""
        clips = self._clips() + [_clip("9-0")]
        profile = library_profile(
            clips, {"library_profile": {"combos": 0, "rare_below": 0.9}}
        )
        assert "稀有" in profile
        rare_line = profile.split("稀有")[1]
        assert "全景" in rare_line

    def test_empty_library(self):
        assert library_profile([]) == ""


class TestSectionsMaterial:
    def test_material_passed_through(self):
        reply = _reply(
            {
                "sections": [
                    {"from": 1, "to": 1, "intent": "空镜", "material": "cinematic_broll"},
                    {"from": 2, "to": 2, "intent": "新闻", "material": "news"},
                ]
            }
        )
        _, sections, _ = direct_texts(["一", "二"], "文稿", _config(), chat_fn=lambda *a: reply)

        assert [section["material"] for section in sections] == ["cinematic_broll", "news"]

    def test_invalid_material_becomes_unspecified(self):
        reply = _reply({"sections": [{"from": 1, "to": 1, "intent": "空镜", "material": "科幻"}]})
        _, sections, _ = direct_texts(["一"], "文稿", _config(), chat_fn=lambda *a: reply)

        assert sections[0]["material"] == "unspecified"

    def test_library_profile_injected_into_prompt(self):
        captured = {}

        def fake(messages, config):
            captured["body"] = messages[1]["content"]
            return _reply({"sections": []})

        direct_texts(
            ["一"], "文稿", _config(), chat_fn=fake,
            library=[_rich_clip("1-0", "影片A")],
        )
        assert "素材库概况" in captured["body"]
        assert "可用切片" in captured["body"]


class TestRerankPayload:
    def test_candidate_line_carries_facts(self):
        captured = {}

        def fake(messages, config):
            captured["body"] = messages[1]["content"]
            return _reply({"picks": []})

        rerank_candidates(["这段讲山火"], [[(_rich_clip(), 0.9)]], _config(), chat_fn=fake)
        body = captured["body"]

        assert "1-0" in body
        assert "叙事：一场无法控制的山火" in body      # 描述按字段给额度，没被砍
        assert "类型:空镜/叙事画面" in body
        assert "文字:0.01" in body

    def test_fields_config_controls_facts(self):
        captured = {}

        def fake(messages, config):
            captured["body"] = messages[1]["content"]
            return _reply({"picks": []})

        rerank_candidates(
            ["这段讲山火"], [[(_rich_clip(), 0.9)]], _config(), chat_fn=fake,
            prompt_config={"fields": ["text"], "description_limits": {}},
        )
        assert "文字:0.01" in captured["body"]
        assert "景别:" not in captured["body"]


class TestApplyPick:
    def test_pick_moves_to_front(self):
        options = [(_clip("a1"), 0.9), (_clip("a2"), 0.8)]
        ordered = apply_pick(options, "a2")
        assert [clip.clip_id for clip, _ in ordered] == ["a2", "a1"]

    def test_unknown_pick_keeps_order(self):
        options = [(_clip("a1"), 0.9), (_clip("a2"), 0.8)]
        ordered = apply_pick(options, "zzz")
        assert [clip.clip_id for clip, _ in ordered] == ["a1", "a2"]

    def test_no_pick_keeps_order(self):
        options = [(_clip("a1"), 0.9)]
        assert apply_pick(options, None) == options

    def test_original_list_untouched(self):
        options = [(_clip("a1"), 0.9), (_clip("a2"), 0.8)]
        apply_pick(options, "a2")
        assert [clip.clip_id for clip, _ in options] == ["a1", "a2"]

    def test_library_pick_inserted_at_front(self):
        """本格候选里没有、但库里存在的编号：插队首（没有相似度分数记 0）"""
        options = [(_clip("a1"), 0.9), (_clip("a2"), 0.8)]
        library = {"z9": _clip("z9")}
        ordered = apply_pick(options, "z9", library)
        assert [clip.clip_id for clip, _ in ordered] == ["z9", "a1", "a2"]
        assert ordered[0][1] == 0.0

    def test_library_pick_unknown_still_keeps_order(self):
        options = [(_clip("a1"), 0.9)]
        ordered = apply_pick(options, "zzz", {"a9": _clip("a9")})
        assert [clip.clip_id for clip, _ in ordered] == ["a1"]


class TestClipReuseQuota:
    """同一个片段全片最多进 2 格窗口：治「一条万能画面通吃 21 格」"""

    @staticmethod
    def _clip(cid):
        from genvideo.utils.clip_utils import ClipInfo

        return ClipInfo(cid, "/v.mp4", 0.0, 5.0, 5.0, "描述")

    def _cells(self, count=5, shared="x", per_cell=3):
        from genvideo.utils.clip_utils import ClipInfo

        cells = []
        for _ in range(count):
            options = [(ClipInfo(shared, "/v.mp4", 0.0, 5.0, 5.0, "d"), 0.95)]
            options += [
                (ClipInfo(f"u{len(cells)}-{j}", "/v.mp4", 0.0, 5.0, 5.0, "d"), 0.6 - j * 0.01)
                for j in range(per_cell - 1)
            ]
            cells.append(options)
        return cells

    def test_shared_clip_limited_to_two_windows(self):
        from genvideo.generate import _limit_clip_reuse

        cells = self._cells(5)
        result, moved = _limit_clip_reuse(cells, window=2, max_cells=2)
        used = sum(1 for options in result if options[0][0].clip_id == "x")
        assert used == 2
        assert moved == 3

    def test_no_clip_dropped(self):
        from genvideo.generate import _limit_clip_reuse

        cells = self._cells(4)
        result, _ = _limit_clip_reuse(cells, window=2, max_cells=2)
        assert [len(o) for o in result] == [len(c) for c in cells]
        for before, after in zip(cells, result):
            assert {c.clip_id for c, _ in before} == {c.clip_id for c, _ in after}

    def test_all_shared_falls_back(self):
        """一格全是超配额片段时宁可重复，也不能空窗"""
        from genvideo.utils.clip_utils import ClipInfo

        from genvideo.generate import _limit_clip_reuse

        same = [(ClipInfo("x", "/v.mp4", 0.0, 5.0, 5.0, "d"), 0.9 - i * 0.01) for i in range(3)]
        result, _ = _limit_clip_reuse([same, same, same], window=2, max_cells=2)
        assert all(len(options) >= 2 for options in result)
        assert all(options[:1] for options in result)
