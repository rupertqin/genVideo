"""
大模型选片（策略层 + 重排层）的单元测试：不联网，模型回复用假实现注入。
"""
import json

import pytest

from genvideo.audio.llm import LLMConfig
from genvideo.clip_director import apply_pick, direct_texts, rerank_candidates
from genvideo.utils.clip_utils import ClipInfo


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

    def test_pick_outside_top_k_but_in_ranking_accepted(self):
        """召回只作参考：榜单里排第 3 的编号也算合法"""
        def fake(messages, config):
            return _reply({"picks": [{"grid": 1, "clip": "a3"}]})

        picks = rerank_candidates(
            ["一", "二", "三"], self._candidates(), _config(), chat_fn=fake, batch=8, top_k=1
        )
        assert picks == {0: "a3"}

    def test_pick_from_library_outside_grid_accepted(self):
        """给了全库映射时，本格榜单之外的编号也接受"""
        library = {"z9": _clip("z9")}

        def fake(messages, config):
            return _reply({"picks": [{"grid": 1, "clip": "z9"}]})

        picks = rerank_candidates(
            ["一", "二", "三"], self._candidates(), _config(), chat_fn=fake, batch=8,
            library=library,
        )
        assert picks == {0: "z9"}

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
