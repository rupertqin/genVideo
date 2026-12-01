"""
中文段落 → 英文关键词的单元测试：解析、缓存、失败回退。

不真的发请求：``chat`` 被 monkeypatch 替换。
"""

import json

import pytest

from genvideo.audio import translate as translate_mod
from genvideo.audio.translate import parse_reply, to_english_keywords


class TestParseReply:
    def test_json_array(self):
        assert parse_reply('["soft piano, sad", "rain, thunder"]', 2) == [
            "soft piano, sad",
            "rain, thunder",
        ]

    def test_json_fenced(self):
        raw = '```json\n["a, b", "c, d"]\n```'
        assert parse_reply(raw, 2) == ["a, b", "c, d"]

    def test_numbered_lines(self):
        assert parse_reply("1. soft piano, sad\n2. rain, thunder", 2) == [
            "soft piano, sad",
            "rain, thunder",
        ]

    def test_wrong_count_returns_empty(self):
        """数量对不上宁可回退原文，也不要拿错位的关键词去检索"""
        assert parse_reply('["only one"]', 2) == []

    def test_garbage_returns_empty(self):
        assert parse_reply("我不知道", 1) == []
        assert parse_reply("", 1) == []


class TestToEnglishKeywords:
    def test_without_llm_falls_back_to_original(self, tmp_path):
        texts = ["雨打屋檐", "钢琴独奏"]
        result = to_english_keywords(
            texts, None, cache_path=str(tmp_path / "cache.json"), verbose=False
        )
        assert result == texts

    def test_translates_and_caches(self, tmp_path, monkeypatch):
        calls = []

        def fake_chat(messages, config, post=None):
            calls.append(messages)
            payload = messages[-1]["content"]
            count = payload.count('", "') + 1
            return json.dumps([f"english keywords {i}" for i in range(count)])

        monkeypatch.setattr(translate_mod, "chat", fake_chat)
        cache = tmp_path / "cache.json"
        result = to_english_keywords(
            ["雨声", "钢琴"], object(), cache_path=str(cache), verbose=False
        )
        assert result == ["english keywords 0", "english keywords 1"]
        assert cache.exists()

        # 第二次：同一批文本，命中缓存，不再请求
        result_again = to_english_keywords(
            ["雨声", "钢琴"], object(), cache_path=str(cache), verbose=False
        )
        assert result_again == result
        assert len(calls) == 1

    def test_repeated_text_sends_once(self, tmp_path, monkeypatch):
        sent = []

        def fake_chat(messages, config, post=None):
            sent.append(messages[-1]["content"])
            return json.dumps(["rain, thunder"])

        monkeypatch.setattr(translate_mod, "chat", fake_chat)
        result = to_english_keywords(
            ["雨声", "雨声"], object(), cache_path=str(tmp_path / "c.json"), verbose=False
        )
        assert result == ["rain, thunder", "rain, thunder"]
        assert len(sent) == 1

    def test_llm_failure_falls_back(self, tmp_path, monkeypatch):
        def boom(messages, config, post=None):
            raise RuntimeError("网络断了")

        monkeypatch.setattr(translate_mod, "chat", boom)
        result = to_english_keywords(
            ["雨声"], object(), cache_path=str(tmp_path / "c.json"), verbose=False
        )
        assert result == ["雨声"]

    def test_bad_reply_falls_back(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            translate_mod, "chat", lambda messages, config, post=None: "随便回答"
        )
        result = to_english_keywords(
            ["雨声"], object(), cache_path=str(tmp_path / "c.json"), verbose=False
        )
        assert result == ["雨声"]

    def test_empty_input(self, tmp_path):
        assert to_english_keywords([], None, cache_path=str(tmp_path / "c.json")) == []
        assert to_english_keywords([""], None, cache_path=str(tmp_path / "c.json"),
                                   verbose=False) == [""]

    def test_cache_corrupted_is_ignored(self, tmp_path, monkeypatch):
        cache = tmp_path / "c.json"
        cache.write_text("not json", encoding="utf-8")
        monkeypatch.setattr(
            translate_mod, "chat", lambda messages, config, post=None: '["rain"]'
        )
        result = to_english_keywords(["雨"], object(), cache_path=str(cache), verbose=False)
        assert result == ["rain"]
        assert json.loads(cache.read_text(encoding="utf-8"))
