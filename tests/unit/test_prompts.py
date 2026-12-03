"""
prompts_loader 的单元测试：三份角色提示词能被读到、内容不是空壳、缺文件时报错清晰。
"""
import os

import pytest

from genvideo import clip_director, prompts_loader
from genvideo.audio import script as audio_script


class TestPromptFiles:
    def test_three_roles_exist(self):
        for name in ("visual_strategy.md", "clip_rerank.md", "audio_design.md"):
            path = os.path.join(prompts_loader.PROMPT_DIR, name)
            assert os.path.exists(path), f"缺少提示词文件: {path}"

    def test_role_sentences_intact(self):
        """角色句是这几份提示词的核心，被误删会让模型失去身份设定"""
        assert "视觉导演" in prompts_loader.load_prompt("visual_strategy.md")
        assert "剪辑师" in prompts_loader.load_prompt("clip_rerank.md")
        assert "sound designer" in prompts_loader.load_prompt("audio_design.md")

    def test_modules_use_files(self):
        """模块里的常量必须来自文件，而不是残留的字符串副本"""
        assert clip_director._STRATEGY_SYSTEM == prompts_loader.load_prompt(
            "visual_strategy.md"
        )
        assert clip_director._RERANK_SYSTEM == prompts_loader.load_prompt("clip_rerank.md")
        assert audio_script._SYSTEM_PROMPT == prompts_loader.load_prompt("audio_design.md")

    def test_rules_survive(self):
        """关键约束（输出 JSON、素材需求枚举）不能丢：丢了模型会自由发挥"""
        strategy = prompts_loader.load_prompt("visual_strategy.md")
        assert "cinematic_broll" in strategy and "unspecified" in strategy
        assert "JSON" in strategy

        rerank = prompts_loader.load_prompt("clip_rerank.md")
        assert "编造的编号会被丢弃" in rerank

    def test_missing_file_raises_with_path(self, monkeypatch, tmp_path):
        monkeypatch.setattr(prompts_loader, "PROMPT_DIR", str(tmp_path))
        prompts_loader.clear_prompt_cache()
        try:
            with pytest.raises(RuntimeError) as error:
                prompts_loader.load_prompt("nope.md")
            assert str(tmp_path) in str(error.value)
        finally:
            prompts_loader.clear_prompt_cache()

    def test_empty_file_rejected(self, monkeypatch, tmp_path):
        (tmp_path / "blank.md").write_text("  \n", encoding="utf-8")
        monkeypatch.setattr(prompts_loader, "PROMPT_DIR", str(tmp_path))
        prompts_loader.clear_prompt_cache()
        try:
            with pytest.raises(RuntimeError):
                prompts_loader.load_prompt("blank.md")
        finally:
            prompts_loader.clear_prompt_cache()
