"""LLM 调用日志：摘要行、重试耗时、full 模式落盘"""
import json

import pytest

from genvideo.audio import llm


def _cfg():
    return llm.LLMConfig(base_url="http://x", model="m", api_key_env="TEST_LLM_KEY")


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    monkeypatch.delenv(llm.LOG_ENV, raising=False)


def _ok(reply="好的", usage=None):
    def post(url, payload, headers, timeout):
        data = {"choices": [{"message": {"content": reply}}]}
        if usage:
            data["usage"] = usage
        return data
    return post


def test_logs_label_chars_and_elapsed(capsys):
    llm.chat(
        [{"role": "system", "content": "角色"}, {"role": "user", "content": "正文"}],
        _cfg(), post=_ok(), label="视觉策略",
    )
    out = capsys.readouterr().out
    assert "LLM[视觉策略]" in out
    assert "输入 4 字" in out
    assert "耗时" in out


def test_uses_usage_tokens_when_present(capsys):
    llm.chat(
        [{"role": "user", "content": "x"}], _cfg(),
        post=_ok(usage={"prompt_tokens": 1234, "completion_tokens": 56}), label="判分",
    )
    out = capsys.readouterr().out
    assert "1234 tokens" in out and "56 tokens" in out


def test_off_silences_summary(capsys, monkeypatch):
    monkeypatch.setenv(llm.LOG_ENV, "off")
    llm.chat([{"role": "user", "content": "x"}], _cfg(), post=_ok(), label="静默")
    assert capsys.readouterr().out == ""


def test_retry_line_carries_elapsed(capsys, monkeypatch):
    monkeypatch.setattr(llm, "RETRY_BACKOFF", (0.0,))
    calls = {"n": 0}

    def flaky(url, payload, headers, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise llm._Retryable("HTTP 500")
        return {"choices": [{"message": {"content": "好"}}]}

    assert llm.chat([{"role": "user", "content": "x"}], _cfg(), post=flaky, label="重排") == "好"
    out = capsys.readouterr().out
    assert "第 1/3 次失败" in out and "后重试" in out
    assert "第 2 次才成功" in out


def test_full_mode_dumps_request(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(llm.LOG_ENV, "full")
    monkeypatch.setenv(llm.LOG_DIR_ENV, str(tmp_path))
    llm.chat(
        [{"role": "system", "content": "角色"}], _cfg(), post=_ok("回复"), label="选片重排",
    )
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["label"] == "选片重排"
    assert data["messages"][0]["content"] == "角色"
    assert data["reply"] == "回复"
