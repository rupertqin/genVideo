"""
OpenAI 兼容的 ``/chat/completions`` 客户端（httpx 直连，不引 SDK）。

只提供一处能力：把 messages 发出去、取回第一条回复的文本。
密钥只从环境变量读（配置项 ``llm.api_key_env``），不落进仓库。

每次调用都会打一行日志：哪一处调用、发出去多少字、回来多少字、花了多少秒；
重试也打印间隔与耗时，失败时能看出卡在哪个环节而不是只知道「跑了很久」。

日志详细程度用环境变量 ``GENVIDEO_LLM_LOG`` 控制：
    不设 / brief  一行摘要（默认）
    full          额外把完整请求与回复存成 json，落到 output/.llm_log/
    off           不打摘要（出错信息仍然照打）

为什么手写而不用 SDK：DeepSeek / 通义 / 智谱 / Moonshot / 自建 vLLM 都讲这套协议，
一个 POST 就够了，少一个依赖。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Sequence

import httpx

DEFAULT_TIMEOUT = 120.0
DEFAULT_RETRIES = 3
DEFAULT_TEMPERATURE = 0.2
# 重试间隔（秒）：服务端 5xx / 429 / 网络抖动时退避，够一次抖动恢复
RETRY_BACKOFF = (5.0, 10.0, 15.0)

# 日志级别：off / brief / full
LOG_ENV = "GENVIDEO_LLM_LOG"
LOG_DIR_ENV = "GENVIDEO_LLM_LOG_DIR"
DEFAULT_LOG_DIR = os.path.join("output", ".llm_log")
# 中文约 1.5 字符一个 token（没有 usage 时用它估算）
CHARS_PER_TOKEN = 1.5


@dataclass
class LLMConfig:
    """一个 OpenAI 兼容端点的连接参数（密钥在环境变量里）"""

    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = DEFAULT_TIMEOUT
    temperature: float = DEFAULT_TEMPERATURE
    retries: int = DEFAULT_RETRIES

    def api_key(self) -> str:
        """取密钥；缺了直接报错（不静默降级成假数据）"""
        name = (self.api_key_env or "").strip()
        if not name:
            raise ValueError("没有配置密钥的环境变量名（llm.api_key_env）")
        key = os.environ.get(name, "").strip()
        if not key:
            raise ValueError(
                f"环境变量 `{name}` 没有值：编排脚本需要模型接口的密钥，"
                f"请先 export {name}=<你的 key>（密钥只从环境变量读，不写进配置）"
            )
        return key


class _Retryable(Exception):
    """可以重试的失败（5xx / 429 / 网络）"""


def endpoint(base_url: str) -> str:
    """把 base_url 拼成完整的 chat/completions 地址（已带路径则原样用）"""
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("没有配置模型接口地址（llm.base_url）")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def chat(
    messages: Sequence[Dict[str, str]],
    config: LLMConfig,
    post: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    label: str = "",
) -> str:
    """
    发一次对话请求，返回第一条回复的文本。

    参数:
        messages: [{"role": "system"|"user", "content": "..."}]
        config: 连接参数（密钥从 config.api_key_env 指定的环境变量读）
        post: 测试注入用的请求函数；None = 真的发 HTTP
        label: 这一处调用的名字（「视觉策略」「选片重排」…），只用于日志

    异常:
        ValueError: 缺 base_url / model / 密钥
        RuntimeError: 重试用尽仍失败，或返回体结构不对
    """
    if not (config.model or "").strip():
        raise ValueError("没有配置模型名（llm.model）")
    url = endpoint(config.base_url)
    headers = {
        "Authorization": f"Bearer {config.api_key()}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": config.model.strip(),
        "messages": list(messages),
        "temperature": float(config.temperature),
    }
    poster = post or _post_json
    attempts = max(1, int(config.retries))
    last_error: Optional[Exception] = None
    tag = (label or "对话").strip()
    prompt_chars = sum(len(str(message.get("content") or "")) for message in messages)

    for index in range(attempts):
        started = time.time()
        try:
            data = poster(url, payload, headers, float(config.timeout))
        except _Retryable as error:
            last_error = error
            spent = time.time() - started
            if index + 1 >= attempts:
                print(f"  LLM[{tag}] 第 {index + 1}/{attempts} 次失败（{spent:.1f}s）：{error}")
                break
            delay = RETRY_BACKOFF[min(index, len(RETRY_BACKOFF) - 1)]
            print(
                f"  LLM[{tag}] 第 {index + 1}/{attempts} 次失败（{spent:.1f}s）：{error}"
                f"，{delay:.0f}s 后重试"
            )
            time.sleep(delay)
            continue
        text = _content(data)
        _report(
            tag, config, prompt_chars, len(text), time.time() - started, data,
            index + 1, messages,
        )
        return text
    raise RuntimeError(f"LLM 请求失败（{url}）: {last_error}")


def _level() -> str:
    level = (os.environ.get(LOG_ENV) or "brief").strip().lower()
    return level if level in ("off", "brief", "full") else "brief"


def _report(
    label: str,
    config: LLMConfig,
    prompt_chars: int,
    reply_chars: int,
    elapsed: float,
    data: Dict[str, Any],
    attempt: int,
    messages: Sequence[Dict[str, str]],
) -> None:
    """打一行调用摘要：谁、发出去多少、回来多少、多久"""
    level = _level()
    if level == "off":
        return
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or round(prompt_chars / CHARS_PER_TOKEN))
    reply_tokens = int(usage.get("completion_tokens") or round(reply_chars / CHARS_PER_TOKEN))
    retried = f"，第 {attempt} 次才成功" if attempt > 1 else ""
    print(
        f"  LLM[{label}] {config.model} 输入 {prompt_chars} 字（约 {prompt_tokens} tokens）"
        f" → 输出 {reply_chars} 字（约 {reply_tokens} tokens），耗时 {elapsed:.1f}s{retried}"
    )
    if level == "full":
        _dump(label, config, data, messages, elapsed)


def _dump(
    label: str,
    config: LLMConfig,
    data: Dict[str, Any],
    messages: Sequence[Dict[str, str]],
    elapsed: float,
) -> None:
    """把完整请求与回复落盘（只在 GENVIDEO_LLM_LOG=full 时用）"""
    directory = os.environ.get(LOG_DIR_ENV) or DEFAULT_LOG_DIR
    try:
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe = "".join(char if char.isalnum() else "_" for char in label)[:40]
        path = os.path.join(directory, f"{stamp}_{safe}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "label": label,
                    "model": config.model,
                    "elapsed": round(elapsed, 3),
                    "messages": list(messages),
                    "reply": (data.get("choices") or [{}])[0].get("message", {}).get("content", ""),
                    "usage": data.get("usage"),
                },
                handle, ensure_ascii=False, indent=2,
            )
        print(f"  LLM[{label}] 完整请求已存 {path}")
    except OSError as error:
        print(f"  LLM[{label}] 日志落盘失败：{error}")


def _post_json(
    url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float
) -> Dict[str, Any]:
    """真发一次 POST；可重试的失败抛 _Retryable，不可重试的抛 RuntimeError"""
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.HTTPError as error:
        raise _Retryable(f"网络错误: {error}") from error

    if response.status_code == 429 or response.status_code >= 500:
        raise _Retryable(f"HTTP {response.status_code}: {_excerpt(response.text)}")
    if response.status_code >= 400:
        raise RuntimeError(
            f"LLM 接口返回 HTTP {response.status_code}: {_excerpt(response.text)}"
        )
    try:
        return response.json()
    except ValueError as error:
        raise RuntimeError(f"LLM 接口返回的不是 JSON: {_excerpt(response.text)}") from error


def _content(data: Dict[str, Any]) -> str:
    """从返回体里取第一条回复文本"""
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM 返回体没有 choices: {_excerpt(str(data))}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"LLM 返回的 content 为空: {_excerpt(str(data))}")
    return content


def _excerpt(text: str, limit: int = 300) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def config_from_dict(raw: Optional[Dict[str, Any]]) -> LLMConfig:
    """把配置字典（config.yaml 的 llm）转成 LLMConfig"""
    data = raw or {}
    return LLMConfig(
        base_url=str(data.get("base_url") or ""),
        model=str(data.get("model") or ""),
        api_key_env=str(data.get("api_key_env") or "OPENAI_API_KEY"),
        timeout=float(data.get("timeout") or DEFAULT_TIMEOUT),
        temperature=float(
            DEFAULT_TEMPERATURE if data.get("temperature") is None else data.get("temperature")
        ),
        retries=int(data.get("retries") or DEFAULT_RETRIES),
    )


__all__ = ["LLMConfig", "chat", "config_from_dict", "endpoint"]
