"""
中文段落 → 英文检索关键词（CLAP 文本编码用）。

CLAP 的文本塔在英文语料上训练，中文直接送进去，向量会落到不相关的区域
（实测「雨打屋檐」最像「街头人声」）。这里先用大模型把每段压成一句英文关键词，
再交给编码器；模型不可用或解析失败时退回原文，绝不阻断出片。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Sequence

from genvideo.audio.llm import LLMConfig, chat

SYSTEM_PROMPT = """You turn Chinese narration into English audio-search keywords.

Rules:
- Describe the SOUND only: instruments, timbre, mood, tempo, ambience, events.
- 5-8 lowercase English words, comma separated. No sentences, no explanations.
- Keep the same order as the input.
- Reply with a JSON array of strings only, e.g. ["soft piano, sad, slow", "rain, thunder"].

只输出 JSON 数组，不要任何其它文字。"""

# 一次请求最多翻多少段（段落太多会超出上下文，也更容易跑偏）
BATCH_SIZE = 40
# 默认缓存：翻过一次就不再花钱
DEFAULT_CACHE = os.path.join("output", ".audio_embed", "text-translation.json")


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _load_cache(path: str) -> Dict[str, str]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): str(value) for key, value in data.items() if value}


def _save_cache(path: str, cache: Dict[str, str]) -> None:
    """原子写入：中途失败不会留下半个 JSON"""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temp = f"{path}.tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, ensure_ascii=False, indent=1, sort_keys=True)
        os.replace(temp, path)
    except OSError:
        pass


def _looks_english(value: str) -> bool:
    """关键词必须含英文字母：模型偶尔会把中文原样抄回来，那种要当解析失败"""
    return any("a" <= char.lower() <= "z" for char in value)


def _strip_fence(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def parse_reply(raw: str, expected: int) -> List[str]:
    """
    从模型回复里取出 expected 条英文关键词。

    优先按 JSON 数组解析；不是合法 JSON 时退回「一行一条」，行首编号会被去掉。
    数量对不上时返回空列表——宁可回退原文，也不要拿错位的关键词去检索。
    """
    text = _strip_fence(raw)
    if not text:
        return []
    try:
        data = json.loads(text)
    except ValueError:
        data = None

    items: Sequence = ()
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("items", "results", "keywords", "data"):
            if isinstance(data.get(key), list):
                items = data[key]
                break

    values: List[str] = []
    for item in items:
        if isinstance(item, str):
            values.append(item.strip())
        elif isinstance(item, dict):
            for key in ("keywords", "english", "text", "value"):
                if isinstance(item.get(key), str):
                    values.append(item[key].strip())
                    break

    if not values:
        # 兜底：模型偶尔会回「1. rain, thunder」这种一行一条的格式
        lines = []
        for line in text.splitlines():
            stripped = line.strip().strip('",[]“”')
            stripped = re.sub(r"^\s*\d+\s*[.、)]\s*", "", stripped).strip()
            if stripped:
                lines.append(stripped)
        if len(lines) == expected:
            values = lines

    if len(values) != expected:
        return []
    if not all(_looks_english(value) for value in values):
        return []
    return values


def _request_batch(texts: Sequence[str], llm_config: LLMConfig) -> List[str]:
    payload = json.dumps(list(texts), ensure_ascii=False)
    reply = chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"共 {len(texts)} 段，按顺序翻译：\n{payload}"},
        ],
        llm_config,
    )
    return parse_reply(reply, len(texts))


def to_english_keywords(
    texts: Sequence[str],
    llm_config: Optional[LLMConfig] = None,
    cache_path: Optional[str] = None,
    verbose: bool = True,
) -> List[str]:
    """
    把中文段落批量翻成英文关键词。

    参数:
        texts: 中文段落（空串原样返回空串）
        llm_config: 大模型连接参数；None 或调用失败时全部回退原文
        cache_path: 缓存文件路径；默认 ``output/.audio_embed/text-translation.json``
        verbose: 是否打印一行提示（失败原因 / 命中缓存的数量）

    返回:
        List[str]: 与入参等长的英文关键词；翻译不了的位置就是原文
    """
    originals = [str(text or "").strip() for text in texts]
    if not originals:
        return []

    cache_file = cache_path or DEFAULT_CACHE
    cache = _load_cache(cache_file)

    resolved: List[str] = [""] * len(originals)
    pending: Dict[str, List[int]] = {}
    for index, text in enumerate(originals):
        if not text:
            resolved[index] = ""
            continue
        hit = cache.get(_digest(text))
        if hit:
            resolved[index] = hit
        else:
            pending.setdefault(_digest(text), []).append(index)

    translated = 0
    if pending and llm_config is not None:
        texts_to_send = [originals[indices[0]] for indices in pending.values()]
        for start in range(0, len(texts_to_send), BATCH_SIZE):
            batch = texts_to_send[start : start + BATCH_SIZE]
            try:
                answers = _request_batch(batch, llm_config)
            except Exception as error:  # noqa: BLE001 - 翻译失败不能阻断出片
                if verbose:
                    print(f"提示: 中文→英文关键词翻译失败（{error}），这批段落按原文检索")
                continue
            for text, answer in zip(batch, answers):
                keyword = (answer or "").strip()
                if not keyword:
                    continue
                cache[_digest(text)] = keyword
                for index in pending[_digest(text)]:
                    resolved[index] = keyword
                translated += 1
        if translated:
            _save_cache(cache_file, cache)

    if verbose:
        reused = sum(1 for text in originals if text and cache.get(_digest(text)))
        if translated:
            print(f"文本检索: 已翻译 {translated} 段中文为英文关键词（缓存 {reused} 段）")
        elif reused:
            print(f"文本检索: 复用 {reused} 段英文关键词缓存")
        elif llm_config is None:
            print("文本检索: 未配置大模型，直接用中文编码（匹配精度会下降）")

    return [resolved[index] or originals[index] for index in range(len(originals))]
