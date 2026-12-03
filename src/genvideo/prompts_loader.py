"""
提示词文件加载：把 system prompt 从代码里挪到 prompts/*.md，改完重跑即生效。

放在包内（src/genvideo/prompts/）而不是项目根目录：源码运行与安装运行都能找到，
不依赖当前工作目录。

只放「角色 + 规则」这类会随创作意图调整的文本；JSON 输出格式仍留在代码里——
它是解析器的契约，改坏会让整轮结果被丢弃，不适合当文案随手编辑。
"""
from __future__ import annotations

import os
from functools import lru_cache

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """
    读取 prompts 目录下的提示词文件（进程内缓存，改文件后需重新运行）。

    参数:
        name (str): 文件名，如 ``clip_rerank.md``

    返回:
        str: 文件内容（去掉首尾空白）

    异常:
        RuntimeError: 文件缺失或为空时抛出，附带绝对路径便于定位
    """
    path = os.path.join(PROMPT_DIR, name)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read().strip()
    except OSError as exc:
        raise RuntimeError(f"读取提示词失败: {path}: {exc}") from exc
    if not text:
        raise RuntimeError(f"提示词文件是空的: {path}")
    return text


def clear_prompt_cache() -> None:
    """清掉缓存（测试与热改提示词时用）"""
    load_prompt.cache_clear()
