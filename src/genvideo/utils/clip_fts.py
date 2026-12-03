"""
切片库的词汇检索（semantic-video 的 units_fts，独立索引）

向量检索擅长「模糊语义」，词汇检索擅长专有名词（人名、地名、物件："圣经"、
"地铁"、"保时捷"）。semantic-video 已经把描述 / 标签 / OCR 文本按「重叠双字」
切好放进 FTS5 索引（unicode61 分词器会把整段汉字当一个 token，所以入库前切双字），
本模块只读这张表，**不建自己的缓存**——与 `clip_utils` 的向量缓存互不耦合。

用法::

    index = open_index(db_path)          # 表不存在 / 库打不开时返回 None
    ids = index.search("夜晚的森林", 30)  # → unit_id 列表（按 bm25 相关度）

检索不到 / 表异常时一律返回空列表，由调用方退回纯向量排序。
"""
from __future__ import annotations

import os
import re
import sqlite3
from typing import Dict, Iterable, List, Optional, Sequence

# 汉字范围（基本区 + 扩展A + 兼容区）；连续汉字串按重叠双字切
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
# 英文/数字词（允许中间出现 - _ + # . 等常见连接符）
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_+#.\-]*")

# 同义词组（组内互为同义）。只收「画面里能看见的东西」，供镜头描述检索用；
# 组内任意词都能扩展到其它词，因此同组不要放反义词。
SYNONYM_GROUPS: Sequence[Sequence[str]] = (
    ("孤独", "独自", "一个人", "孤单", "寂寞"),
    ("夜晚", "深夜", "夜里", "夜晚", "夜间"),
    ("黄昏", "傍晚", "日落", "夕阳"),
    ("森林", "树林", "林子", "丛林"),
    ("大海", "海洋", "海边", "海上"),
    ("城市", "都市", "街头", "街道"),
    ("雪景", "下雪", "积雪"),
    ("天空", "天上", "云层"),
    ("车辆", "汽车", "卡车", "马车"),
    ("建筑", "房子", "房屋", "楼房"),
    ("人物", "男人", "女人", "孩子", "人群"),
    ("温馨", "温暖", "治愈"),
    ("紧张", "紧绷", "压迫"),
    ("悲伤", "难过", "伤心"),
    ("宁静", "安静", "平静", "静谧"),
    ("热闹", "喧闹", "繁华"),
    ("打斗", "搏斗", "冲突"),
    ("奔跑", "跑动", "运动"),
    ("暖调", "暖色", "偏暖"),
    ("冷调", "冷色", "偏冷"),
)

# 全是虚词的双字对相似度没贡献，还会把「一个字都没关系」的切片召回进来
STOP_CHARS = set("的了是在和与也就都而及其这那有为不我你他她它们个上下中里到把被给对从很更最又还只着过地说要会能可以")

# 一次查询最多 OR 多少个词：字幕句子很长，全 OR 会退化成「几乎全库命中」
MAX_QUERY_TOKENS = 32


def build_synonyms(groups: Optional[Iterable[Iterable[str]]] = None) -> Dict[str, List[str]]:
    """把同义词组展开成双向查表（组内任意词互相扩展）"""
    table: Dict[str, List[str]] = {}
    for group in groups if groups is not None else SYNONYM_GROUPS:
        words = [word for word in dict.fromkeys(group) if word]
        for word in words:
            bucket = table.setdefault(word, [])
            for other in words:
                if other != word and other not in bucket:
                    bucket.append(other)
    return table


SYNONYMS = build_synonyms()


def tokenize(text: str) -> List[str]:
    """切成「重叠双字 + 英文/数字词」，保持出现顺序并去重"""
    if not text:
        return []
    out: List[str] = []
    lowered = text.lower()
    for run in _CJK_RE.findall(lowered):
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[index : index + 2] for index in range(len(run) - 1))
    for word in _WORD_RE.findall(lowered):
        word = word.strip(".-_#+")
        if word:
            out.append(word)
    return list(dict.fromkeys(out))


def _usable(token: str) -> bool:
    """索引里最小单位是双字 / 英文词，单汉字查不到"""
    return len(token) >= 2


def _informative(token: str) -> bool:
    """虚词双字（"的世" 这种两字都在虚词表里）不参与查询"""
    return not (len(token) == 2 and all(char in STOP_CHARS for char in token))


def query_tokens(text: str, limit: int = MAX_QUERY_TOKENS) -> List[str]:
    """查询串 → 去噪、同义词扩展后、可直接 OR 的 FTS 词"""
    tokens: List[str] = []
    for token in tokenize(text):
        if not _usable(token) or not _informative(token):
            continue
        tokens.append(token)
        tokens.extend(alt for alt in SYNONYMS.get(token, ()) if _usable(alt))
        if len(tokens) >= limit:
            break
    return list(dict.fromkeys(tokens))[:limit]


def _quote(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def build_match_expr(text: str, limit: int = MAX_QUERY_TOKENS) -> str:
    """
    查询串 → FTS5 MATCH 表达式：所有词 OR 起来，靠 bm25 让「命中越多的切片」排前面。

    不做 AND：一句话里的双字太多，AND 会把命中压到 0；OR + 相关度排序才是召回用法，
    精确度交给后面的向量分与模型重排。
    """
    tokens = query_tokens(text, limit)
    if not tokens:
        return ""
    return " OR ".join(_quote(token) for token in tokens)


class ClipFtsIndex:
    """units_fts 的只读查询入口（每次查询短连接，用完即关）"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._failed = False

    def search(self, text: str, limit: int = 30) -> List[int]:
        """返回按相关度排序的 unit_id（最多 limit 条）；索引异常时返回空列表"""
        if self._failed or limit <= 0:
            return []
        expr = build_match_expr(text)
        if not expr:
            return []
        connection = None
        try:
            connection = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=5)
            rows = connection.execute(
                "SELECT unit_id FROM units_fts WHERE units_fts MATCH ? ORDER BY rank LIMIT ?",
                (expr, int(limit)),
            ).fetchall()
        except sqlite3.Error as error:
            self._failed = True
            print(f"  FTS 词汇召回不可用（{error}），后续格子退回纯向量")
            return []
        finally:
            if connection is not None:
                connection.close()
        return [int(row[0]) for row in rows]


def open_index(db_path: Optional[str]) -> Optional[ClipFtsIndex]:
    """
    打开词汇检索索引；库不存在 / 没有 units_fts 表 / 打不开时返回 None。

    老库可能根本没建 FTS 表（semantic-video 早期版本），这不是错误——调用方退回纯向量。
    """
    if not db_path or not os.path.exists(db_path):
        return None
    connection = None
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='units_fts'"
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        if connection is not None:
            connection.close()
    return ClipFtsIndex(db_path) if row else None
