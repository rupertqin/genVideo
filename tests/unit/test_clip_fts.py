"""
clip_fts.py 的单元测试：重叠双字切词、FTS5 查询串、只读索引的打开与降级。

用临时 SQLite 造一张与 semantic-video 同构的 units_fts 表（FTS5, unicode61），
不依赖真实库。
"""
import sqlite3

from genvideo.utils import clip_fts

SCHEMA = """
CREATE VIRTUAL TABLE units_fts USING fts5(
    unit_id UNINDEXED,
    description_tokens,
    tags_text,
    ocr_tokens,
    tokenize = 'unicode61'
);
"""


def _make_fts_db(tmp_path, entries):
    """entries: [(unit_id, 描述文本)]，与 semantic-video 一样按重叠双字入库"""
    db_path = tmp_path / "fts.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    for unit_id, text in entries:
        conn.execute(
            "INSERT INTO units_fts(unit_id, description_tokens, tags_text, ocr_tokens)"
            " VALUES (?, ?, '', '')",
            (unit_id, " ".join(clip_fts.tokenize(text))),
        )
    conn.commit()
    conn.close()
    return str(db_path)


class TestTokenize:
    def test_overlapping_bigrams(self):
        assert clip_fts.tokenize("夜晚森林") == ["夜晚", "晚森", "森林"]

    def test_ascii_words(self):
        tokens = clip_fts.tokenize("Hi there 2024-06")
        assert "hi" in tokens and "there" in tokens
        assert any(token.startswith("2024") for token in tokens)

    def test_single_char_kept(self):
        assert "雾" in clip_fts.tokenize("雾")

    def test_deduplicates_in_order(self):
        """重复的双字只留第一次出现的位置（索引与查询共用这套口径）"""
        assert clip_fts.tokenize("夜晚夜晚") == ["夜晚", "晚夜"]


class TestQueryTokens:
    def test_drops_stopword_bigrams(self):
        tokens = clip_fts.query_tokens("他的是一个")
        assert "他的" not in tokens
        assert "的是" not in tokens

    def test_expands_synonyms(self):
        tokens = clip_fts.query_tokens("孤独")
        assert "孤独" in tokens
        assert "一个人" in tokens or "独自" in tokens

    def test_respects_limit(self):
        text = "春夏秋冬风花雪月山川湖海" * 10
        assert len(clip_fts.query_tokens(text, limit=8)) <= 8


class TestMatchExpr:
    def test_or_joins_quoted_tokens(self):
        expr = clip_fts.build_match_expr("夜晚森林")
        assert '"夜晚"' in expr and " OR " in expr

    def test_empty_text_gives_empty_expr(self):
        assert clip_fts.build_match_expr("，。！？") == ""


class TestOpenIndex:
    def test_returns_none_without_table(self, tmp_path):
        db_path = tmp_path / "plain.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE units(id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
        assert clip_fts.open_index(str(db_path)) is None

    def test_returns_none_for_missing_file(self, tmp_path):
        assert clip_fts.open_index(str(tmp_path / "nope.db")) is None
        assert clip_fts.open_index(None) is None

    def test_search_returns_matching_units(self, tmp_path):
        db = _make_fts_db(
            tmp_path,
            [
                (1, "夜晚的森林，月光透过树叶"),
                (2, "城市街头的车流"),
                (3, "森林边缘的小屋"),
            ],
        )
        index = clip_fts.open_index(db)
        assert index is not None

        ids = index.search("森林", 10)
        assert set(ids) == {1, 3}

    def test_search_nonsense_returns_empty(self, tmp_path):
        db = _make_fts_db(tmp_path, [(1, "夜晚的森林")])
        index = clip_fts.open_index(db)
        assert index.search("航空发动机", 10) == []

    def test_search_limit(self, tmp_path):
        db = _make_fts_db(tmp_path, [(index, "森林") for index in range(1, 6)])
        index = clip_fts.open_index(db)
        assert len(index.search("森林", 2)) == 2
