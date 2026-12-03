"""
clip_utils.py 模块的单元测试（semantic-video 切片背景）

用临时 SQLite 造表造数、注入假编码器、mock subprocess，不依赖真实库与模型。
"""
import hashlib
import os
import sqlite3

import numpy as np
import pytest

from genvideo.utils import clip_utils
from genvideo.utils.clip_utils import (
    ClipInfo,
    clip_cache_path,
    cut_clip,
    cut_clip_from_master,
    load_audio_units,
    load_clips,
    match_clips,
    rank_clips,
    segment_texts,
)
from genvideo.utils.subtitle_utils import SubtitleCue

SCHEMA = """
CREATE TABLE assets (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'video', mime TEXT, duration REAL DEFAULT 0,
    width INTEGER DEFAULT 0, height INTEGER DEFAULT 0, fps REAL DEFAULT 0,
    has_audio INTEGER DEFAULT 0
);
CREATE TABLE units (
    id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL, idx INTEGER NOT NULL,
    start_time REAL, end_time REAL, duration REAL,
    content TEXT, description TEXT, ocr_text TEXT,
    loudness_db REAL, bpm REAL, UNIQUE(asset_id, idx)
);
CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, category TEXT);
CREATE TABLE unit_tags (unit_id INTEGER, tag_id INTEGER, source TEXT, status TEXT);
"""


def _make_db(tmp_path, rows, tags=()):
    """构造临时切片库；rows 为 (idx, start, end, description, content) 列表"""
    video_file = tmp_path / "src.mp4"
    video_file.write_bytes(b"")
    db_path = tmp_path / "semantic_video.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT INTO assets(id, path, name, kind) VALUES (1, ?, 'src.mp4', 'video')",
        (str(video_file),),
    )
    for index, start, end, description, content in rows:
        conn.execute(
            "INSERT INTO units(asset_id, idx, start_time, end_time, duration, description, content)"
            " VALUES (1, ?, ?, ?, ?, ?, ?)",
            (index, start, end, end - start, description, content),
        )
    for tag_index, (name, category) in enumerate(tags, start=1):
        conn.execute("INSERT INTO tags(id, name, category) VALUES (?, ?, ?)",
                     (tag_index, name, category))
        conn.execute(
            "INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (1, ?, 'cv', 'detected')",
            (tag_index,),
        )
    conn.commit()
    conn.close()
    return str(db_path)


class TestLoadClips:
    """load_clips：只读查询 + 数据契约校验"""

    def test_loads_valid_clips_with_tags(self, tmp_path):
        """正常切片被加载，标签聚合到 ClipInfo.tags"""
        db_path = _make_db(
            tmp_path,
            [(0, 10.0, 20.0, "一匹马在雾中拉车", "b_roll")],
            tags=[("人物", "内容"), ("中景", "景别")],
        )

        clips = load_clips(db_path)

        assert len(clips) == 1
        clip = clips[0]
        assert clip.clip_id == "1-0"
        assert clip.start == 10.0 and clip.end == 20.0
        assert clip.duration == pytest.approx(10.0)
        assert clip.description == "一匹马在雾中拉车"
        assert clip.content == "b_roll"
        assert set(clip.tags) == {"人物", "中景"}

    def test_skips_bad_records(self, tmp_path):
        """描述为空 / 时间无效 / 源文件缺失的记录被跳过，好记录保留"""
        db_path = _make_db(
            tmp_path,
            [
                (0, 10.0, 20.0, "可用切片", "b_roll"),
                (1, 20.0, 30.0, "   ", "b_roll"),
                (2, 30.0, 30.0, "时间无效", "b_roll"),
            ],
        )
        # 再挂一个源文件已丢失的视频（semantic-video 常见：临时文件被清理）
        conn = sqlite3.connect(db_path)
        conn.execute(
            "INSERT INTO assets(id, path, name, kind) VALUES (2, '/nonexistent/ghost.mp4',"
            " 'ghost.mp4', 'video')"
        )
        conn.execute(
            "INSERT INTO units(asset_id, idx, start_time, end_time, duration, description)"
            " VALUES (2, 0, 0, 5, 5, '源文件已不在')"
        )
        conn.commit()
        conn.close()

        clips = load_clips(db_path)

        assert [clip.description for clip in clips] == ["可用切片"]

    def test_skips_placeholder_description(self, tmp_path):
        """只有标签没有描述（描述写成「无」）的切片没有可用语义，参与匹配只会乱命中"""
        db_path = _make_db(
            tmp_path,
            [
                (0, 10.0, 20.0, "可用切片", "b_roll"),
                (1, 20.0, 98.0, "无", "b_roll"),
                (2, 98.0, 108.0, " None ", "b_roll"),
            ],
        )

        clips = load_clips(db_path)

        assert [clip.description for clip in clips] == ["可用切片"]

    def test_missing_db_raises(self, tmp_path):
        """数据库文件不存在时抛出 FileNotFoundError"""
        with pytest.raises(FileNotFoundError):
            load_clips(str(tmp_path / "nope.db"))

    def test_none_db_raises(self):
        """未配置数据库路径时抛出 ValueError"""
        with pytest.raises(ValueError):
            load_clips(None)

    def test_missing_table_raises(self, tmp_path):
        """表结构不符时抛出 RuntimeError"""
        db_path = tmp_path / "empty.db"
        sqlite3.connect(db_path).close()

        with pytest.raises(RuntimeError):
            load_clips(str(db_path))


FACT_SCHEMA = """
CREATE TABLE assets (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'video', width INTEGER DEFAULT 0, height INTEGER DEFAULT 0
);
CREATE TABLE units (
    id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL, idx INTEGER NOT NULL,
    start_time REAL, end_time REAL, duration REAL,
    shot_type TEXT, content TEXT, audio TEXT, pace TEXT, suggested_use TEXT,
    brightness REAL, motion REAL, text_score REAL, lower_text_score REAL,
    description TEXT, thumbnail_path TEXT, is_bw INTEGER DEFAULT 0,
    UNIQUE(asset_id, idx)
);
CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, category TEXT);
CREATE TABLE unit_tags (unit_id INTEGER, tag_id INTEGER, source TEXT, status TEXT, score REAL);
"""


def _make_fact_db(tmp_path):
    """造一个「带语义事实列」的库：用于验证 shot_type/text_score/标签维度都被读到"""
    video_file = tmp_path / "src.mp4"
    video_file.write_bytes(b"")
    db_path = tmp_path / "facts.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(FACT_SCHEMA)
    conn.execute(
        "INSERT INTO assets(id, path, name, kind) VALUES (1, ?, 'src.mp4', 'video')",
        (str(video_file),),
    )
    conn.execute(
        "INSERT INTO units(id, asset_id, idx, start_time, end_time, duration, shot_type,"
        " content, audio, pace, suggested_use, brightness, motion, text_score,"
        " lower_text_score, description, thumbnail_path, is_bw)"
        " VALUES (11, 1, 0, 10, 20, 10, 'dynamic', 'text_overlay', 'speech', 'long_take',"
        " '带字幕/说明的镜头', 42.5, 6.3, 0.11, 0.09,"
        " '场景：夜晚的森林\n人物：无\n动作：推开木门\n叙事：孤独的旅程', '/tmp/t.jpg', 1)"
    )
    for index, (name, category, status) in enumerate(
        [("中景", "景别", "detected"), ("夜晚", "光线", None), ("孤独", "情绪", "uncertain")],
        start=1,
    ):
        conn.execute("INSERT INTO tags(id, name, category) VALUES (?, ?, ?)", (index, name, category))
        conn.execute(
            "INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (11, ?, 'cv', ?)",
            (index, status),
        )
    conn.commit()
    conn.close()
    return str(db_path)


class TestClipFacts:
    """视频切片的库内语义事实（镜头/节奏/文字占比/标签维度）"""

    def test_reads_facts_and_tag_details(self, tmp_path):
        clip = load_clips(_make_fact_db(tmp_path))[0]

        assert clip.unit_id == 11
        assert clip.shot_type == "dynamic"
        assert clip.pace == "long_take"
        assert clip.source_audio == "speech"
        assert clip.suggested_use == "带字幕/说明的镜头"
        assert clip.text_score == pytest.approx(0.11)
        assert clip.lower_text_score == pytest.approx(0.09)
        assert clip.brightness == pytest.approx(42.5)
        assert clip.motion == pytest.approx(6.3)
        assert clip.is_bw is True
        assert clip.thumbnail_path == "/tmp/t.jpg"
        # 排序：可信的在前，同组内按维度顺序（情绪在景别/光线之前）
        assert [tag.name for tag in clip.tag_details] == ["中景", "孤独", "夜晚"]
        assert clip.tag_details[0].category == "景别"

    def test_unlabelled_tags_are_kept(self, tmp_path):
        """视频历史标签没有 status（CV 规则产出），不能因为「没标注」就丢掉"""
        clip = load_clips(_make_fact_db(tmp_path))[0]
        assert "夜晚" in clip.tags          # status 为空，按可用处理
        assert "中景" in clip.tags          # status=detected
        assert "孤独" not in clip.tags      # uncertain 且同页有可信标签时不进 tags
        assert "孤独" in [tag.name for tag in clip.tag_details]   # 但细节保留，便于排查

    def test_legacy_db_without_fact_columns(self, tmp_path):
        """老库没有这些列时照常加载，事实字段留空"""
        db_path = _make_db(tmp_path, [(0, 10.0, 20.0, "一匹马在雾中拉车", "b_roll")])
        clip = load_clips(db_path)[0]

        assert clip.shot_type == "" and clip.pace == "" and clip.source_audio == ""
        assert clip.text_score is None and clip.lower_text_score is None
        assert clip.tag_details == () and clip.is_bw is False


class TestSplitDescription:
    """四段式描述拆分：提示词层才能按字段给额度、丢掉空字段"""

    def test_splits_four_fields(self):
        fields = clip_utils.split_description("场景：森林\n人物：无\n动作：推门\n叙事：离开")
        assert fields == {"场景": "森林", "人物": "无", "动作": "推门", "叙事": "离开"}

    def test_plain_description_returns_empty(self):
        assert clip_utils.split_description("一匹马在雾中拉车") == {}
        assert clip_utils.split_description("") == {}

    def test_colon_variants(self):
        """全角冒号与半角冒号都认"""
        fields = clip_utils.split_description("场景:森林 动作：推门")
        assert fields["场景"] == "森林"
        assert fields["动作"] == "推门"


class TestRetrievalText:
    """v2 检索文本：描述 + 库内事实 + 标签（v1 只用描述）"""

    def test_includes_facts_and_tags(self, tmp_path):
        clip = load_clips(_make_fact_db(tmp_path))[0]
        text = clip_utils.retrieval_text(clip)

        assert "场景：夜晚的森林" in text
        assert "人物：无" not in text              # 空字段不进检索文本
        assert "画面含文字或字幕" in text          # content 的中文写法
        assert "动态镜头" in text and "长镜头" in text
        assert "景别：中景" in text and "光线：夜晚" in text

    def test_plain_description_still_usable(self):
        clip = ClipInfo("1-0", "/v.mp4", 0.0, 5.0, 5.0, "一匹马在雾中拉车", content="b_roll")
        text = clip_utils.retrieval_text(clip)
        assert "一匹马在雾中拉车" in text
        assert "空镜/叙事画面" in text


class _HashingEncoder:
    """把任意文本映射成确定性向量，便于验证缓存口径（不依赖固定词表）"""

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            digest = hashlib.md5(text.encode("utf-8")).digest()
            vectors.append(np.frombuffer(digest, dtype=np.uint8).astype(np.float32) + 1.0)
        return np.array(vectors, dtype=np.float32)


class TestClipTextModes:
    """两种切片文本口径（描述+标签 / 仅描述）各存一份缓存，互不覆盖"""

    @staticmethod
    def _clip():
        return ClipInfo(
            "1-0", "/v.mp4", 0.0, 5.0, 5.0,
            "场景：森林\n人物：无", content="b_roll", unit_id=7, shot_type="static",
        )

    def test_modes_use_separate_files(self, tmp_path):
        description_path = clip_utils.embedding_cache_path(
            str(tmp_path), clip_utils.CLIP_TEXT_DESCRIPTION
        )
        full_path = clip_utils.embedding_cache_path(str(tmp_path), clip_utils.CLIP_TEXT_FULL)
        assert description_path != full_path
        assert description_path.endswith("embeddings.npz")
        assert full_path.endswith("embeddings_v2.npz")   # 历史文件名，仅为免重建

        rank_clips(["森林"], [self._clip()], "m", cache_path=description_path,
                   encoder=_HashingEncoder(), clip_text=clip_utils.CLIP_TEXT_DESCRIPTION)
        rank_clips(["森林"], [self._clip()], "m", cache_path=full_path,
                   encoder=_HashingEncoder(), clip_text=clip_utils.CLIP_TEXT_FULL)

        keys_description = [str(key) for key in np.load(description_path)["keys"]]
        keys_full = [str(key) for key in np.load(full_path)["keys"]]
        assert all(key.startswith("m|") for key in keys_description)
        assert all(key.startswith("v2|m|") for key in keys_full)

    def test_full_cache_reused_on_second_run(self, tmp_path):
        cache = clip_utils.embedding_cache_path(str(tmp_path), clip_utils.CLIP_TEXT_FULL)
        first = _HashingEncoder()
        rank_clips(["森林"], [self._clip()], "m", cache_path=cache,
                   encoder=first, clip_text=clip_utils.CLIP_TEXT_FULL)
        assert len(first.calls[0]) == 1           # 首轮编码了切片检索文本

        second = _HashingEncoder()
        rank_clips(["森林"], [self._clip()], "m", cache_path=cache,
                   encoder=second, clip_text=clip_utils.CLIP_TEXT_FULL)
        assert second.calls == [["森林"]]         # 切片走缓存，只编码格子文本

    def test_unknown_mode_falls_back_to_full(self):
        assert clip_utils.normalize_clip_text("v2") == clip_utils.CLIP_TEXT_FULL
        assert clip_utils.normalize_clip_text("") == clip_utils.CLIP_TEXT_FULL
        assert clip_utils.normalize_clip_text(None) == clip_utils.CLIP_TEXT_FULL
        assert (
            clip_utils.normalize_clip_text("description")
            == clip_utils.CLIP_TEXT_DESCRIPTION
        )


class _FakeFtsIndex:
    def __init__(self, unit_ids):
        self.unit_ids = unit_ids
        self.queries = []

    def search(self, text, limit):
        self.queries.append((text, limit))
        return list(self.unit_ids)[:limit]


class TestFtsFusion:
    """FTS 词汇召回按名次加分（RRF 形式），关闭时结果与改动前一致"""

    @staticmethod
    def _clips():
        return [
            ClipInfo("1-0", "/v.mp4", 0.0, 5.0, 5.0, "马在雾中拉车", unit_id=1),
            ClipInfo("1-1", "/v.mp4", 5.0, 10.0, 5.0, "一个人在房间里读书", unit_id=2),
        ]

    @staticmethod
    def _encoder():
        return _FakeEncoder({
            "马在雾中拉车": np.array([1.0, 0.0], dtype=np.float32),
            "一个人在房间里读书": np.array([0.0, 1.0], dtype=np.float32),
            "讲到雾中的马": np.array([1.0, 0.0], dtype=np.float32),
        })

    def test_fts_hit_can_rerank(self):
        """词汇命中给第一名加的分够大时，能把向量第二名的切片顶上来"""
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m", cache_path=None, encoder=self._encoder(),
            fts_index=_FakeFtsIndex([2]), fts_recall=10, fts_weight=1.5,
        )
        assert ranked[0][0][0].clip_id == "1-1"

    def test_fts_weight_below_gap_keeps_content_winner(self):
        """默认权重 0.08 时，内容明显更贴的切片仍排第一（词汇只做微调）"""
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m", cache_path=None, encoder=self._encoder(),
            fts_index=_FakeFtsIndex([2]), fts_recall=10, fts_weight=0.08,
        )
        assert ranked[0][0][0].clip_id == "1-0"

    def test_fts_disabled_keeps_vector_order(self):
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m", cache_path=None, encoder=self._encoder(),
            fts_index=_FakeFtsIndex([2]), fts_recall=0, fts_weight=1.0,
        )
        assert ranked[0][0][0].clip_id == "1-0"

    def test_unknown_units_ignored(self):
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m", cache_path=None, encoder=self._encoder(),
            fts_index=_FakeFtsIndex([999]), fts_recall=10, fts_weight=1.0,
        )
        assert ranked[0][0][0].clip_id == "1-0"

    def test_index_error_does_not_break_ranking(self):
        class _Broken:
            def search(self, text, limit):
                raise RuntimeError("no such table")

        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m", cache_path=None, encoder=self._encoder(),
            fts_index=_Broken(), fts_recall=10, fts_weight=1.0,
        )
        assert ranked[0][0][0].clip_id == "1-0"


class TestLoadAudioUnits:
    """load_audio_units：音频素材读取 + BGM/音效分类"""

    def _make_db(self, tmp_path, entries):
        """entries: (相对路径, 时长, 平均响度, 标签名列表)"""
        db_path = tmp_path / "audio.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(SCHEMA)
        for index, (rel_path, duration, loudness, tags) in enumerate(entries, start=1):
            path = tmp_path / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
            conn.execute(
                "INSERT INTO assets(id, path, name, kind, duration)"
                " VALUES (?, ?, ?, 'audio', ?)",
                (index, str(path), path.name, duration),
            )
            cursor = conn.execute(
                "INSERT INTO units(asset_id, idx, start_time, end_time, duration, loudness_db)"
                " VALUES (?, 0, 0, ?, ?, ?)",
                (index, duration, duration, loudness),
            )
            for tag_name in tags:
                conn.execute(
                    "INSERT OR IGNORE INTO tags(name, category) VALUES (?, '音频')", (tag_name,)
                )
                tag_id = conn.execute("SELECT id FROM tags WHERE name = ?", (tag_name,)).fetchone()[0]
                conn.execute(
                    "INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (?, ?, 'clap', 'detected')",
                    (cursor.lastrowid, tag_id),
                )
        conn.commit()
        conn.close()
        return str(db_path)

    def test_classifies_bgm_and_sfx_by_path(self, tmp_path, capsys):
        """路径里有 bgm/loop 判定为配乐，其余按音效处理"""
        db_path = self._make_db(
            tmp_path,
            [
                ("Audio/bgm/mixkit-light-rain-loop.wav", 15.0, -30.5, ()),
                ("Audio/effect/mixkit-whoosh-2.wav", 2.3, -12.0, ()),
            ],
        )

        units = load_audio_units(db_path)

        assert [unit.role for unit in units] == ["music", "sfx"]
        assert units[0].duration == pytest.approx(15.0)
        assert units[0].loudness_db == pytest.approx(-30.5)
        assert units[0].audio_id == "1-0"
        assert "音频素材: 可用 2 条" in capsys.readouterr().out

    def test_semantic_tag_wins_over_path(self, tmp_path):
        """CLAP 标签落地后，标签优先于路径关键字"""
        db_path = self._make_db(tmp_path, [("Audio/clip-1.wav", 5.0, -20.0, ("背景音乐",))])

        units = load_audio_units(db_path)

        assert units[0].role == "music"

    def test_skips_missing_file(self, tmp_path):
        """源文件被清理的音频素材跳过，不阻塞生成"""
        db_path = self._make_db(tmp_path, [("Audio/effect/a.wav", 3.0, -18.0, ())])
        os.remove(tmp_path / "Audio/effect/a.wav")

        assert load_audio_units(db_path) == []

    def _with_db_role(self, tmp_path, rel_path, role):
        db_path = self._make_db(tmp_path, [(rel_path, 30.0, -20.0, ())])
        conn = sqlite3.connect(db_path)
        conn.execute("ALTER TABLE units ADD COLUMN audio_role TEXT")
        conn.execute("ALTER TABLE units ADD COLUMN role_score REAL")
        conn.execute("UPDATE units SET audio_role = ?, role_score = 0.42", (role,))
        conn.commit()
        conn.close()
        return db_path

    def test_db_role_wins_over_path(self, tmp_path):
        """素材库判好的 audio_role 是权威的，压过目录 / 文件名兜底"""
        db_path = self._with_db_role(tmp_path, "Audio/配乐/track.wav", "ambience")

        units = load_audio_units(db_path)

        assert units[0].role == "ambience"     # 目录说 music，库里说 ambience，听库里的
        assert units[0].role_source == "db"
        assert units[0].role_score == pytest.approx(0.42)

    def test_unknown_db_role_falls_back_to_path(self, tmp_path):
        """库里的角色认不出来时退回目录兜底"""
        db_path = self._with_db_role(tmp_path, "Audio/effect/whoosh.wav", "mystery")

        units = load_audio_units(db_path)

        assert units[0].role == "sfx"
        assert units[0].role_source == "path"


class TestSegmentTexts:
    """segment_texts：按格子收集字幕文字"""

    def test_collects_cues_by_midpoint(self):
        """字幕按中点归属格子并拼接"""
        cues = [
            SubtitleCue(0.0, 2.0, "第一句。"),
            SubtitleCue(2.0, 4.0, "第二句。"),
            SubtitleCue(4.0, 6.0, "第三句。"),
        ]
        texts = segment_texts([0.0, 4.0, 6.0], cues)
        assert texts == ["第一句。第二句。", "第三句。"]

    def test_empty_segment_inherits_neighbour(self):
        """没有字幕的格子沿用相邻格文本（优先后面一格）"""
        cues = [
            SubtitleCue(0.0, 1.0, "只在第一格"),
            SubtitleCue(10.0, 11.0, "只在第三格"),
        ]
        texts = segment_texts([0.0, 5.0, 10.0, 15.0], cues)
        assert texts == ["只在第一格", "只在第三格", "只在第三格"]

    def test_last_empty_segment_falls_back_to_previous(self):
        """最后一格没有字幕时取前一格"""
        cues = [SubtitleCue(0.0, 1.0, "只有第一格有字")]
        texts = segment_texts([0.0, 5.0, 10.0], cues)
        assert texts == ["只有第一格有字", "只有第一格有字"]

    def test_all_empty_raises(self):
        """所有格子都没有字幕时报错"""
        with pytest.raises(ValueError):
            segment_texts([0.0, 5.0], [])

    def test_too_few_points_raises(self):
        """切换点不足两格时报错"""
        with pytest.raises(ValueError):
            segment_texts([0.0], [])


class _FakeEncoder:
    """按文本查表的假编码器（记录调用，便于断言缓存生效）"""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        return np.array([self.table[text] for text in texts], dtype=np.float32)


class TestMatchClips:
    """match_clips：向量打分取 top-1 + 缓存"""

    @staticmethod
    def _clips():
        return [
            ClipInfo("1-0", "/v.mp4", 0.0, 5.0, 5.0, "马在雾中拉车"),
            ClipInfo("1-1", "/v.mp4", 5.0, 10.0, 5.0, "一个人在房间里读书"),
        ]

    def test_picks_highest_similarity(self, tmp_path):
        """每格取余弦相似度最高的切片"""
        encoder = _FakeEncoder({
            "马在雾中拉车": np.array([1.0, 0.0], dtype=np.float32),
            "一个人在房间里读书": np.array([0.0, 1.0], dtype=np.float32),
            "讲到雾中的马": np.array([1.0, 0.0], dtype=np.float32),
            "讲到读书的人": np.array([0.0, 1.0], dtype=np.float32),
        })

        results = match_clips(
            ["讲到雾中的马", "讲到读书的人"],
            self._clips(),
            "fake-model",
            cache_path=str(tmp_path / "emb.npz"),
            encoder=encoder,
        )

        assert [clip.clip_id for clip, _ in results] == ["1-0", "1-1"]
        assert results[0][1] > 0.9

    def test_cache_reused_across_runs(self, tmp_path):
        """第二次运行只编码格子文本，切片描述走缓存"""
        cache_file = str(tmp_path / "emb.npz")
        table = {
            "马在雾中拉车": np.array([1.0, 0.0], dtype=np.float32),
            "一个人在房间里读书": np.array([0.0, 1.0], dtype=np.float32),
            "讲到雾中的马": np.array([1.0, 0.0], dtype=np.float32),
        }
        first = _FakeEncoder(table)
        match_clips(["讲到雾中的马"], self._clips(), "m", cache_path=cache_file, encoder=first)
        assert len(first.calls[0]) == 2  # 首轮编码了两条描述

        second = _FakeEncoder(table)
        match_clips(["讲到雾中的马"], self._clips(), "m", cache_path=cache_file, encoder=second)
        assert second.calls == [["讲到雾中的马"]]  # 只剩格子文本

    def test_switch_model_does_not_mix_dimensions(self, tmp_path):
        """换模型后缓存只留新模型的向量，不因维度不同写回失败"""
        cache_file = str(tmp_path / "emb.npz")
        old = _FakeEncoder({
            "马在雾中拉车": np.array([1.0, 0.0], dtype=np.float32),
            "一个人在房间里读书": np.array([0.0, 1.0], dtype=np.float32),
            "讲到雾中的马": np.array([1.0, 0.0], dtype=np.float32),
        })
        match_clips(
            ["讲到雾中的马"], self._clips(), "old-model", cache_path=cache_file,
            encoder=old, clip_text=clip_utils.CLIP_TEXT_DESCRIPTION,
        )

        new = _FakeEncoder({
            "马在雾中拉车": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "一个人在房间里读书": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "讲到雾中的马": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        })
        results = match_clips(
            ["讲到雾中的马"], self._clips(), "new-model", cache_path=cache_file,
            encoder=new, clip_text=clip_utils.CLIP_TEXT_DESCRIPTION,
        )

        assert results[0][0].clip_id == "1-0"
        data = np.load(cache_file, allow_pickle=False)
        assert data["vecs"].shape == (2, 3)
        assert all(str(key).startswith("new-model|") for key in data["keys"])

    def test_empty_inputs(self):
        """没有切片时报错，没有文本时返回空"""
        with pytest.raises(ValueError):
            match_clips(["x"], [], "m", cache_path=None, encoder=_FakeEncoder({}))
        assert match_clips([], self._clips(), "m", cache_path=None, encoder=_FakeEncoder({})) == []


class TestRankClips:
    """rank_clips：内容相似度 + 时长不足惩罚，返回每格排序候选"""

    @staticmethod
    def _clips():
        return [
            ClipInfo("short-0", "/v.mp4", 0.0, 4.0, 4.0, "马在雾中拉车"),
            ClipInfo("long-1", "/v.mp4", 5.0, 25.0, 20.0, "马在雾中慢慢走"),
        ]

    @staticmethod
    def _encoder(long_similarity):
        """短切片相似度固定为 1.0，长切片为 long_similarity（点积即相似度）"""
        return _FakeEncoder({
            "马在雾中拉车": np.array([1.0, 0.0], dtype=np.float32),
            "马在雾中慢慢走": np.array([long_similarity, 0.0], dtype=np.float32),
            "讲到雾中的马": np.array([1.0, 0.0], dtype=np.float32),
        })

    def test_ranks_all_candidates_by_similarity(self):
        """不给 needs 时纯按相似度降序，且返回每格全部候选"""
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m",
            cache_path=None, encoder=self._encoder(0.95),
        )

        assert len(ranked) == 1
        assert [clip.clip_id for clip, _ in ranked[0]] == ["short-0", "long-1"]
        assert ranked[0][0][1] == pytest.approx(1.0)

    def test_covering_clip_wins_within_small_gap(self):
        """相似度接近时，时长够用的候选优先（短片段被扣分）"""
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m",
            cache_path=None, needs=[20.0], encoder=self._encoder(0.95),
        )

        assert [clip.clip_id for clip, _ in ranked[0]] == ["long-1", "short-0"]
        assert ranked[0][0][1] == pytest.approx(0.95)

    def test_penalty_does_not_override_clear_content_gap(self):
        """内容差距明显时，时长不足的候选仍排第一（只扣有限的分）"""
        ranked = rank_clips(
            ["讲到雾中的马"], self._clips(), "m",
            cache_path=None, needs=[20.0], encoder=self._encoder(0.5),
        )

        assert ranked[0][0][0].clip_id == "short-0"
        # 4s 覆盖 20s = 0.2 -> 1.0 - 0.1 * (1 - 0.2) = 0.92
        assert ranked[0][0][1] == pytest.approx(0.92)

    def test_needs_length_mismatch_raises(self):
        """needs 与格子数不一致时报错"""
        with pytest.raises(ValueError):
            rank_clips(
                ["讲到雾中的马", "讲到读书的人"], self._clips(), "m",
                cache_path=None, needs=[5.0], encoder=self._encoder(0.9),
            )

    def test_empty_inputs(self):
        """没有切片时报错，没有文本时返回空"""
        with pytest.raises(ValueError):
            rank_clips(["x"], [], "m", cache_path=None, encoder=self._encoder(0.9))
        assert rank_clips([], self._clips(), "m", cache_path=None, encoder=self._encoder(0.9)) == []


class TestCutClip:
    """cut_clip：ffmpeg 参数与缓存"""

    @staticmethod
    def _clip(duration):
        return ClipInfo("1-0", "/src.mp4", 120.0, 120.0 + duration, duration, "描述")

    def test_cuts_long_clip_once(self, tmp_path, monkeypatch):
        """片段够长：一次截取，命令带映射/去字幕/去音轨/缩放裁切"""
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())

        dst = str(tmp_path / "out.mp4")
        cut_clip(self._clip(20.0), dst, duration=5.0, stage_size=(320, 180), fps=10,
                 ffmpeg="ffmpeg", encoder="libx264")

        assert len(calls) == 1
        command = " ".join(calls[0])
        assert "-map 0:v:0" in command
        assert "-sn" in command and "-dn" in command and "-an" in command
        assert "scale=320:180:force_original_aspect_ratio=increase,crop=320:180" in command
        assert "-t 5.000" in command

    def test_contain_fit_pads_black(self, tmp_path, monkeypatch):
        """fit=contain：不裁剪，缩到框内后补黑边"""
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())

        cut_clip(self._clip(20.0), str(tmp_path / "out.mp4"), 5.0, (320, 180), 10,
                 ffmpeg="ffmpeg", encoder="libx264", fit="contain")

        command = " ".join(calls[0])
        assert "force_original_aspect_ratio=decrease" in command
        assert "pad=320:180" in command and "color=black" in command
        assert "crop=320:180" not in command

    def test_hardware_encoder_replaces_libx264(self, tmp_path, monkeypatch):
        """显式指定硬件编码器时不再用 libx264 veryfast"""
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())

        cut_clip(self._clip(20.0), str(tmp_path / "out.mp4"), 5.0, (320, 180), 10,
                 ffmpeg="ffmpeg", encoder="h264_videotoolbox")

        command = " ".join(calls[0])
        assert "-c:v h264_videotoolbox" in command
        assert "libx264" not in command
        assert "-preset" not in command

    def test_matching_source_copies_stream(self, tmp_path, monkeypatch):
        """源已是目标分辨率/帧率：直接复制码流，不做缩放转码"""
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())
        monkeypatch.setattr(clip_utils, "_matches_stage", lambda path, size, fps: True)

        cut_clip(self._clip(20.0), str(tmp_path / "out.mp4"), 5.0, (320, 180), 10,
                 ffmpeg="ffmpeg", encoder="libx264")

        assert len(calls) == 1
        command = " ".join(calls[0])
        assert "-c copy" in command
        assert "-vf" not in command and "scale=" not in command
        assert "-t 5.000" in command

    def test_bars_are_cropped_before_cover(self, tmp_path, monkeypatch):
        """源片自带黑边：cover 前先裁掉，且不能走「直接复制码流」的捷径"""
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())
        monkeypatch.setattr(clip_utils, "_matches_stage", lambda path, size, fps: True)
        monkeypatch.setattr(clip_utils, "detect_source_bars", lambda path: (120, 120, 0, 0))
        monkeypatch.setattr(clip_utils, "_probe_video", lambda path: (1920, 1080, 24.0))

        cut_clip(self._clip(20.0), str(tmp_path / "out.mp4"), 5.0, (320, 180), 10,
                 ffmpeg="ffmpeg", encoder="libx264")

        assert len(calls) == 1
        command = " ".join(calls[0])
        assert "-c copy" not in command
        assert "-vf crop=1920:840:0:120,scale=320:180:" in command

    def test_short_clip_loops_via_concat(self, tmp_path, monkeypatch):
        """片段偏短：先切整段再 concat 重复（避免 -stream_loop 从文件头循环）"""
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())

        dst = str(tmp_path / "out.mp4")
        cut_clip(self._clip(2.0), dst, duration=6.0, stage_size=(320, 180), fps=10,
                 ffmpeg="ffmpeg", encoder="libx264")

        assert len(calls) == 2
        assert "concat" in calls[1]
        assert "-stream_loop" not in " ".join(" ".join(cmd) for cmd in calls)
        assert "-t 6.000" in " ".join(calls[1])

    def test_existing_file_is_reused(self, tmp_path, monkeypatch):
        """目标文件已存在时不重复截取"""
        dst = tmp_path / "out.mp4"
        dst.write_bytes(b"x")
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda *a, **k: pytest.fail("不应调用 ffmpeg"))

        assert cut_clip(self._clip(20.0), str(dst), 5.0, (320, 180), 10) == str(dst)

    def test_ffmpeg_failure_raises(self, tmp_path, monkeypatch):
        """ffmpeg 返回非 0 时抛出带 stderr 的异常"""
        monkeypatch.setattr(
            clip_utils.subprocess, "run",
            lambda cmd, **kw: type("R", (), {"returncode": 1, "stderr": "boom: invalid data"})(),
        )

        with pytest.raises(RuntimeError, match="截取切片失败"):
            cut_clip(self._clip(20.0), str(tmp_path / "o.mp4"), 5.0, (320, 180), 10,
                     ffmpeg="ffmpeg", encoder="libx264")


class TestSourceBars:
    """源片自带黑边探测：cover 前先裁掉，否则黑边会被等比放大后留在画面里"""

    def test_edge_bars_counts_letterbox(self):
        frame = np.full((100, 200, 3), 128, dtype=np.uint8)
        frame[:10] = 0
        frame[-15:] = 0
        assert clip_utils._edge_bars(frame) == (10, 15, 0, 0)

    def test_edge_bars_counts_pillarbox(self):
        frame = np.full((100, 200, 3), 128, dtype=np.uint8)
        frame[:, :20] = 0
        frame[:, -12:] = 0
        assert clip_utils._edge_bars(frame) == (0, 0, 20, 12)

    def test_consensus_drops_dark_scene_outliers(self):
        """暗场景偶尔整帧发黑测出的假黑边，不该带动结果"""
        assert clip_utils._consensus([262] * 11 + [1005, 927, 534, 900]) == 262

    def test_consensus_requires_majority(self):
        """样本各说各话（明暗交替的片子）时保守地当没有黑边"""
        assert clip_utils._consensus([0, 400, 800, 1200]) == 0

    def test_source_crop_evens_edges(self, monkeypatch):
        monkeypatch.setattr(clip_utils, "detect_source_bars", lambda path: (0, 0, 245, 271))
        monkeypatch.setattr(clip_utils, "_probe_video", lambda path: (1920, 1080, 24.0))

        assert clip_utils._source_crop("x") == (1404, 1080, 244, 0)

    def test_source_crop_none_without_bars(self, monkeypatch):
        monkeypatch.setattr(clip_utils, "detect_source_bars", lambda path: (0, 0, 0, 0))

        assert clip_utils._source_crop("x") is None

    def test_source_crop_rejects_absurd_bars(self, monkeypatch):
        """裁完不足一半画面：判定为误判（整片压暗），不裁"""
        monkeypatch.setattr(clip_utils, "detect_source_bars", lambda path: (0, 0, 600, 700))
        monkeypatch.setattr(clip_utils, "_probe_video", lambda path: (1920, 1080, 24.0))

        assert clip_utils._source_crop("x") is None


class TestCutClipFromMaster:
    """cut_clip_from_master：从母版派生短片段（不再解码源片、不做缩放）"""

    def test_cuts_from_master_without_scaling(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0, "stderr": ""})())

        master = str(tmp_path / "master.mp4")
        dst = str(tmp_path / "out.mp4")
        cut_clip_from_master(master, dst, duration=5.0, fps=24, ffmpeg="ffmpeg")

        assert len(calls) == 1
        command = " ".join(calls[0])
        assert master in command
        assert "-vf" not in command and "scale=" not in command
        assert "-t 5.000" in command
        assert "-an" in command

    def test_existing_file_is_reused(self, tmp_path, monkeypatch):
        dst = tmp_path / "out.mp4"
        dst.write_bytes(b"x")
        monkeypatch.setattr(clip_utils.subprocess, "run",
                            lambda *a, **k: pytest.fail("不应调用 ffmpeg"))

        result = cut_clip_from_master(str(tmp_path / "master.mp4"), str(dst), 5.0, 24)
        assert result == str(dst)


class TestClipCachePath:
    """clip_cache_path：缓存命名"""

    def test_name_contains_key_fields(self, tmp_path):
        """文件名包含切片、区间、时长、尺寸、帧率与填充方式"""
        path = clip_cache_path(str(tmp_path), TestCutClip._clip(9.0), 5.0, (320, 180), 24)

        assert path.endswith("1-0_120.00_129.00_5.00_320x180_24_cover.mp4")

    def test_name_contains_fit(self, tmp_path):
        """填充方式不同不能复用同一份缓存"""
        cover = clip_cache_path(str(tmp_path), TestCutClip._clip(9.0), 5.0, (320, 180), 24, "cover")
        contain = clip_cache_path(str(tmp_path), TestCutClip._clip(9.0), 5.0, (320, 180), 24, "contain")

        assert cover != contain and contain.endswith("_contain.mp4")

    def test_name_has_version_prefix(self, tmp_path):
        """带缓存版本前缀：编码参数变化后旧片不会被误用"""
        path = clip_cache_path(str(tmp_path), TestCutClip._clip(9.0), 5.0, (320, 180), 24)

        assert clip_utils.CLIP_CACHE_VERSION in path
        assert f"/{clip_utils.CLIP_CACHE_VERSION}_" in path

AUDIO_SCHEMA = """
CREATE TABLE assets (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'video', mime TEXT, duration REAL DEFAULT 0,
    width INTEGER DEFAULT 0, height INTEGER DEFAULT 0, fps REAL DEFAULT 0,
    has_audio INTEGER DEFAULT 0
);
CREATE TABLE units (
    id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL, idx INTEGER NOT NULL,
    start_time REAL, end_time REAL, duration REAL, description TEXT,
    loudness_db REAL, bpm REAL, audio_role TEXT, role_score REAL,
    role_margin REAL, description_source TEXT, UNIQUE(asset_id, idx)
);
CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, category TEXT);
CREATE TABLE unit_tags (
    unit_id INTEGER, tag_id INTEGER, source TEXT, status TEXT, score REAL
);
"""


def _make_audio_db(tmp_path, tags, legacy_tags_table=False):
    """造一个只含音频素材的库；tags 为 (name, category, status, score) 列表"""
    audio_file = tmp_path / "whoosh.mp3"
    audio_file.write_bytes(b"")
    db_path = tmp_path / "semantic_video.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(AUDIO_SCHEMA)
    conn.execute(
        "INSERT INTO assets(id, path, name, kind, duration) VALUES (1, ?, 'whoosh.mp3', 'audio', 2.0)",
        (str(audio_file),),
    )
    conn.execute(
        "INSERT INTO units(asset_id, idx, start_time, end_time, duration, description,"
        " loudness_db, audio_role, role_score, role_margin, description_source)"
        " VALUES (1, 0, 0, 2, 2, '空气流动的呼啸声', -25.2, 'transition', 0.61, 0.35, 'clap')"
    )
    if legacy_tags_table:
        # 老库没有 category 列
        conn.execute("DROP TABLE tags")
        conn.execute("CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)")
        conn.execute("DROP TABLE unit_tags")
        conn.execute("CREATE TABLE unit_tags (unit_id INTEGER, tag_id INTEGER, source TEXT, status TEXT)")
    for index, (name, category, status, score) in enumerate(tags, start=1):
        if legacy_tags_table:
            conn.execute("INSERT INTO tags(id, name) VALUES (?, ?)", (index, name))
            conn.execute(
                "INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (1, ?, 'clap', ?)",
                (index, status),
            )
        else:
            conn.execute(
                "INSERT INTO tags(id, name, category) VALUES (?, ?, ?)",
                (index, name, category),
            )
            conn.execute(
                "INSERT INTO unit_tags(unit_id, tag_id, source, status, score)"
                " VALUES (1, ?, 'clap', ?, ?)",
                (index, status, score),
            )
    conn.commit()
    conn.close()
    return str(db_path)


class TestAudioTags:
    """素材库重新解析后：标签带维度 / 置信状态，描述带来源"""

    def test_tag_details_carry_dimension_and_status(self, tmp_path):
        db = _make_audio_db(
            tmp_path,
            [("呼啸", "事件", "detected", 0.57), ("风声", "来源", "confirmed", 0.66)],
        )
        unit = load_audio_units(db)[0]
        # 维度顺序：事件在来源之前（先「发生了什么」，再「声音来自哪」）
        assert [tag.name for tag in unit.tag_details] == ["呼啸", "风声"]
        assert unit.tag_details[0].category == "事件"
        assert unit.tag_details[0].source == "clap"
        assert unit.tag_details[0].score == pytest.approx(0.57)
        assert unit.tag_details[0].reliable is True

    def test_uncertain_tags_kept_out_of_names(self, tmp_path):
        """uncertain 是「矮子里拔将军」，不能当成事实交给模型"""
        db = _make_audio_db(
            tmp_path,
            [("呼啸", "事件", "detected", 0.57), ("雷声", "来源", "uncertain", 0.31)],
        )
        unit = load_audio_units(db)[0]
        assert unit.tags == ("呼啸",)
        assert [tag.name for tag in unit.tag_details] == ["呼啸", "雷声"]
        assert unit.tag_details[1].reliable is False

    def test_all_uncertain_keeps_names_for_role_fallback(self, tmp_path):
        db = _make_audio_db(tmp_path, [("雷声", "来源", "uncertain", 0.31)])
        unit = load_audio_units(db)[0]
        assert unit.tags == ("雷声",)

    def test_description_source_and_margin(self, tmp_path):
        db = _make_audio_db(tmp_path, [("呼啸", "事件", "detected", 0.57)])
        unit = load_audio_units(db)[0]
        assert unit.description_source == "clap"
        assert unit.role_margin == pytest.approx(0.35)
        assert unit.role_source == "db"

    def test_legacy_db_without_category(self, tmp_path):
        """老版库没有 category / status 细分时照常读，不能崩"""
        db = _make_audio_db(tmp_path, [("呼啸", "", "detected", 0.0)], legacy_tags_table=True)
        unit = load_audio_units(db)[0]
        assert unit.tags == ("呼啸",)
        assert unit.tag_details[0].category == ""
        assert unit.tag_details[0].status == "detected"
