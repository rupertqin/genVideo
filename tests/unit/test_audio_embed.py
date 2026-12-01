"""
CLAP 中间产物消费层（audio/embed.py）的单元测试。

不加载 CLAP：npz / JSON 自己造，CLI 用临时脚本顶替。
"""
import json
import stat
import sys

import numpy as np
import pytest

from genvideo.audio import embed as embed_mod
from genvideo.audio.embed import (
    AudioVectors,
    TextVectors,
    check_same_space,
    cosine_scores,
    encode_texts,
    export_audio_vectors,
    unit_scores,
)


def _write_audio(npz_path, ids, rows, schema="semantic-video/audio-embeddings@1"):
    np.savez(
        npz_path,
        unit_ids=np.asarray(ids, dtype=np.int64),
        vectors=np.asarray(rows, dtype=np.float32),
        schema=np.array(schema),
    )


def _write_manifest(path, **extra):
    payload = {"model": "laion/clap-htsat-unfused", "model_version": "4.57.6", "dim": 2}
    payload.update(extra)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


class TestLoadAudio:
    def test_reads_manifest_and_ids(self, tmp_path):
        npz = tmp_path / "audio-embeddings.npz"
        _write_audio(npz, [7, 9], [[1.0, 0.0], [0.0, 1.0]])
        _write_manifest(tmp_path / "audio-embeddings.json")

        vectors = embed_mod._load_audio(str(npz), str(tmp_path / "audio-embeddings.json"))
        assert list(vectors.unit_ids) == [7, 9]
        assert vectors.dim == 2
        assert vectors.model_version == "4.57.6"
        assert vectors.index_of(9) == 1

    def test_rejects_row_count_mismatch(self, tmp_path):
        npz = tmp_path / "audio-embeddings.npz"
        _write_audio(npz, [7, 9], [[1.0, 0.0]])
        with pytest.raises(RuntimeError, match="行数不一致"):
            embed_mod._load_audio(str(npz), str(tmp_path / "missing.json"))

    def test_rejects_non_normalized(self, tmp_path):
        npz = tmp_path / "audio-embeddings.npz"
        _write_audio(npz, [7], [[3.0, 4.0]])
        with pytest.raises(RuntimeError, match="单位向量"):
            embed_mod._load_audio(str(npz), str(tmp_path / "missing.json"))

    def test_rejects_foreign_schema(self, tmp_path):
        npz = tmp_path / "audio-embeddings.npz"
        _write_audio(npz, [7], [[1.0, 0.0]], schema="other/thing@2")
        with pytest.raises(RuntimeError, match="契约不符"):
            embed_mod._load_audio(str(npz), str(tmp_path / "missing.json"))


class TestLoadText:
    def _payload(self, texts, rows):
        return {
            "schema": "semantic-video/text-embeddings@1",
            "model": "laion/clap-htsat-unfused",
            "model_version": "4.57.6",
            "dim": 2,
            "vectors": [
                {"text": text, "vector": row} for text, row in zip(texts, rows)
            ],
        }

    def test_reads_vectors(self, tmp_path):
        path = tmp_path / "text.json"
        path.write_text(json.dumps(self._payload(["雨"], [[1.0, 0.0]])), encoding="utf-8")
        vectors = embed_mod._load_text(str(path), ["雨"])
        assert vectors.texts == ["雨"]
        assert vectors.vectors.shape == (1, 2)

    def test_count_mismatch_rejected(self, tmp_path):
        path = tmp_path / "text.json"
        path.write_text(
            json.dumps(self._payload(["雨", "雷"], [[1.0, 0.0]])), encoding="utf-8"
        )
        with pytest.raises(RuntimeError, match="条数不符"):
            embed_mod._load_text(str(path), ["雨", "雷"])


class TestScoring:
    def test_cosine_is_dot_of_normalized(self):
        text = np.asarray([[1.0, 0.0]], dtype=np.float32)
        audio = np.asarray([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
        scores = cosine_scores(text, audio)
        assert scores[0].tolist() == pytest.approx([0.6, 0.0])

    def test_dim_mismatch_rejected(self):
        with pytest.raises(ValueError, match="维度不一致"):
            cosine_scores(np.zeros((1, 2), dtype=np.float32), np.zeros((1, 3), dtype=np.float32))

    def test_unit_scores_skip_missing_vectors(self):
        vectors = AudioVectors(
            unit_ids=np.asarray([1, 2], dtype=np.int64),
            vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        )
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        ids, scores = unit_scores(vectors, query, [2, 3])
        # unit 3 没有向量被跳过，只对 unit 2 打分
        assert ids == [2]
        assert scores.tolist() == pytest.approx([0.0])

    def test_same_space_checks_model(self):
        audio = AudioVectors(np.asarray([1]), np.asarray([[1.0, 0.0]]), model="a")
        texts = TextVectors(["t"], np.asarray([[1.0, 0.0]]), model="b")
        with pytest.raises(RuntimeError, match="无法比较"):
            check_same_space(texts, audio)


FAKE_CLI = '''#!__PYTHON__
import json, os, sys
import numpy as np

args = sys.argv[1:]
is_embed = "audio-embed" in args
out = args[args.index("--out") + 1]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
if is_embed:
    np.savez(
        out,
        unit_ids=np.asarray([4], dtype=np.int64),
        vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        schema=np.array("semantic-video/audio-embeddings@1"),
    )
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump({"model": "fake", "model_version": "0", "dim": 2}, fh)
else:
    texts = open(args[args.index("--texts-file") + 1], encoding="utf-8").read().splitlines()
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({
            "schema": "semantic-video/text-embeddings@1",
            "model": "fake",
            "model_version": "0",
            "dim": 2,
            "vectors": [{"text": t, "vector": [1.0, 0.0]} for t in texts],
        }, fh)
'''


@pytest.fixture()
def fake_cli(tmp_path):
    path = tmp_path / "semantic-video"
    path.write_text(FAKE_CLI.replace("__PYTHON__", sys.executable), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


class TestSubprocess:
    def test_export_runs_cli_and_reads_npz(self, tmp_path, fake_cli):
        db = tmp_path / "semantic_video.db"
        db.write_bytes(b"")
        vectors = export_audio_vectors(
            str(db), cli=fake_cli, cache_dir=str(tmp_path / "cache")
        )
        assert list(vectors.unit_ids) == [4]
        assert vectors.model == "fake"

    def test_encode_writes_texts_file(self, tmp_path, fake_cli):
        vectors = encode_texts(
            ["雨夜", "转折"], cli=fake_cli, cache_dir=str(tmp_path / "cache")
        )
        assert vectors.texts == ["雨夜", "转折"]
        assert vectors.vectors.shape == (2, 2)

    def test_missing_cli_message(self, tmp_path):
        db = tmp_path / "semantic_video.db"
        db.write_bytes(b"")
        with pytest.raises(RuntimeError, match="找不到"):
            export_audio_vectors(
                str(db), cli="/nonexistent/semantic-video", cache_dir=str(tmp_path)
            )

    def test_missing_db_rejected(self):
        with pytest.raises(ValueError, match="素材库"):
            export_audio_vectors(None)
