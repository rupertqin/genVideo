"""
CLAP 中间产物的消费层（音频向量 + 文本向量）。

genVideo **不安装 CLAP**：向量全部由 semantic-video 现算现导，本项目只做子进程调用与点积。

    audio-embed  → 库里已入库的音频向量（npz + 同名 manifest json）
    audio-encode → 任意文本（文稿段落）在同一模型文本塔上的向量

两条硬约束（由 semantic-video 的 manifest 定义，这里负责校验）：

1. 向量已 L2 归一化，余弦相似度 = 点积；
2. 音频向量与文本向量必须是**同一个 model + model_version**，否则相似度无意义。

两个命令都用同一份临时配置（``database.path`` 指向本项目配置的库），
避免 CLI 自身的配置文件与 ``media.database.db`` 指向不同的库。

**送 ``audio-encode`` 的文本必须是英文**（CLAP 文本塔只在英文语料上训练）：
中文「雨夜，主角推开门，雷声滚过」top1 是 nokia-resurrection（0.45，不相干），
英文 `rainy night, thunder and wind` 才命中 mixkit-light-rain-loop（0.49）；
「紧张的悬疑氛围」中文 top1 是键盘敲击声，英文 `tense suspenseful atmosphere,
strings approaching` 才命中 dark-horror-buildup-stinger。调用方负责先转英文，
契约见 semantic-video 的 ``docs/adr/0004-clap-embedding-contract.md``。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# CLI 名（装在 PATH 上；tests 里注入假实现，不碰真模型）
CLI_NAME = "semantic-video"
# 向量产物落盘位置（每次重导，只作中转，不作为长期缓存）
CACHE_DIR = "output/.audio_embed"
NPZ_NAME = "audio-embeddings.npz"
TEXT_NAME = "text-embeddings.json"

AUDIO_SCHEMA = "semantic-video/audio-embeddings@1"
TEXT_SCHEMA = "semantic-video/text-embeddings@1"

# 单次命令超时（秒）：CLAP 加载约 15s，首次下载权重可能更久
COMMAND_TIMEOUT = 900.0
# 归一化容差：manifest 承诺单位向量，超出说明契约没被遵守
UNIT_TOL = 1e-4


@dataclass
class AudioVectors:
    """音频向量池：``unit_ids[i]`` 对应 ``vectors[i]``"""

    unit_ids: np.ndarray
    vectors: np.ndarray
    model: str = ""
    model_version: str = ""
    dim: int = 0
    _index: Dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.unit_ids = np.asarray(self.unit_ids, dtype=np.int64)
        self.vectors = np.asarray(self.vectors, dtype=np.float32)
        if not self.dim:
            self.dim = int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0
        self._index = {int(uid): row for row, uid in enumerate(self.unit_ids)}

    def __len__(self) -> int:
        return int(self.unit_ids.size)

    def index_of(self, unit_id: Optional[int]) -> Optional[int]:
        """按 unit_id 找行号（库里没向量时返回 None）"""
        if unit_id is None:
            return None
        return self._index.get(int(unit_id))


@dataclass
class TextVectors:
    """文本向量：``texts[i]`` 对应 ``vectors[i]``"""

    texts: List[str]
    vectors: np.ndarray
    model: str = ""
    model_version: str = ""
    dim: int = 0

    def __post_init__(self) -> None:
        self.vectors = np.asarray(self.vectors, dtype=np.float32)
        if not self.dim:
            self.dim = int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    def __len__(self) -> int:
        return len(self.texts)


# ---------------------------------------------------------------------------
# 子进程
# ---------------------------------------------------------------------------


def _run(command: Sequence[str], timeout: float, cli: str) -> None:
    """跑一条 CLI 命令；失败时把 stderr 尾部带进异常（模型/数据问题都在那里）"""
    try:
        result = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            f"找不到 `{cli}` 命令：audio.mode=embedding 需要 semantic-video 的 CLI"
            f"（pip install -e <semantic-video> 后确认在 PATH 上）"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"`{cli} {command[1]}` 超过 {timeout:.0f}s 未返回") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        tail = " / ".join(detail[-3:]) if detail else "（无输出）"
        raise RuntimeError(f"`{' '.join(command)}` 执行失败（退出码 {result.returncode}）：{tail}")


def _write_config(db_path: str, path: str) -> None:
    """写一份只指定数据库路径的临时配置（JSON 字符串即合法 YAML 标量）"""
    body = f"database:\n  path: {json.dumps(db_path)}\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(body)


def _require_db(db_path: Optional[str]) -> str:
    if not db_path:
        raise ValueError(
            "audio.mode=embedding 需要素材库路径（config.yaml 的 media.database.db）"
        )
    if not os.path.exists(db_path):
        raise ValueError(f"素材库不存在: {db_path}")
    return os.path.abspath(db_path)


def _prepare_cache(cache_dir: str) -> str:
    path = cache_dir or CACHE_DIR
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# 导出 / 编码
# ---------------------------------------------------------------------------


def export_audio_vectors(
    db_path: Optional[str],
    cli: str = CLI_NAME,
    cache_dir: str = CACHE_DIR,
    timeout: float = COMMAND_TIMEOUT,
) -> AudioVectors:
    """
    现导一次音频向量（``semantic-video audio-embed``），读回 ``AudioVectors``。

    参数:
        db_path: 素材库 SQLite（本项目 config.yaml 的 media.database.db）
        cli: CLI 名或绝对路径
        cache_dir: npz / manifest 的落盘目录（每次覆盖）
        timeout: 单次命令超时（秒）

    返回:
        AudioVectors（unit_ids 与 vectors 同序）

    异常:
        RuntimeError: CLI 不可用 / 库里没有音频向量
        ValueError: 库路径缺失
    """
    db = _require_db(db_path)
    cache = _prepare_cache(cache_dir)
    npz_path = os.path.join(cache, NPZ_NAME)
    manifest_path = os.path.splitext(npz_path)[0] + ".json"

    with tempfile.TemporaryDirectory(prefix="genvideo-audio-") as tmp:
        config_path = os.path.join(tmp, "semantic-video.yaml")
        _write_config(db, config_path)
        _run(
            [cli, "-c", config_path, "audio-embed", "--out", npz_path],
            timeout=timeout,
            cli=cli,
        )

    return _load_audio(npz_path, manifest_path)


def encode_texts(
    texts: Sequence[str],
    db_path: Optional[str] = None,
    cli: str = CLI_NAME,
    cache_dir: str = CACHE_DIR,
    timeout: float = COMMAND_TIMEOUT,
) -> TextVectors:
    """
    把文稿段落编码成 CLAP 文本向量（``semantic-video audio-encode``）。

    参数:
        texts: 待编码文本（空串会被跳过，调用方需自己对齐行号）
        db_path: 素材库路径，仅用于生成临时配置（CLAP 配置与它无关）
        cli: CLI 名或绝对路径
        cache_dir: 文本向量 JSON 的落盘目录（每次覆盖）
        timeout: 单次命令超时（秒）

    返回:
        TextVectors（texts 与 vectors 同序）

    异常:
        RuntimeError: CLI 不可用 / 编码失败
        ValueError: 文本为空
    """
    cleaned = [str(text).strip() for text in texts]
    if not cleaned:
        raise ValueError("没有要编码的文本（audio.mode=embedding 需要文稿段落）")
    if any(not text for text in cleaned):
        raise ValueError("存在空段落：调用方要保证 texts 与段落一一对应")

    cache = _prepare_cache(cache_dir)
    out_path = os.path.join(cache, TEXT_NAME)

    with tempfile.TemporaryDirectory(prefix="genvideo-audio-") as tmp:
        texts_path = os.path.join(tmp, "texts.txt")
        with open(texts_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(cleaned))
        config_path = os.path.join(tmp, "semantic-video.yaml")
        _write_config(os.path.abspath(db_path) if db_path else "", config_path)
        _run(
            [
                cli, "-c", config_path,
                "audio-encode", "--texts-file", texts_path, "--out", out_path,
            ],
            timeout=timeout,
            cli=cli,
        )

    return _load_text(out_path, cleaned)


# ---------------------------------------------------------------------------
# 读回与校验
# ---------------------------------------------------------------------------


def _load_audio(npz_path: str, manifest_path: str) -> AudioVectors:
    if not os.path.exists(npz_path):
        raise RuntimeError(f"audio-embed 没有产出向量文件: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [key for key in ("unit_ids", "vectors") if key not in data]
        if missing:
            raise RuntimeError(f"{npz_path} 缺少数组: {', '.join(missing)}")
        unit_ids = np.asarray(data["unit_ids"], dtype=np.int64)
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        schema = str(data["schema"]) if "schema" in data else ""

    if schema and schema != AUDIO_SCHEMA:
        raise RuntimeError(f"音频向量契约不符: {schema}（期望 {AUDIO_SCHEMA}）")
    if unit_ids.size != vectors.shape[0]:
        raise RuntimeError(
            f"{npz_path} 的 unit_ids({unit_ids.size}) 与 vectors({vectors.shape[0]}) 行数不一致"
        )
    _check_normalized(vectors, npz_path)

    meta = _read_json(manifest_path, required=False)
    return AudioVectors(
        unit_ids=unit_ids,
        vectors=vectors,
        model=str(meta.get("model") or ""),
        model_version=str(meta.get("model_version") or ""),
        dim=int(meta.get("dim") or (vectors.shape[1] if vectors.ndim == 2 else 0)),
    )


def _load_text(json_path: str, texts: Sequence[str]) -> TextVectors:
    payload = _read_json(json_path, required=True)
    schema = str(payload.get("schema") or "")
    if schema and schema != TEXT_SCHEMA:
        raise RuntimeError(f"文本向量契约不符: {schema}（期望 {TEXT_SCHEMA}）")

    rows = payload.get("vectors") or []
    if len(rows) != len(texts):
        raise RuntimeError(
            f"文本向量条数不符：返回 {len(rows)} 条，输入 {len(texts)} 条"
        )
    vectors = np.asarray([row.get("vector") or [] for row in rows], dtype=np.float32)
    _check_normalized(vectors, json_path)
    return TextVectors(
        texts=list(texts),
        vectors=vectors,
        model=str(payload.get("model") or ""),
        model_version=str(payload.get("model_version") or ""),
        dim=int(payload.get("dim") or (vectors.shape[1] if vectors.ndim == 2 else 0)),
    )


def _read_json(path: str, required: bool) -> Dict:
    if not os.path.exists(path):
        if required:
            raise RuntimeError(f"缺少向量文件: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _check_normalized(vectors: np.ndarray, where: str) -> None:
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise RuntimeError(f"{where} 里没有向量（形状 {vectors.shape}）")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(np.abs(norms - 1.0) > UNIT_TOL):
        raise RuntimeError(
            f"{where} 的向量不是单位向量（契约要求 L2 归一化，点积才等于余弦）"
        )


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------


def cosine_scores(text_vectors: np.ndarray, audio_vectors: np.ndarray) -> np.ndarray:
    """文本 × 音频的点积矩阵（两者都已归一化，结果即余弦相似度）"""
    text = np.asarray(text_vectors, dtype=np.float32)
    audio = np.asarray(audio_vectors, dtype=np.float32)
    if text.ndim != 2 or audio.ndim != 2:
        raise ValueError(f"向量必须是二维矩阵（text={text.shape}, audio={audio.shape}）")
    if text.shape[1] != audio.shape[1]:
        raise ValueError(
            f"维度不一致：文本 {text.shape[1]} 维，音频 {audio.shape[1]} 维"
            "（文本向量必须由同一个 CLAP 模型生成）"
        )
    return text @ audio.T


def check_same_space(texts: TextVectors, audio: AudioVectors) -> None:
    """校验音频向量与文本向量出自同一模型（不通过就直接报错，不猜）"""
    if texts.model and audio.model and texts.model != audio.model:
        raise RuntimeError(
            f"文本向量模型 {texts.model} 与音频向量模型 {audio.model} 不一致，无法比较"
        )
    if (
        texts.model_version
        and audio.model_version
        and texts.model_version != audio.model_version
    ):
        raise RuntimeError(
            f"模型版本不一致：文本 {texts.model_version}，音频 {audio.model_version}"
        )
    if texts.dim and audio.dim and texts.dim != audio.dim:
        raise RuntimeError(f"维度不一致：文本 {texts.dim}，音频 {audio.dim}")


def unit_scores(
    audio: AudioVectors,
    query: np.ndarray,
    unit_ids: Sequence[int],
) -> Tuple[List[int], np.ndarray]:
    """
    一次查询只对给定素材池打分，返回 ``(命中的 unit_id 列表, 分数数组)``。

    池里没有向量的素材被跳过（库里可能只有部分单元做过 CLAP）。
    """
    ids: List[int] = []
    rows: List[np.ndarray] = []
    for unit_id in unit_ids:
        row = audio.index_of(unit_id)
        if row is None:
            continue
        ids.append(int(unit_id))
        rows.append(audio.vectors[row])
    if not rows:
        return [], np.zeros((0,), dtype=np.float32)
    matrix = np.vstack(rows)
    scores = np.asarray(query, dtype=np.float32) @ matrix.T
    return ids, scores


__all__ = [
    "AUDIO_SCHEMA",
    "CACHE_DIR",
    "CLI_NAME",
    "COMMAND_TIMEOUT",
    "TEXT_SCHEMA",
    "AudioVectors",
    "TextVectors",
    "check_same_space",
    "cosine_scores",
    "encode_texts",
    "export_audio_vectors",
    "unit_scores",
]
