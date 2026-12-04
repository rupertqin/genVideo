"""
画面层面的重复与风格度量（纯计算，不调用模型）。

同片惩罚管的是「哪部电影用得多」，观众看到的却是「同一张脸、同一个场景、同一种画面」。
两件事不等价：不同影片可以有几乎相同的构图，同一部影片的两个镜头也可能完全不同。

这里提供三个轻量信号：

    pHash       64 位感知哈希 → 近似帧（同场景重拍、同一镜头相邻片段）
    风格标量    饱和度 / 边缘密度 / 主色数 → 区分动画、实拍、舞台、黑白
    离群判定    与全片中位数的偏离 → 找出夹在暗调实拍里的高饱和动画

刻意不引入视觉大模型：核对图阶段的目标是「让人看见问题」，不是自动重排。
真正要影响选片时，把这些信号并进候选打分即可。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from genvideo.utils.clip_utils import ClipInfo

# pHash 边长（8x8 低频系数 = 64 位）
HASH_SIZE = 8
# 近似帧阈值：汉明距离 ≤ 这个值视为同一画面（8 位以内对压缩和裁剪基本不敏感）
NEAR_DUPLICATE = 8
# 风格分桶的判据（宁可粗，不要误判）：
#   黑白   —— 几乎没有饱和度
#   动画感 —— 高饱和 + 弱边缘（纯色块、描边），这是实拍很难同时满足的组合
#   实拍   —— 其余
MONO_SATURATION = 0.05
ANIMATION_SATURATION = 0.60
ANIMATION_EDGES = 0.12
STYLE_LABELS = {"live": "实拍", "animation": "动画感", "mono": "黑白"}
PROFILE_CACHE_NAME = "profiles.json"


@dataclass
class FrameProfile:
    """一帧的画面的指纹与风格标量"""

    phash: int
    saturation: float     # 平均饱和度 0~1
    edges: float          # 边缘密度 0~1（Sobel 平均梯度）
    colors: int           # 主色数（量化后不同颜色个数，粗看画面复杂度）
    is_low_saturation: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "phash": str(self.phash),
            "saturation": round(self.saturation, 4),
            "edges": round(self.edges, 4),
            "colors": self.colors,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameProfile":
        return cls(
            int(data.get("phash") or 0),
            float(data.get("saturation") or 0.0),
            float(data.get("edges") or 0.0),
            int(data.get("colors") or 0),
        )


def _dct_matrix(size: int) -> np.ndarray:
    """DCT-II 变换矩阵（只算到 size×size，够 pHash 用）"""
    n = size
    k = np.arange(n).reshape(-1, 1)
    x = np.arange(n).reshape(1, -1)
    return np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n)


_DCT = _dct_matrix(32)


def phash(image: Image.Image) -> int:
    """
    感知哈希：灰度 → 32×32 → 2D DCT → 取左上 8×8 低频 → 与中位数比较成位。

    参数:
        image (Image.Image): 任意尺寸

    返回:
        int: 64 位哈希（0 表示近全黑画面）
    """
    small = image.convert("L").resize((32, 32), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.float64)
    coefficients = _DCT @ pixels @ _DCT.T
    low = coefficients[:HASH_SIZE, :HASH_SIZE].flatten()
    median = np.median(low[1:])   # 跳过直流分量，它对整体亮度敏感
    bits = 0
    for index, value in enumerate(low):
        if value > median:
            bits |= 1 << index
    return bits


def hamming(left: int, right: int) -> int:
    """两个哈希的汉明距离"""
    return bin(left ^ right).count("1")


def frame_profile(image: Image.Image) -> FrameProfile:
    """
    一帧的风格标量。

    动画/插画的特征是「高饱和 + 平坦色块 + 弱边缘」；实拍是「饱和适中 + 边缘丰富」。
    单独看某一项会误判（比如霓虹夜景也高饱和），所以三项一起给人工看，不自动下结论。
    """
    rgb = image.convert("RGB")
    small = rgb.resize((96, 54), Image.BILINEAR)
    array = np.asarray(small, dtype=np.float64) / 255.0

    maximum = array.max(axis=2)
    minimum = array.min(axis=2)
    saturation = float(np.mean((maximum - minimum) / np.maximum(maximum, 1e-6)))

    gray = array.mean(axis=2)
    grad_x = np.abs(np.diff(gray, axis=1)).mean()
    grad_y = np.abs(np.diff(gray, axis=0)).mean()
    edges = float(min(1.0, (grad_x + grad_y) * 6))

    quantized = (array * 5).astype(np.int16)
    flat = quantized[:, :, 0] * 36 + quantized[:, :, 1] * 6 + quantized[:, :, 2]
    colors = int(len(np.unique(flat)))

    return FrameProfile(
        phash=phash(rgb),
        saturation=saturation,
        edges=edges,
        colors=colors,
        is_low_saturation=saturation < 0.08,
    )


def _cache_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, PROFILE_CACHE_NAME)


def _cache_key(clip: ClipInfo) -> str:
    """键里带源文件修改时间和起点：源片被替换或重新切片后不会复用旧指纹"""
    try:
        stamp = int(os.path.getmtime(clip.video_path))
    except OSError:
        stamp = 0
    return f"{clip.clip_id}|{stamp}|{clip.start:.3f}"


def load_cache(cache_dir: str) -> Dict[str, Any]:
    path = _cache_path(cache_dir)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(cache_dir: str, cache: Dict[str, Any]) -> None:
    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(_cache_path(cache_dir), "w", encoding="utf-8") as handle:
            json.dump(cache, handle)
    except OSError:
        pass


def profile_clip(
    clip: ClipInfo,
    cache: Dict[str, Any],
    frame_getter,
) -> Optional[FrameProfile]:
    """
    取切片的画面指纹（走缓存）。

    参数:
        clip (ClipInfo): 切片
        cache (dict): load_cache 的结果，命中会就地更新
        frame_getter: 可调用 (clip) -> Image|None，负责取缩略图或抽帧

    返回:
        FrameProfile|None: 取不到画面时为 None
    """
    key = _cache_key(clip)
    cached = cache.get(key)
    if isinstance(cached, dict):
        return FrameProfile.from_dict(cached)
    image = frame_getter(clip)
    if image is None:
        return None
    profile = frame_profile(image)
    cache[key] = profile.as_dict()
    return profile


def duplicate_pairs(
    items: Sequence[Tuple[str, int, FrameProfile]],
    threshold: int = NEAR_DUPLICATE,
) -> List[Tuple[str, str, int]]:
    """
    找出近似帧对。

    参数:
        items: [(标签, clip_id 序号?, FrameProfile)] —— 实际用 (标签, 组号, Profile)
        threshold (int): 汉明距离上限

    返回:
        list[(标签A, 标签B, 距离)]: 距离升序
    """
    pairs = []
    for index in range(len(items)):
        label_a, _group_a, profile_a = items[index]
        for other in range(index + 1, len(items)):
            label_b, _group_b, profile_b = items[other]
            distance = hamming(profile_a.phash, profile_b.phash)
            if distance <= threshold:
                pairs.append((label_a, label_b, distance))
    pairs.sort(key=lambda item: item[2])
    return pairs


def style_bucket(profile: FrameProfile) -> str:
    """
    粗分画面风格：黑白 / 动画感 / 实拍。

    判据故意简单（饱和 + 边缘两个标量），因为目标是「让人看见断层」，不是精确分类。
    超现实或高度风格化的实拍可能被判成动画感——这也正要人来判断，不该自动淘汰。
    """
    if profile.saturation < MONO_SATURATION:
        return "mono"
    if profile.saturation >= ANIMATION_SATURATION and profile.edges < ANIMATION_EDGES:
        return "animation"
    return "live"


def style_composition(
    items: Sequence[Tuple[str, FrameProfile]],
) -> Tuple[Dict[str, List[str]], float, float]:
    """
    风格构成：各类各几个镜头、分别是哪些格。

    参数:
        items: [(标签, FrameProfile)]，按文稿顺序

    返回:
        (各风格 -> 标签列表, 饱和度中位, 边缘中位)
    """
    groups: Dict[str, List[str]] = {"live": [], "animation": [], "mono": []}
    for label, profile in items:
        groups.setdefault(style_bucket(profile), []).append(label)
    saturations = [profile.saturation for _, profile in items] or [0.0]
    edges = [profile.edges for _, profile in items] or [0.0]
    return groups, float(np.median(saturations)), float(np.median(edges))


def style_jumps(
    items: Sequence[Tuple[str, FrameProfile]],
) -> List[Tuple[str, str, str, str]]:
    """
    相邻镜头的风格跳变：前后都是同一类，中间突然换一类。

    这是「一段动画夹在暗调实拍里」的可测形态——单看某一镜是否动画没有意义，
    前后环境一致才叫断层。

    参数:
        items: [(标签, FrameProfile)]，按文稿顺序

    返回:
        list[(标签, 本镜风格, 前一镜风格, 后一镜风格)]
    """
    buckets = [style_bucket(profile) for _, profile in items]
    jumps = []
    for index in range(1, len(buckets) - 1):
        before, current, after = buckets[index - 1], buckets[index], buckets[index + 1]
        if current != before and current != after and before == after:
            jumps.append((items[index][0], current, before, after))
    return jumps


__all__ = [
    "FrameProfile",
    "STYLE_LABELS",
    "duplicate_pairs",
    "frame_profile",
    "hamming",
    "load_cache",
    "phash",
    "profile_clip",
    "save_cache",
    "style_bucket",
    "style_composition",
    "style_jumps",
]
