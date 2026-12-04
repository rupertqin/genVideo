"""
画面重复与风格度量：pHash、近似帧对、风格离群。

全部用合成图测试，不依赖真实素材；重点是「同画面→距离接近 0」「不同画面→距离大」
这两条方向性判断，以及缓存键随源文件变化。
"""
import os

import numpy as np
from PIL import Image, ImageDraw

from genvideo.utils import visual_similarity as vs
from genvideo.utils.clip_utils import ClipInfo


def _clip(clip_id="1-0", path="/v.mp4", start=0.0):
    return ClipInfo(clip_id, path, start, start + 5, 5.0, "描述")


def _gradient(size=(320, 180)):
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for x in range(size[0]):
        draw.line([(x, 0), (x, size[1])], fill=(x * 255 // size[0], 80, 160))
    return image


def _flat(color=(40, 40, 40), size=(320, 180)):
    return Image.new("RGB", size, color)


def _photo(seed=0, size=(320, 180)):
    """模拟实拍：纹理丰富（边缘高）、饱和度中等"""
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 200, (size[1], size[0]), dtype=np.uint8)
    array = np.stack([base, (base * 0.8).astype(np.uint8), (base * 0.6).astype(np.uint8)], axis=2)
    return Image.fromarray(array)


class TestHash:
    def test_same_image_zero_distance(self):
        image = _gradient()
        assert vs.hamming(vs.phash(image), vs.phash(image)) == 0

    def test_resized_copy_still_similar(self):
        image = _gradient()
        smaller = image.resize((160, 90))
        assert vs.hamming(vs.phash(image), vs.phash(smaller)) <= vs.NEAR_DUPLICATE

    def test_different_images_far(self):
        left = _gradient()
        right = Image.new("RGB", left.size)
        draw = ImageDraw.Draw(right)
        draw.rectangle([20, 20, 300, 160], fill=(250, 250, 240))
        assert vs.hamming(vs.phash(left), vs.phash(right)) > vs.NEAR_DUPLICATE


class TestProfile:
    def test_animation_like_is_saturated_and_flat(self):
        animation = Image.new("RGB", (320, 180), (30, 20, 120))
        draw = ImageDraw.Draw(animation)
        draw.ellipse([80, 40, 240, 140], fill=(120, 40, 200))
        cartoon = vs.frame_profile(animation)
        live = vs.frame_profile(_gradient())
        assert cartoon.saturation > live.saturation

    def test_frame_profile_roundtrip(self):
        profile = vs.frame_profile(_gradient())
        restored = vs.FrameProfile.from_dict(profile.as_dict())
        assert restored.phash == profile.phash
        assert restored.colors == profile.colors


class TestClipCache:
    def test_cached_by_source_mtime(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        clip = _clip(path=str(video))
        calls = {"n": 0}

        def getter(_clip):
            calls["n"] += 1
            return _gradient()

        cache = {}
        first = vs.profile_clip(clip, cache, getter)
        second = vs.profile_clip(clip, cache, getter)
        assert calls["n"] == 1          # 第二次走缓存
        assert first.phash == second.phash

        os.utime(video, (1, 1))         # 源文件变了 → 键变 → 重新计算
        vs.profile_clip(clip, cache, getter)
        assert calls["n"] == 2

    def test_missing_frame_returns_none(self):
        assert vs.profile_clip(_clip(), {}, lambda _clip: None) is None


class TestReports:
    def test_duplicate_pairs_found(self):
        image = _gradient()
        items = [
            ("#1", 0, vs.frame_profile(image)),
            ("#2", 0, vs.frame_profile(image)),
            ("#3", 0, vs.frame_profile(_flat())),
        ]
        pairs = vs.duplicate_pairs(items)
        assert ("#1", "#2", 0) in pairs

    def test_style_buckets(self):
        flat_color = vs.frame_profile(Image.new("RGB", (320, 180), (255, 255, 0)))
        assert vs.style_bucket(flat_color) == "animation"

        mono = vs.frame_profile(Image.new("RGB", (320, 180), (30, 30, 30)))
        assert vs.style_bucket(mono) == "mono"

        assert vs.style_bucket(vs.frame_profile(_photo())) == "live"

    def test_composition_counts(self):
        items = [("#1", vs.frame_profile(_photo())),
                 ("#2", vs.frame_profile(Image.new("RGB", (320, 180), (255, 255, 0))))]
        groups, _sat, _edge = vs.style_composition(items)
        assert groups["live"] == ["#1"]
        assert groups["animation"] == ["#2"]

    def test_style_jump_detected(self):
        """动画夹在实拍中间才算跳变；放在开头不算"""
        live = vs.frame_profile(_photo())
        anime = vs.frame_profile(Image.new("RGB", (320, 180), (255, 255, 0)))
        middle = [("#1", live), ("#2", anime), ("#3", live)]
        assert [jump[0] for jump in vs.style_jumps(middle)] == ["#2"]
        edge = [("#1", anime), ("#2", live), ("#3", live)]
        assert vs.style_jumps(edge) == []
