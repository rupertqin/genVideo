"""
audio_mix.py 模块的单元测试（BGM / 转场音效排布）

只测「时间轴事件怎么排」，不碰 ffmpeg 与真实音频文件。
"""
import pytest

from genvideo.utils.audio_mix import (
    BGM_FADE_IN,
    BGM_FADE_OUT,
    BGM_TARGET_LOUDNESS_DB,
    build_audio_plan,
    pick_bgm,
    pick_transition_sfx,
)
from genvideo.utils.clip_utils import AudioUnit


def _unit(path, duration, role, loudness=None, name=None):
    return AudioUnit(
        audio_id="1-0",
        path=path,
        name=name or path.rsplit("/", 1)[-1],
        duration=duration,
        role=role,
        loudness_db=loudness,
    )


class TestPickBgm:
    """pick_bgm：主调取最长的那条"""

    def test_takes_longest_bgm(self):
        long_bgm = _unit("/a/bgm/rain-loop.wav", 60.0, "bgm")
        short_bgm = _unit("/a/bgm/ding.wav", 3.0, "bgm")
        assert pick_bgm([short_bgm, long_bgm]) is long_bgm

    def test_none_when_only_sfx(self):
        assert pick_bgm([_unit("/a/effect/ping.wav", 1.0, "sfx")]) is None


class TestPickTransitionSfx:
    """pick_transition_sfx：优先转场类音效，挑不到才取最短的"""

    def test_prefers_transition_hint(self):
        hinted = _unit("/a/effect/big-whoosh.wav", 6.0, "sfx")
        short = _unit("/a/effect/ping.wav", 1.0, "sfx")
        assert pick_transition_sfx([short, hinted]) is hinted

    def test_falls_back_to_shortest(self):
        long_sfx = _unit("/a/effect/birds.wav", 8.3, "sfx")
        short_sfx = _unit("/a/effect/ping.wav", 1.5, "sfx")
        assert pick_transition_sfx([long_sfx, short_sfx]) is short_sfx


class TestBuildAudioPlan:
    """build_audio_plan：BGM 铺满全片 + 音效结束在切换点"""

    def test_bgm_loops_with_gain_and_fades(self):
        plan = build_audio_plan([_unit("/a/bgm/rain.wav", 15.0, "bgm", -30.5)], 300.0)

        assert plan.bgm is not None
        assert plan.bgm.loop is True
        assert plan.bgm.duration == pytest.approx(15.0)  # 素材段长度，循环由滤镜负责
        assert plan.bgm.gain_db == pytest.approx(BGM_TARGET_LOUDNESS_DB - (-30.5))
        assert plan.bgm.fade_in == pytest.approx(BGM_FADE_IN)
        assert plan.bgm.fade_out == pytest.approx(BGM_FADE_OUT)

    def test_fades_clamped_for_short_video(self):
        plan = build_audio_plan([_unit("/a/bgm/rain.wav", 15.0, "bgm")], 2.0)

        assert plan.bgm.fade_in == pytest.approx(1.0)
        assert plan.bgm.fade_out == pytest.approx(1.0)

    def test_sfx_ends_at_each_cut(self):
        units = [
            _unit("/a/bgm/rain.wav", 15.0, "bgm"),
            _unit("/a/effect/whoosh.wav", 2.32, "sfx"),
        ]

        plan = build_audio_plan(units, 60.0, [10.0, 30.0, 59.0])

        assert [round(event.at, 2) for event in plan.sfx] == [7.68, 27.68, 56.68]
        for event in plan.sfx:
            assert event.duration == pytest.approx(2.32)

    def test_skips_cut_too_close_to_start(self):
        units = [_unit("/a/effect/whoosh.wav", 2.32, "sfx")]

        assert build_audio_plan(units, 60.0, [1.0]).sfx == []

    def test_skips_cut_at_tail(self):
        units = [_unit("/a/effect/whoosh.wav", 2.32, "sfx")]

        assert build_audio_plan(units, 60.0, [60.0]).sfx == []

    def test_no_audio_units(self):
        plan = build_audio_plan([], 60.0, [10.0])

        assert plan.bgm is None
        assert plan.sfx == []
