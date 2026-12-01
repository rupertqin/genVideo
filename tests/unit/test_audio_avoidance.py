"""
音效 / 转场避让旁白、选材依据持久化的单元测试。

规则来源：旁白优先级最高，音效只在「与旁白实际发声区间重叠」的那几秒降增益，
不重叠的部分保持原样；BGM 仍走 sidechain，两者不共用一套逻辑。
"""
import os

import pytest

from genvideo.audio.compile import compile_project
from genvideo.audio.model import AudioClip, AudioProject, AudioTrack
from genvideo.audio.spec import project_from_spec, spec_from_project
from genvideo.utils.audio_mix import (
    SFX_DUCK_ATTACK,
    SFX_DUCK_DB,
    SFX_DUCK_MIN_OVERLAP,
    SFX_DUCK_RELEASE,
)


def _touch(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"")
    return str(path)


def _clip(tmp_path, name, start, duration, gain_db=0.0, selection=None):
    return AudioClip(
        path=_touch(tmp_path, name),
        duration=duration,
        timeline_start=start,
        gain_db=gain_db,
        selection=selection,
    )


def _compile(tmp_path, narration, sfx=(), transition=(), total=20.0):
    tracks = [AudioTrack(role="narration", clips=list(narration))]
    if sfx:
        tracks.append(AudioTrack(role="sfx", clips=list(sfx)))
    if transition:
        tracks.append(AudioTrack(role="transition", clips=list(transition)))
    project = AudioProject(name="mix", duration=total, tracks=tracks)
    return compile_project(project)


class TestSfxAvoidance:
    def test_duck_only_inside_overlap(self, tmp_path):
        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        sfx = [_clip(tmp_path, "s.wav", 8.0, 4.0)]
        plan = _compile(tmp_path, narration, sfx)
        event = plan.track("sfx").events[0]
        # 音效起播就在旁白里（8.0 起就在说），所以没有 attack 只需在重叠处压；
        # 10.0 出旁白后用 0.15s 收回原音量
        assert event.automation == [
            (pytest.approx(8.0), SFX_DUCK_DB),
            (pytest.approx(10.0), SFX_DUCK_DB),
            (pytest.approx(10.15), 0.0),
        ]

    def test_no_overlap_keeps_gain(self, tmp_path):
        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        sfx = [_clip(tmp_path, "s.wav", 12.0, 2.0)]
        plan = _compile(tmp_path, narration, sfx)
        assert plan.track("sfx").events[0].automation == []

    def test_tiny_overlap_below_threshold_ignored(self, tmp_path):
        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        short = SFX_DUCK_MIN_OVERLAP / 2
        sfx = [_clip(tmp_path, "s.wav", 10.0 - short, short)]
        plan = _compile(tmp_path, narration, sfx)
        assert plan.track("sfx").events[0].automation == []

    def test_overlap_starting_at_event_head_has_no_attack(self, tmp_path):
        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        sfx = [_clip(tmp_path, "s.wav", 9.0, 2.0)]
        plan = _compile(tmp_path, narration, sfx)
        points = plan.track("sfx").events[0].automation
        assert points[0] == (pytest.approx(9.0), SFX_DUCK_DB)
        assert points[-1] == (pytest.approx(10.15), 0.0)

    def test_crossing_two_narration_pieces(self, tmp_path):
        narration = [
            _clip(tmp_path, "n1.m4a", 0.0, 5.0),
            _clip(tmp_path, "n2.m4a", 10.0, 5.0),
        ]
        sfx = [_clip(tmp_path, "s.wav", 4.0, 7.0)]
        plan = _compile(tmp_path, narration, sfx)
        points = plan.track("sfx").events[0].automation
        # 两段旁白各压一次，中间的 5.15~9.92 是原音量
        assert [round(t, 2) for t, _ in points] == [4.0, 5.0, 5.15, 9.92, 10.0, 11.0]
        assert [db for _, db in points] == [
            SFX_DUCK_DB, SFX_DUCK_DB, 0.0, 0.0, SFX_DUCK_DB, SFX_DUCK_DB
        ]

    def test_transition_track_uses_same_rule(self, tmp_path):
        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        transition = [_clip(tmp_path, "t.wav", 9.5, 2.0)]
        plan = _compile(tmp_path, narration, transition=transition)
        points = plan.track("transition").events[0].automation
        assert points[0] == (pytest.approx(9.5), SFX_DUCK_DB)
        assert points[-1] == (pytest.approx(10.15), 0.0)

    def test_music_keeps_sidechain_instead_of_timeline(self, tmp_path):
        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        music = [_clip(tmp_path, "m.mp3", 0.0, 10.0)]
        project = AudioProject(
            name="mix",
            duration=20.0,
            tracks=[
                AudioTrack(role="narration", clips=narration),
                AudioTrack(role="music", clips=music),
            ],
        )
        plan = compile_project(project)
        assert plan.track("music").events[0].automation == []
        assert plan.track("music").duck_under_narration is True

    def test_attack_and_release_are_short(self):
        assert 0 < SFX_DUCK_ATTACK <= 0.2
        assert 0 < SFX_DUCK_RELEASE <= 0.3


class TestEventAutomationRender:
    def test_event_chain_appends_volume_after_delay(self, tmp_path):
        from genvideo.render.ffmpeg import _event_chain
        from genvideo.utils.audio_mix import AudioEvent

        event = AudioEvent(
            path=_touch(tmp_path, "s.wav"),
            at=9.0,
            duration=2.0,
            automation=[(9.0, SFX_DUCK_DB), (10.0, SFX_DUCK_DB), (10.15, 0.0)],
        )
        chain = _event_chain("[src]", event)
        assert "adelay=9000" in chain
        # 包络必须排在 adelay 之后（时间点是项目时间轴）
        assert chain.index("adelay") < chain.index("volume=volume=")

    def test_no_automation_keeps_chain_simple(self, tmp_path):
        from genvideo.render.ffmpeg import _event_chain
        from genvideo.utils.audio_mix import AudioEvent

        event = AudioEvent(path=_touch(tmp_path, "s.wav"), at=0.0, duration=2.0)
        assert "volume=volume=" not in _event_chain("[src]", event)


class TestFilterGraphIntegration:
    """compile → renderer 的衔接：避让包络必须真的进到 ffmpeg 滤镜图里"""

    def test_graph_contains_duck_envelope(self, tmp_path):
        from genvideo.render.ffmpeg import _build_audio_filters

        narration = [_clip(tmp_path, "n.m4a", 0.0, 10.0)]
        sfx = [_clip(tmp_path, "s.wav", 8.0, 4.0)]
        plan = _compile(tmp_path, narration, sfx)
        source_index = {
            event.path: index
            for index, event in enumerate(
                list(plan.narration) + [e for track in plan.tracks for e in track.events]
            )
        }
        filters, label = _build_audio_filters(
            plan.narration, plan.tracks, plan.duration, source_index
        )
        assert label == "[aout]"
        # 音效那一路带上了 6dB 的线性包络（0.501 而不是静态 volume=-6dB）
        assert "volume=volume=" in filters
        assert "0.501" in filters

    def test_no_envelope_when_no_overlap(self, tmp_path):
        from genvideo.render.ffmpeg import _build_audio_filters

        narration = [_clip(tmp_path, "n.m4a", 0.0, 5.0)]
        sfx = [_clip(tmp_path, "s.wav", 8.0, 2.0)]
        plan = _compile(tmp_path, narration, sfx)
        source_index = {
            event.path: index
            for index, event in enumerate(
                list(plan.narration) + [e for track in plan.tracks for e in track.events]
            )
        }
        filters, _ = _build_audio_filters(
            plan.narration, plan.tracks, plan.duration, source_index
        )
        assert "volume=volume=" not in filters


class TestSelectionProvenance:
    def test_round_trip_through_spec(self, tmp_path):
        selection = {
            "method": "clap",
            "reason": "整篇段落向量的平均",
            "score": 0.4173,
            "model": "laion/clap-htsat-unfused",
        }
        project = AudioProject(
            name="spec",
            duration=10.0,
            tracks=[
                AudioTrack(
                    role="music",
                    clips=[
                        AudioClip(
                            path="/tmp/m.mp3",
                            duration=10.0,
                            selection=selection,
                        )
                    ],
                )
            ],
        )
        spec = spec_from_project(project)
        assert spec["tracks"][0]["clips"][0]["selection"] == selection

        again = project_from_spec(spec)
        assert again.tracks[0].clips[0].selection == selection

    def test_legacy_spec_without_selection(self):
        spec = {
            "name": "legacy",
            "tracks": [
                {
                    "role": "music",
                    "clips": [{"path": "/tmp/m.mp3", "duration": 10.0}],
                }
            ],
        }
        project = project_from_spec(spec)
        assert project.tracks[0].clips[0].selection is None
        # 再序列化也不会凭空造出这个字段
        assert "selection" not in spec_from_project(project)["tracks"][0]["clips"][0]

    def test_broken_selection_does_not_block_render(self, tmp_path):
        spec = {
            "name": "broken",
            "tracks": [
                {
                    "role": "music",
                    "clips": [
                        {
                            "path": _touch(tmp_path, "m.mp3"),
                            "duration": 10.0,
                            "selection": {"method": "", "reason": "空方法"},
                        }
                    ],
                }
            ],
        }
        project = project_from_spec(spec)
        assert project.tracks[0].clips[0].selection is None

    def test_llm_reason_recorded(self, tmp_path):
        from genvideo.audio.script import script_to_project

        beats = [
            {
                "quote": "q0",
                "start": 0.0,
                "end": 10.0,
                "music": {"unit": "1-0"},
                "ambience": None,
                "sfx": [],
                "hold": None,
                "transition": False,
                "why": "开场用钢琴建立沉思基调",
            }
        ]
        units = [
            _unit("1-0", "music", 60.0, "钢琴", -18.0),
        ]
        project, _ = script_to_project(
            beats, units, "demo", 10.0, model_name="deepseek-chat"
        )
        selection = project.track("music").clips[0].selection
        assert selection == {
            "method": "llm",
            "reason": "开场用钢琴建立沉思基调",
            "model": "deepseek-chat",
        }


def _unit(audio_id, role, duration, name, loudness_db):
    from genvideo.utils.clip_utils import AudioUnit

    return AudioUnit(
        audio_id=audio_id,
        path=f"/tmp/{audio_id}.wav",
        name=name,
        duration=duration,
        role=role,
        start=0.0,
        end=duration,
        loudness_db=loudness_db,
    )
