"""
音频工程（model / store / spec / autobuild / compile / runtime）的单元测试。

只测数据模型与编译结果，不碰 ffmpeg、不解码真实音频。
"""

import numpy as np
import pytest

from genvideo.audio.autobuild import (
    AMBIENCE_TARGET_LOUDNESS_DB,
    MUSIC_FADE,
    MUSIC_TARGET_LOUDNESS_DB,
    build_embedding_project,
    pick_transition_sfx,
)
from genvideo.audio.compile import compile_project
from genvideo.audio.embed import AudioVectors, TextVectors
from genvideo.audio.model import (
    AudioClip,
    AudioProject,
    AudioTrack,
    AutomationPoint,
)
from genvideo.audio.runtime import prepare_project, project_cells, shift_cues
from genvideo.audio.spec import load_spec, project_from_spec, save_spec, spec_from_project
from genvideo.utils.clip_utils import AudioUnit
from genvideo.utils.subtitle_utils import SubtitleCue


def _unit(path, duration, role, loudness=None, name=None, asset_id=1, unit_id=1):
    return AudioUnit(
        audio_id=f"{asset_id}-0",
        path=path,
        name=name or path.rsplit("/", 1)[-1],
        duration=duration,
        role=role,
        loudness_db=loudness,
        asset_id=asset_id,
        unit_id=unit_id,
    )


def _narration(duration=60.0, at=0.0, source_start=0.0, path="/tmp/story.m4a"):
    return AudioClip(
        path=path, duration=duration, timeline_start=at, source_start=source_start
    )


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class TestAudioClip:
    def test_rejects_non_positive_duration(self):
        with pytest.raises(ValueError):
            AudioClip(path="/tmp/a.wav", duration=0)

    def test_rejects_missing_path(self):
        with pytest.raises(ValueError):
            AudioClip(path="", duration=1.0)

    def test_source_end_tracks_source_offset(self):
        clip = AudioClip(path="/tmp/a.wav", duration=5.0, source_start=10.0)
        assert clip.source_end == pytest.approx(15.0)

    def test_anchor_resolves_to_beat_time(self):
        clip = AudioClip(path="/tmp/a.wav", duration=2.0, anchor={"beat": "forest_in", "offset": 7.0})
        clip.resolve_anchor({"forest_in": 8.0})
        assert clip.timeline_start == pytest.approx(15.0)

    def test_unknown_beat_raises(self):
        clip = AudioClip(path="/tmp/a.wav", duration=2.0, anchor={"beat": "nope"})
        with pytest.raises(ValueError, match="未定义的叙事节拍"):
            clip.resolve_anchor({})


class TestAudioTrack:
    def test_unknown_role_rejected(self):
        with pytest.raises(ValueError, match="未知的轨道角色"):
            AudioTrack(role="drums")

    def test_duck_and_dip_default_by_role(self):
        assert AudioTrack(role="music").should_duck() is True
        assert AudioTrack(role="ambience").should_duck() is True
        assert AudioTrack(role="sfx").should_duck() is False
        assert AudioTrack(role="transition").should_dip() is False

    def test_explicit_flags_override_defaults(self):
        assert AudioTrack(role="music", duck_under_narration=False).should_duck() is False
        assert AudioTrack(role="sfx", dip_under_transition=True).should_dip() is True


class TestAudioProject:
    def _project(self):
        return AudioProject(
            name="demo",
            tracks=[
                AudioTrack(role="narration", clips=[_narration(20.0, at=10.0)]),
                AudioTrack(
                    role="music",
                    clips=[AudioClip(path="/tmp/bgm.wav", duration=15.0, loop=True)],
                ),
            ],
            tail_seconds=2.0,
        )

    def test_duration_ignores_looped_clips(self):
        project = self._project()
        # 循环剪辑的 duration 是时间轴占用（15s），够不到这里：项目结尾由旁白 + 留白决定
        assert project.resolved_duration() == pytest.approx(32.0)

    def test_explicit_duration_wins(self):
        project = self._project()
        project.duration = 100.0
        assert project.resolved_duration() == pytest.approx(100.0)

    def test_map_source_time_through_offsets(self):
        project = AudioProject(
            name="demo",
            tracks=[AudioTrack(role="narration", clips=[_narration(20.0, at=10.0, source_start=30.0)])],
        )
        assert project.map_source_time(35.0) == pytest.approx(15.0)
        assert project.map_source_time(50.0) == pytest.approx(30.0)  # 正好源结尾
        assert project.map_source_time(10.0) is None

    def test_narration_gaps(self):
        project = AudioProject(
            name="demo",
            duration=100.0,
            tracks=[
                AudioTrack(
                    role="narration",
                    clips=[_narration(20.0, at=10.0), _narration(20.0, at=50.0, source_start=20.0)],
                )
            ],
        )
        assert project.narration_gaps() == [(0.0, 10.0), (30.0, 50.0), (70.0, 100.0)]


# ---------------------------------------------------------------------------
# spec（YAML / JSON 导入导出）
# ---------------------------------------------------------------------------

class TestSpec:
    SPEC = {
        "name": "forest_night",
        "tail_seconds": 1.0,
        "anchors": {"door_open": 3.0, "forest_in": 8.0},
        "tracks": [
            {
                "role": "narration",
                "clips": [{"path": "/tmp/story.m4a", "timeline_start": 0, "duration": 60}],
            },
            {
                "role": "ambience",
                "name": "森林风声",
                "gain_db": -6,
                "duck_under_narration": False,
                "clips": [
                    {"path": "/tmp/wind.wav", "timeline_start": 0, "duration": 60,
                     "fade_in": 3, "loop": True}
                ],
                "automation": [{"t": 0, "value_db": -12}, {"t": 12, "value_db": 0}],
            },
        ],
    }

    def test_project_from_spec(self):
        project = project_from_spec(self.SPEC)
        assert project.name == "forest_night"
        assert project.tail_seconds == pytest.approx(1.0)
        assert project.anchors() == {"door_open": 3.0, "forest_in": 8.0}

        ambience = project.track("ambience")
        assert ambience.name == "森林风声"
        assert ambience.should_duck() is False
        assert ambience.clips[0].loop is True
        assert [point.value_db for point in ambience.automation] == [-12.0, 0.0]

    def test_missing_name_rejected(self):
        with pytest.raises(ValueError, match="缺少 name"):
            project_from_spec({"tracks": [{"role": "narration", "clips": []}]})

    def test_unknown_role_rejected(self):
        with pytest.raises(ValueError, match="角色未知"):
            project_from_spec({"name": "x", "tracks": [{"role": "drums"}]})

    def test_clip_without_duration_rejected(self):
        with pytest.raises(ValueError, match="缺少 duration"):
            project_from_spec(
                {
                    "name": "x",
                    "tracks": [{"role": "sfx", "clips": [{"path": "/tmp/a.wav"}]}],
                }
            )

    def test_yaml_roundtrip(self, tmp_path):
        path = tmp_path / "project.yaml"
        save_spec(project_from_spec(self.SPEC), str(path))

        again = project_from_spec(load_spec(str(path)))
        assert again.name == "forest_night"
        assert again.track("ambience").clips[0].fade_in == pytest.approx(3.0)

    def test_spec_from_project_omits_defaults(self):
        project = AudioProject(name="plain")
        project.ensure_track("narration").clips.append(_narration(10.0))
        spec = spec_from_project(project)
        assert spec["tracks"][0]["clips"][0] == {"path": "/tmp/story.m4a", "duration": 10.0}

    def test_loop_clip_keeps_source_length(self, tmp_path):
        """循环剪辑的素材段长度要写进规格，否则重新导入会退化成整段循环"""
        project = AudioProject(name="loop", duration=60.0)
        project.ensure_track("narration").clips.append(_narration(60.0))
        project.track("narration").clips[0].path = "/tmp/story.m4a"
        project.ensure_track("music").clips.append(
            AudioClip(path="/tmp/bgm.wav", duration=60.0, source_length=15.0, loop=True)
        )
        path = str(tmp_path / "loop.yaml")
        save_spec(project, path)

        spec = load_spec(path)
        music_spec = next(track for track in spec["tracks"] if track["role"] == "music")
        assert music_spec["clips"][0]["source_length"] == pytest.approx(15.0)

        loaded = project_from_spec(spec)
        clip = loaded.track("music").clips[0]
        assert clip.source_length == pytest.approx(15.0)
        assert clip.duration == pytest.approx(60.0)
        assert clip.material_length == pytest.approx(15.0)

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_spec("/tmp/definitely-not-here.yaml")


# ---------------------------------------------------------------------------
# autobuild（向量编排：段落 ↔ 素材）
# ---------------------------------------------------------------------------

def _audio_vectors(pairs):
    """pairs: [(unit_id, [分量...]), ...]；向量已归一化，点积即余弦"""
    ids = [unit_id for unit_id, _ in pairs]
    rows = [np.asarray(vector, dtype=np.float32) for _, vector in pairs]
    rows = [row / np.linalg.norm(row) for row in rows]
    return AudioVectors(unit_ids=np.asarray(ids, dtype=np.int64), vectors=np.vstack(rows))


def _text_vectors(texts, vectors):
    rows = [np.asarray(vector, dtype=np.float32) for vector in vectors]
    rows = [row / np.linalg.norm(row) for row in rows]
    return TextVectors(texts=list(texts), vectors=np.vstack(rows))


def _beats(*spans):
    """spans: [(start, end), ...] → 段落节拍"""
    return [
        {"quote": f"q{index}", "text": f"段落{index}", "start": start, "end": end}
        for index, (start, end) in enumerate(spans)
    ]


class TestEmbeddingBuilder:
    def test_music_picks_best_match_and_normalizes_gain(self):
        units = [
            _unit("/a/bgm/rain.wav", 60.0, "music", -30.5, unit_id=1),
            _unit("/a/bgm/piano.wav", 60.0, "music", -20.0, unit_id=2),
        ]
        audio = _audio_vectors([(1, [1.0, 0.0]), (2, [0.0, 1.0])])
        texts = _text_vectors(["钢琴"], [[0.0, 1.0]])

        project, _ = build_embedding_project(
            units, _beats((0.0, 300.0)), audio, texts, [_narration(300.0)], 300.0
        )
        clip = project.track("music").clips[0]
        assert clip.path == "/a/bgm/piano.wav"
        assert clip.loop is True
        assert clip.duration == pytest.approx(300.0)
        assert clip.gain_db == pytest.approx(MUSIC_TARGET_LOUDNESS_DB + 20.0)
        assert clip.fade_in == pytest.approx(MUSIC_FADE[0])
        assert clip.fade_out == pytest.approx(MUSIC_FADE[1])

    def test_music_uses_whole_script_average(self):
        units = [
            _unit("/a/bgm/a.wav", 60.0, "music", unit_id=1),
            _unit("/a/bgm/b.wav", 60.0, "music", unit_id=2),
        ]
        audio = _audio_vectors([(1, [1.0, 0.0]), (2, [0.0, 1.0])])
        # 第一段最像 b，但整篇平均明显偏 a：音乐按整篇选，不跟着单段走
        texts = _text_vectors(["一", "二", "三"], [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])

        project, _ = build_embedding_project(
            units, _beats((0.0, 10.0), (10.0, 20.0), (20.0, 30.0)),
            audio, texts, [_narration(30.0)], 30.0,
        )
        clips = project.track("music").clips
        assert [clip.path for clip in clips] == ["/a/bgm/a.wav"]  # 整片一条主调
        assert clips[0].timeline_start == pytest.approx(0.0)
        assert clips[0].duration == pytest.approx(30.0)

    def test_ambience_only_at_best_paragraph(self):
        units = [_unit("/a/ambience/rain.wav", 60.0, "ambience", -18.0, unit_id=5)]
        audio = _audio_vectors([(5, [0.0, 1.0])])
        # 只有第 2 段对得上环境声：环境声只在那一段铺一次
        texts = _text_vectors(["一", "二", "三"], [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        project, _ = build_embedding_project(
            units, _beats((0.0, 10.0), (10.0, 20.0), (20.0, 30.0)),
            audio, texts, [_narration(30.0)], 30.0,
        )
        clips = project.track("ambience").clips
        assert len(clips) == 1
        assert clips[0].timeline_start == pytest.approx(10.0)
        assert clips[0].gain_db == pytest.approx(AMBIENCE_TARGET_LOUDNESS_DB + 18.0)

    def test_ambience_limited_to_one_scene(self):
        units = [_unit("/a/ambience/rain.wav", 60.0, "ambience", unit_id=5)]
        audio = _audio_vectors([(5, [0.0, 1.0])])
        texts = _text_vectors(["一", "二", "三"], [[0.0, 1.0]] * 3)
        project, _ = build_embedding_project(
            units, _beats((0.0, 10.0), (10.0, 20.0), (20.0, 30.0)),
            audio, texts, [_narration(30.0)], 30.0,
        )
        assert len(project.track("ambience").clips) == 1

    def test_sfx_hits_are_limited_and_spaced(self):
        units = [_unit("/a/effect/ding.wav", 5.0, "sfx", unit_id=9)]
        audio = _audio_vectors([(9, [0.0, 1.0])])
        texts = _text_vectors(["一", "二", "三", "四"], [[0.0, 1.0]] * 4)
        project, _ = build_embedding_project(
            units, _beats((0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 20.0)),
            audio, texts, [_narration(20.0)], 20.0,
        )
        clips = project.track("sfx").clips
        # 间距 2s < SFX_MIN_GAP，只留最先的一段，且时长截到段落长度
        assert len(clips) == 1
        assert clips[0].timeline_start == pytest.approx(0.0)
        assert clips[0].duration == pytest.approx(2.0)
        assert clips[0].loop is False

    def test_sfx_limited_to_quota(self):
        units = [_unit("/a/effect/ding.wav", 1.0, "sfx", unit_id=9)]
        audio = _audio_vectors([(9, [0.0, 1.0])])
        texts = _text_vectors(["一"] * 6, [[0.0, 1.0]] * 6)
        project, _ = build_embedding_project(
            units,
            _beats(*[(index * 20.0, index * 20.0 + 20.0) for index in range(6)]),
            audio, texts, [_narration(120.0)], 120.0,
        )
        assert len(project.track("sfx").clips) == 3  # SFX_HITS

    def test_transition_ends_at_each_cut(self):
        units = [_unit("/a/effect/whoosh.wav", 2.32, "sfx", unit_id=3)]
        audio = _audio_vectors([(3, [0.0, 1.0])])
        texts = _text_vectors(["段落"], [[0.0, 1.0]])
        project, _ = build_embedding_project(
            units, _beats((0.0, 60.0)), audio, texts, [_narration(60.0)], 60.0,
            cut_points=[10.0, 30.0, 59.0],
        )
        starts = [round(clip.timeline_start, 2) for clip in project.track("transition").clips]
        assert starts == [7.68, 27.68, 56.68]

    def test_skips_cut_too_close_to_start_or_tail(self):
        units = [_unit("/a/effect/whoosh.wav", 2.32, "sfx", unit_id=3)]
        audio = _audio_vectors([(3, [0.0, 1.0])])
        texts = _text_vectors(["段落"], [[0.0, 1.0]])
        project, _ = build_embedding_project(
            units, _beats((0.0, 60.0)), audio, texts, [_narration(60.0)], 60.0,
            cut_points=[1.0, 60.0],
        )
        assert project.track("transition") is None

    def test_no_units_gives_narration_only(self):
        project, warnings = build_embedding_project(
            [], _beats((0.0, 60.0)), _audio_vectors([(1, [1.0, 0.0])]),
            _text_vectors(["段落"], [[1.0, 0.0]]), [_narration(60.0)], 60.0,
        )
        assert [track.role for track in project.tracks] == ["narration"]
        assert any("音乐轨留空" in line for line in warnings)

    def test_rule_inserts_hold_and_grows_total(self):
        units = [_unit("/a/bgm/a.wav", 60.0, "music", unit_id=1)]
        audio = _audio_vectors([(1, [1.0, 0.0])])
        texts = _text_vectors(["一", "二", "三", "四"], [[1.0, 0.0]] * 4)
        beats = _beats((0.0, 60.0), (60.0, 120.0), (120.0, 180.0), (180.0, 240.0))

        project, _ = build_embedding_project(
            units, beats, audio, texts, [_narration(240.0)], 240.0
        )
        # 每 ~120s 停一拍、5s，片尾不留
        assert project.resolved_duration() == pytest.approx(245.0)
        assert len(project.track("narration").clips) == 2  # 旁白被留白切成两段
        music = project.track("music").clips
        assert len(music) == 1  # solo=music：音乐不断
        assert music[0].duration == pytest.approx(245.0)

    def test_hold_on_ambience_scene_lets_ambience_solo(self):
        units = [
            _unit("/a/bgm/a.wav", 60.0, "music", unit_id=1),
            _unit("/a/ambience/rain.wav", 60.0, "ambience", unit_id=2),
        ]
        audio = _audio_vectors([(1, [1.0, 0.0]), (2, [0.0, 1.0])])
        # 第 2 段（60~120s）是环境声场景，正好是留白所在，于是让环境声独占
        texts = _text_vectors("一二三四", [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
        beats = _beats((0.0, 60.0), (60.0, 120.0), (120.0, 180.0), (180.0, 240.0))

        project, _ = build_embedding_project(
            units, beats, audio, texts, [_narration(240.0)], 240.0
        )
        assert project.resolved_duration() == pytest.approx(245.0)
        music = project.track("music").clips
        assert [clip.duration for clip in music] == pytest.approx([120.0, 120.0])
        assert music[1].timeline_start == pytest.approx(125.0)
        ambience = project.track("ambience").clips
        assert len(ambience) == 1
        assert ambience[0].duration == pytest.approx(65.0)  # 段 60s + 留白 5s

    def test_text_vector_count_must_match_beats(self):
        units = [_unit("/a/bgm/a.wav", 60.0, "music", unit_id=1)]
        audio = _audio_vectors([(1, [1.0, 0.0])])
        texts = _text_vectors(["一"], [[1.0, 0.0]])
        with pytest.raises(ValueError, match="段落数"):
            build_embedding_project(
                units, _beats((0.0, 10.0), (10.0, 20.0)), audio, texts,
                [_narration(20.0)], 20.0,
            )


class TestTransitionPick:
    def test_transition_prefers_neutral_hint(self):
        hinted = _unit("/a/effect/big-whoosh.wav", 6.0, "sfx")
        short = _unit("/a/effect/ping.wav", 1.0, "sfx")
        # 中性风声优先，哪怕更长的 ping 更短
        assert pick_transition_sfx([short, hinted]) is hinted

    def test_no_neutral_material_gives_none(self):
        long_sfx = _unit("/a/effect/drum-sting.wav", 8.3, "sfx")
        short_sfx = _unit("/a/effect/ping.wav", 1.5, "sfx")
        assert pick_transition_sfx([long_sfx, short_sfx]) is None

    def test_legacy_rule_falls_back_to_shortest(self):
        long_sfx = _unit("/a/effect/birds.wav", 8.3, "sfx")
        short_sfx = _unit("/a/effect/ping.wav", 1.5, "sfx")
        assert pick_transition_sfx([long_sfx, short_sfx], neutral_only=False) is short_sfx


# ---------------------------------------------------------------------------
# compile
# ---------------------------------------------------------------------------

class TestCompile:
    @staticmethod
    def _touch(tmp_path, name):
        """编译会检查源文件是否存在，测试里先落一个空文件"""
        path = tmp_path / name
        path.write_bytes(b"")
        return str(path)

    def test_narration_is_required(self, tmp_path):
        project = AudioProject(name="x", duration=10.0)
        project.ensure_track("music").clips.append(
            AudioClip(path=self._touch(tmp_path, "bgm.wav"), duration=10.0)
        )
        with pytest.raises(ValueError, match="没有旁白轨"):
            compile_project(project)

    def test_maps_tracks_and_flags(self, tmp_path):
        story = self._touch(tmp_path, "story.m4a")
        project = AudioProject(name="x", duration=60.0)
        project.ensure_track("narration").clips.append(_narration(60.0, path=story))
        music = project.ensure_track("music", gain_db=-3.0)
        music.clips.append(
            AudioClip(path=self._touch(tmp_path, "bgm.wav"), duration=15.0, loop=True)
        )
        music.automation.append(AutomationPoint(t=5.0, value_db=-6.0))

        plan = compile_project(project)
        assert plan.duration == pytest.approx(60.0)
        assert len(plan.narration) == 1
        assert [track.role for track in plan.tracks] == ["music"]

        track = plan.tracks[0]
        assert track.duck_under_narration is True
        assert track.dip_under_transition is True
        assert track.gain_db == pytest.approx(-3.0)
        assert track.automation == [(5.0, -6.0)]

    def test_muted_track_is_dropped(self, tmp_path):
        project = AudioProject(name="x", duration=60.0)
        project.ensure_track("narration").clips.append(
            _narration(60.0, path=self._touch(tmp_path, "story.m4a"))
        )
        music = project.ensure_track("music")
        music.muted = True
        music.clips.append(
            AudioClip(path=self._touch(tmp_path, "bgm.wav"), duration=15.0, loop=True)
        )

        assert compile_project(project).tracks == []

    def test_clip_overflowing_project_raises(self, tmp_path):
        """非旁白剪辑越过项目结尾要报错（旁白被 --duration 截断属于正常剪切）"""
        project = AudioProject(name="x", duration=10.0)
        project.ensure_track("narration").clips.append(
            _narration(10.0, path=self._touch(tmp_path, "story.m4a"))
        )
        sfx = project.ensure_track("sfx")
        sfx.clips.append(
            AudioClip(path=self._touch(tmp_path, "boom.wav"), duration=20.0, timeline_start=5.0)
        )

        with pytest.raises(ValueError, match="超出项目总时长"):
            compile_project(project)

    def test_duration_limit_truncates_instead_of_raising(self, tmp_path):
        """--duration 截断：越过截断点的剪辑整条丢弃，不算越界错误"""
        project = AudioProject(name="x", duration=60.0)
        project.ensure_track("narration").clips.append(
            _narration(60.0, path=self._touch(tmp_path, "story.m4a"))
        )
        sfx = project.ensure_track("sfx")
        sfx.clips.append(
            AudioClip(path=self._touch(tmp_path, "a.wav"), duration=1.0, timeline_start=5.0)
        )
        sfx.clips.append(
            AudioClip(path=self._touch(tmp_path, "b.wav"), duration=1.0, timeline_start=50.0)
        )

        plan = compile_project(project, duration=20.0)
        assert plan.duration == pytest.approx(20.0)
        assert [event.at for event in plan.tracks[0].events] == [5.0]

    def test_anchor_resolved_at_compile(self, tmp_path):
        project = AudioProject(name="x", duration=60.0, meta={"anchors": {"impact": 35.0}})
        project.ensure_track("narration").clips.append(
            _narration(60.0, path=self._touch(tmp_path, "story.m4a"))
        )
        sfx = project.ensure_track("sfx")
        sfx.clips.append(
            AudioClip(
                path=self._touch(tmp_path, "impact.wav"), duration=2.0,
                anchor={"beat": "impact", "offset": -0.5},
            )
        )

        plan = compile_project(project)
        assert plan.tracks[0].events[0].at == pytest.approx(34.5)

    def test_missing_source_file_is_skipped(self, tmp_path, capsys):
        """素材库会被人重新整理目录：轨道上失效的剪辑跳过，不阻塞出片"""
        project = AudioProject(name="x", duration=60.0)
        project.ensure_track("narration").clips.append(
            _narration(60.0, path=self._touch(tmp_path, "story.m4a"))
        )
        music = project.ensure_track("music")
        music.clips.append(AudioClip(path="/tmp/gone-bgm.wav", duration=15.0, loop=True))

        plan = compile_project(project)
        assert plan.tracks == []
        assert "源文件不存在，已跳过" in capsys.readouterr().out

    def test_missing_narration_raises(self):
        project = AudioProject(name="x", duration=60.0)
        project.ensure_track("narration").clips.append(_narration(60.0, path="/tmp/gone.m4a"))

        with pytest.raises(ValueError, match="旁白素材全部不存在"):
            compile_project(project)


# ---------------------------------------------------------------------------
# runtime（工程准备 / 时间映射）
# ---------------------------------------------------------------------------

class TestProjectCells:
    def test_maps_switch_points_and_adds_gaps(self):
        project = AudioProject(
            name="x",
            duration=100.0,
            tracks=[
                AudioTrack(
                    role="narration",
                    clips=[_narration(20.0, at=10.0), _narration(20.0, at=50.0, source_start=20.0)],
                )
            ],
        )
        # 源时间 5 → 项目 15；源时间 25 → 项目 55
        cells = project_cells(project, [5.0, 25.0], 100.0)
        assert cells == [10.0, 15.0, 30.0, 50.0, 55.0, 70.0]

    def test_drops_points_outside_narration(self):
        project = AudioProject(
            name="x", duration=60.0,
            tracks=[AudioTrack(role="narration", clips=[_narration(60.0)])],
        )
        assert project_cells(project, [10.0, 10.05], 60.0) == [10.0]


class TestShiftCues:
    def test_offsets_and_clamps(self):
        project = AudioProject(
            name="x", duration=80.0,
            tracks=[AudioTrack(role="narration", clips=[_narration(60.0, at=10.0)])],
        )
        cues = [
            SubtitleCue(start=0.0, end=2.0, text="第一句"),
            SubtitleCue(start=59.0, end=65.0, text="跨结尾"),
            SubtitleCue(start=100.0, end=102.0, text="范围外"),
        ]

        shifted = shift_cues(project, cues, 80.0)
        # 第二条跨过旁白结尾（70s 之后是静音尾巴），截到旁白结束，不显示到静音里
        assert [(cue.start, cue.end) for cue in shifted] == [(10.0, 12.0), (69.0, 70.0)]
        assert shifted[0].text == "第一句"

    def test_without_offsets_is_identity(self):
        project = AudioProject(
            name="x", duration=60.0,
            tracks=[AudioTrack(role="narration", clips=[_narration(60.0)])],
        )
        cues = [SubtitleCue(start=1.0, end=3.0, text="a")]
        assert shift_cues(project, cues, 60.0) == cues

    def _held_project(self):
        """旁白被留白切成两段：源 0-10 在 0s，源 10-20 在 15s，中间 10-15 是留白"""
        return AudioProject(
            name="x",
            duration=25.0,
            tracks=[
                AudioTrack(
                    role="narration",
                    clips=[
                        AudioClip(path="/tmp/n.m4a", duration=10.0, timeline_start=0.0),
                        AudioClip(
                            path="/tmp/n.m4a", duration=10.0,
                            timeline_start=15.0, source_start=10.0,
                        ),
                    ],
                )
            ],
        )

    def test_cue_never_spans_hold(self):
        """跨留白的字幕截到留白起点，绝不把留白时长算进显示时间"""
        project = self._held_project()
        cues = [
            SubtitleCue(start=2.0, end=4.0, text="正常"),
            SubtitleCue(start=9.0, end=12.0, text="跨越留白"),
        ]
        shifted = shift_cues(project, cues, 25.0)
        assert [(cue.start, cue.end) for cue in shifted] == [(2.0, 4.0), (9.0, 10.0)]

    def test_cue_after_hold_lands_in_second_piece(self):
        project = self._held_project()
        cues = [SubtitleCue(start=11.0, end=13.0, text="留白之后")]
        shifted = shift_cues(project, cues, 25.0)
        assert [(cue.start, cue.end) for cue in shifted] == [(16.0, 18.0)]

    def test_no_cue_overlaps_any_gap(self):
        project = self._held_project()
        cues = [
            SubtitleCue(start=float(t), end=float(t) + 1.5, text=f"c{t}")
            for t in range(0, 20)
        ]
        gaps = project.narration_gaps(25.0)
        for cue in shift_cues(project, cues, 25.0):
            for gap_start, gap_end in gaps:
                assert not (cue.start < gap_end - 1e-6 and cue.end > gap_start + 1e-6)


class TestPrepareProject:
    def test_embedding_mode_writes_project_file(self, tmp_path, monkeypatch):
        from genvideo.audio import embed as embed_mod

        audio = _audio_vectors([(1, [1.0, 0.0])])
        texts = _text_vectors(["第一段开头在这里。"], [[1.0, 0.0]])
        monkeypatch.setattr(embed_mod, "export_audio_vectors", lambda *a, **k: audio)
        monkeypatch.setattr(embed_mod, "encode_texts", lambda *a, **k: texts)

        out = tmp_path / "project.yaml"
        project = prepare_project(
            narration_path="/tmp/story.m4a",
            narration_duration=60.0,
            total_duration=60.0,
            units=[_unit("/a/bgm/rain.wav", 60.0, "music", -30.5, unit_id=1)],
            cut_points=[20.0],
            mode="embedding",
            script_text="第一段开头在这里。",
            cues=[SubtitleCue(start=0.0, end=10.0, text="第一段开头在这里。")],
            db_path="/tmp/does-not-matter.db",
            out_path=str(out),
        )
        assert [track.role for track in project.tracks] == ["narration", "music"]
        # 向量编排也写同一个工程文件，格式与导入的一致
        loaded = project_from_spec(load_spec(str(out)))
        assert [track.role for track in loaded.tracks] == ["narration", "music"]

    def test_embedding_mode_requires_script(self):
        with pytest.raises(ValueError, match="原文稿"):
            prepare_project(
                narration_path="/tmp/story.m4a",
                narration_duration=60.0,
                total_duration=60.0,
                mode="embedding",
            )

    def test_spec_path_skips_orchestration(self, tmp_path):
        spec_path = tmp_path / "forest.yaml"
        spec_path.write_text(
            "name: forest\n"
            "tracks:\n"
            "  - role: narration\n"
            "    clips:\n"
            "      - {path: /tmp/story.m4a, duration: 60}\n",
            encoding="utf-8",
        )
        out = tmp_path / "project.yaml"

        project = prepare_project(
            narration_path="/tmp/story.m4a",
            narration_duration=60.0,
            total_duration=60.0,
            units=[_unit("/a/bgm/rain.wav", 15.0, "music")],
            spec_path=str(spec_path),
            out_path=str(out),
        )
        assert project.name == "forest"
        assert project.track("music") is None  # 用了现成文件，不再编排
        assert not out.exists()  # 也不会改写那份文件

    def test_llm_mode_requires_config(self):
        with pytest.raises(ValueError, match="模型接口配置"):
            prepare_project(
                narration_path="/tmp/story.m4a",
                narration_duration=60.0,
                total_duration=60.0,
                mode="llm",
            )

class TestIntroOffset:
    """片头独占时间：音频、自动化、字幕都用同一个偏移量后移"""

    @staticmethod
    def _project(duration=10.0):
        project = AudioProject(
            name="p",
            duration=duration,
            tracks=[
                AudioTrack(
                    role="narration",
                    clips=[_narration(duration)],
                    automation=[AutomationPoint(t=2.0, value_db=-6.0)],
                )
            ],
        )
        return project

    def test_clip_and_duration_shift(self):
        project = self._project()
        project.with_intro(0.8)
        assert project.tracks[0].clips[0].timeline_start == pytest.approx(0.8)
        assert project.duration == pytest.approx(10.8)
        assert project.meta["intro_seconds"] == pytest.approx(0.8)

    def test_automation_shifts(self):
        project = self._project()
        project.with_intro(0.8)
        assert project.tracks[0].automation[0].t == pytest.approx(2.8)

    def test_zero_is_noop(self):
        project = self._project()
        project.with_intro(0.0)
        assert project.tracks[0].clips[0].timeline_start == 0.0
        assert project.duration == pytest.approx(10.0)
        assert "intro_seconds" not in project.meta

    def test_intro_becomes_silent_gap(self):
        """片头区间没有旁白，画面正好挂标题卡"""
        project = self._project()
        project.with_intro(0.8)
        gaps = project.narration_gaps(project.resolved_duration())
        assert gaps and gaps[0][0] == pytest.approx(0.0)
        assert gaps[0][1] == pytest.approx(0.8)

    def test_shift_cues_follows_intro(self):
        """字幕靠 project 的剪辑映射，平移后自动带同一偏移"""
        project = self._project()
        project.with_intro(0.8)
        cues = [SubtitleCue(0.0, 2.0, "第一句"), SubtitleCue(5.0, 7.0, "第二句")]
        shifted = shift_cues(project, cues, project.resolved_duration())
        assert shifted[0].start == pytest.approx(0.8)
        assert shifted[0].end == pytest.approx(2.8)
        assert shifted[1].start == pytest.approx(5.8)

    def test_shift_cues_without_intro_unchanged(self):
        project = self._project()
        cues = [SubtitleCue(0.0, 2.0, "第一句")]
        shifted = shift_cues(project, cues, project.resolved_duration())
        assert shifted[0].start == pytest.approx(0.0)
        assert shifted[0].end == pytest.approx(2.0)


class TestTagRerank:
    """标签命中给向量打分加分：中文段落与中文标签要对得上号"""

    @staticmethod
    def _unit(uid, name, tags):
        from genvideo.utils.clip_utils import AudioTag

        return AudioUnit(
            audio_id=f"{uid}-0",
            path=f"/tmp/{name}.wav",
            name=name,
            duration=10.0,
            role="ambience",
            unit_id=uid,
            asset_id=uid,
            tag_details=tuple(
                AudioTag(name=tag, category="来源", status="detected") for tag in tags
            ),
        )

    def test_tag_hits_uses_prefix_and_suffix(self):
        from genvideo.audio.autobuild import _tag_hits

        unit = self._unit(1, "rain", ["雨声", "滴水"])
        # 「雨声」不在原文里，但雨 ✓ 声 ✓
        assert _tag_hits(unit, "雨打屋檐的声音，安静而潮湿") == 1
        assert _tag_hits(unit, "雨声淅沥，水滴石阶") == 2
        assert _tag_hits(unit, "钢琴独奏") == 0
        assert _tag_hits(unit, "") == 0

    def test_unreliable_tags_ignored(self):
        from genvideo.audio.autobuild import _tag_hits
        from genvideo.utils.clip_utils import AudioTag

        unit = self._unit(1, "rain", [])
        unit.tag_details = (
            AudioTag(name="雨声", category="来源", status="uncertain"),
        )
        assert _tag_hits(unit, "雨声很大") == 0

    def test_rerank_flips_close_scores(self):
        """余弦只差 0.03 时，命中标签的素材应该翻上来"""
        from genvideo.audio.autobuild import _best_match

        rain = self._unit(1, "rain", ["雨声"])
        crowd = self._unit(2, "crowd", ["人声"])
        pool = [rain, crowd]
        # crowd 更接近 query，但 rain 命中「雨」
        audio = AudioVectors(
            unit_ids=np.array([1, 2]),
            vectors=np.array([[0.83, 0.558], [0.86, 0.51]], dtype=np.float32),
        )
        query = np.array([1.0, 0.0], dtype=np.float32)

        plain, _plain_score = _best_match(pool, audio, query)
        assert plain.name == "crowd"

        picked, score = _best_match(pool, audio, query, query_text="雨打屋檐的声音")
        assert picked.name == "rain"
        assert score > 0.83

    def test_no_text_keeps_pure_vector_order(self):
        from genvideo.audio.autobuild import _best_match

        rain = self._unit(1, "rain", ["雨声"])
        crowd = self._unit(2, "crowd", ["人声"])
        audio = AudioVectors(
            unit_ids=np.array([1, 2]),
            vectors=np.array([[0.83, 0.558], [0.86, 0.51]], dtype=np.float32),
        )
        picked, _score = _best_match([rain, crowd], audio, np.array([1.0, 0.0], dtype=np.float32))
        assert picked.name == "crowd"
