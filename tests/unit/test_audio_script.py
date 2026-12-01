"""
编排脚本（audio.mode=llm）的单元测试：解析 / 摘句定位 / 成段 / 落盘规格 / LLM 客户端。

不打真网络：模型回复与 HTTP 请求都用注入的假实现。
"""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from genvideo.audio import llm as llm_mod
from genvideo.audio.model import AudioClip
from genvideo.audio.script import (
    _catalog_facts,
    _description_extra,
    catalog_line,
    _is_neutral_transition,
    semantic_description,
    apply_holds,
    build_messages,
    script_to_project,
    generate_script,
    loop_eligible,
    loop_window,
    parse_script,
    parse_script_document,
    resolve_beats,
)
from genvideo.audio.llm import LLMConfig, chat, endpoint
from genvideo.audio.spec import load_spec, project_from_spec
from genvideo.utils.clip_utils import AudioUnit


def _unit(audio_id, role, duration, name="素材", path=None, start=0.0,
          fade_in=None, fade_out=None, silence_ratio=None, loudness_db=None):
    return AudioUnit(
        audio_id=audio_id,
        path=path or f"/tmp/{audio_id}.wav",
        name=name,
        duration=duration,
        role=role,
        start=start,
        end=start + duration,
        fade_in=fade_in,
        fade_out=fade_out,
        silence_ratio=silence_ratio,
        loudness_db=loudness_db,
    )


def _cue(start, text):
    return SimpleNamespace(start=start, end=start + 5.0, text=text)


# ---------------------------------------------------------------------------
# 解析模型回复
# ---------------------------------------------------------------------------

class TestParseScript:
    def test_code_fence_and_extra_text(self):
        reply = (
            "下面是结果：\n```json\n"
            '{"beats": [{"quote": "第一段开头", "music": {"unit": "1-0", "gain_db": -6}}]}\n'
            "```\n希望有帮助。"
        )
        beats = parse_script(reply)
        assert len(beats) == 1
        assert beats[0]["quote"] == "第一段开头"
        assert beats[0]["music"]["unit"] == "1-0"
        assert beats[0]["ambience"] is None
        assert beats[0]["sfx"] == []

    def test_null_choices_and_sfx_list(self):
        reply = json.dumps(
            {
                "beats": [
                    {
                        "quote": "某段",
                        "music": None,
                        "ambience": {"unit": 7},
                        "sfx": [{"unit": "3-1"}, {"unit": "3-2"}, {"unit": "3-3"}],
                    }
                ]
            }
        )
        beat = parse_script(reply)[0]
        assert beat["music"] is None
        assert beat["ambience"]["unit"] == "7"
        # 每段最多 2 条音效
        assert [item["unit"] for item in beat["sfx"]] == ["3-1", "3-2"]

    def test_hash_prefix_stripped(self):
        """清单里编号带 #，模型把它抄回来也要认"""
        beat = parse_script('{"beats": [{"quote": "某段", "music": {"unit": "#147-0"}}]}')[0]
        assert beat["music"]["unit"] == "147-0"

    def test_missing_beats_raises(self):
        with pytest.raises(ValueError, match="没有 beats"):
            parse_script('{"foo": 1}')

    def test_missing_quote_raises(self):
        with pytest.raises(ValueError, match="缺少 quote"):
            parse_script('{"beats": [{"music": null}]}')

    def test_no_json_raises(self):
        with pytest.raises(ValueError, match="没有 JSON"):
            parse_script("模型今天不想说话")

    def test_document_keeps_design_notes(self):
        reply = json.dumps(
            {"design": "开场留白，中段一层底，结尾全撤。", "beats": [{"quote": "某段"}]}
        )
        document = parse_script_document(reply)
        assert document["design"] == "开场留白，中段一层底，结尾全撤。"
        assert len(document["beats"]) == 1


# ---------------------------------------------------------------------------
# 摘句 → 时间
# ---------------------------------------------------------------------------

class TestResolveBeats:
    def _cues(self):
        return [
            _cue(0.0, "第一段话。"),
            _cue(10.0, "第二段开头在这里。"),
            _cue(25.0, "最后一段。"),
        ]

    def test_locates_quote_in_subtitles(self):
        beats = [
            {"quote": "第二段开头", "mood": "", "music": None, "ambience": None, "sfx": []},
            {"quote": "最后一段", "mood": "", "music": None, "ambience": None, "sfx": []},
        ]
        located, warnings = resolve_beats(beats, self._cues(), total=40.0)
        assert [round(beat["start"], 2) for beat in located] == [10.0, 25.0]
        assert round(located[0]["end"], 2) == 25.0
        assert round(located[1]["end"], 2) == 40.0  # 最后一拍收到片尾
        assert warnings == []

    def test_punctuation_and_spacing_ignored(self):
        beats = [{"quote": "「第二段，开头」", "music": None, "ambience": None, "sfx": []}]
        located, _ = resolve_beats(beats, self._cues(), total=40.0)
        assert located[0]["start"] == pytest.approx(10.0)

    def test_unmatched_beat_is_dropped_with_warning(self):
        beats = [{"quote": "这句话不在字幕里", "music": None, "ambience": None, "sfx": []}]
        located, warnings = resolve_beats(beats, self._cues(), total=40.0)
        assert located == []
        assert any("定位失败" in line for line in warnings)

    def test_falls_back_to_position_without_subtitles(self):
        script = "零一二三四五六七八九"
        beats = [{"quote": "五", "music": None, "ambience": None, "sfx": []}]
        located, warnings = resolve_beats(beats, [], total=100.0, script_text=script)
        assert located[0]["start"] == pytest.approx(50.0)
        assert any("按文稿位置估算" in line for line in warnings)

    def test_too_close_beats_merged(self):
        beats = [
            {"quote": "第二段开头", "music": None, "ambience": None, "sfx": []},
            {"quote": "在这里", "music": None, "ambience": None, "sfx": []},
        ]
        located, warnings = resolve_beats(beats, self._cues(), total=40.0)
        assert len(located) == 1
        assert any("太近" in line for line in warnings)


# ---------------------------------------------------------------------------
# 节拍 → 工程
# ---------------------------------------------------------------------------

class TestScriptToProject:
    def _units(self):
        return [
            _unit("1-0", "music", 30.0, name="钢琴"),
            _unit("1-1", "music", 60.0, name="弦乐"),
            _unit("2-0", "ambience", 30.0, name="雨声"),
            _unit("3-0", "sfx", 2.0, name="刮擦"),
        ]

    def _beat(self, start, end, music=None, ambience=None, sfx=None):
        return {
            "quote": f"q{start}",
            "start": start,
            "end": end,
            "length": end - start,
            "music": music,
            "ambience": ambience,
            "sfx": sfx or [],
        }

    def test_same_music_merges_into_one_segment(self):
        beats = [
            self._beat(0.0, 20.0, music={"unit": "1-0"}),
            self._beat(20.0, 40.0, music={"unit": "1-0"}),
        ]
        project, warnings = script_to_project(beats, self._units(), "demo", total=40.0)
        music = project.track("music")
        assert warnings == []
        assert len(music.clips) == 1
        clip = music.clips[0]
        assert clip.duration == pytest.approx(40.0)
        # 素材只有 30s，要循环铺满 40s
        assert clip.loop is True
        assert clip.source_length == pytest.approx(30.0)

    def test_different_music_makes_two_segments(self):
        beats = [
            self._beat(0.0, 10.0, music={"unit": "1-0", "fade_in": 1.0, "fade_out": 1.0}),
            self._beat(10.0, 20.0, music={"unit": "1-1"}),
        ]
        project, _ = script_to_project(beats, self._units(), "demo", total=20.0)
        clips = project.track("music").clips
        assert [clip.duration for clip in clips] == pytest.approx([10.0, 10.0])
        assert clips[0].fade_in == pytest.approx(1.0)
        assert clips[0].loop is False  # 30s 素材盖 10s 段，不用循环

    def test_ambience_loops_over_long_beat(self):
        units = [_unit("2-0", "ambience", 30.0, name="雨声", loudness_db=-20.0)]
        beats = [self._beat(0.0, 60.0, ambience={"unit": "2-0", "gain_db": -14})]
        project, _ = script_to_project(beats, units, "demo", total=60.0)
        clip = project.track("ambience").clips[0]
        # 归一到 -24dB：-24 - (-20) = -4，模型给的 -14 只当 -3dB 微调
        assert clip.gain_db == pytest.approx(-7.0)
        assert clip.loop is True
        assert clip.source_length == pytest.approx(30.0)
        assert clip.duration == pytest.approx(60.0)

    def test_sfx_offset_and_clamp(self):
        beats = [
            self._beat(0.0, 20.0, sfx=[{"unit": "3-0", "offset": 3.5, "gain_db": -2}]),
            self._beat(20.0, 30.0, sfx=[{"unit": "3-0", "offset": 1.0}]),
        ]
        project, _ = script_to_project(beats, self._units(), "demo", total=30.0)
        starts = [round(clip.timeline_start, 2) for clip in project.track("sfx").clips]
        assert starts == [3.5, 21.0]

    def test_hash_prefixed_unit_resolves(self):
        beats = [self._beat(0.0, 10.0, music={"unit": "#1-0"})]
        project, warnings = script_to_project(beats, self._units(), "demo", total=10.0)
        assert warnings == []
        assert len(project.track("music").clips) == 1

    def test_short_material_is_not_looped(self):
        """不合适循环的短素材：只播本身长度，后面留白，不硬循环"""
        units = self._units() + [_unit("1-2", "music", 6.0, name="短片段")]
        beats = [self._beat(0.0, 60.0, music={"unit": "1-2"})]
        project, warnings = script_to_project(beats, units, "demo", total=60.0)
        clip = project.track("music").clips[0]
        assert clip.loop is False
        assert clip.duration == pytest.approx(6.0)
        assert any("不适合循环" in line for line in warnings)

    def test_long_material_repetition_warned(self):
        """合法素材但循环次数太多时提示审核"""
        units = self._units() + [_unit("1-3", "music", 30.0, name="长素材")]
        beats = [self._beat(0.0, 130.0, music={"unit": "1-3"})]
        project, warnings = script_to_project(beats, units, "demo", total=130.0)
        assert project.track("music").clips[0].loop is True
        assert any("循环约" in line and "听感可能单调" in line for line in warnings)

    def test_unknown_unit_warns_and_skips(self):
        beats = [self._beat(0.0, 10.0, music={"unit": "9-9"})]
        project, warnings = script_to_project(beats, self._units(), "demo", total=10.0)
        assert project.track("music") is None
        assert any("不存在的素材编号" in line for line in warnings)

    def test_silent_beat_stays_silent(self):
        beats = [self._beat(0.0, 10.0), self._beat(10.0, 20.0, music={"unit": "1-0"})]
        project, _ = script_to_project(beats, self._units(), "demo", total=20.0)
        clips = project.track("music").clips
        assert len(clips) == 1
        assert clips[0].timeline_start == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 留白（hold）：转场独占时间，旁白整体后推
# ---------------------------------------------------------------------------

class TestHolds:
    def _units(self):
        return [
            _unit("1-0", "music", 60.0, name="钢琴"),
            _unit("2-0", "ambience", 30.0, name="雨声"),
            _unit("3-0", "sfx", 3.0, name="心跳"),
        ]

    def _beat(self, start, end, music=None, ambience=None, sfx=None, hold=None):
        return {
            "quote": f"q{start}",
            "start": start,
            "end": end,
            "length": end - start,
            "music": {"unit": music} if music else None,
            "ambience": {"unit": ambience} if ambience else None,
            "sfx": sfx or [],
            "hold": hold,
        }

    def test_apply_holds_pushes_later_beats(self):
        beats = [
            self._beat(0.0, 10.0, hold={"seconds": 5.0}),
            self._beat(10.0, 20.0),
        ]
        placed, holds, total = apply_holds(beats, 20.0)
        assert [(b["timeline_start"], b["timeline_end"]) for b in placed] == pytest.approx(
            [(0.0, 10.0), (15.0, 25.0)]
        )
        assert holds[0]["start"] == pytest.approx(10.0)
        assert holds[0]["end"] == pytest.approx(15.0)
        assert total == pytest.approx(25.0)

    def test_hold_seconds_clamped(self):
        placed, holds, total = apply_holds(
            [self._beat(0.0, 10.0, hold={"seconds": 99.0})], 10.0
        )
        assert holds[0]["seconds"] == pytest.approx(12.0)  # HOLD_MAX_SECONDS
        assert total == pytest.approx(22.0)
        assert placed[0]["hold"]["seconds"] == pytest.approx(12.0)

    def test_narration_splits_around_hold(self):
        beats = [
            self._beat(0.0, 10.0, hold={"seconds": 5.0}),
            self._beat(10.0, 20.0),
        ]
        project, _ = script_to_project(beats, self._units(), "demo", total=20.0)
        pieces = project.track("narration").clips if project.track("narration") else []
        assert pieces == []  # 没给旁白母带就不产生旁白轨

    def test_total_duration_grows_and_narration_splits(self):
        beats = [
            self._beat(0.0, 10.0, hold={"seconds": 5.0}),
            self._beat(10.0, 20.0),
        ]
        narration = AudioClip(path="/tmp/story.m4a", duration=20.0, timeline_start=0.0)
        project, _ = script_to_project(
            beats, self._units(), "demo", total=20.0, narration_clips=[narration]
        )
        assert project.resolved_duration() == pytest.approx(25.0)
        pieces = project.track("narration").clips
        assert [(clip.timeline_start, clip.duration) for clip in pieces] == pytest.approx(
            [(0.0, 10.0), (15.0, 10.0)]
        )
        assert [clip.source_start for clip in pieces] == pytest.approx([0.0, 10.0])

    def test_music_solo_keeps_playing_through_hold(self):
        beats = [
            self._beat(0.0, 10.0, music="1-0", hold={"seconds": 5.0, "solo": "music"}),
            self._beat(10.0, 20.0, music="1-0"),
        ]
        project, _ = script_to_project(beats, self._units(), "demo", total=20.0)
        clips = project.track("music").clips
        assert len(clips) == 1  # 留白期间不断，接成一条
        assert clips[0].duration == pytest.approx(25.0)

    def test_ambience_solo_cuts_music_before_hold(self):
        beats = [
            self._beat(
                0.0, 10.0, music="1-0", ambience="2-0",
                hold={"seconds": 5.0, "solo": "ambience"},
            ),
            self._beat(10.0, 20.0, music="1-0"),
        ]
        project, _ = script_to_project(beats, self._units(), "demo", total=20.0)
        music = project.track("music").clips
        assert [clip.duration for clip in music] == pytest.approx([10.0, 10.0])
        assert music[1].timeline_start == pytest.approx(15.0)  # 留白后才重新进
        ambience = project.track("ambience").clips
        assert len(ambience) == 1
        assert ambience[0].duration == pytest.approx(15.0)  # 铺满「段 + 留白」

    def test_sfx_solo_places_clip_inside_hold(self):
        beats = [
            self._beat(0.0, 10.0, hold={"seconds": 5.0, "solo": "sfx", "unit": "3-0"}),
            self._beat(10.0, 20.0),
        ]
        project, warnings = script_to_project(beats, self._units(), "demo", total=20.0)
        clips = project.track("sfx").clips
        assert len(clips) == 1
        assert clips[0].timeline_start == pytest.approx(10.0)
        assert clips[0].duration == pytest.approx(3.0)
        assert warnings == []

    def test_sfx_solo_without_material_falls_back_to_music(self):
        beats = [
            self._beat(0.0, 10.0, music="1-0", hold={"seconds": 5.0, "solo": "sfx"}),
            self._beat(10.0, 20.0, music="1-0"),
        ]
        project, warnings = script_to_project(beats, self._units(), "demo", total=20.0)
        assert any("改为音乐铺底" in line for line in warnings)
        # 降级后音乐不断，接成一条
        assert len(project.track("music").clips) == 1

    def test_no_hold_keeps_original_duration(self):
        beats = [self._beat(0.0, 10.0), self._beat(10.0, 20.0)]
        project, _ = script_to_project(beats, self._units(), "demo", total=20.0)
        assert project.resolved_duration() == pytest.approx(20.0)

    def test_hold_snaps_back_to_paragraph_boundary(self):
        """节拍末尾晚于真实段落边界时，留白往前吸到边界（只往前，不往后）"""
        beats = [
            self._beat(0.0, 20.0, hold={"seconds": 5.0}),
            self._beat(20.0, 30.0),
        ]
        placed, holds, total = apply_holds(
            beats, 30.0, [], boundaries=[0.0, 18.5, 30.0]
        )
        assert holds[0]["source_at"] == pytest.approx(18.5)
        assert holds[0]["start"] == pytest.approx(18.5)
        assert holds[0]["end"] == pytest.approx(23.5)
        assert total == pytest.approx(35.0)
        # 后面的节拍整体后移，且首尾衔接不重叠
        assert placed[1]["timeline_start"] == pytest.approx(25.0)
        assert placed[0]["timeline_end"] == pytest.approx(25.0)

    def test_hold_exactly_on_boundary_kept(self):
        placed, holds, total = apply_holds(
            [self._beat(0.0, 10.0, hold={"seconds": 5.0}), self._beat(10.0, 20.0)],
            20.0, [], boundaries=[0.0, 10.0, 20.0],
        )
        assert holds[0]["source_at"] == pytest.approx(10.0)
        assert placed[1]["timeline_start"] == pytest.approx(15.0)
        assert total == pytest.approx(25.0)

    def test_hold_dropped_when_far_from_any_boundary(self):
        """离段落边界太远说明模型标错了位置：宁可不停，也不切在句子中间"""
        warnings = []
        placed, holds, total = apply_holds(
            [self._beat(0.0, 20.0, hold={"seconds": 5.0}), self._beat(20.0, 30.0)],
            30.0, warnings, boundaries=[0.0, 10.0, 30.0],
        )
        assert holds == []
        assert total == pytest.approx(30.0)
        assert placed[1]["timeline_start"] == pytest.approx(20.0)
        assert any("不在段落边界" in line for line in warnings)

    def test_without_boundaries_keeps_beat_end(self):
        placed, holds, total = apply_holds(
            [self._beat(0.0, 20.0, hold={"seconds": 5.0}), self._beat(20.0, 30.0)],
            30.0,
        )
        assert holds[0]["source_at"] == pytest.approx(20.0)
        assert total == pytest.approx(35.0)

    def test_narration_split_follows_snapped_point(self):
        beats = [
            self._beat(0.0, 20.0, hold={"seconds": 5.0}),
            self._beat(20.0, 30.0),
        ]
        narration = AudioClip(path="/tmp/story.m4a", duration=30.0, timeline_start=0.0)
        project, _ = script_to_project(
            beats, self._units(), "demo", 30.0, [narration],
            boundaries=[0.0, 18.5, 30.0],
        )
        pieces = project.track("narration").clips
        assert [(round(c.source_start, 2), round(c.duration, 2), round(c.timeline_start, 2)) for c in pieces] == [
            (0.0, 18.5, 0.0),
            (18.5, 11.5, 23.5),
        ]
        assert project.resolved_duration() == pytest.approx(35.0)

    def test_parse_accepts_hold_and_clamps(self):
        reply = json.dumps(
            {
                "beats": [
                    {
                        "quote": "第一段开头",
                        "hold": {"seconds": 1.0, "solo": "Ambience", "why": "换气"},
                    }
                ]
            }
        )
        beat = parse_script_document(reply)["beats"][0]
        assert beat["hold"] == {"seconds": 2.0, "solo": "ambience", "why": "换气"}

    def test_parse_rejects_zero_hold(self):
        reply = json.dumps({"beats": [{"quote": "第一段开头", "hold": {"seconds": 0}}]})
        assert parse_script_document(reply)["beats"][0]["hold"] is None


# ---------------------------------------------------------------------------
# 转场音效轨（模型标 transition 才挂，素材只用中性风声）
# ---------------------------------------------------------------------------

class TestAudioTagsInPrompt:
    """素材库标签进提示词：带维度、过滤可疑标签"""

    def _unit(self, tags):
        from genvideo.utils.clip_utils import AudioTag, AudioUnit

        details = tuple(
            AudioTag(name=name, category=category, status=status, source="clap", score=score)
            for name, category, status, score in tags
        )
        reliable = [tag.name for tag in details if tag.reliable]
        return AudioUnit(
            audio_id="1-0",
            path="/tmp/a.wav",
            name="空气声",
            duration=6.0,
            role="ambience",
            tags=tuple(reliable or [tag.name for tag in details]),
            tag_details=details,
        )

    def test_labels_show_dimension(self):
        unit = self._unit([("雨声", "来源", "detected", 0.66), ("滴水", "事件", "detected", 0.33)])
        facts = _catalog_facts(unit)
        assert "标签 来源·雨声、事件·滴水" in facts

    def test_uncertain_labels_dropped(self):
        unit = self._unit([("雨声", "来源", "detected", 0.66), ("雷声", "来源", "uncertain", 0.31)])
        facts = _catalog_facts(unit)
        assert "雨声" in facts
        assert "雷声" not in facts

    def test_no_reliable_labels_means_no_facts(self):
        unit = self._unit([("雷声", "来源", "uncertain", 0.31)])
        assert "标签" not in _catalog_facts(unit)

    def test_neutral_by_tag_not_name(self):
        """文件名不带 whoosh，但素材库判了「事件·呼啸」也算中性转场"""
        unit = self._unit([("呼啸", "事件", "detected", 0.57)])
        unit = replace(unit, role="transition", name="mixkit-1489")
        assert _is_neutral_transition(unit) is True

    def test_drum_transition_is_not_neutral(self):
        unit = self._unit([("鼓点", "乐器", "detected", 0.71), ("快节奏", "节奏", "detected", 0.5)])
        unit = replace(unit, role="transition", name="comedy-drum-sting")
        assert _is_neutral_transition(unit) is False

    def test_description_keeps_only_semantics(self):
        """描述里的技术参数全部剥掉，只留「风格：」后面的语义"""
        text = (
            "时长 7.5s / 44.1kHz / 2声道 / 响度 -21.9 dBFS / 峰值 -1.8 dBFS / "
            "静音 34% / 淡入 0.7s / 谱质心 877Hz / 风格：钢琴、合唱、古典"
        )
        assert semantic_description(text) == "钢琴、合唱、古典"

    def test_description_without_style_marker(self):
        """没有「风格：」标记时按段过滤技术参数，自由文本整段保留"""
        assert semantic_description("时长 2.3s / 44.1kHz / 雨打屋檐的声音") == "雨打屋檐的声音"
        assert semantic_description("雨打屋檐的声音") == "雨打屋檐的声音"
        assert semantic_description("") == ""

    def test_extra_description_skips_labeled_words(self):
        """标签已经说过的词不再重复，只补充没覆盖的"""
        unit = self._unit(
            [("钢琴", "乐器", "detected", 0.7), ("古典", "风格", "detected", 0.5)]
        )
        unit = replace(
            unit,
            description="时长 7.5s / 风格：钢琴、合唱、古典、欢快",
        )
        assert _description_extra(unit) == "合唱、欢快"

    def test_catalog_line_has_no_technical_noise(self):
        unit = self._unit([("雨声", "来源", "detected", 0.66)])
        unit = replace(
            unit,
            description="时长 15.0s / 44.1kHz / 2声道 / 响度 -30.5 dBFS / 风格：雨声、雷声",
        )
        line = catalog_line(unit)
        assert "44.1kHz" not in line
        assert "响度 -30.5 dBFS" not in line
        assert "雷声" in line  # 标签没有的词，作为语义补充保留

    def test_tag_limit_is_five(self):
        unit = self._unit(
            [
                ("钢琴", "乐器", "detected", 0.7),
                ("古典", "风格", "detected", 0.6),
                ("欢快", "情绪", "detected", 0.5),
                ("渐出", "结构", "detected", 0.4),
                ("爵士", "风格", "detected", 0.3),
                ("循环", "结构", "detected", 0.2),
            ]
        )
        facts = _catalog_facts(unit)
        # 只取前 5 个标签（同维度合并展示），第 6 个「循环」不该出现
        assert "钢琴" in facts and "爵士" in facts
        assert "循环" not in facts

    def test_name_hint_still_works(self):
        unit = self._unit([])
        unit = replace(unit, role="transition", name="big-whoosh")
        assert _is_neutral_transition(unit) is True


class TestTransitionTrack:
    def _units(self, transition_name="air-woosh", transition_loudness=-25.0):
        return [
            _unit("1-0", "music", 60.0, name="钢琴", loudness_db=-18.0),
            _unit("3-0", "sfx", 0.5, name="点一下", loudness_db=-20.0),
            _unit(
                "4-0", "transition", 2.0,
                name=transition_name, loudness_db=transition_loudness,
            ),
        ]

    def _beats(self, marks=(False, False), hold=None):
        beats = []
        for index, mark in enumerate(marks):
            beats.append(
                {
                    "quote": f"q{index}",
                    "start": index * 10.0,
                    "end": (index + 1) * 10.0,
                    "music": {"unit": "1-0"},
                    "ambience": None,
                    "sfx": [],
                    "hold": hold if index == 0 else None,
                    "transition": mark,
                }
            )
        return beats

    def test_only_marked_beats_get_transition(self):
        project, _ = script_to_project(
            self._beats((True, False, True, False)), self._units(), "demo", 40.0
        )
        clips = project.track("transition").clips
        assert len(clips) == 2
        assert [round(clip.timeline_start, 2) for clip in clips] == [8.0, 28.0]
        assert clips[0].timeline_start + clips[0].duration == pytest.approx(10.0)

    def test_no_marks_means_no_track(self):
        project, _ = script_to_project(
            self._beats((False, False)), self._units(), "demo", 20.0
        )
        assert project.track("transition") is None

    def test_ends_at_beat_end_after_hold(self):
        # 第一拍后有 5s 留白：后面的节拍整体后移，转场仍结束在该拍末尾
        project, _ = script_to_project(
            self._beats((False, True, False), hold={"seconds": 5.0}),
            self._units(), "demo", 30.0,
        )
        assert project.resolved_duration() == pytest.approx(35.0)
        clip = project.track("transition").clips[0]
        assert clip.timeline_start + clip.duration == pytest.approx(25.0)

    def test_last_beat_mark_skipped_at_tail(self):
        # 末拍结束就是片尾，没有「切」可言
        project, _ = script_to_project(
            self._beats((False, True)), self._units(), "demo", 20.0
        )
        assert project.track("transition") is None

    def test_neutral_whoosh_preferred_over_shorter_drum(self):
        units = self._units() + [
            _unit("4-1", "transition", 1.0, name="comedy-drum-sting", loudness_db=-15.0),
        ]
        project, _ = script_to_project(
            self._beats((True, False)), units, "demo", 20.0
        )
        clip = project.track("transition").clips[0]
        assert clip.label == "air-woosh"  # 更短的鼓点被排除
        assert clip.duration == pytest.approx(2.0)

    def test_no_neutral_material_means_no_track(self):
        units = [
            _unit("1-0", "music", 60.0, name="钢琴", loudness_db=-18.0),
            _unit("4-1", "transition", 1.0, name="comedy-drum-sting", loudness_db=-15.0),
        ]
        project, _ = script_to_project(self._beats((True, False)), units, "demo", 20.0)
        assert project.track("transition") is None

    def test_close_transitions_deduplicated(self):
        beats = [
            {
                "quote": f"q{index}",
                "start": index * 5.0,
                "end": (index + 1) * 5.0,
                "music": {"unit": "1-0"},
                "ambience": None,
                "sfx": [],
                "hold": None,
                "transition": index < 2,
            }
            for index in range(4)
        ]
        project, _ = script_to_project(beats, self._units(), "demo", 20.0)
        clips = project.track("transition").clips
        # 5s 与 10s 末尾只隔 5s（< TRANSITION_MIN_GAP），只留第一处
        assert [round(clip.timeline_start, 2) for clip in clips] == [3.0]

    def test_transition_gain_normalized(self):
        project, _ = script_to_project(
            self._beats((True, False)), self._units(), "demo", 20.0
        )
        # 目标 -22dB，素材 -25dB → +3dB
        assert project.track("transition").clips[0].gain_db == pytest.approx(3.0)

    def test_generate_script_mounts_transition_from_model_mark(self, tmp_path):
        reply = json.dumps(
            {
                "beats": [
                    {"quote": "第一段开头", "music": {"unit": "1-0"}, "transition": True},
                    {"quote": "第二段开头", "music": {"unit": "1-0"}},
                ]
            }
        )
        out = tmp_path / "script.yaml"
        result = generate_script(
            units=self._units(),
            script_text="第一段开头在这里。第二段开头。",
            cues=[_cue(0.0, "第一段开头在这里。"), _cue(12.0, "第二段开头。")],
            total=30.0,
            narration_path="/tmp/story.m4a",
            narration_duration=30.0,
            name="demo",
            out_path=str(out),
            llm_config=LLMConfig(base_url="https://example/v1", model="m"),
            chat_fn=lambda messages, config: reply,
        )
        project = result["project"]
        assert project.track("transition") is not None
        assert project.track("transition").clips[0].timeline_start == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 电平：按素材响度归一，模型 gain 只作 ±3dB 微调
# ---------------------------------------------------------------------------

class TestLoudnessNormalization:
    def _beat(self, start, end, music=None, sfx=None):
        return {
            "quote": f"q{start}",
            "start": start,
            "end": end,
            "music": music,
            "ambience": None,
            "sfx": sfx or [],
            "hold": None,
        }

    def test_music_gain_follows_material_loudness(self):
        units = [
            _unit("1-0", "music", 60.0, name="响的", loudness_db=-12.86),
            _unit("1-1", "music", 60.0, name="轻的", loudness_db=-20.09),
        ]
        beats = [
            self._beat(0.0, 10.0, music={"unit": "1-0"}),
            self._beat(10.0, 20.0, music={"unit": "1-1"}),
        ]
        project, _ = script_to_project(beats, units, "demo", total=20.0)
        gains = [clip.gain_db for clip in project.track("music").clips]
        # 两段都落到 -28dB：-28-(-12.86) 与 -28-(-20.09)
        assert gains == pytest.approx([-15.14, -7.91])

    def test_model_gain_only_trims_within_3db(self):
        units = [_unit("1-0", "music", 60.0, name="钢琴", loudness_db=-20.0)]
        beats = [self._beat(0.0, 20.0, music={"unit": "1-0", "gain_db": -14})]
        project, _ = script_to_project(beats, units, "demo", total=20.0)
        # 基准 -8dB，-14 被夹到 -3 → -11
        assert project.track("music").clips[0].gain_db == pytest.approx(-11.0)

    def test_missing_loudness_uses_fallback(self):
        units = [_unit("1-0", "music", 60.0, name="没量响度")]
        beats = [self._beat(0.0, 20.0, music={"unit": "1-0"})]
        project, _ = script_to_project(beats, units, "demo", total=20.0)
        # 兜底 -18dB：-28-(-18) = -10
        assert project.track("music").clips[0].gain_db == pytest.approx(-10.0)

    def test_sfx_gain_normalized_not_model_absolute(self):
        units = [_unit("3-0", "sfx", 2.0, name="点一下", loudness_db=-10.0)]
        beats = [self._beat(0.0, 20.0, sfx=[{"unit": "3-0", "gain_db": -3}])]
        project, _ = script_to_project(beats, units, "demo", total=20.0)
        # 目标 -20dB，素材 -10dB → -10；模型 -3 只当微调 → -13
        assert project.track("sfx").clips[0].gain_db == pytest.approx(-13.0)


# ---------------------------------------------------------------------------
# 能不能循环
# ---------------------------------------------------------------------------

class TestLoopEligible:
    def test_long_clean_material_is_loopable(self):
        assert loop_eligible(_unit("1-0", "music", 60.0)) is True
        assert loop_eligible(_unit("2-0", "ambience", 30.0)) is True

    def test_too_short_is_not(self):
        assert loop_eligible(_unit("1-0", "music", 29.9)) is False
        # 环境声门槛低一些（十几秒的雨声/风声循环是常见做法）
        assert loop_eligible(_unit("2-0", "ambience", 12.0)) is True
        assert loop_eligible(_unit("2-0", "ambience", 11.9)) is False

    def test_builtin_fade_trimmed_off(self):
        unit = _unit("1-0", "music", 60.0, fade_in=1.0, fade_out=2.0, start=5.0)
        start, length = loop_window(unit)
        assert start == pytest.approx(6.0)   # 5.0 + 1.0 的淡入
        assert length == pytest.approx(57.0)  # 60 - 1 - 2

    def test_trimmed_material_too_short_is_not_loopable(self):
        # 31s 去掉首尾各 1s 只剩 29s，不够 30s 门槛
        assert loop_eligible(_unit("1-0", "music", 31.0, fade_in=1.0, fade_out=1.0)) is False

    def test_long_silence_blocks_loop(self):
        assert loop_eligible(_unit("1-0", "music", 60.0, silence_ratio=0.4)) is False

    def test_sfx_never_loops(self):
        # 音效是一次性播放：再长也不算「可循环」
        assert loop_eligible(_unit("3-0", "sfx", 58.0)) is False

    def test_catalog_only_lists_loopable_music_and_ambience(self):
        units = [
            _unit("1-0", "music", 60.0, name="长曲"),
            _unit("1-1", "music", 4.0, name="短曲"),
            _unit("2-0", "ambience", 8.0, name="短环境"),
            _unit("3-0", "sfx", 2.0, name="音效"),
        ]
        body = build_messages("文稿。", units, total=60.0)[1]["content"]
        assert "#1-0" in body
        assert "#1-1" not in body
        assert "#2-0" not in body
        assert "#3-0" in body


# ---------------------------------------------------------------------------
# 一站式：写出的规格能被 spec.py 读回
# ---------------------------------------------------------------------------

class TestGenerateScript:
    def test_writes_spec_that_round_trips(self, tmp_path):
        units = [
            _unit("1-0", "music", 30.0, name="钢琴", loudness_db=-18.0),
            _unit("2-0", "ambience", 30.0, loudness_db=-18.0),
        ]
        reply = json.dumps(
            {
                "beats": [
                    {
                        "quote": "第一段开头",
                        "mood": "开场",
                        "music": {"unit": "1-0", "gain_db": -8},
                        "ambience": {"unit": "2-0", "gain_db": -16},
                    },
                    {"quote": "第二段开头", "music": None},
                ]
            }
        )
        cues = [_cue(0.0, "第一段开头在这里。"), _cue(12.0, "第二段开头。")]
        out = tmp_path / "cue.yaml"

        result = generate_script(
            units=units,
            script_text="第一段开头在这里。第二段开头。",
            cues=cues,
            total=30.0,
            narration_path="/tmp/story.m4a",
            narration_duration=30.0,
            name="demo",
            out_path=str(out),
            llm_config=LLMConfig(base_url="https://example/v1", model="m"),
            chat_fn=lambda messages, config: reply,
        )

        assert out.exists()
        assert result["path"] == str(out)
        assert [round(beat["start"], 2) for beat in result["beats"]] == [0.0, 12.0]

        project = project_from_spec(load_spec(str(out)))
        assert [track.role for track in project.tracks] == ["narration", "music", "ambience"]
        assert project.track("music").clips[0].timeline_start == pytest.approx(0.0)
        # 增益按素材响度归一：-28 - (-18) 与 -24 - (-18)，模型给的 -8 / -16 只当 -3dB 微调
        assert project.track("music").clips[0].gain_db == pytest.approx(-13.0)
        assert project.track("ambience").clips[0].gain_db == pytest.approx(-9.0)
        assert project.duration == pytest.approx(30.0)

    def test_design_notes_written_as_yaml_header(self, tmp_path):
        units = [_unit("1-0", "music", 30.0, name="钢琴")]
        reply = json.dumps(
            {
                "design": "开场留白，中段一层底，结尾全撤。",
                "beats": [{"quote": "第一段开头", "music": {"unit": "1-0"}}],
            }
        )
        out = tmp_path / "cue.yaml"
        result = generate_script(
            units=units,
            script_text="第一段开头在这里。",
            cues=[_cue(0.0, "第一段开头在这里。")],
            total=30.0,
            narration_path="/tmp/story.m4a",
            narration_duration=30.0,
            name="demo",
            out_path=str(out),
            llm_config=LLMConfig(base_url="https://example/v1", model="m"),
            chat_fn=lambda messages, config: reply,
        )

        assert result["design"] == "开场留白，中段一层底，结尾全撤。"
        text = out.read_text(encoding="utf-8")
        assert text.startswith("# 开场留白")
        # 注释头不影响 YAML 解析
        project = project_from_spec(load_spec(str(out)))
        assert project.track("music") is not None

    def test_prompt_teaches_sound_design(self):
        messages = build_messages("文稿。", [_unit("1-0", "music", 30.0)], total=60.0)
        system = messages[0]["content"]
        for hint in ("克制", "留白", "换曲", "dB", "design"):
            assert hint in system
        assert "design" in messages[1]["content"]

    def test_prompt_lists_units_and_script(self):
        units = [_unit("1-0", "music", 30.0, name="钢琴"), _unit("3-0", "sfx", 2.0, name="刮擦")]
        messages = build_messages("这是一段文稿。", units, total=60.0)
        assert messages[0]["role"] == "system"
        body = messages[1]["content"]
        assert "#1-0" in body and "#3-0" in body
        assert "这是一段文稿。" in body
        assert "60.0" in body

    def test_empty_script_rejected(self):
        with pytest.raises(ValueError, match="原文稿"):
            build_messages("   ", [_unit("1-0", "music", 1.0)], total=10.0)


# ---------------------------------------------------------------------------
# LLM 客户端
# ---------------------------------------------------------------------------

class TestLLMClient:
    def _config(self, **kwargs):
        return LLMConfig(base_url="https://api.example/v1", model="chat-model", **kwargs)

    def test_endpoint_join(self):
        assert endpoint("https://api.example/v1") == "https://api.example/v1/chat/completions"
        assert (
            endpoint("https://api.example/v1/chat/completions")
            == "https://api.example/v1/chat/completions"
        )
        assert endpoint(" https://api.example/v1/ ") == "https://api.example/v1/chat/completions"
        with pytest.raises(ValueError, match="接口地址"):
            endpoint("")

    def test_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("GENVIDEO_TEST_KEY", raising=False)
        config = LLMConfig(
            base_url="https://api.example/v1", model="m", api_key_env="GENVIDEO_TEST_KEY"
        )
        with pytest.raises(ValueError, match="GENVIDEO_TEST_KEY"):
            chat([{"role": "user", "content": "hi"}], config)

    def test_returns_content(self, monkeypatch):
        monkeypatch.setenv("GENVIDEO_TEST_KEY", "k")
        seen = {}

        def fake_post(url, payload, headers, timeout):
            seen.update(url=url, payload=payload, headers=headers)
            return {"choices": [{"message": {"content": "ok"}}]}

        reply = chat(
            [{"role": "user", "content": "hi"}],
            LLMConfig(
                base_url="https://api.example/v1",
                model="m",
                api_key_env="GENVIDEO_TEST_KEY",
            ),
            post=fake_post,
        )
        assert reply == "ok"
        assert seen["url"] == "https://api.example/v1/chat/completions"
        assert seen["headers"]["Authorization"] == "Bearer k"
        assert seen["payload"]["model"] == "m"

    def test_retries_then_succeeds(self, monkeypatch):
        monkeypatch.setenv("GENVIDEO_TEST_KEY", "k")
        monkeypatch.setattr(llm_mod.time, "sleep", lambda *_: None)
        calls = []

        def flaky(url, payload, headers, timeout):
            calls.append(url)
            if len(calls) < 3:
                raise llm_mod._Retryable("HTTP 503")
            return {"choices": [{"message": {"content": "finally"}}]}

        reply = chat(
            [{"role": "user", "content": "hi"}],
            LLMConfig(
                base_url="https://api.example/v1",
                model="m",
                api_key_env="GENVIDEO_TEST_KEY",
                retries=3,
            ),
            post=flaky,
        )
        assert reply == "finally"
        assert len(calls) == 3

    def test_gives_up_after_retries(self, monkeypatch):
        monkeypatch.setenv("GENVIDEO_TEST_KEY", "k")
        monkeypatch.setattr(llm_mod.time, "sleep", lambda *_: None)

        def always_fail(url, payload, headers, timeout):
            raise llm_mod._Retryable("HTTP 500")

        with pytest.raises(RuntimeError, match="LLM 请求失败"):
            chat(
                [{"role": "user", "content": "hi"}],
                LLMConfig(
                    base_url="https://api.example/v1",
                    model="m",
                    api_key_env="GENVIDEO_TEST_KEY",
                    retries=2,
                ),
                post=always_fail,
            )

    def test_empty_choices_raises(self, monkeypatch):
        monkeypatch.setenv("GENVIDEO_TEST_KEY", "k")
        with pytest.raises(RuntimeError, match="没有 choices"):
            chat(
                [{"role": "user", "content": "hi"}],
                LLMConfig(
                    base_url="https://api.example/v1",
                    model="m",
                    api_key_env="GENVIDEO_TEST_KEY",
                ),
                post=lambda *_: {"choices": []},
            )
