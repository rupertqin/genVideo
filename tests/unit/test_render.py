"""
render 包（编码器 / 进度计时 / ffmpeg 滤镜链后端）的单元测试
"""
from types import SimpleNamespace

import pytest

from genvideo.render import encoder as encoder_mod
from genvideo.render import ffmpeg as ffmpeg_mod
from genvideo.render import progress as progress_mod
from genvideo.utils.audio_mix import AudioEvent, AudioPlan, AudioTrackPlan
from genvideo.utils.media_utils import MediaType


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------

class TestResolveEncoder:
    def test_explicit_encoder_passthrough(self):
        assert encoder_mod.resolve_encoder("libx264") == "libx264"
        assert encoder_mod.resolve_encoder("h264_nvenc") == "h264_nvenc"

    def test_auto_with_hardware(self, monkeypatch):
        monkeypatch.setattr(encoder_mod, "detect_hardware_encoder", lambda: "h264_videotoolbox")
        assert encoder_mod.resolve_encoder("auto") == "h264_videotoolbox"

    def test_auto_fallback_to_libx264(self, monkeypatch):
        monkeypatch.setattr(encoder_mod, "detect_hardware_encoder", lambda: None)
        assert encoder_mod.resolve_encoder("auto") == "libx264"


class TestBuildWriteKwargs:
    def test_software_keeps_preset(self):
        kwargs = encoder_mod.build_write_kwargs(24, "libx264", "veryfast", "5000k")
        assert kwargs["preset"] == "veryfast"
        assert kwargs["codec"] == "libx264"

    def test_hardware_omits_preset(self):
        kwargs = encoder_mod.build_write_kwargs(24, "h264_videotoolbox", "veryfast", "8000k")
        assert "preset" not in kwargs


class TestBuildFfmpegEncodeArgs:
    def test_libx264(self):
        args = encoder_mod.build_ffmpeg_encode_args("libx264", "veryfast", "5000k")
        assert args == ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "5000k"]

    def test_videotoolbox(self):
        args = encoder_mod.build_ffmpeg_encode_args("h264_videotoolbox", None, "12000k")
        assert args[0:2] == ["-c:v", "h264_videotoolbox"]
        assert "-b:v" in args and "12000k" in args
        assert "-allow_sw" in args


# ---------------------------------------------------------------------------
# progress
# ---------------------------------------------------------------------------

class TestFpsMeter:
    def test_elapsed_and_fps(self, monkeypatch):
        times = iter([100.0, 105.0])
        monkeypatch.setattr(progress_mod.time, "time", lambda: next(times))
        meter = progress_mod.FpsMeter()
        meter.start()
        meter.stop(frames=100)
        assert meter.elapsed == pytest.approx(5.0)
        assert meter.fps == pytest.approx(20.0)

    def test_no_frames_fps_none(self):
        meter = progress_mod.FpsMeter()
        meter.start()
        meter.stop()
        assert meter.fps is None


class TestParseFfmpegProgress:
    def test_parse_kv(self):
        state = {}
        progress_mod.parse_ffmpeg_progress("frame=100", state)
        progress_mod.parse_ffmpeg_progress("fps=42.5", state)
        progress_mod.parse_ffmpeg_progress("out_time=00:00:03.50", state)
        assert state["frame"] == "100"
        assert state["fps"] == "42.5"
        assert state["out_time"] == "00:00:03.50"

    def test_ignore_noise(self):
        state = {}
        progress_mod.parse_ffmpeg_progress("", state)
        progress_mod.parse_ffmpeg_progress("garbage", state)
        assert state == {}


# ---------------------------------------------------------------------------
# ffmpeg 滤镜链后端
# ---------------------------------------------------------------------------

class TestSegmentDurations:
    def test_basic(self):
        assert ffmpeg_mod._segment_durations([0.0, 3.0, 5.0, 9.0]) == [3.0, 2.0, 4.0]


class TestClampTransition:
    def test_within_range(self):
        assert ffmpeg_mod._clamp_transition(1.0, [3.0, 5.0, 4.0]) == 1.0

    def test_clamped_to_shortest(self):
        # 最短段 3.0，1.0 过渡 < 3.0，不 clamp
        assert ffmpeg_mod._clamp_transition(2.9, [3.0, 5.0]) == pytest.approx(2.9)
        # 过渡超过最短段，clamp 到最短段 - 0.01
        assert ffmpeg_mod._clamp_transition(5.0, [3.0, 5.0]) == pytest.approx(2.99)

    def test_zero_or_single_segment(self):
        assert ffmpeg_mod._clamp_transition(1.0, [3.0]) == 0.0
        assert ffmpeg_mod._clamp_transition(0.0, [3.0, 5.0]) == 0.0


class TestJoinTransitions:
    """逐接缝转场：格内硬切、格间转场（切片段接续换镜时用）"""

    def test_uniform_when_no_override(self):
        assert ffmpeg_mod._join_transitions([3.0, 5.0, 4.0], 1.0) == [1.0, 1.0]

    def test_override_zero_is_hard_cut(self):
        assert ffmpeg_mod._join_transitions([3.0, 2.0, 4.0], 1.0, [0.0, 1.0]) == [0.0, 1.0]

    def test_override_clamped_by_neighbour_segments(self):
        assert ffmpeg_mod._join_transitions([1.0, 5.0], 1.0, [3.0]) == [pytest.approx(0.99)]

    def test_short_override_falls_back_to_uniform(self):
        assert ffmpeg_mod._join_transitions([3.0, 3.0, 3.0], 1.0, [0.0]) == [1.0, 1.0]

    def test_single_segment_has_no_join(self):
        assert ffmpeg_mod._join_transitions([3.0], 1.0) == []


class TestBuildFilterComplex:
    @staticmethod
    def _media(count, media_type=MediaType.IMAGE):
        return [SimpleNamespace(media_type=media_type, path=f"/tmp/m{i}.mp4") for i in range(count)]

    @staticmethod
    def _fullscreen():
        # 无背景无 mask：图片 cover 铺满
        return dict(img_base=0, mask_idx=None, has_bg=False, has_mask=False, hero_rect=(0, 0, 1920, 1080))

    @staticmethod
    def _hero_fade():
        # 有背景有 mask：图片 cover + alphamerge + overlay
        return dict(img_base=3, mask_idx=6, has_bg=True, has_mask=True, hero_rect=(0, 0, 1152, 1080))

    def _build(self, durations, transition=0.0, ass_path=None, fontsdir=None,
               media_type=MediaType.IMAGE, fps=24, **kwargs):
        media = self._media(max(1, len(durations)), media_type)
        return ffmpeg_mod._build_filter_complex(
            durations, media, [1920, 1080], fps, transition, ass_path, fontsdir, **kwargs
        )

    def test_fullscreen_cover(self):
        fc = self._build([3.0], **self._fullscreen())
        assert "scale=1920:1080" in fc
        assert "null,format=yuv420p[vout]" in fc
        assert "overlay" not in fc and "alphamerge" not in fc

    def test_fullscreen_contain_pads_black(self):
        fc = self._build([3.0], fit="contain", **self._fullscreen())
        assert "force_original_aspect_ratio=decrease" in fc
        assert "pad=1920:1080" in fc and "color=black" in fc
        assert "crop=1920:1080" not in fc

    def test_fullscreen_fill_stretches(self):
        fc = self._build([3.0], fit="fill", **self._fullscreen())
        assert "scale=1920:1080,setsar=1" in fc
        assert "crop=" not in fc and "pad=" not in fc

    def test_hero_ignores_fit(self):
        """card/hero 的前景图固定 cover，不受 fullscreen 的 fit 影响"""
        fc = self._build([3.0], fit="contain", **self._hero_fade())
        assert "pad=" not in fc
        assert "force_original_aspect_ratio=increase" in fc

    def test_hero_fade_alphamerge_overlay(self):
        fc = self._build([3.0], **self._hero_fade())
        assert "scale=1152:1080" in fc
        assert "alphamerge" in fc
        assert "overlay=0:0" in fc

    def test_hero_no_fade_no_alphamerge(self):
        opts = self._hero_fade()
        opts["has_mask"] = False
        opts["mask_idx"] = None
        fc = self._build([3.0], **opts)
        assert "alphamerge" not in fc
        assert "overlay=0:0" in fc

    def test_multi_segment_concat_no_transition(self):
        fc = self._build([2.0, 3.0], **self._fullscreen())
        assert "concat=n=2:v=1:a=0" in fc
        assert "xfade" not in fc

    def test_multi_segment_xfade(self):
        # durations=[3,5,4], trans=1 -> offsets: xfade1=3, xfade2=8
        fc = self._build([3.0, 5.0, 4.0], transition=1.0, **self._fullscreen())
        assert "xfade=transition=fade:duration=1.0000:offset=3.0000" in fc
        assert "xfade=transition=fade:duration=1.0000:offset=8.0000" in fc

    def test_mixed_hard_cut_and_xfade(self):
        """格内硬切 + 格间转场：concat 与 xfade 混用，offset 仍按段时长累加"""
        fc = self._build(
            [3.0, 2.0, 4.0], transition=1.0, transitions=[0.0, 1.0], **self._fullscreen()
        )
        assert "concat=n=2:v=1:a=0" in fc
        assert "[c1]" in fc
        # concat 之后要恢复时间基，否则接 xfade 会报 timebase 不匹配
        assert "settb=expr=1/24" in fc
        assert "xfade=transition=fade:duration=1.0000:offset=5.0000" in fc

    def test_video_segment_normalizes_rate_and_timebase(self):
        """视频段要重置 PTS 再定帧率，否则 xfade 取不到常量帧率"""
        fc = self._build([3.0], media_type=MediaType.VIDEO, fps=24, **self._fullscreen())
        assert "setpts=PTS-STARTPTS" in fc
        assert "fps=24" in fc
        assert fc.index("setpts=PTS-STARTPTS") < fc.index("fps=24")
        assert "overlay" not in fc and "alphamerge" not in fc

    def test_ass_subtitle_filter(self):
        """字幕走单条 ass 滤镜，不再生成逐条 overlay"""
        fc = self._build([3.0], ass_path="/tmp/sub.ass", **self._fullscreen())
        assert "ass=filename=/tmp/sub.ass" in fc
        assert "enable='between" not in fc
        assert fc.rstrip().endswith("[vout]")

    def test_ass_subtitle_fontsdir(self):
        """显式配置字体时把 fontsdir 传给 libass"""
        fc = self._build([3.0], ass_path="/tmp/sub.ass", fontsdir="/tmp/fonts", **self._fullscreen())
        assert "fontsdir=/tmp/fonts" in fc


class TestBuildCommand:
    @staticmethod
    def _media(count, media_type=MediaType.IMAGE):
        return [SimpleNamespace(media_type=media_type, path=f"/tmp/m{i}.mp4") for i in range(count)]

    def _command(self, media, durations, transition=0.0):
        return ffmpeg_mod._build_command(
            media, durations, "audio.m4a", "out.mp4", [1920, 1080], 24, transition,
            None, None, "libx264", "veryfast", "5000k", None, None, (0, 0, 1920, 1080),
        )

    def test_image_input_uses_loop(self):
        command = self._command(self._media(1), [3.0])
        index = command.index("/tmp/m0.mp4")
        assert command[index - 1] == "-i"
        assert "-loop" in command[max(0, index - 7):index]
        assert "-framerate" in command[max(0, index - 7):index]

    def test_video_input_has_no_loop(self):
        """视频段直接按需截取，不能再加 -loop（否则会被无限循环）"""
        command = self._command(self._media(1, MediaType.VIDEO), [3.0])
        index = command.index("/tmp/m0.mp4")
        assert command[index - 3:index] == ["-t", "3.0000", "-i"]
        assert "-loop" not in command

    def test_audio_input_index_after_segments(self):
        command = self._command(self._media(2), [2.0, 3.0])
        assert command[command.index("audio.m4a") - 1] == "-i"
        assert "-map" in command and "2:a:0" in command

    def test_transition_override_shortens_segment_input(self):
        """接缝是硬切（0）时，该段输入不该再多截一段转场冗余"""
        command = ffmpeg_mod._build_command(
            self._media(2, MediaType.VIDEO), [2.0, 3.0], "audio.m4a", "out.mp4",
            [1920, 1080], 24, 1.0, None, None, "libx264", "veryfast", "5000k",
            None, None, (0, 0, 1920, 1080), transitions=[0.0],
        )
        index = command.index("/tmp/m0.mp4")
        assert command[index - 3:index] == ["-t", "2.0000", "-i"]


class TestAudioPlanCommand:
    """多轨音频计划（旁白 + 音乐 / 环境声 / 音效 / 转场）在 ffmpeg 命令里的接线"""

    def _command(self, plan, durations=(45.0, 45.0), **kwargs):
        return ffmpeg_mod._build_command(
            self._media(2, MediaType.VIDEO), list(durations), "audio.m4a", "out.mp4",
            [1920, 1080], 24, 1.0, None, None, "libx264", "veryfast", "5000k",
            None, None, (0, 0, 1920, 1080), audio_plan=plan, **kwargs,
        )

    @staticmethod
    def _media(count, media_type=MediaType.IMAGE):
        return [
            SimpleNamespace(path=f"/tmp/m{i}.mp4", media_type=media_type) for i in range(count)
        ]

    @staticmethod
    def _plan(narration=None, tracks=None, duration=90.0):
        if narration is None:
            narration = [AudioEvent(path="audio.m4a", at=0.0, duration=90.0)]
        return AudioPlan(narration=narration, tracks=tracks or [], duration=duration)

    @staticmethod
    def _filters(command):
        return command[command.index("-filter_complex") + 1]

    def test_without_plan_maps_narration_directly(self):
        command = self._command(None)
        assert "2:a:0" in command

    def test_narration_only_skips_amix(self):
        """只有旁白时不必 amix（单路直通限幅器），也没有侧链闪避"""
        command = self._command(self._plan())
        filters = self._filters(command)

        assert "[2:a]aresample=48000" in filters  # 旁白（两个视频段之后）
        assert "atrim=start=0.0000:end=90.0000" in filters
        assert "sidechaincompress" not in filters
        assert "alimiter=limit=0.95:level=0" in filters
        assert "[aout]" in command

    def test_outro_fade_skips_narration(self):
        """片尾淡出只压在音乐/环境声的 bus 上，旁白要说到最后一句"""
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="music",
                    events=[AudioEvent(path="/tmp/bgm.wav", at=0.0, duration=90.0)],
                )
            ]
        )
        command = self._command(plan, durations=(88.0, 2.0), outro={"fade": 1.5, "audio_fade": 1.5})
        filters = self._filters(command)

        # 淡出挂在 bus 上（音乐），而不是最终混音 [aout]（会把旁白一起压低）
        assert "afade=t=out:st=88.5000:d=1.5000[busf0]" in filters
        assert "afade=t=out:st=88.5000:d=1.5000[aout]" not in filters

    def test_outro_fade_absent_without_tracks(self):
        """只有旁白时不做任何淡出"""
        command = self._command(self._plan(), durations=(88.0, 2.0), outro={"fade": 1.5, "audio_fade": 1.5})
        assert "afade=t=out" not in self._filters(command)

    def test_music_track_loops_ducks_and_dips(self):
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="music",
                    gain_db=-3.0,
                    duck_under_narration=True,
                    dip_under_transition=True,
                    events=[
                        AudioEvent(
                            path="/tmp/bgm.wav", at=0.0, duration=90.0,
                            loop=True, source_length=15.0, fade_in=1.5, fade_out=2.0,
                        )
                    ],
                ),
                AudioTrackPlan(
                    role="transition",
                    events=[AudioEvent(path="/tmp/whoosh.wav", at=7.68, duration=2.32)],
                ),
            ]
        )

        command = self._command(plan)
        bgm_index = command.index("/tmp/bgm.wav")
        # 输入只取用到的源范围，精确取段交给 atrim；循环交给 aloop
        assert command[bgm_index - 3:bgm_index] == ["-t", "15.0000", "-i"]

        filters = self._filters(command)
        assert "aloop=loop=-1:size=720000" in filters
        assert "afade=t=in:st=0:d=1.50" in filters
        assert "afade=t=out:st=88.00:d=2.00" in filters  # 循环轨道按项目结尾淡出
        assert "volume=-3.00dB" in filters
        # 旁白当侧链 key（补静音到项目结尾，否则音乐跟着旁白一起收口），音乐总线被压
        assert "[nr0]asplit=2[narrpad0][narrmix]" in filters
        assert "[narrpad0]apad=whole_dur=90.0000[narrk0]" in filters
        assert "[t0a][narrk0]sidechaincompress" in filters
        # 转场音效区间挖断口
        assert "volume=volume=0.280:enable='between(t,7.580,10.200)'" in filters
        # 总混：旁白 + 音乐（已闪避）+ 转场
        assert "[narrmix][t0d][t1_0]amix=inputs=3" in filters

    def test_track_without_ducking_skips_sidechain(self):
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="sfx",
                    events=[AudioEvent(path="/tmp/whoosh.wav", at=1.0, duration=2.32)],
                )
            ]
        )

        filters = self._filters(self._command(plan))
        assert "sidechaincompress" not in filters
        assert "adelay=1000:all=1" in filters
        assert "[nr0][t0_0]amix=inputs=2" in filters

    def test_segment_uses_source_start_via_atrim(self):
        """库里把音频切成段时，用 atrim 按 source_start 精确取，不重开输入"""
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="sfx",
                    events=[
                        AudioEvent(path="/tmp/whoosh.wav", at=1.0, duration=2.0, source_start=5.0)
                    ],
                )
            ]
        )

        command = self._command(plan)
        index = command.index("/tmp/whoosh.wav")
        assert command[index - 3:index] == ["-t", "7.0000", "-i"]
        assert "atrim=start=5.0000:end=7.0000" in self._filters(command)

    def test_same_asset_used_twice_is_opened_once(self):
        """同一素材在时间轴上出现两次：只解码一次，asplit 分发"""
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="ambience",
                    events=[
                        AudioEvent(path="/tmp/wind.wav", at=0.0, duration=20.0, fade_in=3.0),
                        AudioEvent(path="/tmp/wind.wav", at=40.0, duration=10.0, source_start=5.0),
                    ],
                )
            ]
        )

        command = self._command(plan)
        assert command.count("/tmp/wind.wav") == 1
        filters = self._filters(command)
        assert "asplit=2[t0_0p][t0_1p]" in filters

    def test_automation_becomes_volume_expression(self):
        """音量自动化编译成按帧求值的 volume 表达式"""
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="music",
                    automation=[(0.0, -12.0), (12.0, 0.0)],
                    events=[AudioEvent(path="/tmp/bgm.wav", at=0.0, duration=15.0)],
                )
            ]
        )

        filters = self._filters(self._command(plan))
        assert "volume=volume='if(lt(t,0.0000),0.251189," in filters
        assert "eval=frame" in filters

    def test_multiple_ducking_tracks_each_get_their_own_key(self):
        """两条轨道都要闪避时，侧链 key 必须 asplit 成两份（标签只能消费一次）"""
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="music",
                    duck_under_narration=True,
                    events=[AudioEvent(path="/tmp/bgm.wav", at=0.0, duration=15.0)],
                ),
                AudioTrackPlan(
                    role="ambience",
                    duck_under_narration=True,
                    events=[AudioEvent(path="/tmp/rain.wav", at=0.0, duration=15.0)],
                ),
            ]
        )

        filters = self._filters(self._command(plan))
        assert "[nr0]asplit=3[narrpad0][narrpad1][narrmix]" in filters
        assert "[t0_0][narrk0]sidechaincompress" in filters
        assert "[t1_0][narrk1]sidechaincompress" in filters

    def test_transition_track_is_never_dipped(self):
        """转场轨自己不该被断口压（否则音效被挖掉一半）"""
        plan = self._plan(
            tracks=[
                AudioTrackPlan(
                    role="transition",
                    dip_under_transition=True,
                    events=[AudioEvent(path="/tmp/whoosh.wav", at=7.68, duration=2.32)],
                )
            ]
        )

        filters = self._filters(self._command(plan))
        assert "enable='between" not in filters

class TestOutroFreeze:
    """片尾画面由 render_outro_clip 渲染成独立片段（失焦 + 压暗 + 标题渐现），ffmpeg 侧不再做 tpad/fade"""

    @staticmethod
    def _build(ass_path=None, **kwargs):
        media = [SimpleNamespace(media_type=MediaType.IMAGE, path="/tmp/m0.png")]
        return ffmpeg_mod._build_filter_complex(
            [8.0], media, [1920, 1080], 24, 0.0, ass_path, None,
            img_base=0, mask_idx=None, has_bg=False, has_mask=False,
            hero_rect=(0, 0, 1920, 1080), **kwargs,
        )

    def test_no_visual_fade_in_filter(self):
        """ffmpeg 的 gblur 不接受时间变量，做不出连续对焦，所以这段不该出现在滤镜里"""
        fc = self._build(outro={"fade": 1.5})
        assert "tpad" not in fc
        assert "fade=t=out" not in fc

    def test_ass_still_rendered(self):
        fc = self._build(ass_path="/tmp/a.ass", outro={"fade": 1.0})
        assert "ass=filename=/tmp/a.ass" in fc
