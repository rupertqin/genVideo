"""
generate.create_slideshow 工作流程的集成测试

覆盖：渲染后端接线（frame / ffmpeg）、动画、尺寸解析、音频时长、
切图点驱动的媒体轮播、错误处理与配置校验。
"""
import os
import shutil
import wave

import numpy as np
import pytest
from PIL import Image

from genvideo.generate import create_slideshow
from genvideo.utils.media_utils import MediaItem, MediaType
from genvideo.utils.animation_utils import AnimationConfig
from genvideo.utils.slideshow_utils import SlideshowController


SAMPLE_RATE = 8000


def _make_images(tmp_dir, count=2, size=(640, 480)):
    """在临时目录里生成 count 张图片，返回 MediaItem 列表"""
    items = []
    for i in range(count):
        path = os.path.join(tmp_dir, f"img{i}.jpg")
        Image.new("RGB", size, ((i * 40) % 255, 60, 120)).save(path, "JPEG")
        items.append(MediaItem(path=path, media_type=MediaType.IMAGE, name=os.path.basename(path)))
    return items


def _tone(duration):
    """440Hz 正弦波（16 位单声道）"""
    frames = int(duration * SAMPLE_RATE)
    t = np.linspace(0, duration, frames, endpoint=False)
    return (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)


def _make_audio(path, tone=0.4, silence=0.5, parts=3):
    """生成带停顿的音频（每段 tone 后接 silence），用于制造静音切图点"""
    chunks = []
    for i in range(parts):
        chunks.append(_tone(tone))
        if i != parts - 1:
            chunks.append(np.zeros(int(silence * SAMPLE_RATE), dtype=np.int16))
    data = np.concatenate(chunks)

    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(data.tobytes())
    return path


@pytest.fixture
def media_workspace(temp_dir):
    """图片 + 带停顿音频的最小工作区"""
    images = _make_images(temp_dir, count=2)
    audio_path = _make_audio(os.path.join(temp_dir, "audio.wav"))
    return images, audio_path


class TestGenerateSlideshowWorkflow:
    """create_slideshow 函数的集成测试"""

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_basic_slideshow_generation(self, media_workspace, temp_dir):
        """frame 后端：按音频静音切图，多张图片轮播生成视频"""
        images, audio_path = media_workspace
        output_path = os.path.join(temp_dir, "test_output.mp4")

        create_slideshow(
            media_items=images,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(160, 120),
            fps=5,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            backend="frame",
        )

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_ffmpeg_backend_generation(self, media_workspace, temp_dir):
        """ffmpeg 滤镜链后端：只支持图片轮播，输出成片"""
        images, audio_path = media_workspace
        output_path = os.path.join(temp_dir, "test_ffmpeg.mp4")

        create_slideshow(
            media_items=images,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(160, 120),
            fps=5,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            backend="ffmpeg",
        )

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_slideshow_with_animation(self, media_workspace, temp_dir):
        """frame 后端 + 指定动画：ZOOM_IN 动画生效且能正常出片"""
        images, audio_path = media_workspace
        output_path = os.path.join(temp_dir, "test_animated.mp4")

        animation_config = AnimationConfig(
            animation_type=AnimationConfig.ZOOM_IN,
            intensity=0.1,
            easing="ease_in_out_quad",
        )

        create_slideshow(
            media_items=images,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(160, 120),
            fps=5,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            random_animation=False,
            animation_config=animation_config,
            backend="frame",
        )

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_slideshow_with_random_animation(self, media_workspace, temp_dir):
        """frame 后端 + 随机动画：每张图片随机选动画也能正常出片"""
        images, audio_path = media_workspace
        output_path = os.path.join(temp_dir, "test_random_animated.mp4")

        create_slideshow(
            media_items=images,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(160, 120),
            fps=5,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            random_animation=True,
            animation_config=None,
            backend="frame",
        )

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_video_size_parsing_integration(self, media_workspace, temp_dir):
        """尺寸解析在集成流程中生效：tuple / 预设名 / WIDTHxHEIGHT 都能出片"""
        images, audio_path = media_workspace
        test_sizes = [
            (160, 120),  # tuple
            "TEST_SMALL",  # 预设名称
            "160x120",  # WIDTHxHEIGHT 格式
        ]

        for index, stage_size in enumerate(test_sizes):
            output_path = os.path.join(temp_dir, f"test_size_{index}.mp4")
            create_slideshow(
                media_items=images,
                audio_path=audio_path,
                output_path=output_path,
                stage_size=stage_size,
                fps=5,
                transition_duration=0,
                switch_mode="silence",
                min_pause=0.3,
                min_interval=0.2,
                backend="frame",
            )
            assert os.path.exists(output_path)

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_slideshow_controller_integration(self, media_workspace):
        """SlideshowController 在实际流程中的集成：切换数量与时间区间连续"""
        images, _ = media_workspace

        audio_duration = 10.0
        change_points = [0.0, 2.0, 5.0, 8.0, audio_duration]
        controller = SlideshowController(images, change_points, random_loop=False)

        segments = []
        while True:
            segment = controller.next()
            if segment is None:
                break
            segments.append(segment)

        # 切换点数量决定片段数量
        assert len(segments) == len(change_points) - 1

        # 当前片段结束时间等于下一片段开始时间
        for current, following in zip(segments, segments[1:]):
            assert current.end_time == pytest.approx(following.start_time)

        # 素材循环使用，且首片段从 0 开始
        assert segments[0].start_time == 0.0
        assert [segment.media_item.name for segment in segments[:2]] == [
            item.name for item in images
        ]

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_audio_processing_integration(self, media_workspace, temp_dir, monkeypatch):
        """音频时长交给 get_audio_duration_ffmpeg，被调用一次且成片不受影响"""
        images, audio_path = media_workspace
        output_path = os.path.join(temp_dir, "test_audio_integration.mp4")

        calls = []

        def fake_duration(path):
            calls.append(path)
            return 2.2  # 与实际音频长度一致，避免 MoviePy 裁剪越界

        monkeypatch.setattr("genvideo.generate.get_audio_duration_ffmpeg", fake_duration)

        create_slideshow(
            media_items=images,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(160, 120),
            fps=5,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            backend="frame",
        )

        # 音频时长被探测一次（未传 audio_duration 时用原始时长）
        assert calls == [audio_path]
        assert os.path.exists(output_path)

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_error_handling_integration(self, media_workspace, temp_dir):
        """素材文件不存在时抛 FileNotFoundError"""
        _, audio_path = media_workspace
        invalid_items = [
            MediaItem(path="nonexistent1.jpg", media_type=MediaType.IMAGE, name="nonexistent1.jpg"),
        ]

        with pytest.raises(FileNotFoundError):
            create_slideshow(
                media_items=invalid_items,
                audio_path=audio_path,
                output_path=os.path.join(temp_dir, "error_test.mp4"),
                stage_size=(160, 120),
                fps=5,
                transition_duration=0,
                switch_mode="silence",
                min_pause=0.3,
                min_interval=0.2,
                backend="frame",
            )

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_minimal_inputs(self, media_workspace, temp_dir):
        """最小输入：一张图片 + 极低分辨率/帧率"""
        images, audio_path = media_workspace
        output_path = os.path.join(temp_dir, "test_minimal.mp4")

        create_slideshow(
            media_items=images[:1],
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(64, 48),
            fps=4,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            backend="frame",
        )

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    @pytest.mark.slow
    def test_large_inputs(self, media_workspace, temp_dir):
        """大量素材：素材数量多于切换点时循环使用，仍能出片"""
        images, audio_path = media_workspace
        large_items = []
        for i in range(10):
            source = images[i % len(images)]
            new_path = os.path.join(temp_dir, f"large_img_{i}.jpg")
            shutil.copy2(source.path, new_path)
            large_items.append(
                MediaItem(path=new_path, media_type=MediaType.IMAGE, name=os.path.basename(new_path))
            )

        output_path = os.path.join(temp_dir, "test_large.mp4")

        create_slideshow(
            media_items=large_items,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=(160, 120),
            fps=5,
            transition_duration=0,
            switch_mode="silence",
            min_pause=0.3,
            min_interval=0.2,
            random_animation=True,
            backend="frame",
        )

        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0

    def test_configuration_validation(self, media_workspace, temp_dir):
        """无效视频尺寸抛 ValueError；paragraph 模式缺原文稿也抛 ValueError"""
        images, audio_path = media_workspace

        for invalid_size in ["INVALID_SIZE", "123"]:
            with pytest.raises(ValueError):
                create_slideshow(
                    media_items=images,
                    audio_path=audio_path,
                    output_path=os.path.join(temp_dir, "test_config.mp4"),
                    stage_size=invalid_size,
                    fps=10,
                    transition_duration=0,
                    switch_mode="silence",
                )

        with pytest.raises(ValueError, match="script_text"):
            create_slideshow(
                media_items=images,
                audio_path=audio_path,
                output_path=os.path.join(temp_dir, "test_config.mp4"),
                stage_size=(160, 120),
                fps=10,
                transition_duration=0,
                switch_mode="paragraph",
            )

    @pytest.mark.requires_images
    @pytest.mark.requires_audio
    def test_workflow_state_consistency(self, media_workspace):
        """控制器重置后状态与初始一致"""
        images, _ = media_workspace
        change_points = [0.0, 2.0, 5.0, 10.0]

        controller = SlideshowController(images, change_points)
        controller.next()
        controller.next()

        controller.reset()
        assert controller.idx == 0
        assert controller.last_media_item is None

        first_segment = controller.next()
        assert first_segment.start_time == 0.0
        assert first_segment.media_item.name == images[0].name
