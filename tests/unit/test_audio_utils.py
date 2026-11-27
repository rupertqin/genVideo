"""
audio_utils.py 模块的单元测试
"""
import pytest
from unittest.mock import patch, MagicMock

from genvideo.utils import audio_utils
from genvideo.utils.audio_utils import (
    get_audio_duration_ffmpeg,
    get_audio_pauses,
    get_audio_silences,
)


class TestGetAudioDuration:
    """get_audio_duration_ffmpeg 函数的测试"""

    def test_valid_audio_file(self, temp_audio_file):
        """测试有效音频文件的时长获取"""
        audio_path = temp_audio_file(duration=5.0)
        duration = get_audio_duration_ffmpeg(audio_path)
        assert isinstance(duration, float)
        assert duration > 0
        assert abs(duration - 5.0) < 0.1  # 允许小的误差

    def test_different_durations(self, temp_audio_file):
        """测试不同时长的音频文件"""
        durations = [1.0, 3.5, 10.0, 30.0]
        for expected_duration in durations:
            audio_path = temp_audio_file(duration=expected_duration)
            actual_duration = get_audio_duration_ffmpeg(audio_path)
            assert abs(actual_duration - expected_duration) < 0.2

    def test_nonexistent_file(self):
        """测试不存在的音频文件"""
        with pytest.raises(RuntimeError):
            get_audio_duration_ffmpeg("nonexistent.wav")

    @patch('genvideo.utils.audio_utils.av.open')
    def test_av_exception_handling(self, mock_av_open):
        """测试 PyAV 异常处理"""
        mock_av_open.side_effect = Exception("Test error")

        with pytest.raises(RuntimeError) as exc_info:
            get_audio_duration_ffmpeg("test.wav")

        assert "无法获取音频时长（PyAV）" in str(exc_info.value)

    @patch('genvideo.utils.audio_utils.av.open')
    def test_no_audio_stream(self, mock_av_open):
        """测试没有音频流的情况"""
        mock_container = MagicMock()
        mock_container.streams.audio = []
        mock_av_open.return_value.__enter__.return_value = mock_container

        with pytest.raises(RuntimeError):
            get_audio_duration_ffmpeg("test.wav")


class TestGetAudioSilences:
    """get_audio_silences：走 ffmpeg silencedetect，失败回退 PyAV"""

    # 真实 ffmpeg 的日志形态：silence_start 单独一行，silence_end 带 duration
    STDERR = """\
Input #0, wav, from 'a.wav':
  Duration: 00:00:10.00, bitrate: 705 kb/s
[silencedetect @ 0x7f01] silence_start: 1.2
[silencedetect @ 0x7f01] silence_end: 2.9 | silence_duration: 1.7
[silencedetect @ 0x7f01] silence_start: 5.0
[silencedetect @ 0x7f01] silence_end: 5.1 | silence_duration: 0.1
[silencedetect @ 0x7f01] silence_start: 9.5
"""

    @staticmethod
    def _mock_run(monkeypatch, stderr, returncode=0):
        """接管 subprocess.run，记录命令并返回伪造的进程结果"""
        calls = []
        monkeypatch.setattr(
            audio_utils.subprocess,
            "run",
            lambda cmd, **kw: calls.append(cmd) or type(
                "R", (), {"returncode": returncode, "stderr": stderr}
            )(),
        )
        return calls

    def test_parses_silences_and_drops_short_ones(self, monkeypatch):
        """解析 silence_end/duration；短于 min_pause 的停顿与尾部静音都被丢弃"""
        calls = self._mock_run(monkeypatch, self.STDERR)

        silences = get_audio_silences("a.wav", min_pause=0.5, noise_threshold=-35.0)

        assert len(silences) == 1
        start, duration = silences[0]
        assert start == pytest.approx(1.2)
        assert duration == pytest.approx(1.7)

        command = " ".join(calls[0])
        assert "silencedetect=noise=-35.0dB:d=0.5" in command
        assert "a.wav" in command

    def test_min_pause_is_passed_to_filter(self, monkeypatch):
        """min_pause 与阈值都体现在滤镜参数里"""
        calls = self._mock_run(monkeypatch, "")

        assert get_audio_silences("a.wav", min_pause=0.3, noise_threshold=-30.0) == []
        assert "silencedetect=noise=-30.0dB:d=0.3" in " ".join(calls[0])

    def test_empty_output_returns_empty_list(self, monkeypatch):
        """没有静音时返回空列表"""
        self._mock_run(monkeypatch, "Input #0, wav, from 'a.wav':\n")
        assert get_audio_silences("a.wav") == []

    def test_falls_back_to_pyav_when_ffmpeg_fails(self, monkeypatch):
        """ffmpeg 执行失败时回退 PyAV 实现，返回契约不变"""
        self._mock_run(monkeypatch, "boom: no such file", returncode=1)
        used = []
        monkeypatch.setattr(
            audio_utils,
            "_get_audio_silences_pyav",
            lambda path, min_pause, noise_threshold: used.append(path) or [(3.0, 1.0)],
        )

        silences = get_audio_silences("a.wav", min_pause=0.5, noise_threshold=-35.0)

        assert silences == [(3.0, 1.0)]
        assert used == ["a.wav"]


class TestGetAudioSilencesPyav:
    """PyAV 回退实现：只在 ffmpeg 不可用时使用"""

    def test_error_returns_empty_and_warns(self, monkeypatch, capsys):
        """解码异常时返回空列表并打印警告，不向上抛"""
        monkeypatch.setattr(audio_utils.av, "open", MagicMock(side_effect=Exception("Test error")))

        assert audio_utils._get_audio_silences_pyav("test.wav") == []
        assert "检测音频停顿时出错" in capsys.readouterr().out


class TestGetAudioPauses:
    """get_audio_pauses：在静音区间之上按最小间隔过滤"""

    @staticmethod
    def _silences(monkeypatch, values):
        monkeypatch.setattr(
            audio_utils, "get_audio_silences", lambda path, min_pause, noise_threshold: values
        )

    def test_filters_points_closer_than_interval(self, monkeypatch):
        """间隔不足 min_interval 的停顿点被丢弃"""
        self._silences(monkeypatch, [(1.0, 1.0), (3.0, 1.0), (9.0, 1.0)])

        assert get_audio_pauses("a.wav", min_pause=0.5, min_interval=5.0) == [9.0]

    def test_zero_interval_keeps_all(self, monkeypatch):
        """min_interval=0 时不过滤"""
        self._silences(monkeypatch, [(1.0, 1.0), (3.0, 1.0)])

        assert get_audio_pauses("a.wav", min_interval=0) == [1.0, 3.0]

    def test_no_silence_returns_empty(self, monkeypatch):
        """没有停顿点时返回空列表"""
        self._silences(monkeypatch, [])

        assert get_audio_pauses("a.wav") == []
