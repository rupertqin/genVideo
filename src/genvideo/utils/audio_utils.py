"""
音频处理工具模块
提供音频时长获取和停顿点检测功能
"""
import re
import subprocess

import av
import numpy as np

# silencedetect 的输出行样例：
#   [silencedetect @ 0x...] silence_start: 1.234
#   [silencedetect @ 0x...] silence_end: 2.345 | silence_duration: 1.111
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*(-?\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*(\d+(?:\.\d+)?)"
)


def get_audio_duration_ffmpeg(audio_path):
    """
    使用 PyAV 获取音频文件的时长

    参数:
        audio_path (str): 音频文件路径

    返回:
        float: 音频时长（秒）

    异常:
        RuntimeError: 无法获取音频时长时抛出
    """
    try:
        with av.open(audio_path) as container:
            audio_stream = container.streams.audio[0]
            # 使用 duration 和 time_base 计算时长
            if audio_stream.duration:
                duration = float(audio_stream.duration * audio_stream.time_base)
            else:
                # 如果流没有 duration，使用容器的 duration
                duration = float(container.duration) / av.time_base
            return duration
    except Exception as e:
        raise RuntimeError(f"无法获取音频时长（PyAV）：{e}")


def _ffmpeg_exe():
    """优先用 imageio-ffmpeg 自带的 ffmpeg"""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _parse_silencedetect(stderr, min_pause):
    """
    解析 ffmpeg silencedetect 的输出，返回 [(静音开始时间, 静音时长)]。

    ``silence_end`` 行给的是结束时间与时长，开始时间按 结束 - 时长 反推。

    结尾处的静音没有 ``silence_end``（文件直接结束），时长未知，这里跳过——
    段落切换只需要「落在段末的那段停顿」，尾部静音不会成为切换点。
    """
    silences = []
    for line in (stderr or "").splitlines():
        match = _SILENCE_END_RE.search(line)
        if not match:
            continue
        end = float(match.group(1))
        duration = float(match.group(2))
        if duration >= min_pause:
            silences.append((end - duration, duration))
    return silences


def _get_audio_silences_ffmpeg(audio_path, min_pause, noise_threshold):
    """
    用 ffmpeg 的 silencedetect 滤镜检测静音区间（只解码一次，比逐帧算 RMS 快很多）。

    返回:
        list[tuple[float, float]]: [(静音开始时间, 静音时长)]

    异常:
        RuntimeError: ffmpeg 执行失败（调用方会回退 PyAV 实现）
    """
    command = [
        _ffmpeg_exe(), "-hide_banner", "-nostats", "-loglevel", "info",
        "-i", audio_path,
        "-af", f"silencedetect=noise={noise_threshold}dB:d={min_pause}",
        "-f", "null", "-",
    ]
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode != 0:
        detail = (process.stderr or "").strip().splitlines()
        tail = " / ".join(detail[-3:]) if detail else "无输出"
        raise RuntimeError(tail)
    return _parse_silencedetect(process.stderr, min_pause)


def get_audio_silences(audio_path, min_pause=0.5, noise_threshold=-35.0):
    """
    检测音频静音区间，返回 (开始时间, 时长) 列表。
    只有停顿时长 >= min_pause 才计入。

    实现：优先用 ffmpeg 的 silencedetect 滤镜（一次解码、无可调参数），
    ffmpeg 不可用/执行失败时回退到 PyAV 逐帧 RMS 判定。

    参数:
        audio_path (str): 音频文件路径
        min_pause (float): 最小停顿时长（秒）
        noise_threshold (float): 噪音阈值（dB），默认 -35dB

    返回:
        list[tuple[float, float]]: [(静音开始时间, 静音时长)]，单位：秒
    """
    try:
        return _get_audio_silences_ffmpeg(audio_path, min_pause, noise_threshold)
    except Exception as e:
        print(f"警告：ffmpeg 静音检测失败，回退 PyAV：{e}")
    return _get_audio_silences_pyav(audio_path, min_pause, noise_threshold)


def _get_audio_silences_pyav(audio_path, min_pause=0.5, noise_threshold=-35.0):
    """
    使用 PyAV 逐帧 RMS 检测静音区间（ffmpeg 不可用时的回退实现）。
    只有停顿时长 >= min_pause 才计入。

    参数:
        audio_path (str): 音频文件路径
        min_pause (float): 最小停顿时长（秒）
        noise_threshold (float): 噪音阈值（dB），默认 -35dB

    返回:
        list[tuple[float, float]]: [(静音开始时间, 静音时长)]，单位：秒
    """
    silences = []

    try:
        with av.open(audio_path) as container:
            audio_stream = container.streams.audio[0]

            # 重采样到单声道，便于处理
            resampler = av.audio.resampler.AudioResampler(
                format='s16',
                layout='mono',
                rate=audio_stream.rate
            )

            silence_start = None
            current_time = 0.0
            frame_duration = 0.0

            for frame in container.decode(audio=0):
                # 重采样为单声道
                frame = resampler.resample(frame)
                if not frame:
                    continue
                frame = frame[0]

                # 将音频帧转换为 numpy 数组
                audio_array = frame.to_ndarray()

                # 计算当前帧的时间戳
                if frame.pts is not None:
                    current_time = float(frame.pts * frame.time_base)

                # 计算帧时长
                frame_duration = float(frame.samples) / frame.sample_rate

                # 计算帧的 RMS（均方根）振幅，并归一化到 [0, 1]
                if audio_array.size > 0:
                    # 归一化到 [-1, 1] 范围
                    audio_normalized = audio_array.astype(np.float32) / 32768.0

                    # 计算 RMS
                    rms = np.sqrt(np.mean(audio_normalized ** 2))

                    # 转换为 dB
                    if rms > 0:
                        rms_db = 20 * np.log10(rms)
                    else:
                        rms_db = -100  # 极小值

                    # 检测静音
                    is_silent = rms_db < noise_threshold

                    if is_silent:
                        if silence_start is None:
                            silence_start = current_time
                    else:
                        if silence_start is not None:
                            silence_duration = current_time - silence_start
                            if silence_duration >= min_pause:
                                silences.append((silence_start, silence_duration))
                            silence_start = None

            # 处理结尾的静音
            if silence_start is not None:
                silence_duration = (current_time + frame_duration) - silence_start
                if silence_duration >= min_pause:
                    silences.append((silence_start, silence_duration))

    except Exception as e:
        print(f"警告：检测音频停顿时出错（PyAV）：{e}")
        import traceback
        traceback.print_exc()
        return []

    return silences


def get_audio_pauses(audio_path, min_pause=0.5, noise_threshold=-35.0, min_interval=5.0):
    """
    检测音频静音区间，返回停顿时间点集合。
    只有停顿时长 >= min_pause 才计入。
    过滤掉间隔小于 min_interval 的停顿点。

    参数:
        audio_path (str): 音频文件路径
        min_pause (float): 最小停顿时长（秒）
        noise_threshold (float): 噪音阈值（dB），默认 -35dB
        min_interval (float): 停顿点之间的最小间隔（秒），默认 5.0

    返回:
        list: 停顿开始时间点列表（单位：秒），已过滤间隔过小的点
    """
    pauses = [
        start for start, _ in get_audio_silences(audio_path, min_pause, noise_threshold)
    ]

    # 过滤掉间隔小于 min_interval 的停顿点
    if min_interval > 0 and len(pauses) > 0:
        filtered_pauses = []
        last_point = 0.0
        for point in pauses:
            if point - last_point >= min_interval:
                filtered_pauses.append(point)
                last_point = point
        return filtered_pauses

    return pauses
