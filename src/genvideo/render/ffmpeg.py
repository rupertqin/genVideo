"""
ffmpeg 滤镜链渲染后端。

与 MoviePy 逐帧后端（frame）不同，这里把「缩放、转场、字幕」全部下推到
ffmpeg 的滤镜图（filter_complex），整条管线在 ffmpeg 内部完成，可搭配硬件
编码器，接近剪辑软件的速度。

支持两种素材：
    - 图片轮播：静态布局（fullscreen / card / hero）
    - 视频段落（切片背景）：每个切片段已由 ``cut_clip`` 转成目标尺寸/帧率，
      这里只按段取用、用 xfade 串联，布局固定 fullscreen
字幕统一写成 ASS 交给 libass（``ass`` 滤镜）烧录，底色框是直角。
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import List, Optional, Sequence, Tuple

from genvideo.render.encoder import build_ffmpeg_encode_args, _ffmpeg_candidates
from genvideo.render.progress import default_progress_printer, parse_ffmpeg_progress
from genvideo.render.subtitles_ass import build_ass, escape_filter_path, resolve_font
from genvideo.utils.audio_mix import (
    DUCK_ATTACK_MS,
    DUCK_RATIO,
    DUCK_RELEASE_MS,
    DUCK_THRESHOLD,
    TRANSITION_DIP_GAIN,
    TRANSITION_DIP_LEAD,
    TRANSITION_DIP_TAIL,
    AudioEvent,
    AudioPlan,
)
from genvideo.utils.fit_utils import fit_filter
from genvideo.utils.layouts import render_layout_static
from genvideo.utils.media_utils import ensure_parent_dir, MediaType


def render_slideshow_ffmpeg(
    media_items: Sequence,
    change_points: Sequence[float],
    audio_path: str,
    output_path: str,
    stage_size: Tuple[int, int],
    fps: int,
    transition_duration: float,
    subtitle_path: Optional[str] = None,
    subtitle_options: Optional[dict] = None,
    subtitle_cues: Optional[Sequence] = None,
    encoder: str = "libx264",
    preset: Optional[str] = None,
    bitrate: Optional[str] = None,
    layout_name: str = "fullscreen",
    layout_options: Optional[dict] = None,
    segment_transitions: Optional[Sequence[float]] = None,
    audio_plan: Optional[AudioPlan] = None,
    outro: Optional[dict] = None,
) -> None:
    """
    用纯 ffmpeg 滤镜链渲染轮播视频（图片段或视频段）。

    参数:
        media_items: MediaItem 列表（图片或视频；视频段需已是目标尺寸/帧率）
        change_points: 切换时间点（秒），含首尾 [0, ..., total]
        audio_path: 音频文件路径
        output_path: 输出文件路径
        stage_size: (width, height)
        fps: 帧率
        transition_duration: 默认转场时长（秒），segment_transitions 未给时所有接缝都用它
        segment_transitions: 逐接缝的转场时长（长度 = 段数 - 1，0 = 硬切）；
            切片段接续换镜时用它把「格内硬切、格间转场」分开
        audio_plan: 多轨混音计划（None 表示只有旁白）
        subtitle_path: 字幕文件（.srt/.ass），None 表示不叠加
        subtitle_cues: 已解析（且已挪到项目时间轴）的字幕条目；给了就不再读文件
        subtitle_options: 字幕样式（font_size/bottom_ratio/text_color/stroke_width）
        encoder / preset / bitrate: 编码参数
        layout_name: 布局组件名（fullscreen / card / hero），与 frame 后端共用同一套定义
        layout_options: 布局参数（与 frame 后端一致）
        outro: 片尾淡出 {"fade": 画面秒数, "audio_fade": 音频秒数}；None = 不淡出

    异常:
        ValueError: 视频段配了非 fullscreen 布局，或 layout 暂不支持 ffmpeg 后端
        RuntimeError: ffmpeg 执行失败
    """
    widths = [int(stage_size[0]), int(stage_size[1])]
    durations = _segment_durations(change_points)

    has_video = any(item.media_type == MediaType.VIDEO for item in media_items)
    if has_video and layout_name != "fullscreen":
        raise ValueError(
            f"视频段落只支持 fullscreen 布局，当前 layout='{layout_name}'。"
            f"切片背景请把 layout 改回 fullscreen。"
        )

    # 渲染布局静态资源（背景图 + 渐隐 mask + 图片区域），复用 frame 后端的视觉定义
    static = render_layout_static(layout_name, stage_size, layout_options or {})
    if static is None:
        raise ValueError(f"ffmpeg 后端暂不支持 layout '{layout_name}'，请改用 backend=frame")

    bg_path, mask_path, tmpdir = _dump_static(static)
    # 字幕：整轨写成 ASS，交给 libass 一次烧录（底色为直角方框）
    ass_path, fontsdir, sub_tmpdir = _prepare_ass(
        subtitle_path, stage_size, subtitle_options, sum(durations), subtitle_cues
    )
    try:
        command = _build_command(
            media_items=media_items,
            durations=durations,
            audio_path=audio_path,
            output_path=output_path,
            size=widths,
            fps=fps,
            transition=transition_duration,
            ass_path=ass_path,
            fontsdir=fontsdir,
            encoder=encoder,
            preset=preset,
            bitrate=bitrate,
            bg_path=bg_path,
            mask_path=mask_path,
            hero_rect=static["hero_rect"],
            fit=(layout_options or {}).get("fit") or "cover",
            transitions=segment_transitions,
            audio_plan=audio_plan,
            outro=outro,
        )
        ensure_parent_dir(output_path)
        print("ffmpeg 命令:", " ".join(command))
        _run_with_progress(command)
    finally:
        _cleanup(tmpdir)
        _cleanup(sub_tmpdir)


# --------------------------------------------------------------------------
# 内部实现
# --------------------------------------------------------------------------

def _segment_durations(change_points: Sequence[float]) -> List[float]:
    """把切换点转成每段时长列表。"""
    return [change_points[i + 1] - change_points[i] for i in range(len(change_points) - 1)]


def _clamp_transition(transition: float, durations: Sequence[float]) -> float:
    """xfade 的 duration 不能超过相邻段时长，这里做下限保护。"""
    if transition <= 0 or len(durations) < 2:
        return 0.0
    return max(0.0, min(float(transition), min(durations) - 0.01))


def _join_transitions(
    durations: Sequence[float],
    transition: float,
    override: Optional[Sequence[float]] = None,
) -> List[float]:
    """
    逐接缝的转场时长（长度 = 段数 - 1，0 表示硬切）。

    override 给定时按接缝取值（切片段接续换镜：格内 0、格间给配置值），
    否则所有接缝统一用 transition；两者都按相邻段时长做 clamp。
    """
    joins = max(0, len(durations) - 1)
    if joins == 0:
        return []
    if override is None or len(override) < joins:
        return [_clamp_transition(transition, durations)] * joins
    values = []
    for k in range(joins):
        limit = min(float(durations[k]), float(durations[k + 1])) - 0.01
        values.append(max(0.0, min(float(override[k]), limit)))
    return values


def _ffmpeg_exe() -> str:
    """取一个可用的 ffmpeg 可执行文件；都没有则回退字符串 "ffmpeg"（报错时可见）。"""
    for exe in _ffmpeg_candidates():
        return exe
    return "ffmpeg"


def _dump_static(static: dict) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """把布局静态资源（背景图/渐隐 mask）落盘为临时 PNG，返回 (bg_path, mask_path, tmpdir)。"""
    bg = static.get("background")
    mask = static.get("mask")
    if bg is None and mask is None:
        return None, None, None
    tmpdir = tempfile.mkdtemp(prefix="genvideo_layout_")
    bg_path = None
    mask_path = None
    if bg is not None:
        bg_path = os.path.join(tmpdir, "background.png")
        bg.save(bg_path)
    if mask is not None:
        mask_path = os.path.join(tmpdir, "mask.png")
        mask.save(mask_path)
    return bg_path, mask_path, tmpdir


def _cleanup(tmpdir: Optional[str]) -> None:
    """安全删除临时目录（逐文件删除，再删目录；不使用 rm -rf / rmtree）。"""
    if not tmpdir or not os.path.isdir(tmpdir):
        return
    for name in os.listdir(tmpdir):
        try:
            os.remove(os.path.join(tmpdir, name))
        except OSError:
            pass
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass


def _prepare_ass(
    subtitle_path: Optional[str],
    size: Tuple[int, int],
    options: Optional[dict],
    duration: float,
    cues: Optional[Sequence] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    解析字幕并写成临时 .ass（供 libass 的 ``ass`` 滤镜一次烧录）。

    参数:
        cues: 已解析好的字幕条目（已在项目时间轴上）；None 时从 subtitle_path 读取

    返回:
        (ass_path, fontsdir, tmpdir)
        ass_path: .ass 文件路径；无字幕时为 None
        fontsdir: 仅当显式配置了字体文件时才返回其目录（交给 libass 查找），
                  否则 None（用系统字体提供者，macOS 下已验证可用）
        tmpdir: 存放 .ass 的临时目录（无字幕时为 None）
    """
    if not subtitle_path:
        return None, None, None

    from genvideo.utils.subtitle_utils import filter_cues, load_subtitles

    if cues is None:
        cues = load_subtitles(subtitle_path)
    cues = filter_cues(cues, duration)
    if not cues:
        return None, None, None

    tmpdir = tempfile.mkdtemp(prefix="genvideo_ass_")
    ass_path = os.path.join(tmpdir, "subtitle.ass")
    if not build_ass(cues, size, options or {}, ass_path):
        _cleanup(tmpdir)
        return None, None, None

    fontsdir = None
    if (options or {}).get("font_path"):
        fontsdir = resolve_font(options).fontsdir
    return ass_path, fontsdir, tmpdir


# 音频滤镜统一到 48kHz / 立体声 / fltp：sidechaincompress 与 amix 都要求两路格式一致
_AUDIO_FORMAT = "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000"
# 立体声化单独用 pan 完成：mono→stereo 走 aformat 会被 swr 衰减 3dB（旁白变小），
# 用 pan 复制声道可以保持原电平
_PAN_MONO = "pan=stereo|c0=c0|c1=c0"
_PAN_STEREO = "pan=stereo|c0=c0|c1=c1"


def _audio_format_filter(path: str) -> str:
    """按源声道布局挑立体声化滤镜：mono 复制声道（保持电平），立体声直通"""
    layout = "stereo"
    try:
        import av

        with av.open(path) as container:
            stream = container.streams.audio[0]
            name = stream.layout.name if stream.layout is not None else ""
            layout = name or "stereo"
    except Exception:
        # 探不到布局时按立体声处理：即使误判也不会衰减电平
        layout = "stereo"
    if layout == "mono":
        return f"{_AUDIO_FORMAT},{_PAN_MONO}"
    if layout in ("stereo", "2.0"):
        return f"{_AUDIO_FORMAT},{_PAN_STEREO}"
    # 5.1 等多声道：交给 swr 下混
    return f"{_AUDIO_FORMAT}:channel_layouts=stereo"


def _db_to_linear(db: float) -> float:
    """分贝 → 线性增益（volume 的表达式按线性幅度算）"""
    return 10.0 ** (float(db) / 20.0)


def _automation_filter(points: Sequence[Tuple[float, float]]) -> Optional[str]:
    """
    音量自动化 → ``volume='表达式':eval=frame`` 的滤镜片段。

    关键点之间线性插值（分贝先转线性再插值，否则听感不是等速变化）；
    只给一个点就是常量增益，没有点返回 None。
    """
    values = sorted(((float(t), _db_to_linear(db)) for t, db in points), key=lambda item: item[0])
    deduped: List[Tuple[float, float]] = []
    for t, value in values:
        if deduped and abs(t - deduped[-1][0]) < 1e-6:
            deduped[-1] = (t, value)
            continue
        deduped.append((t, value))
    if not deduped:
        return None
    if len(deduped) == 1:
        return f"volume=volume={deduped[0][1]:.6f}"

    # 从最后一个关键点往回套 if：t 落在哪一段就取那一段的线性增益
    expression = f"{deduped[-1][1]:.6f}"
    for index in range(len(deduped) - 2, -1, -1):
        t0, v0 = deduped[index]
        t1, v1 = deduped[index + 1]
        span = t1 - t0
        if span <= 0:
            continue
        ramp = f"{v0:.6f}+({v1 - v0:.6f})*(t-{t0:.4f})/{span:.4f}"
        expression = f"if(lt(t,{t0:.4f}),{v0:.6f},if(lt(t,{t1:.4f}),{ramp},{expression}))"
    return f"volume=volume='{expression}':eval=frame"


def _event_chain(source: str, event: AudioEvent) -> str:
    """
    一个事件从源标签到「已定位、已调好音量」的滤镜片段。

    ``source`` 是这条素材的输入标签（同一文件的多条剪辑由 asplit 分发过来），
    所以这里只做 atrim（按 source_start 精确取段）——不再用 -ss 逐事件重开输入。
    """
    chain = (
        f"{source}atrim=start={event.source_start:.4f}:"
        f"end={event.source_end:.4f},asetpts=PTS-STARTPTS"
    )
    if event.loop:
        # 素材段按 48kHz 样本数循环，再收到 duration（时间轴上的占用长度）。
        # 必须显式 atrim：aloop 是无限流，不收口的话 amix 会等到其它有限输入
        # 都结束才收，尾巴就没了。
        samples = max(1, int(round(event.material_length * 48000)))
        chain += f",aloop=loop=-1:size={samples},atrim=duration={event.duration:.4f}"
    if event.gain_db:
        chain += f",volume={event.gain_db:.2f}dB"
    if event.fade_in > 0:
        chain += f",afade=t=in:st=0:d={event.fade_in:.2f}"
    if event.fade_out > 0:
        fade_start = max(0.0, event.duration - event.fade_out)
        chain += f",afade=t=out:st={fade_start:.2f}:d={event.fade_out:.2f}"
    if event.at > 0:
        chain += f",adelay={int(round(event.at * 1000))}:all=1"
    if event.automation:
        # 事件级包络（避让旁白用）：时间点已经是项目时间轴，必须在 adelay 之后套
        automation = _automation_filter(event.automation)
        if automation:
            chain += f",{automation}"
    return chain


def _build_audio_filters(
    narration: Sequence,
    tracks: Sequence,
    total: float,
    source_index: dict,
    outro_fade: float = 0.0,
) -> Tuple[str, str]:
    """
    组装多轨音频滤镜链。

    结构（旁白是一条普通轨道，只是它还能当侧链 key）：

        素材输入 → asplit（同一文件被多条剪辑使用时只解码一次）
        旁白剪辑 → amix → [narr]（需要闪避时再 asplit 成 key / 混音两路）
        每条轨道 → 剪辑 amix → 轨道增益 → 音量自动化 → 转场断口 →（旁白侧链闪避）→ bus
        [narr][bus…] → amix → alimiter(level=0) → [aout]

    断口用 ``volume`` 时间线门控而不是 sidechain：sidechaincompress 对带 adelay 的短 key
    会错位（实测输出被推迟、时长翻倍），而转场时间点是已知的，直接按 t 门控更准。

    ``outro_fade`` 只作用在 bus（音乐 / 环境声 / 音效 / 转场），**旁白不参与**：
    旁白是说话的，结尾被压低会听不清最后一句。

    返回:
        (filter 片段, 输出标签)
    """
    parts: List[str] = []

    # 1. 同一素材文件只开一次输入：按 path 分组后 asplit 分发
    groups: List[Tuple[str, List[Tuple[str, object]]]] = []
    index_of_group: dict = {}

    def _register(tag: str, event) -> None:
        position = index_of_group.get(event.path)
        if position is None:
            index_of_group[event.path] = len(groups)
            groups.append((event.path, [(tag, event)]))
        else:
            groups[position][1].append((tag, event))

    narration_tags: List[str] = []
    for n, event in enumerate(narration):
        tag = f"nr{n}"
        narration_tags.append(tag)
        _register(tag, event)

    track_tags: List[List[str]] = []
    for t, track in enumerate(tracks):
        tags: List[str] = []
        for n, event in enumerate(track.events):
            tag = f"t{t}_{n}"
            tags.append(tag)
            _register(tag, event)
        track_tags.append(tags)

    for position, (path, items) in enumerate(groups):
        source_id = source_index[path]
        if len(items) == 1:
            parts.append(
                f"[{source_id}:a]{_audio_format_filter(path)}[{items[0][0]}p]"
            )
            continue
        labels = "".join(f"[{tag}p]" for tag, _ in items)
        parts.append(f"[{source_id}:a]{_audio_format_filter(path)},asplit={len(items)}{labels}")

    # 2. 每个事件各自的定位片段
    for _, items in groups:
        for tag, event in items:
            parts.append(_event_chain(f"[{tag}p]", event) + f"[{tag}]")

    # 3. 旁白总线
    if not narration_tags:
        # 没有旁白就没有时间轴锚点：只混轨道（compile 不会产出这种工程，这里兜底）
        mix_label, key_label = None, None
    else:
        if len(narration_tags) == 1:
            narration_bus = f"[{narration_tags[0]}]"
        else:
            inputs = "".join(f"[{tag}]" for tag in narration_tags)
            parts.append(
                f"{inputs}amix=inputs={len(narration_tags)}:normalize=0:"
                "dropout_transition=0[narr]"
            )
            narration_bus = "[narr]"

        # 每个要闪避的轨道各要一份 key（同一个 filter 标签只能被消费一次）
        key_labels = {}
        ducking = [index for index, track in enumerate(tracks) if track.duck_under_narration]
        if ducking:
            # 侧链 key 必须补静音到项目结尾：sidechaincompress 会随 key 结束而收口，
            # 不补的话旁白说完音乐就没了（旁白不再是全片的时长基准）
            pads = "".join(f"[narrpad{index}]" for index in ducking)
            parts.append(f"{narration_bus}asplit={len(ducking) + 1}{pads}[narrmix]")
            for index in ducking:
                parts.append(f"[narrpad{index}]apad=whole_dur={total:.4f}[narrk{index}]")
                key_labels[index] = f"[narrk{index}]"
            mix_label = "[narrmix]"
        else:
            mix_label = narration_bus

    # 4. 各轨道总线
    transition_events = [
        event for track in tracks if track.role == "transition" for event in track.events
    ]
    buses: List[str] = []
    for index, track in enumerate(tracks):
        tags = track_tags[index]
        if len(tags) == 1:
            current = f"[{tags[0]}]"
        else:
            inputs = "".join(f"[{tag}]" for tag in tags)
            parts.append(
                f"{inputs}amix=inputs={len(tags)}:normalize=0:dropout_transition=0[t{index}x]"
            )
            current = f"[t{index}x]"

        effects: List[str] = []
        if track.gain_db:
            effects.append(f"volume={track.gain_db:.2f}dB")
        automation = _automation_filter(track.automation) if track.automation else None
        if automation:
            effects.append(automation)
        # 转场轨自己不会被断口压：音效区间挖的是音乐 / 环境声，不是音效本身
        if track.dip_under_transition and track.role != "transition":
            for event in transition_events:
                start = max(0.0, event.at - TRANSITION_DIP_LEAD)
                end = min(total, event.at + event.duration + TRANSITION_DIP_TAIL)
                if end - start <= 0:
                    continue
                effects.append(
                    f"volume=volume={TRANSITION_DIP_GAIN:.3f}:"
                    f"enable='between(t,{start:.3f},{end:.3f})'"
                )
        if effects:
            parts.append(current + ",".join(effects) + f"[t{index}a]")
            current = f"[t{index}a]"

        key_label = key_labels.get(index)
        if key_label:
            parts.append(
                f"{current}{key_label}sidechaincompress=threshold={DUCK_THRESHOLD}:"
                f"ratio={DUCK_RATIO}:attack={DUCK_ATTACK_MS}:release={DUCK_RELEASE_MS}"
                f"[t{index}d]"
            )
            current = f"[t{index}d]"
        buses.append(current)

    # 4.5 片尾音频淡出：只压 bus，旁白（mix_label）不参与
    if outro_fade > 0 and buses:
        start = max(0.0, total - outro_fade)
        faded: List[str] = []
        for position, label in enumerate(buses):
            parts.append(
                f"{label}afade=t=out:st={start:.4f}:d={outro_fade:.4f}[busf{position}]"
            )
            faded.append(f"[busf{position}]")
        buses = faded

    # 5. 总混
    inputs = (mix_label or "") + "".join(buses)
    count = (1 if mix_label else 0) + len(buses)
    if count == 0:
        raise ValueError("音频计划里没有任何可混音的轨道")
    if count == 1:
        # 只有一路时 amix 没有意义（还会多一次重采样），直接串限幅器
        parts.append(f"{inputs}alimiter=limit=0.95:level=0[aout]")
    else:
        parts.append(
            f"{inputs}amix=inputs={count}:normalize=0:dropout_transition=0,"
            "alimiter=limit=0.95:level=0[aout]"
        )
    return ";".join(parts), "[aout]"


def _build_command(
    media_items: Sequence,
    durations: List[float],
    audio_path: str,
    output_path: str,
    size: List[int],
    fps: int,
    transition: float,
    ass_path: Optional[str],
    fontsdir: Optional[str],
    encoder: str,
    preset: Optional[str],
    bitrate: Optional[str],
    bg_path: Optional[str],
    mask_path: Optional[str],
    hero_rect: Tuple[int, int, int, int],
    fit: str = "cover",
    transitions: Optional[Sequence[float]] = None,
    audio_plan: Optional[AudioPlan] = None,
    outro: Optional[dict] = None,
) -> List[str]:
    """组装完整 ffmpeg 命令（背景/段落输入 + filter_complex + 音频 + 编码）。"""
    n = len(durations)
    command = [_ffmpeg_exe(), "-hide_banner", "-y"]
    has_bg = bg_path is not None
    total = sum(durations)
    joins = _join_transitions(durations, transition, transitions)

    # 背景段输入（hero 布局的静态背景，每段一个 loop 供 overlay 用）
    if has_bg:
        for i, dur in enumerate(durations):
            input_dur = dur + (joins[i] if i < n - 1 else 0.0)
            command += ["-loop", "1", "-framerate", str(fps), "-t", f"{input_dur:.4f}", "-i", bg_path]

    # 段落输入：图片用 loop 补足时长；视频段直接按需截取（切片段已含接缝转场冗余）
    for i, dur in enumerate(durations):
        item = media_items[i % len(media_items)]
        input_dur = dur + (joins[i] if i < n - 1 else 0.0)
        if item.media_type == MediaType.IMAGE:
            command += ["-loop", "1", "-framerate", str(fps), "-t", f"{input_dur:.4f}", "-i", item.path]
        else:
            command += ["-t", f"{input_dur:.4f}", "-i", item.path]

    # 渐隐 mask 输入（loop 以对齐各段时长）
    if mask_path:
        command += ["-loop", "1", "-framerate", str(fps), "-i", mask_path]

    img_base = n if has_bg else 0
    mask_idx = img_base + n if mask_path else None
    audio_idx = (mask_idx + 1) if mask_idx is not None else (img_base + n)

    # 音频输入：多轨工程按素材文件去重（同一文件只用一次输入，asplit 分发到各剪辑）；
    # 没有工程计划时仍然只有一条旁白输入
    events: List = []
    if audio_plan is not None:
        events.extend(audio_plan.narration)
        for track in audio_plan.tracks:
            events.extend(track.events)

    source_index = {}
    if events:
        # 每个文件读到「用到的最晚源位置」为止；精确取段交给滤镜里的 atrim
        # 循环剪辑只取素材段（source_length），不能用时间轴占用长度 duration
        need = {}
        for event in events:
            need[event.path] = max(need.get(event.path, 0.0), event.source_end)
        next_idx = audio_idx
        for path, length in need.items():
            command += ["-t", f"{length:.4f}", "-i", path]
            source_index[path] = next_idx
            next_idx += 1
    else:
        command += ["-i", audio_path]
        source_index[audio_path] = audio_idx

    # 片尾段额外追加的秒数（音频要在正文结束处截断，再补静音到视频总长）
    outro_extra = 0.0
    if outro:
        outro_extra = max(0.0, float(outro.get("extra") or 0.0))

    filters = _build_filter_complex(
        durations, media_items, size, fps, transition, ass_path, fontsdir,
        img_base=img_base, mask_idx=mask_idx, has_bg=has_bg,
        has_mask=mask_path is not None, hero_rect=hero_rect,
        fit=fit, transitions=transitions,
        outro=outro,
    )

    audio_label = None
    if audio_plan is not None and not audio_plan.is_empty():
        audio_fade = 0.0
        if outro:
            audio_fade = min(float(outro.get("audio_fade") or 0.0), total)
        audio_filters, audio_label = _build_audio_filters(
            audio_plan.narration,
            audio_plan.tracks,
            total,
            source_index,
            outro_fade=audio_fade,
        )
        filters = f"{filters};{audio_filters}"

    # 片尾是「延长」出来的：音频必须截在原总长，否则旁白会继续说进黑场。
    # 截断后补等长静音，让音轨和视频一样长。
    if outro_extra > 0:
        body_total = max(0.0, total - outro_extra)
        source = audio_label or f"[{audio_idx}:a:0]"
        filters += (
            f";{source}atrim=0:{body_total:.4f},apad=pad_dur={outro_extra:.4f}[aoutpad]"
        )
        audio_label = "[aoutpad]"

    command += ["-filter_complex", filters]
    command += ["-map", "[vout]"]
    command += ["-map", audio_label or f"{audio_idx}:a:0"]

    command += build_ffmpeg_encode_args(encoder, preset, bitrate)
    command += ["-c:a", "aac", "-b:a", "192k", "-r", str(fps)]

    # 精确截断到音频总时长（xfade 的边界误差由这里兜底）；
    # 片尾是额外延长出来的，长度要加上那一段
    command += ["-t", f"{total + outro_extra:.4f}"]

    # 实时进度到 stdout
    command += ["-progress", "pipe:1", "-nostats", "-loglevel", "error"]
    command += [output_path]
    return command


def _build_filter_complex(
    durations: List[float],
    media_items: Sequence,
    size: List[int],
    fps: int,
    transition: float,
    ass_path: Optional[str],
    fontsdir: Optional[str],
    img_base: int,
    mask_idx: Optional[int],
    has_bg: bool,
    has_mask: bool,
    hero_rect: Tuple[int, int, int, int],
    fit: str = "cover",
    transitions: Optional[Sequence[float]] = None,
    outro: Optional[dict] = None,
) -> str:
    """
    生成 filter_complex 字符串。

    图片段：cover → (alphamerge 渐隐 mask) → (overlay 静态背景)；
    视频段：fps/尺寸/时间基归一（切片段已是目标规格，scale 仅作兜底）；
    最后串段（concat / xfade，逐接缝可混用）→ ASS 字幕 → [vout]。
    """
    n = len(durations)
    hx, hy, hw, hh = hero_rect
    joins = _join_transitions(durations, transition, transitions)

    parts: List[str] = []
    for i in range(n):
        item = media_items[i % len(media_items)]
        src_idx = img_base + i

        if item.media_type == MediaType.VIDEO:
            # 视频段：统一尺寸/sar/帧率。setpts 必须放在 fps 之前——
            # 之后再加 fps 才会重新确定帧率，否则 xfade 取不到常量帧率（报 1/0）
            parts.append(
                f"[{src_idx}:v]setpts=PTS-STARTPTS,fps={fps},"
                f"scale={hw}:{hh}:force_original_aspect_ratio=increase,crop={hw}:{hh},"
                f"setsar=1,format=yuv420p[seg{i}]"
            )
            continue

        # 卡片/hero 的前景图固定按 cover 取景；fullscreen 才跟随 fit 配置
        source = f"[{src_idx}:v]{fit_filter(hw, hh, 'cover' if has_bg else fit)}"
        if has_bg:
            if has_mask:
                parts.append(f"{source},format=rgba[imgc{i}]")
                parts.append(f"[imgc{i}][{mask_idx}:v]alphamerge[imga{i}]")
                parts.append(f"[{i}:v][imga{i}]overlay={hx}:{hy}[seg{i}]")
            else:
                parts.append(f"{source}[imgc{i}]")
                parts.append(f"[{i}:v][imgc{i}]overlay={hx}:{hy}[seg{i}]")
        else:
            parts.append(f"{source},format=yuv420p[seg{i}]")

    # 串段：逐接缝决定 concat（硬切）还是 xfade（转场）；全硬切时一次 concat 收尾
    if n == 1:
        last_label = "[seg0]"
    elif all(j <= 0 for j in joins):
        concat_inputs = "".join(f"[seg{i}]" for i in range(n))
        parts.append(f"{concat_inputs}concat=n={n}:v=1:a=0[vout0]")
        last_label = "[vout0]"
    else:
        cur = "[seg0]"
        offset = 0.0
        for k in range(1, n):
            offset += durations[k - 1]
            if joins[k - 1] <= 0:
                # concat 会把时间基改成 1/1000000，后面接 xfade 前必须恢复到 1/fps
                label = f"[c{k}]"
                parts.append(
                    f"{cur}[seg{k}]concat=n=2:v=1:a=0,fps={fps},"
                    f"settb=expr=1/{fps}{label}"
                )
            else:
                label = f"[x{k}]"
                parts.append(
                    f"{cur}[seg{k}]xfade=transition=fade:duration={joins[k - 1]:.4f}:"
                    f"offset={offset:.4f}{label}"
                )
            cur = label
        last_label = cur

    # 片尾画面由 render_outro_clip 渲染成独立片段接在最后（失焦 + 压暗 + 标题渐现），
    # 这里不再加 tpad/fade：ffmpeg 的 gblur 不接受时间变量，做不出连续对焦。
    tail = ""

    # 字幕：整轨 ASS 交给 libass（滤镜链只多一个节点，与字幕条数无关）
    if ass_path:
        ass_filter = f"ass=filename={escape_filter_path(ass_path)}"
        if fontsdir:
            ass_filter += f":fontsdir={escape_filter_path(fontsdir)}"
        parts.append(f"{last_label}{ass_filter},{tail}format=yuv420p[vout]")
    else:
        parts.append(f"{last_label}null,{tail}format=yuv420p[vout]")

    return ";".join(parts)


def _run_with_progress(command: List[str]) -> None:
    """执行 ffmpeg，逐行解析 -progress 输出并打印实时速度。"""
    printer = default_progress_printer(prefix="渲染")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    state: dict = {}
    assert process.stdout is not None
    for line in process.stdout:
        parse_ffmpeg_progress(line, state)
        # ffmpeg 以 `progress=continue/end` 结束一个进度块，此时 state 才完整
        if state.get("progress"):
            printer(state)

    stderr = process.stderr.read() if process.stderr else ""
    return_code = process.wait()
    print()  # 换行，结束 \r 进度行

    if return_code != 0:
        raise RuntimeError(f"ffmpeg 渲染失败（退出码 {return_code}）:\n{stderr}")
