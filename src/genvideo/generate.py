"""
视频生成主脚本
使用 moviepy 创建图片和视频混合轮播视频，支持音频配合和过渡效果
"""
from moviepy import ImageClip, VideoFileClip, AudioFileClip, VideoClip, concatenate_videoclips
from moviepy.video.fx import FadeIn, FadeOut
import os
import argparse
import time
from typing import List, Optional

from genvideo.utils.audio_utils import (
    get_audio_duration_ffmpeg,
    get_audio_pauses,
    get_audio_silences,
)
from genvideo.utils.media_utils import (
    get_media_paths,
    find_audio_in,
    ensure_parent_dir,
    filter_unreadable_images,
    MediaItem,
    MediaType,
)
from genvideo.utils.ad_guard import AD_CACHE_NAME, AdScanner
from genvideo.utils.preview_utils import (
    PreviewItem,
    PreviewSkipped,
    build_preview,
)
from genvideo.utils.clip_utils import (
    EMBEDDING_CACHE_NAME,
    ClipInfo,
    clip_cache_path,
    cut_clip,
    cut_clip_from_master,
    load_clips,
    rank_clips,
    segment_texts,
)
from genvideo.utils.script_utils import (
    find_script_path,
    paragraph_switch_points,
    parse_paragraphs,
    read_text,
)
from genvideo.utils.slideshow_utils import SlideshowController
from genvideo.utils.video_utils import resize_and_position_video
from genvideo.utils.animation_utils import AnimationConfig, apply_animation, get_random_animation_config
from genvideo.utils.subtitle_utils import (
    load_subtitles,
    burn_subtitles,
    filter_cues,
    find_subtitle_path,
    format_timestamp,
)
from genvideo.utils.layouts import get_layout, list_layouts
from genvideo.config import (
    VideoSize,
    FIT_DESCRIPTIONS,
    parse_fit,
    parse_video_size,
    print_available_sizes,
    load_config,
    merge_config,
    parse_duration,
    subtitle_options,
    DEFAULT_CONFIG,
)

# 编码器 / 渲染后端：从 render 层导入（模块化）
from genvideo.render.encoder import (
    HARDWARE_ENCODERS,
    detect_hardware_encoder,
    resolve_encoder,
    build_write_kwargs as _build_write_kwargs,
)
from genvideo.render.ffmpeg import render_slideshow_ffmpeg
from genvideo.render.progress import FpsMeter

# create_slideshow 的程序化默认值（与 config.yaml 的内置默认同源）
DEFAULT_PRESET = DEFAULT_CONFIG["preset"]
DEFAULT_MEDIA_DATABASE = DEFAULT_CONFIG["media"]["database"]

# 默认图片/音频目录不存在时，按顺序回退的旧目录（兼容既有项目结构）
LEGACY_MEDIA_DIRS = ("media", "images")
LEGACY_AUDIO_DIRS = (".", "media")


def _pick_candidate(options, need, scanner, index, total, used_ids=()):
    """
    按得分顺序挑一个「不是广告、不是文字卡、没用过且时长够用」的切片。

    优先级：没用过且够长 → 没用过但偏短（交给 cut_clip 循环填充）→ 只能复用一个
    干净片段（库里可用片段不够时）→ 全部候选都是广告时退回最高分，保证视频照常生成。

    参数:
        options (list[tuple[ClipInfo, float]]): 该格的候选（按得分降序）
        need (float): 该格需要的时长（秒）
        scanner (AdScanner): 广告识别器
        index (int): 格序号（0 起，仅用于打印）
        total (int): 总格数
        used_ids (set[str]): 前面格子已经用掉的 clip_id（尽量避免重复画面）

    返回:
        ((clip, score, looped), 跳过的 [(clip, AdVerdict)], 是否全部候选都是广告)
    """
    used = set(used_ids)
    fresh = None      # 没用过的干净候选（第一个，可能偏短）
    reused = None     # 用过但干净的候选，仅在没有未用候选时兜底
    skipped = []
    for clip, score in options:
        verdict = scanner.check(clip, need=need)
        if verdict.frames == 0:
            print(f"  提示: clip {clip.clip_id} 抽帧失败，未做画面预检")
        if verdict.is_ad:
            skipped.append((clip, verdict))
            print(
                f"  格 {index + 1}/{total}: 跳过疑似广告 clip {clip.clip_id}"
                f"（命中 {'/'.join(verdict.hits)}，源 {clip.start:.1f}-{clip.end:.1f}s）"
            )
            continue
        if verdict.is_card:
            skipped.append((clip, verdict))
            print(
                f"  格 {index + 1}/{total}: 跳过文字卡 clip {clip.clip_id}"
                f"（画面只有居中文字，源 {clip.start:.1f}-{clip.end:.1f}s）"
            )
            continue
        if clip.clip_id in used:
            if reused is None:
                reused = (clip, score, clip.duration < need)
            continue
        if fresh is None:
            fresh = (clip, score, clip.duration < need)
        if clip.duration >= need:
            # 只有「先前那个候选确实偏短」才提示改选，避免同一 clip 自己跟自己比
            if fresh is not None and fresh[0].duration < need:
                shorter = fresh[0]
                print(
                    f"  格 {index + 1}/{total}: 候选 clip {shorter.clip_id} 仅 "
                    f"{shorter.duration:.1f}s < 需 {need:.1f}s，改用 clip {clip.clip_id}"
                )
            return (clip, score, False), skipped, False

    if fresh is not None:
        return fresh, skipped, False

    if reused is not None:
        print(
            f"  格 {index + 1}/{total}: 没有没用过的候选，复用 clip {reused[0].clip_id}"
        )
        return reused, skipped, False

    clip, score = options[0]
    print(
        f"  警告: 格 {index + 1}/{total} 全部候选都疑似广告，仍使用 clip {clip.clip_id}"
        f"（保持生成进度）"
    )
    return (clip, score, clip.duration < need), skipped, True


def _prioritize_options(options, priority_videos, index, total):
    """
    开头几格的候选按「指定影片」重排：该影片的切片排到最前面，其余照旧跟在后面。

    只改顺序、不改规则——广告过滤、时长不足、片段去重仍由 _pick_candidate 决定，
    该影片没有可用切片（库里没这条、都被广告过滤掉）时就是正常匹配的结果。

    参数:
        options (list[tuple[ClipInfo, float]]): 该格的候选（按得分降序）
        priority_videos (Sequence[int]): 按格序排列的优先影片 id，如 [7, 8]
        index (int): 格序号（0 起）
        total (int): 总格数

    返回:
        list[tuple[ClipInfo, float]]: 重排后的候选
    """
    if index >= len(priority_videos):
        return options
    video_id = priority_videos[index]
    preferred = [item for item in options if item[0].video_id == video_id]
    if not preferred:
        print(f"  格 {index + 1}/{total}: 优先影片 {video_id} 没有可用切片，退回正常匹配")
        return options
    print(
        f"  格 {index + 1}/{total}: 优先影片 {video_id}"
        f"（{preferred[0][0].video_name or preferred[0][0].video_path}，候选 {len(preferred)} 条）"
    )
    return preferred + [item for item in options if item[0].video_id != video_id]


def _prefer_orientation(candidates, stage_size):
    """
    候选按「横竖版与成片一致」优先：横屏成片（HD_1080P）优先挑横版切片，
    竖屏成片（PORTRAIT_1080P）优先挑竖版切片。

    只重排候选顺序，广告过滤、时长不足、片段去重规则都不变；同向切片用完后
    照常落到异向切片，不会因为找不到同向切片而卡住。

    参数:
        candidates (list[list[tuple[ClipInfo, float]]]): 每格的候选（按得分降序）
        stage_size (tuple[int, int]): 成片尺寸 (宽, 高)

    返回:
        list[list[tuple[ClipInfo, float]]]: 重排后的候选
    """
    stage_landscape = int(stage_size[0]) >= int(stage_size[1])

    def _same_orientation(clip):
        # 尺寸未知的切片不参与取舍，留在原来的得分位置
        if clip.video_width <= 0 or clip.video_height <= 0:
            return True
        return (clip.video_width >= clip.video_height) == stage_landscape

    reordered = []
    for options in candidates:
        same = [item for item in options if _same_orientation(item[0])]
        if len(same) == len(options):
            reordered.append(options)
            continue
        reordered.append(same + [item for item in options if not _same_orientation(item[0])])
    return reordered


def _prefer_unused_films(options, used_videos):
    """
    把「已经用过的影片」的候选挪到后面，优先选还没出现过的影片。

    宁可用相关性更低的未用影片，也不要整片反复出现同一部片的画面——
    实测纯按得分选，49 段旁白只用到 10/55 部影片、最多一个切片被用 4 次。
    只重排顺序（各组内部仍按得分降序），不淘汰任何候选：未用影片的候选
    用完（或全被广告预检跳过）时照常落回已用影片，不会卡住。

    参数:
        options (list[tuple[ClipInfo, float]]): 该格的候选（按得分降序）
        used_videos (set[int]): 前面格子已经用过的影片 id

    返回:
        list[tuple[ClipInfo, float]]: 重排后的候选（未用影片在前）
    """
    if not used_videos:
        return options
    fresh = [item for item in options if item[0].video_id not in used_videos]
    if not fresh:
        return options
    return fresh + [item for item in options if item[0].video_id in used_videos]


def _one_line(text, limit=120):
    """多行描述压成一行（超长截断），用于控制台日志"""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _log_chosen_clip(index, total, start, end, item):
    """打印一格选中的切片：影片、源区间、标签、描述全部摊开"""
    clip = item["clip"]
    note = "，循环填充" if item["looped"] else ""
    print(
        f"  格 {index + 1}/{total}: {start:.2f}-{end:.2f}s ← clip {clip.clip_id}"
        f"（得分 {item['score']:.3f}，源 {clip.duration:.1f}s{note}）"
    )
    print(
        f"      影片: {clip.video_name or os.path.basename(clip.video_path)}"
        f"  源区间: {clip.start:.2f}-{clip.end:.2f}s"
        f"  内容: {clip.content or '-'}"
        f"  标签: {'/'.join(clip.tags) or '-'}"
    )
    print(f"      描述: {_one_line(clip.description)}")


def _build_clip_media_items(change_points, cues, clip_db, clip_model, clip_cache_dir,
                            stage_size, fps, transition_duration, encoder="auto",
                            preview_dir=None, audio_path=None, fit="cover",
                            priority_videos=()):
    """
    每个格子的字幕文字 → 匹配 semantic-video 切片 → 截取成背景视频。

    参数:
        encoder (str): 切片段编码器；``auto`` 表示探测硬件编码器
        preview_dir (str): 给定则额外产出预览（HTML + 快剪视频）
        audio_path (str): 音频路径（仅用于预览页页头）
        fit (str): 画面填充方式 cover/contain/fill（与 fullscreen 布局同义）
        priority_videos (Sequence[int]): 开头几格优先用的影片 id，按格序对应

    返回:
        list[MediaItem]: 与格子一一对应的视频媒体
    """
    if not cues:
        raise ValueError(
            "media.type=database 需要字幕文件：格子文字来自字幕，请提供 .srt 或用 --subtitles 指定。"
        )

    clips = load_clips(clip_db)
    texts = segment_texts(change_points, cues)
    total = len(change_points) - 1

    # 每格需要的时长（多留 transition 与 0.2s 冗余，避免边界抖动）
    needs = [
        (end - start) + (transition_duration if index < total - 1 else 0) + 0.2
        for index, (start, end) in enumerate(zip(change_points, change_points[1:]))
    ]

    cache_path = os.path.join(clip_cache_dir, EMBEDDING_CACHE_NAME)
    candidates = rank_clips(texts, clips, clip_model, cache_path=cache_path, needs=needs)

    # 横版成片优先挑横版切片、竖版成片优先挑竖版切片（只重排，不淘汰）
    candidates = _prefer_orientation(candidates, stage_size)
    stage_landscape = stage_size[0] >= stage_size[1]
    same_orientation = sum(
        1
        for clip in clips
        if clip.video_width > 0
        and clip.video_height > 0
        and (clip.video_width >= clip.video_height) == stage_landscape
    )
    print(
        f"  横竖版: 成片 {stage_size[0]}x{stage_size[1]}"
        f"（{'横屏' if stage_landscape else '竖屏'}），"
        f"优先{'横' if stage_landscape else '竖'}版切片"
        f"（同向 {same_orientation}/{len(clips)} 条）"
    )

    print("切片匹配:")
    scanner = AdScanner(cache_path=os.path.join(clip_cache_dir, AD_CACHE_NAME))
    chosen = []
    ad_skipped = 0
    card_skipped = 0
    fallbacks = 0
    skipped_records = []
    used_ids = set()
    used_videos = set()
    reused_count = 0
    same_film_count = 0
    for index, options in enumerate(candidates):
        need = needs[index]
        # 先按「影片没出现过」重排，再套用用户指定的优先影片（显式配置优先）
        options = _prefer_unused_films(options, used_videos)
        options = _prioritize_options(options, priority_videos, index, total)
        (clip, score, looped), skipped, fallback = _pick_candidate(
            options, need, scanner, index, total, used_ids=used_ids
        )
        if clip.clip_id in used_ids:
            reused_count += 1
        if clip.video_id in used_videos:
            same_film_count += 1
        used_ids.add(clip.clip_id)
        used_videos.add(clip.video_id)
        fallbacks += 1 if fallback else 0
        for skipped_clip, verdict in skipped:
            if verdict.is_ad:
                ad_skipped += 1
            else:
                card_skipped += 1
            skipped_records.append(
                PreviewSkipped(
                    index=index,
                    clip_id=skipped_clip.clip_id,
                    film=skipped_clip.video_name or os.path.basename(skipped_clip.video_path),
                    hits=verdict.hits,
                    start=skipped_clip.start,
                    end=skipped_clip.end,
                    reason="疑似广告" if verdict.is_ad else "文字卡",
                )
            )
        chosen.append({"clip": clip, "score": score, "need": need, "looped": looped})

    print(
        f"画面预检: 抽帧 {scanner.checked} 个片段（缓存命中 {scanner.cached} 个），"
        f"跳过 {ad_skipped} 个疑似广告"
        + (f"、{card_skipped} 个文字卡" if card_skipped else "")
        + (f"，{fallbacks} 个格子全部候选疑似广告（仍按最高分使用）" if fallbacks else "")
    )
    print(
        f"片段去重: {total} 格用了 {len(used_ids)} 个不同片段"
        + (f"，{reused_count} 格复用已用片段（候选都撞过了）" if reused_count else "，无重复")
    )
    print(
        f"影片去重: 用了 {len(used_videos)} 部影片"
        + (f"，{same_film_count} 格只能复用已用影片（候选都撞过了）" if same_film_count else "，无重复")
    )

    # 同一 clip 被多个格子选中时只从源视频转码一次（取最长需求作母版），
    # 其余格子从母版派生——避免反复解码 4K 源，这是切片阶段的主要耗时
    destinations: List[Optional[str]] = [None] * len(chosen)
    for clip_id in dict.fromkeys(item["clip"].clip_id for item in chosen):
        indexes = [i for i, item in enumerate(chosen) if item["clip"].clip_id == clip_id]
        clip = chosen[indexes[0]]["clip"]
        master_need = max(chosen[i]["need"] for i in indexes)
        master = clip_cache_path(clip_cache_dir, clip, master_need, stage_size, fps, fit)
        cut_clip(clip, master, master_need, stage_size, fps, encoder=encoder, fit=fit)
        for i in indexes:
            need = chosen[i]["need"]
            if abs(need - master_need) < 1e-6:
                destinations[i] = master
            else:
                dst = clip_cache_path(clip_cache_dir, clip, need, stage_size, fps, fit)
                cut_clip_from_master(master, dst, need, fps)
                destinations[i] = dst

    media_items = []
    for index, item in enumerate(chosen):
        start, end = change_points[index], change_points[index + 1]
        _log_chosen_clip(index, total, start, end, item)
        media_items.append(
            MediaItem(
                path=destinations[index],
                media_type=MediaType.VIDEO,
                name=f"clip_{item['clip'].clip_id}",
            )
        )

    if preview_dir:
        preview_items = [
            PreviewItem(
                index=index,
                total=total,
                start=change_points[index],
                end=change_points[index + 1],
                clip_path=destinations[index],
                clip_id=item["clip"].clip_id,
                score=item["score"],
                film=item["clip"].video_name or os.path.basename(item["clip"].video_path),
                content=item["clip"].content or "",
                source_duration=item["clip"].duration,
                looped=item["looped"],
                description=item["clip"].description,
                text=texts[index],
                tags=item["clip"].tags,
            )
            for index, item in enumerate(chosen)
        ]
        page_path, video_path = build_preview(
            preview_items,
            preview_dir,
            stage_size,
            skipped=skipped_records,
            audio_path=audio_path or "",
            duration=change_points[-1],
        )
        print(f"预览页面: {page_path}")
        if video_path:
            print(f"预览视频: {video_path}")
    return media_items


def _filter_by_min_interval(points, min_interval):
    """过滤掉与上一个切换点间隔不足 min_interval 的点"""
    if min_interval <= 0 or not points:
        return list(points)
    kept = []
    last = 0.0
    for point in points:
        if point - last >= min_interval:
            kept.append(point)
            last = point
    return kept


def create_slideshow(media_items, audio_path, output_path,
                     transition_duration=1,
                     stage_size=(1280, 720), fps=30, audio_duration=0,
                     animation_config=None, random_animation=False,
                     subtitle_path=None, subtitle_options=None,
                     encoder=DEFAULT_CONFIG["encoder"], preset=DEFAULT_PRESET,
                     bitrate=DEFAULT_CONFIG["bitrate"],
                     layout_name="fullscreen", layout_options=None,
                     backend="frame",
                     switch_mode="paragraph", script_text=None, min_switch_chars=0,
                     script_srt_path=None,
                     min_pause=0.70, noise_threshold=-35.0, min_interval=5.0,
                     media_type="dir", clip_db=None,
                     clip_model=DEFAULT_MEDIA_DATABASE["model"],
                     clip_cache_dir=DEFAULT_MEDIA_DATABASE["cache_dir"],
                     preview_dir=None, clip_fit="cover", clip_priority_videos=()):
    """
    创建新版 MoviePy 的混合媒体轮播视频

    参数说明:
        media_items (list): MediaItem 媒体项目列表（media.type=database 时可为空）
        audio_path (str): 音频文件路径
        output_path (str): 输出视频文件路径
        transition_duration (int): 过渡效果时长（秒）
        stage_size: 输出视频分辨率，支持以下格式：
            - tuple: (width, height)，如 (1280, 720)
            - str: 预设名称，如 'HD_720P', 'PORTRAIT_1080P'
            - str: 格式 'WIDTHxHEIGHT'，如 '1280x720'
        fps (int): 视频帧率
        audio_duration (float): 目标音频时长，0表示使用原始音频时长
        animation_config (AnimationConfig): 动画配置对象，None 表示无动画
        random_animation (bool): 是否为每张图片随机选择动画效果
        backend (str): 渲染后端。"frame"=MoviePy 逐帧（默认，支持视频/动画）；
            "ffmpeg"=纯 ffmpeg 滤镜链（仅图片轮播，缩放/字幕/转场下推到 ffmpeg，更快）
        switch_mode (str): 切图机制。"paragraph"=按原文稿段落末尾（默认）；"silence"=按音频静音段
        script_text (str): 原文稿全文（paragraph 模式必填）
        min_switch_chars (int): 段落字数阈值，字数 > 该值的段落才在末尾切图
        script_srt_path (str): 用于定位段落结束时间的字幕文件；None 时用 subtitle_path
        min_pause (float): 停顿时长下限（秒）。silence 模式据此找停顿；paragraph 模式要求段末落在这么长的停顿上
        noise_threshold (float): 判静音的阈值（dB），两种模式的静音检测都用它
        min_interval (float): 相邻切换点的最小间隔（秒），两种模式都生效
        media_type (str): 素材类型。"dir"=本地素材目录轮播（默认）；"database"=semantic-video 切片库
        clip_db (str): semantic-video 的 SQLite 路径（media.type=database 时必填）
        clip_model (str): 向量模型名称或本地路径
        clip_cache_dir (str): 截取片段与向量缓存目录
        preview_dir (str): 给定则只出选片预览（HTML + 快剪视频）并直接返回，不渲染成片
        clip_fit (str): 切片背景的画面填充方式 cover/contain/fill
        clip_priority_videos (Sequence[int]): 开头几格优先用的影片 id（media.database.priority_videos）

    内部实现适配 v2.x API
    """
    stage_size = parse_video_size(stage_size)
    encoder = resolve_encoder(encoder)
    print(f"视频尺寸: {stage_size[0]} x {stage_size[1]}")

    # audio_duration > 0 表示调用方明确要求了时长上限；否则用完整音频
    duration_limit = float(audio_duration) if audio_duration and audio_duration > 0 else None
    if duration_limit is None:
        audio_duration = get_audio_duration_ffmpeg(audio_path)
    else:
        audio_duration = duration_limit

    print(f"音频时长: {audio_duration} 秒 (使用音频文件: {audio_path})")
    audio = AudioFileClip(audio_path)
    actual_duration = audio.duration
    if duration_limit is not None:
        audio_duration = min(duration_limit, actual_duration)
        audio = audio.subclipped(0, audio_duration)
    print(f"成片时长: {audio_duration} 秒"
          + ("（已按时长配置截断）" if duration_limit is not None else "（完整音频）"))

    # 切图时机：两种机制，由 switch_mode 选择
    subtitle_cues = None
    switch_points = []
    if switch_mode == "silence":
        switch_points = get_audio_pauses(
            audio_path,
            min_pause=min_pause,
            noise_threshold=noise_threshold,
            min_interval=min_interval,
        )
        # 截断时长时，只保留时长范围内的切换点，否则会出现超出片尾的分段
        switch_points = [point for point in switch_points if 0 < point < audio_duration]
        print(f"按音频静音切图（停顿时长 >= {min_pause}秒, 间隔 >= {min_interval}秒）")
        print(f"切换时间点: {[round(point, 2) for point in switch_points]}")
    elif script_text:
        cue_path = script_srt_path or subtitle_path
        subtitle_cues = load_subtitles(cue_path) if cue_path else []
        paragraphs = parse_paragraphs(script_text)
        # 段末须落在 >= min_pause 的停顿上，所以这里同样要检测音频静音区间
        _t_silence = time.time()
        silences = (
            get_audio_silences(audio_path, min_pause=min_pause, noise_threshold=noise_threshold)
            if min_pause > 0
            else []
        )
        print(f"[计时] 静音检测: {time.time() - _t_silence:.1f}s")
        switch_points = paragraph_switch_points(
            paragraphs,
            subtitle_cues,
            min_switch_chars,
            silences=silences,
            min_pause=min_pause,
        )
        switch_points = _filter_by_min_interval(switch_points, min_interval)
        # 截断时长时，只保留时长范围内的切换点，否则会出现超出片尾的分段
        switch_points = [point for point in switch_points if 0 < point < audio_duration]
        print(
            f"按原文稿切图（段落 {len(paragraphs)} 个，段落字数 > {min_switch_chars}，"
            f"段末停顿 >= {min_pause}秒，间隔 >= {min_interval}秒）"
        )
        print(f"切换时间点: {[round(point, 2) for point in switch_points]}")
    else:
        raise ValueError("switch_mode='paragraph' 需要提供原文稿（script_text）")

    print(f"切换点数量: {len(switch_points)}")
    change_points = [0.0] + switch_points + [audio_duration]

    # ---- 背景来源：semantic-video 切片（每格一个切片，覆盖 media_items）----
    if media_type == "database":
        # 切片背景固定走 ffmpeg 滤镜链（逐帧合成在 1080p 下慢一个数量级）
        if backend != "ffmpeg":
            print("提示: 切片背景固定用 ffmpeg 滤镜链渲染，忽略 backend 参数")
            backend = "ffmpeg"
        if layout_name != "fullscreen":
            print(
                f"提示: 切片背景固定按 fullscreen 渲染（fit={clip_fit}），"
                f"layout={layout_name} 的参数不生效"
            )
        if subtitle_cues is None:
            cue_path = script_srt_path or subtitle_path
            subtitle_cues = load_subtitles(cue_path) if cue_path else []
        _t_clip = time.time()
        media_items = _build_clip_media_items(
            change_points,
            subtitle_cues,
            clip_db,
            clip_model,
            clip_cache_dir,
            stage_size,
            fps,
            transition_duration,
            encoder=encoder,
            preview_dir=preview_dir,
            audio_path=audio_path,
            fit=clip_fit,
            priority_videos=clip_priority_videos,
        )
        print(f"[计时] 切片截取: {time.time() - _t_clip:.1f}s")
        if preview_dir:
            print("预览模式: 只输出选片预览，不渲染成片")
            return

    n_media = len(media_items)
    controller = SlideshowController(media_items, change_points)
    print("轮播切换顺序:")
    for i in range(len(change_points) - 1):
        media_item = media_items[i % n_media]
        start = change_points[i]
        end = change_points[i + 1]
        print(f"媒体: {media_item.name} ({media_item.media_type.value}) | 时间区间: {start:.2f} - {end:.2f}")
    if n_media == 0:
        raise FileNotFoundError("未提供任何媒体文件，无法生成轮播视频。请在 `media` 目录添加图片或视频。")
    if n_media < len(change_points) - 1:
        print(f"媒体数量 ({n_media}) 少于切换点数量 ({len(change_points)-1})，将循环使用媒体以覆盖所有切换点。")

    # ---- ffmpeg 滤镜链后端：缩放/字幕/转场全部下推到 ffmpeg ----
    if backend == "ffmpeg":
        if media_type != "database" and any(item.media_type == MediaType.VIDEO for item in media_items):
            raise ValueError(
                "ffmpeg 后端只支持图片轮播；本地素材含视频时请用 backend: frame。"
            )
        _t_render = time.time()
        render_slideshow_ffmpeg(
            media_items=media_items,
            change_points=change_points,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=stage_size,
            fps=fps,
            transition_duration=transition_duration,
            subtitle_path=subtitle_path,
            subtitle_options=subtitle_options,
            encoder=encoder,
            preset=preset,
            bitrate=bitrate,
            layout_name=layout_name,
            layout_options=layout_options,
        )
        print(f"[计时] 渲染: {time.time() - _t_render:.1f}s")
        print(f"视频生成成功: {output_path}")
        return

    clips = []
    for i in range(len(change_points) - 1):
        segment = controller.next()
        if segment is None:
            break

        media_item = segment.media_item
        start = change_points[i]
        end = change_points[i + 1]
        duration = end - start

        if i < len(change_points) - 2 and transition_duration > 0:
            duration += transition_duration

        if not os.path.exists(media_item.path):
            raise FileNotFoundError(f"媒体文件不存在: {media_item.path}")

        if media_item.media_type == MediaType.IMAGE:
            image_clip = ImageClip(media_item.path, duration=duration)
            anim_config = get_random_animation_config() if random_animation else animation_config
            if (layout_name == "fullscreen"
                    and anim_config is not None
                    and anim_config.animation_type != AnimationConfig.NONE):
                clip = apply_animation(image_clip, anim_config, stage_size)
            else:
                layout_fn = get_layout(layout_name)
                frame_func = layout_fn(image_clip.get_frame(0), stage_size, duration, layout_options)
                clip = VideoClip(frame_func, duration=duration)
                clip.size = stage_size

        else:
            print(f"  [视频] 直接播放，不应用动画")
            video_duration = VideoFileClip(media_item.path).duration
            
            if video_duration >= duration:
                clip = VideoFileClip(media_item.path).subclipped(0, duration)
            else:
                original_clip = VideoFileClip(media_item.path)
                video_part = original_clip.with_duration(video_duration)
                remaining = duration - video_duration
                
                last_frame = original_clip.get_frame(original_clip.duration - 0.01)
                still_frame = ImageClip(last_frame, duration=remaining)
                
                clip = concatenate_videoclips([video_part, still_frame], method="compose")
            
            clip = resize_and_position_video(clip, stage_size, position="center")

        effects = []
        if i > 0:
            effects.append(FadeIn(duration=transition_duration))
        if i < len(change_points) - 2:
            effects.append(FadeOut(duration=transition_duration))
        if effects:
            clip = clip.with_effects(effects)
        clips.append(clip)

    final_video = concatenate_videoclips(
        clips,
        method="compose",
        padding=-transition_duration
    )
    final_video = final_video.with_audio(audio)
    print(f"最终视频时长: {final_video.duration}, 目标音频时长: {audio_duration}")
    clip_end = min(audio_duration, final_video.duration)
    final_video = final_video.subclipped(0, clip_end)

    if subtitle_path:
        cues = subtitle_cues if subtitle_cues is not None else load_subtitles(subtitle_path)
        shown = filter_cues(cues, getattr(final_video, "duration", None))
        if shown:
            final_video = burn_subtitles(final_video, shown, **(subtitle_options or {}))
            print(f"已叠加字幕 {len(shown)} 条（来源: {subtitle_path}，文件共 {len(cues)} 条）")
        else:
            print(f"警告: 字幕文件未解析出内容，已跳过: {subtitle_path}")

    ensure_parent_dir(output_path)
    meter = FpsMeter()
    meter.start()
    final_video.write_videofile(
        output_path, **_build_write_kwargs(fps, encoder, preset, bitrate)
    )
    meter.stop(frames=int(fps * audio_duration))
    print(meter.summary("编码"))
    print(f"视频生成成功: {output_path}")


def main(argv=None):
    """CLI 入口：解析参数并生成视频（供 ``genvideo`` 命令与 ``python -m genvideo`` 调用）。"""
    # config.yaml 提供默认值；命令行参数可覆盖（优先级：命令行 > config.yaml > 内置默认）
    try:
        CFG = load_config()
    except RuntimeError as exc:
        print(f"错误: {exc}")
        raise SystemExit(1)
    media_cfg, sub_cfg = CFG["media"], CFG["subtitle"]

    parser = argparse.ArgumentParser(
        description='生成图片和视频混合轮播视频（默认值来自 config.yaml）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认配置
  python generate.py

  # 指定视频尺寸（使用预设）
  python generate.py --size TEST_SMALL
  python generate.py --size PORTRAIT_1080P

  # 指定视频尺寸（自定义）
  python generate.py --size 1280x720

  # 指定输出文件和帧率
  python generate.py --output my_video.mp4 --fps 30

  # 禁用动画
  python generate.py --no-animation

  # 查看所有可用尺寸预设
  python generate.py --list-sizes

支持的媒体格式:
  图片: jpg, jpeg, png, gif, webp, tiff, bmp
  视频: mp4, mov, avi, mkv, webm, m4v, flv
        """
    )

    parser.add_argument('--media', '-m', default=None,
                        help='素材目录（图片与视频混放）'
                             f' (config.yaml: media.dir = {media_cfg["dir"]})')
    parser.add_argument('--audio', '-a', default=None,
                        help='音频文件，或存放音频的目录 (config.yaml: '
                             f'media.audio = {media_cfg["audio"]})')
    parser.add_argument('--output', '-o', default=media_cfg["output"],
                        help=f'输出视频文件路径 (config.yaml: {media_cfg["output"]})')
    parser.add_argument('--size', '-s', default=CFG["size"],
                        help='视频尺寸，支持预设名称(如 HD_720P)或格式 WIDTHxHEIGHT'
                             f' (config.yaml: {CFG["size"]})')
    parser.add_argument('--fps', '-f', type=int, default=int(CFG["fps"]),
                        help=f'视频帧率 (config.yaml: {CFG["fps"]})')
    parser.add_argument('--duration', default=CFG["duration"],
                        help='输出时长，可精确到毫秒：180 | 180.5 | 180s | 3m | 3:00 | 00:03:00.250'
                             f' (config.yaml: duration = {CFG["duration"]})')
    parser.add_argument('--transition', '-t', type=float, default=float(CFG["transition"]),
                        help=f'过渡效果时长（秒） (config.yaml: {CFG["transition"]})')
    parser.add_argument('--animation', dest='animation', action='store_true',
                        default=bool(CFG["animation"]),
                        help='为图片启用随机缩放/平移动画（会降低编码速度）')
    parser.add_argument('--no-animation', dest='animation', action='store_false',
                        help='不启用动画效果')
    parser.add_argument('--layout', default=CFG["layout"],
                        help='画面布局组件：fullscreen | card | hero'
                             f' (config.yaml: layout = {CFG["layout"]})')
    parser.add_argument('--encoder', default=CFG["encoder"],
                        help='视频编码器: libx264 | h264_videotoolbox | h264_nvenc | ... | auto'
                             f' (config.yaml: {CFG["encoder"]})')
    parser.add_argument('--preset', default=CFG["preset"],
                        help='libx264 编码预设，越快画质略降'
                             f' (config.yaml: {CFG["preset"]})')
    parser.add_argument('--bitrate', default=CFG["bitrate"],
                        help=f'视频码率 (config.yaml: {CFG["bitrate"]}；硬件编码器建议适当调高)')
    parser.add_argument('--backend', default=CFG.get("backend", "frame"),
                        help='渲染后端: frame（MoviePy 逐帧，支持视频/动画）| ffmpeg（滤镜链，仅图片，更快）'
                             f' (config.yaml: backend = {CFG.get("backend", "frame")})')
    parser.add_argument('--preview', action='store_true',
                        help='只做选片与广告过滤，输出预览（output/preview/index.html + clips_preview.mp4），不渲染成片')
    parser.add_argument('--subtitles', dest='subtitles', default=sub_cfg["path"],
                        help='字幕文件路径 (默认: 自动查找与音频同名的 .srt)')
    parser.add_argument('--no-subtitles', dest='subtitles_enabled', action='store_false',
                        default=bool(sub_cfg["enabled"]),
                        help='不叠加字幕（覆盖 config.yaml 的 subtitle.enabled）')
    parser.add_argument('--subtitle-font', default=sub_cfg["font"],
                        help='字幕字体文件路径 (默认: 自动选择系统中文字体)')
    parser.add_argument('--subtitle-size', type=float, default=sub_cfg["size"],
                        help='字幕字号（像素） (默认: 按视频高度自适应)')
    parser.add_argument('--subtitle-bottom', type=float, default=float(sub_cfg["bottom"]),
                        help=f'字幕距底部的高度比例 (config.yaml: {sub_cfg["bottom"]})')
    parser.add_argument('--list-sizes', action='store_true',
                        help='列出所有可用的视频尺寸预设')

    args = parser.parse_args(argv)

    if args.list_sizes:
        print_available_sizes()
        raise SystemExit(0)

    # ---- 素材类型：dir=本地素材目录轮播（默认）| database=semantic-video 切片库 ----
    MEDIA_TYPE = str(media_cfg.get("type") or "dir").lower()
    if MEDIA_TYPE not in ("dir", "database"):
        print(f"错误: 未知素材类型 `{MEDIA_TYPE}`（可用: dir, database）")
        raise SystemExit(1)

    # 切片库配置（media.type=database 时使用）
    database_user = {k: v for k, v in (media_cfg.get("database") or {}).items() if v is not None}
    DATABASE_CFG = merge_config(DEFAULT_MEDIA_DATABASE, database_user)

    # 开头几格优先用的影片：按格序一一对应，取不到就退回正常匹配
    CLIP_PRIORITY_VIDEOS = []
    for value in DATABASE_CFG.get("priority_videos") or []:
        try:
            CLIP_PRIORITY_VIDEOS.append(int(value))
        except (TypeError, ValueError):
            print(f"警告: media.database.priority_videos 里的 `{value}` 不是影片 ID，已忽略")

    media_items = []
    IMAGE_DIR = None
    if MEDIA_TYPE == "database":
        if not DATABASE_CFG.get("db"):
            print("错误: media.type=database 但未配置切片库路径（config.yaml 的 media.database.db）。")
            raise SystemExit(1)
        if args.backend != "ffmpeg":
            print("提示: media.type=database 固定用 ffmpeg 滤镜链渲染，忽略 --backend。")
            args.backend = "ffmpeg"
        print("素材类型: database（semantic-video 切片库），跳过本地素材目录")
    else:
        # ---- 素材目录：--media 优先，其次 config.yaml 的 media.dir ----
        MEDIA_DIR = args.media or media_cfg["dir"]
        if not MEDIA_DIR:
            print("错误: 未配置素材目录（config.yaml 的 media.dir），或用 --media 指定。")
            raise SystemExit(1)
        if not os.path.isdir(MEDIA_DIR):
            print(f"错误: 素材目录不存在: {MEDIA_DIR}")
            raise SystemExit(1)

        IMAGE_DIR = MEDIA_DIR
        media_items = get_media_paths(MEDIA_DIR)

        # 默认目录不存在或还是空的时，回退到旧目录（避免刚建的空目录把流程挡死）
        if not media_items and not args.media:
            for legacy_dir in LEGACY_MEDIA_DIRS:
                if os.path.abspath(legacy_dir) == os.path.abspath(MEDIA_DIR):
                    continue
                legacy_items = get_media_paths(legacy_dir)
                if legacy_items:
                    print(f"提示: `{MEDIA_DIR}` 中没有媒体文件，改用旧目录 `{legacy_dir}/`"
                          f"（建议迁移，或在 config.yaml 设置 media.dir: {legacy_dir}）")
                    IMAGE_DIR, media_items = legacy_dir, legacy_items
                    break

        if not media_items:
            print(f"错误: 目录 `{MEDIA_DIR}` 中没有可用的媒体文件。")
            print("      请把图片/视频放入该目录，或在 config.yaml 中设置 media.dir。")
            raise SystemExit(1)

        image_count = len([m for m in media_items if m.is_image])
        video_count = len([m for m in media_items if m.is_video])
        print(f"从 {MEDIA_DIR} 加载了 {image_count} 张图片、{video_count} 个视频")

    # ---- 剔除损坏/未下载完的图片，避免 ImageClip 解码时抛 InvalidDataError 中断渲染 ----
    media_items, bad_images = filter_unreadable_images(media_items)
    if bad_images:
        print(f"警告: 跳过 {len(bad_images)} 个无法解码的图片文件（可能未下载完整）:")
        for path in bad_images:
            print(f"  - {path}")
        if not media_items:
            print("错误: 所有图片都无法解码，请重新获取素材或从目录中移除这些文件。")
            raise SystemExit(1)

    # ---- 音频：可以是文件，也可以是存放音频的目录；未显式指定时按 config.yaml 查找 ----
    AUDIO_SETTING = args.audio or media_cfg["audio"]
    AUDIO_PATH = find_audio_in(AUDIO_SETTING)
    if not AUDIO_PATH and not args.audio:
        for legacy_dir in LEGACY_AUDIO_DIRS:
            legacy_audio = find_audio_in(legacy_dir)
            if legacy_audio:
                print(f"提示: 在 `{AUDIO_SETTING}` 中未找到音频，改用 `{legacy_audio}`"
                      f"（建议迁移，或在 config.yaml 设置 media.audio: {legacy_dir}）")
                AUDIO_PATH = legacy_audio
                break
    if not AUDIO_PATH:
        print(f"错误: 未找到音频文件（查找位置: `{AUDIO_SETTING}`）。")
        print(f"      请先运行 scripts/cp-audio.sh 从 CosyVoice 同步，或用 --audio 指定。")
        raise SystemExit(1)

    # 切图机制：switch.mode = paragraph（原文稿段落）| silence（音频静音）
    switch_user = {k: v for k, v in (CFG.get("switch") or {}).items() if v is not None}
    SWITCH_CFG = merge_config(DEFAULT_CONFIG["switch"], switch_user)
    SWITCH_MODE = str(SWITCH_CFG.get("mode") or "paragraph").lower()
    if SWITCH_MODE not in ("paragraph", "silence"):
        print(f"错误: 未知切图机制 `{SWITCH_MODE}`（可用: paragraph, silence）")
        raise SystemExit(1)
    SWITCH_OPTIONS = {
        "min_switch_chars": int(SWITCH_CFG["min_chars"]),
        "min_pause": float(SWITCH_CFG["min_pause"]),
        "noise_threshold": float(SWITCH_CFG["noise_threshold"]),
        "min_interval": float(SWITCH_CFG["min_interval"]),
    }

    SCRIPT_TEXT = None
    SWITCH_SRT = None
    if SWITCH_MODE == "paragraph":
        # 原文稿：与音频同名的 .txt（scripts/cp-audio.sh 会一起同步过来）
        SCRIPT_PATH = find_script_path(AUDIO_PATH)
        SCRIPT_TEXT = read_text(SCRIPT_PATH) if SCRIPT_PATH else None
        if not SCRIPT_TEXT:
            print("错误: 未找到原文稿（切图机制为 paragraph）。")
            print("      请先运行 scripts/cp-audio.sh（会同步 <音频名>.txt），"
                  "或在 config.yaml 把 switch.mode 改成 silence。")
            raise SystemExit(1)
        print(f"原文稿: {SCRIPT_PATH}")

        # 切图用字幕：即使关闭字幕烧录，也需要它把段末定位到时间轴
        SWITCH_SRT = args.subtitles or find_subtitle_path(AUDIO_PATH)
        if not SWITCH_SRT or not os.path.exists(SWITCH_SRT):
            print("错误: 未找到字幕文件（srt），无法把原文稿段末对应到音频时间。")
            print("      请先运行 scripts/cp-audio.sh（会同步 <音频名>.srt），"
                  "或用 --subtitles 指定。")
            raise SystemExit(1)

    SUBTITLE_PATH = None
    if args.subtitles_enabled:
        SUBTITLE_PATH = SWITCH_SRT or args.subtitles or find_subtitle_path(AUDIO_PATH)
        if SUBTITLE_PATH and not os.path.exists(SUBTITLE_PATH):
            print(f"错误: 字幕文件不存在: {SUBTITLE_PATH}")
            raise SystemExit(1)

    # 字幕路径：切片背景用它收集每格文字（与是否烧录字幕无关）
    CUES_PATH = SWITCH_SRT or SUBTITLE_PATH or find_subtitle_path(AUDIO_PATH)
    if MEDIA_TYPE == "database" and not CUES_PATH:
        print("错误: media.type=database 需要字幕文件：格子文字来自字幕。")
        print("      请先运行 scripts/cp-audio.sh（会同步 <音频名>.srt），或用 --subtitles 指定。")
        raise SystemExit(1)

    # 字幕样式：config.yaml 提供全部参数，命令行可覆盖其中三项
    SUBTITLE_OPTIONS = subtitle_options(CFG)
    SUBTITLE_OPTIONS.update(
        font_path=args.subtitle_font,
        font_size=int(args.subtitle_size) if args.subtitle_size else None,
        bottom_ratio=args.subtitle_bottom,
    )

    # 画面布局组件：config.yaml 的 layout 选择，命令行可覆盖
    LAYOUT_NAME = args.layout or CFG.get("layout", "fullscreen")
    if get_layout(LAYOUT_NAME) is None:
        print(f"错误: 未知布局 `{LAYOUT_NAME}`（可用: {', '.join(list_layouts())}）")
        raise SystemExit(1)
    LAYOUT_OPTIONS = dict(CFG.get("layouts", {}).get(LAYOUT_NAME, {}) or {})
    # card / hero 布局的标题：未显式配置时，自动用音频文件名（去扩展名）
    if LAYOUT_NAME in ("card", "hero") and not LAYOUT_OPTIONS.get("title"):
        LAYOUT_OPTIONS["title"] = os.path.splitext(os.path.basename(AUDIO_PATH))[0]

    # 画面填充方式：fullscreen 与切片背景共用一个值（切片固定按 fullscreen 渲染）
    try:
        FULLSCREEN_FIT = parse_fit(
            (CFG.get("layouts", {}).get("fullscreen", {}) or {}).get("fit")
        )
    except ValueError as error:
        print(f"错误: {error}")
        raise SystemExit(1)
    if LAYOUT_NAME == "fullscreen":
        LAYOUT_OPTIONS["fit"] = FULLSCREEN_FIT

    ENCODER = resolve_encoder(args.encoder)

    try:
        STAGE_SIZE = parse_video_size(args.size)
    except ValueError as e:
        print(f"错误: {e}")
        raise SystemExit(1)

    try:
        DURATION = parse_duration(args.duration)
    except ValueError as e:
        print(f"错误: {e}")
        raise SystemExit(1)

    animation = None
    random_animation = bool(args.animation)

    n_images = len([m for m in media_items if m.is_image])
    n_videos = len([m for m in media_items if m.is_video])

    print("=" * 60)
    print("视频生成配置:")
    if IMAGE_DIR:
        print(f"  媒体目录: {IMAGE_DIR} ({n_images} 张图片, {n_videos} 个视频)")
    print(f"  音频文件: {AUDIO_PATH}")
    print(f"  输出文件: {args.output}")
    print(f"  视频尺寸: {STAGE_SIZE[0]} x {STAGE_SIZE[1]}")
    print(f"  帧率: {args.fps} fps")
    print("  输出时长: " + (
        f"{format_timestamp(DURATION, sep='.')}  ({DURATION:g} 秒)" if DURATION else "完整音频"))
    print(f"  过渡时长: {args.transition} 秒")
    print(f"  动画效果: {'启用（随机）' if random_animation else '禁用'}")
    print(f"  画面布局: {LAYOUT_NAME}")
    if LAYOUT_NAME == "fullscreen" or MEDIA_TYPE == "database":
        print(f"  画面填充: {FULLSCREEN_FIT}（{FIT_DESCRIPTIONS[FULLSCREEN_FIT]}）")
    if SUBTITLE_PATH:
        print(f"  字幕文件: {SUBTITLE_PATH}")
    elif args.subtitles_enabled:
        print(f"  字幕文件: （未找到与音频同名的 {os.path.splitext(AUDIO_PATH)[0]}.srt，不叠加）")
    else:
        print("  字幕文件: （已关闭）")
    if SUBTITLE_PATH:
        font_name = SUBTITLE_OPTIONS["font_path"]
        print(
            "  字幕样式: "
            f"字号={SUBTITLE_OPTIONS['font_size'] or '自适应'} "
            f"字体={'自动' if not font_name else os.path.basename(font_name)} "
            f"底部={SUBTITLE_OPTIONS['bottom_ratio']:.0%} "
            f"行距={SUBTITLE_OPTIONS['line_spacing']} "
            f"文字=rgba{SUBTITLE_OPTIONS['text_color']} "
            f"底色=rgba{SUBTITLE_OPTIONS['box_color']}"
        )
    print(f"  编码器: {ENCODER}" + (f" (preset={args.preset})" if ENCODER == 'libx264' else ''))
    print(f"  码率: {args.bitrate}")
    print(f"  渲染后端: {args.backend}")
    if MEDIA_TYPE == "database":
        print(f"  素材类型: database（切片库 {DATABASE_CFG['db']}，模型 {DATABASE_CFG['model']}）")
        if CLIP_PRIORITY_VIDEOS:
            print(f"  优先影片: 前 {len(CLIP_PRIORITY_VIDEOS)} 格 {CLIP_PRIORITY_VIDEOS}")
    else:
        print("  素材类型: dir（本地素材轮播）")
    if SWITCH_MODE == "silence":
        print("  切换时机: 音频静音（停顿处切）")
    else:
        print(f"  切换时机: 原文稿段落末尾（段落字数 > {SWITCH_OPTIONS['min_switch_chars']} 才切）")
    print(
        f"  停顿/间隔: 停顿时长 >= {SWITCH_OPTIONS['min_pause']}s "
        f"静音阈值 {SWITCH_OPTIONS['noise_threshold']}dB "
        f"相邻间隔 >= {SWITCH_OPTIONS['min_interval']}s"
    )
    print("=" * 60)

    # 选片预览：只看最终选中的切片，不渲染成片
    PREVIEW_DIR = None
    if args.preview:
        if MEDIA_TYPE != "database":
            print("提示: --preview 只对 media.type=database 生效，已忽略")
        else:
            PREVIEW_DIR = os.path.join(
                os.path.dirname(os.path.abspath(args.output)), "preview"
            )
            print(f"  预览输出: {PREVIEW_DIR}")

    start_time = time.time()

    create_slideshow(
        media_items=media_items,
        audio_path=AUDIO_PATH,
        output_path=args.output,
        audio_duration=DURATION or 0,
        transition_duration=args.transition,
        stage_size=STAGE_SIZE,
        fps=args.fps,
        animation_config=animation,
        random_animation=random_animation,
        subtitle_path=SUBTITLE_PATH,
        subtitle_options=SUBTITLE_OPTIONS,
        layout_name=LAYOUT_NAME,
        layout_options=LAYOUT_OPTIONS,
        encoder=ENCODER,
        preset=args.preset,
        bitrate=args.bitrate,
        backend=args.backend,
        switch_mode=SWITCH_MODE,
        script_text=SCRIPT_TEXT,
        script_srt_path=CUES_PATH,
        media_type=MEDIA_TYPE,
        clip_db=DATABASE_CFG["db"],
        clip_model=DATABASE_CFG["model"],
        clip_cache_dir=DATABASE_CFG["cache_dir"],
        preview_dir=PREVIEW_DIR,
        clip_fit=FULLSCREEN_FIT,
        clip_priority_videos=CLIP_PRIORITY_VIDEOS,
        **SWITCH_OPTIONS,
    )

    end_time = time.time()
    elapsed_time = end_time - start_time
    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60

    print("=" * 60)
    if PREVIEW_DIR:
        print(f"✓ 预览生成完成！")
        print(f"  总耗时: {minutes} 分 {seconds:.2f} 秒")
        print(f"  预览页面: {os.path.join(PREVIEW_DIR, 'index.html')}")
        print(f"  预览视频: {os.path.join(PREVIEW_DIR, 'clips_preview.mp4')}")
    else:
        print(f"✓ 视频生成完成！")
        print(f"  总耗时: {minutes} 分 {seconds:.2f} 秒")
        print(f"  输出文件: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    raise SystemExit(main())
