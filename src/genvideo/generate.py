"""
视频生成主脚本
使用 moviepy 创建图片和视频混合轮播视频，支持音频配合和过渡效果
"""
from moviepy import ImageClip, VideoFileClip, AudioFileClip, VideoClip, concatenate_videoclips
from moviepy.video.fx import FadeIn, FadeOut
import os
import sys
import argparse
import shutil
import tempfile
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
from genvideo.clip_director import TOP_K, apply_pick, direct_texts, rerank_candidates
from genvideo.audio.llm import config_from_dict
from genvideo.audio.compile import compile_project
from genvideo.audio.runtime import prepare_project, project_cells, shift_cues
from genvideo.utils import clip_fts
from genvideo.utils.audio_mix import AudioPlan
from genvideo.utils.clip_policy import (
    adjust_options,
    describe as describe_policy,
    is_blocked,
    materials_for_grids,
    resolve as resolve_policy,
)
from genvideo.utils.clip_utils import (
    CLIP_TEXT_LABELS,
    ClipInfo,
    clip_cache_path,
    cut_clip,
    cut_clip_from_master,
    embedding_cache_path,
    load_audio_units,
    load_clips,
    normalize_clip_text,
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
    MODE_CHOICES,
    parse_fit,
    parse_video_size,
    print_available_sizes,
    load_config,
    merge_config,
    parse_duration,
    parse_overrides,
    subtitle_options,
    title_options,
    intro_transition,
    outro_options,
    resolve_title,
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
from genvideo.render.title_card import (
    grab_frame,
    grab_last_frame,
    render_outro_clip,
    render_title_clip,
)
from genvideo.render.progress import FpsMeter

# create_slideshow 的程序化默认值（与 config.yaml 的内置默认同源）
DEFAULT_PRESET = DEFAULT_CONFIG["preset"]
DEFAULT_MEDIA_DATABASE = DEFAULT_CONFIG["media"]["database"]

# 默认图片/音频目录不存在时，按顺序回退的旧目录（兼容既有项目结构）
LEGACY_MEDIA_DIRS = ("media", "images")
LEGACY_AUDIO_DIRS = (".", "media")

# 一格内接续换镜的最短时长（秒）：更短的切片单独成镜会像闪帧，留到最后并进上一镜
MIN_SHOT_SECONDS = 1.5
# 同片惩罚只看最近几格：观众感知的是「相邻格重复」，不是「第 3 格与第 40 格同片」
RECENT_FILM_WINDOW = 2
# 同片扣分：与时长不足惩罚上限（0.1）同量级，只影响排名接近的候选
RECENT_FILM_PENALTY = 0.06
# 池子里参与重排的深度（同片/配额/相邻去重都只在这么深以内调整）
CANDIDATE_POOL = 30
# 同一个片段全片最多进几格的候选窗口：一条"万能"画面进 21/45 格 top8 是重复的根源
CLIP_REUSE_MAX_CELLS = 2
CROSS_GRID_PENALTY = 0.05
# 相邻两格最多共享几条候选（8 条里最多 4 条）：纯扣分不管用——第 2 格的第 9 名
# 分数往往比共享候选低 0.2，扣 0.05 根本翻不过来，所以留一个多样性下限
CROSS_GRID_MAX_SHARED = 0.5
# 相邻格文稿相似度超过它就视为「同一句话被切成两格」，不再强制去重
SIMILAR_GRID_TEXT = 0.6
# 整片复用同一部片的轻罚：按已用镜头数累加，到 FILM_REUSE_CAP 次封顶
# （0.02 × 3 = 0.06，最重也只等于「相邻格同片」，压不过明显更贴题的画面）
FILM_REUSE_PENALTY = 0.02
FILM_REUSE_CAP = 3
# 每镜从源片多截的余量（秒），避免帧取整后比排期短一帧
CUT_EPS = 0.05


def _frame_getter(clip_db, frame_dir):
    """取一帧给画面对比用：先缩略图，缺了从源视频抽（带缓存）"""
    from PIL import Image

    from genvideo.utils import contact_sheet

    root = contact_sheet._db_root(clip_db)

    def get(clip):
        path = contact_sheet.resolve_thumbnail(clip, root)
        if path:
            try:
                return Image.open(path).convert("RGB")
            except OSError:
                pass
        return contact_sheet._frame_from_source(clip, frame_dir)

    return get


def _write_visual_report(cells, clip_db, frame_dir):
    """
    画面层面的重复与风格报告（纯计算）。

    文字分再高也看不出「两张几乎一样的脸」和「一段动画夹在实拍里」，这两行是给眼睛
    的量化版：pHash 找近似帧，风格标量找与全片中位数差得多的镜头。

    参数:
        cells (list): 每格 {"index", "shots"}
        clip_db (str): 语义库路径（缩略图相对路径按它定位）
        frame_dir (str): 抽帧缓存目录
    """
    from genvideo.utils import visual_similarity as vs

    getter = _frame_getter(clip_db, frame_dir)
    cache = vs.load_cache(frame_dir)
    items = []
    for cell in cells:
        for shot in cell.get("shots") or ():
            profile = vs.profile_clip(shot["clip"], cache, getter)
            if profile is not None:
                items.append((f"#{cell['index'] + 1}", profile))
    vs.save_cache(frame_dir, cache)
    if not items:
        return

    pairs = vs.duplicate_pairs([(label, 0, profile) for label, profile in items])
    if pairs:
        nearest = pairs[0]
        print(
            f"  视觉重复: {len(items)} 镜中近似帧 {len(pairs)} 对（pHash ≤ "
            f"{vs.NEAR_DUPLICATE} 位）；最接近 {nearest[0]} 与 {nearest[1]}（距离 {nearest[2]}）"
        )
    else:
        print(f"  视觉重复: {len(items)} 镜中没有近似帧")

    groups, sat_median, edge_median = vs.style_composition(items)
    parts = [
        f"{vs.STYLE_LABELS.get(name, name)} {len(labels)}"
        for name, labels in groups.items() if labels
    ]
    print(
        "  风格构成: " + " / ".join(parts)
        + f"（饱和度中位 {sat_median:.2f}，边缘中位 {edge_median:.2f}）"
    )
    jumps = vs.style_jumps(items)
    if jumps:
        detail = "，".join(
            f"{label} {vs.STYLE_LABELS.get(current, current)}"
            f"（前后都是{vs.STYLE_LABELS.get(before, before)}）"
            for label, current, before, _after in jumps[:3]
        )
        print(f"  风格跳变: {len(jumps)} 处 —— {detail}")


def _write_contact_sheets(cells, candidates, picks, clip_db, preview_dir):
    """
    生成两张核对图：全片总览（看风格重复）与逐格候选对比（看召回还是选择出错）。

    参数:
        cells (list): 每格 {"index", "shots", "text"}
        candidates (list): 每格候选（画面文字过滤后、模型看到的那份）
        picks (dict): {格子下标: 选中的 clip_id}
        clip_db (str): 语义库路径（缩略图相对路径按它定位）
        preview_dir (str): 输出目录；None 时落到 output/preview
    """
    from genvideo.utils import contact_sheet

    out_dir = preview_dir or os.path.join("output", "preview")
    # 库里只有部分切片带 thumbnail_path，缺的从源视频抽一帧；抽过的存起来复用
    frames = os.path.join(os.path.dirname(os.path.abspath(out_dir)) or ".", ".frames")
    try:
        overview = contact_sheet.build_overview(
            cells,
            os.path.join(out_dir, "contact_overview.jpg"),
            db_path=clip_db,
            subtitle=f"全片选片总览：{len(cells)} 格 / {sum(len(c['shots']) for c in cells)} 镜",
            frame_cache_dir=frames,
        )
        sheets = contact_sheet.build_grids(
            cells, candidates, picks, out_dir, db_path=clip_db, window=TOP_K,
            frame_cache_dir=frames,
        )
    except (OSError, ValueError) as error:
        print(f"选片核对图生成失败：{error}")
        return
    print(f"选片核对图: {overview}")
    for path in sheets:
        print(f"            {path}")


def _subtitle_trim(clip, policy, scanner):
    """
    这一镜要不要裁掉底部字幕带，以及裁多少。

    只在「这一段不要画面文字」时裁（硬过滤 / 强降权 / 轻降权）。允许字幕的新闻、
    优先字卡的海报、以及没想清楚的段落都不动——那些段落的字本来就是内容。

    库里的 lower_text_score 只说「底部有字」，说不出字占多高；这里用预检那批帧的
    OCR 行位置量出来（同一批帧，不额外抽帧）。

    参数:
        clip (ClipInfo): 选中的切片
        policy (dict): 该格的画面文字策略（clip_policy.resolve 的结果）
        scanner (AdScanner): 画面预检器（结果已在缓存里）

    返回:
        float: 底部要裁掉的比例；0 表示不裁
    """
    if policy is None:
        return 0.0
    if policy.get("mode") not in ("hard_filter", "strong_penalty", "soft_penalty"):
        return 0.0
    return float(scanner.check(clip).subtitle_band or 0.0)


def _pick_candidate(options, scanner, index, total, used_ids=()):
    """
    按得分顺序挑「第一镜」：跳过广告 / 文字卡 / 前面格子用过的片段。

    不再要求单个片段盖住整格——盖不住由 _extend_chain 按得分接续下一镜，
    所以这里优先内容相关度，只把过短的片段（< MIN_SHOT_SECONDS）留作兜底。

    参数:
        options (list[tuple[ClipInfo, float]]): 该格的候选（按得分降序）
        scanner (AdScanner): 广告识别器
        index (int): 格序号（0 起，仅用于打印）
        total (int): 总格数
        used_ids (set[str]): 前面格子已经用掉的 clip_id（尽量避免重复画面）

    返回:
        ((clip, score), 跳过的 [(clip, AdVerdict)], 是否全部候选都是广告)
    """
    used = set(used_ids)
    reused = None      # 用过但干净的候选，仅在没有未用候选时兜底
    too_short = None   # 过短（像闪帧）的干净候选，仅在没有够长候选时兜底
    skipped = []
    for clip, score in options:
        verdict = scanner.check(clip)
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
                reused = (clip, score)
            continue
        if clip.duration < MIN_SHOT_SECONDS:
            if too_short is None:
                too_short = (clip, score)
            continue
        return (clip, score), skipped, False

    if too_short is not None:
        return too_short, skipped, False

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
    return (clip, score), skipped, True


def _extend_chain(options, remaining, scanner, index, total, used_ids=(), seen_ids=()):
    """
    主选镜头之后按得分顺序继续取候选，把这一格剩余时长填满（不再循环同一段画面）。

    与 _pick_candidate 的分工：它决定「第一镜」，这里决定「后续镜头」。
    规则：
      - 广告 / 文字卡跳过；同一格里不重复同一个切片；
      - 优先没用过的切片，用完了才允许跨格复用（避免整段视频反复同一画面）；
      - 每镜取「片段自然时长」与「剩余时长」的较小值；剩余不足一镜时并进最后一镜，
        由 cut_clip 循环补足，不切出闪帧。

    参数:
        options (list[tuple[ClipInfo, float]]): 该格候选（按得分降序，已按偏好重排）
        remaining (float): 还要填的时长（秒）
        scanner (AdScanner): 广告识别器
        index (int): 格序号（0 起，仅用于打印）
        total (int): 总格数
        used_ids (set[str]): 前面格子已经用过的 clip_id
        seen_ids (set[str]): 本格第一镜已经用掉的 clip_id

    返回:
        (shots, skipped)
        shots: [{"clip", "score", "duration"}]，duration 之和不超过 remaining；
            差额（候选用完或不足一镜）由调用方并进最后一镜，交给 cut_clip 循环补足
        skipped: [(clip, AdVerdict)] 这次新跳过的候选
    """
    shots = []
    skipped = []
    remaining = float(remaining)
    if remaining <= 0.05:
        return shots, skipped

    seen = set(seen_ids)
    verdicts = {}   # 懒预检：只有真正可能用到的候选才跑画面检查（结果按切片缓存）
    skipped_ids = set()

    def _verdict(clip):
        if clip.clip_id not in verdicts:
            verdicts[clip.clip_id] = scanner.check(clip)
        return verdicts[clip.clip_id]

    for allow_used in (False, True):
        for clip, score in options:
            if remaining <= MIN_SHOT_SECONDS:
                break
            if clip.clip_id in seen:
                continue
            if not allow_used and clip.clip_id in used_ids:
                continue
            verdict = _verdict(clip)
            if verdict.is_ad or verdict.is_card:
                if clip.clip_id not in skipped_ids:
                    skipped_ids.add(clip.clip_id)
                    skipped.append((clip, verdict))
                continue
            duration = min(float(clip.duration), remaining)
            if duration <= 0.05:
                continue
            if duration < MIN_SHOT_SECONDS and shots:
                continue
            shots.append({"clip": clip, "score": score, "duration": duration})
            seen.add(clip.clip_id)
            remaining -= duration
        if remaining <= MIN_SHOT_SECONDS:
            break

    return shots, skipped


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


def _penalize_recent_films(options, recent_videos, film_uses):
    """
    同片扣分：邻近格重罚、整片用多了轻罚，都是连续扣分而不是二元重排。

    以前是全局二分——影片没出现过的候选整体排在前面，于是 0.95 分的同片好画面会被
    0.75 分的陌生画面压住，且没有上限。库里只有几十部片、上百个镜头，「全片不重复
    影片」本来就做不到，那个二元重排更多是在牺牲相关性。

    现在是两档连续惩罚：
      1. 最近几格用过（观众能明显感觉到的重复）→ 扣 RECENT_FILM_PENALTY；
      2. 整片用得越多扣得越多，到 FILM_REUSE_CAP 次封顶——避免一部片吃掉半部视频，
         但远处的同片镜头只要明显更贴题仍然能胜出。

    参数:
        options (list[tuple[ClipInfo, float]]): 该格的候选（按得分降序）
        recent_videos (set[int]): 最近几格用过的影片 id
        film_uses (dict[int, int]): 各影片已被用了几个镜头

    返回:
        list[tuple[ClipInfo, float]]: 扣分后重新排序的候选
    """
    if not recent_videos and not film_uses:
        return list(options)
    adjusted = []
    for clip, score in options:
        penalty = 0.0
        if clip.video_id in recent_videos:
            penalty += RECENT_FILM_PENALTY
        used = film_uses.get(clip.video_id, 0)
        if used:
            penalty += FILM_REUSE_PENALTY * min(used, FILM_REUSE_CAP)
        adjusted.append((clip, score - penalty))
    adjusted.sort(key=lambda item: -item[1])
    return adjusted


def _apply_grid_policies(candidates, policies, scanner=None, window=None):
    """
    逐格套用画面文字过滤（硬过滤 / 连续扣分 / 字卡提权）。

    某格候选全被过滤时 adjust_options 会原样返回并给出回退标记——宁可这一格
    出一点带字画面，也不能因为策略太严让整片失败。

    参数:
        candidates (list[list[tuple[ClipInfo, float]]]): 每格候选（按得分降序）
        policies (list[dict]): 与格子一一对应的策略（clip_policy.resolve 的结果）
        scanner (AdScanner): 给了且该格要硬过滤时，先对窗口内候选跑预检拿 OCR 行数
            （演职员表这类「字多但像素占比低」的画面，只有这一层能拦住）
        window (int): 检查前几个候选；None 表示只用 TOP_K

    返回:
        (候选, 被过滤掉的候选数, 回退的格数)
    """
    adjusted = []
    dropped = 0
    fallbacks = 0
    limit = window or TOP_K
    for index, options in enumerate(candidates):
        policy = policies[index] if index < len(policies) else None
        if policy is None:
            adjusted.append(options)
            continue
        lines = {}
        if scanner is not None and policy.get("filter"):
            for clip, _score in options[:limit]:
                try:
                    lines[clip.clip_id] = scanner.check(clip).text_lines
                except (OSError, RuntimeError):
                    continue
        kept, cut, fallback = adjust_options(options, policy, lines)
        dropped += cut
        fallbacks += 1 if fallback else 0
        if fallback:
            print(
                f"  格 {index + 1}/{len(candidates)}: 按「{policy['material']}」过滤后没有候选，"
                f"回退为全部候选"
            )
        adjusted.append(kept)
    return adjusted, dropped, fallbacks


def _text_similarity(left, right):
    """相邻格文稿的字符三元组 Jaccard：判断两格是不是在讲同一句话"""
    def grams(text):
        text = " ".join(str(text or "").split())
        return {text[i:i + 3] for i in range(len(text) - 2)}

    first, second = grams(left), grams(right)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def _diversify_windows(
    candidates,
    window=None,
    pool=None,
    penalty=CROSS_GRID_PENALTY,
    max_shared=CROSS_GRID_MAX_SHARED,
    texts=None,
    similar_text=SIMILAR_GRID_TEXT,
):
    """
    相邻格候选池去重：保证每格交给模型的清单里，来自上一格窗口的候选不超过一半。

    相邻格前 8 的 Jaccard：文稿不同的相邻格平均约 6%（最高 23%），
    但「同一句话被切成两格」的那几对是 100%——两格拿到完全相同的 8 条。
    后者去重没有意义（本来就该是同一批画面），所以对相邻文稿高度相似的跳过。

    为什么是「配额」而不是「扣分」：第 2 格的第 9 名分数通常比共享候选低 0.2，
    扣 0.05 完全不改变顺序（实测 Jaccard 仍是 100%）。所以按分数贪心取，
    共享条数到上限就跳过，用后面的候选补足——下限有保证，上限不干预。

    只改顺序不删候选：尾部原样保留，候选全被过滤时的回退逻辑不受影响。

    参数:
        candidates (list): 每格候选（按得分降序）
        window (int): 交给模型的条数；None 表示 TOP_K
        pool (int): 参与重排的池子大小；None 表示 CANDIDATE_POOL
        penalty (float): 共享候选的扣分（排序用，量级小于配额的作用）
        max_shared (float): 允许共享的比例（0.5 = 8 条里最多 4 条）
        texts (Sequence[str]): 每格文稿；给了就启用动态配额
        similar_text (float): 相邻格文稿相似度超过它就不去重（同一句话被切成两格）

    返回:
        (新候选列表, 被让位的共享候选条数, 被让位候选的原始名次列表)
    """
    size = window or TOP_K
    depth = max(pool or CANDIDATE_POOL, size)
    limit = max(1, int(size * max_shared))
    result = []
    previous = set()
    moved = 0
    ranks = []
    for position, options in enumerate(candidates):
        # 相邻格讲的是同一句话时不做去重：硬拆只会让同一个意思配两个不相干的画面
        same_topic = (
            texts is not None
            and position > 0
            and _text_similarity(texts[position - 1], texts[position]) >= similar_text
        )
        quota = size if same_topic else limit
        head = list(options[:depth])
        tail = list(options[depth:])
        if not previous:
            result.append(head + tail)
            previous = {clip.clip_id for clip, _ in head[:size]}
            continue
        chosen = []
        deferred = []
        moved_ranks = []
        shared = 0
        for rank, (clip, score) in enumerate(head, start=1):
            is_shared = clip.clip_id in previous
            if len(chosen) < size and (not is_shared or shared < quota):
                chosen.append((clip, score - penalty if is_shared else score))
                shared += 1 if is_shared else 0
            else:
                if is_shared:
                    moved += 1
                    moved_ranks.append(rank)
                deferred.append((clip, score))
        chosen.sort(key=lambda item: -item[1])
        result.append(chosen + deferred + tail)
        previous = {clip.clip_id for clip, _ in chosen}
        ranks.extend(moved_ranks)
    return result, moved, ranks


def _limit_clip_reuse(candidates, window=None, max_cells=CLIP_REUSE_MAX_CELLS, pool=None):
    """
    同一片段全片最多进几格的候选窗口。

    实测一条「昏暗室内两人对谈」的切片能进 21/45 格的 top8——文稿主题单一、描述又笼统，
    于是它对任何一段都"最像"。模型每格都在同一小撮画面里挑，成片自然每次都差不多。

    这里只限制「交给模型的窗口」，不删候选：配额用完的片段排到窗口之后，
    仍可能被接续换镜用到。某格候选全部超配额时原样保留（宁可重复，不可空窗）。

    参数:
        candidates (list): 每格候选（按得分降序）
        window (int): 交给模型的条数；None 表示 TOP_K
        max_cells (int): 一个片段最多占几格的窗口
        pool (int): 参与重排的池子深度；None 表示 CANDIDATE_POOL

    返回:
        (新候选列表, 被降位的条数)
    """
    size = window or TOP_K
    depth = max(pool or CANDIDATE_POOL, size)
    usage: dict = {}
    result = []
    moved = 0
    for options in candidates:
        head = list(options[:depth])
        tail = list(options[depth:])
        chosen = []
        deferred = []
        for clip, score in head:
            used = usage.get(clip.clip_id, 0)
            if len(chosen) < size and used < max_cells:
                chosen.append((clip, score))
                usage[clip.clip_id] = used + 1
            else:
                if used >= max_cells:
                    moved += 1
                deferred.append((clip, score))
        if not chosen:                      # 一格里全是钉子户：宁可重复也不空窗
            chosen = head[:size]
            for clip, _score in chosen:
                usage[clip.clip_id] = usage.get(clip.clip_id, 0) + 1
            deferred = head[size:]
        result.append(chosen + deferred + tail)
    return result, moved


def _overlap_report(candidates, window=None):
    """
    相邻格候选池的重合度（Jaccard）：|A∩B| / |A∪B|，各取前 window 条。

    重合高说明两格拿到同一批素材——即使模型每格都挑了"最对的"，画面还是同一批。
    这是「组合不好」在召回层的样子，只能用扩大候选池 + 多样性重排解决，调提示词没用。

    参数:
        candidates (list): 每格候选（按得分降序）
        window (int): 取前几条；None 表示 TOP_K

    返回:
        (平均重合, 最高重合, 超过 0.6 的对数, 格数)
    """
    size = window or TOP_K
    sets = [
        {clip.clip_id for clip, _ in options[:size]}
        for options in candidates
        if options
    ]
    if len(sets) < 2:
        return 0.0, 0.0, 0, len(sets)
    scores = []
    for left, right in zip(sets, sets[1:]):
        union = left | right
        scores.append(len(left & right) / len(union) if union else 0.0)
    heavy = sum(1 for score in scores if score >= 0.6)
    return sum(scores) / len(scores), max(scores), heavy, len(sets)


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
    text_score = f"{clip.text_score:.2f}" if clip.text_score is not None else "-"
    print(
        f"      影片: {clip.video_name or os.path.basename(clip.video_path)}"
        f"  源区间: {clip.start:.2f}-{clip.end:.2f}s"
        f"  内容: {clip.content or '-'}"
        f"  镜头: {clip.shot_type or '-'}/{clip.pace or '-'}"
        f"  文字: {text_score}"
        f"  源声: {clip.source_audio or '-'}"
    )
    print(f"      标签: {'/'.join(clip.tags) or '-'}")
    print(f"      描述: {_one_line(clip.description)}")


def _build_clip_media_items(change_points, cues, clip_db, clip_model, clip_cache_dir,
                            stage_size, fps, transition_duration, encoder="auto",
                            preview_dir=None, audio_path=None, fit="cover",
                            priority_videos=(), llm_config=None, script_text=None,
                            clip_options=None, contact_sheet=False, visual_report=False):
    """
    每个格子的字幕文字 → 匹配 semantic-video 切片 → 截取成背景视频。

    一格时长超过所选切片时，按得分顺序接续下一个候选（广告 / 文字卡 / 用过的跳过），
    不再循环同一段画面；接续的镜头之间是硬切，格与格之间才用 transition_duration 过渡。

    参数:
        encoder (str): 切片段编码器；``auto`` 表示探测硬件编码器
        preview_dir (str): 给定则额外产出预览（HTML + 快剪视频）
        audio_path (str): 音频路径（仅用于预览页页头）
        fit (str): 画面填充方式 cover/contain/fill（与 fullscreen 布局同义）
        priority_videos (Sequence[int]): 开头几格优先用的影片 id，按格序对应
        llm_config (LLMConfig): 给定则让模型参与选片（策略层拼意图 + 重排候选）
        script_text (str): 原文稿；策略层要读全文
        clip_options (dict): media.database 配置（retrieval / prompt / screen_text_filter / ad_check）
        contact_sheet (bool): 生成选片核对图（全片总览 + 逐格候选对比）
        visual_report (bool): 输出画面重复与风格离群报告（纯计算）

    返回:
        (media_items, shot_points, shot_transitions)
        media_items: 与镜头一一对应的视频媒体
        shot_points: 镜头边界时间点（秒，含首尾），供 ffmpeg 后端串联
        shot_transitions: 每个接缝的转场时长（格内 0 = 硬切，格间为配置值）
    """
    if not cues:
        raise ValueError(
            "media.type=database 需要字幕文件：格子文字来自字幕，请提供 .srt 或用 --subtitles 指定。"
        )

    options_config = clip_options or {}
    retrieval = options_config.get("retrieval") or {}
    prompt_config = options_config.get("prompt") or {}
    policy_config = options_config.get("screen_text_filter") or {}
    budget_config = options_config.get("ad_check") or {}

    clips = load_clips(clip_db)
    texts = segment_texts(change_points, cues)
    total = len(change_points) - 1

    # 策略层：模型读全文稿 + 库容摘要，把「这段要什么画面 / 不要什么画面」拼进检索文本，
    # 同时给出这一段的「素材需求」，交给画面文字过滤决定带字画面的命运
    sections = []
    if llm_config is not None:
        texts, sections, design = direct_texts(
            texts, script_text, llm_config, prompt_config=prompt_config, library=clips
        )
        if design:
            print(f"  视觉调性: {design}")
        if sections:
            for section in sections:
                policy = resolve_policy(section.get("material") or "unspecified", policy_config)
                print(
                    f"    #{section['from']}-{section['to']} {section['intent']}"
                    + (f"（避免: {'、'.join(section['avoid'])}）" if section["avoid"] else "")
                    + f" [素材: {describe_policy(policy)}]"
                )

    # 格尾转场（最后一格没有）：这一格最后一镜要让出这段重叠时长
    cell_transitions = [
        float(transition_duration) if index < total - 1 else 0.0 for index in range(total)
    ]
    # 每格要铺满的时长（格时长 + 格尾转场），由「第一镜 + 接续镜头」共同覆盖
    allocations = [
        (end - start) + cell_transitions[index]
        for index, (start, end) in enumerate(zip(change_points, change_points[1:]))
    ]

    # 召回：切片文本向量 + FTS 词汇名次融合（两套索引互不耦合）
    clip_text = normalize_clip_text(retrieval.get("clip_text"))
    fts_recall = int(retrieval.get("fts_recall") or 0)
    fts_index = clip_fts.open_index(clip_db) if fts_recall > 0 else None
    print(
        f"  检索口径: 切片向量用「{CLIP_TEXT_LABELS.get(clip_text, clip_text)}」"
        + (f" + FTS 词汇召回（每格 {fts_recall} 条）" if fts_index else "（无 FTS 索引，纯向量）")
    )
    cache_path = embedding_cache_path(clip_cache_dir, clip_text)
    candidates = rank_clips(
        texts,
        clips,
        clip_model,
        cache_path=cache_path,
        clip_text=clip_text,
        fts_index=fts_index,
        fts_recall=fts_recall,
        rrf_k=int(retrieval.get("rrf_k") or 60),
        fts_weight=float(retrieval.get("fts_weight") or 0.0),
    )

    # 画面预检要早于文字过滤：演职员表这类「字多但像素占比低」的画面只有 OCR 行数能拦住
    scanner = AdScanner(
        cache_path=os.path.join(clip_cache_dir, AD_CACHE_NAME), budget_config=budget_config
    )
    # 画面文字过滤：先按意图过滤 / 扣分 / 提权，再按横竖版重排（否则重排会被重新排序冲掉）
    materials = materials_for_grids(sections, len(candidates))
    policies = [resolve_policy(material, policy_config) for material in materials]
    candidates, policy_dropped, policy_fallbacks = _apply_grid_policies(
        candidates, policies, scanner=scanner, window=TOP_K
    )
    if policy_dropped or policy_fallbacks:
        print(
            f"  画面文字过滤: 过滤 {policy_dropped} 个候选"
            + (f"，{policy_fallbacks} 格候选全被过滤已回退" if policy_fallbacks else "")
        )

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

    # 初始重合要在两道处理之前测：否则报出来的「去重前」已经是配额的产物了
    overlap_before, _, _, _ = _overlap_report(candidates)
    candidates, clip_moved = _limit_clip_reuse(candidates)
    if clip_moved:
        print(
            f"  片段配额: 同一片段最多进 {CLIP_REUSE_MAX_CELLS} 格窗口，"
            f"降位 {clip_moved} 条（其余顺延）"
        )
    candidates, cross_moved, cross_ranks = _diversify_windows(candidates, texts=texts)
    overlap_mean, overlap_max, overlap_heavy, overlap_n = _overlap_report(candidates)
    if overlap_n >= 2:
        change = (
            f"（初始 {overlap_before:.0%}，让位 {cross_moved} 条共享候选，"
            f"原中位名次 {sorted(cross_ranks)[len(cross_ranks) // 2]}）"
            if cross_moved else ""
        )
        print(
            f"  候选重合: 相邻格前 {TOP_K} 平均 {overlap_mean:.0%}"
            f"（最高 {overlap_max:.0%}，≥60% 的 {overlap_heavy} 对）{change}"
        )

    # 重排层：候选按相关度列出来只是参考，模型可回库里任意编号（编造的丢弃）
    llm_picks = {}
    clip_library = {clip.clip_id: clip for clip in clips}
    if llm_config is not None:
        llm_picks = rerank_candidates(
            texts,
            candidates,
            llm_config,
            library=clip_library,
            prompt_config=prompt_config,
        )
        print(f"  选片重排: 采纳 {len(llm_picks)}/{total} 格")

    print("切片匹配:")
    cells = []
    ad_skipped = 0
    card_skipped = 0
    fallbacks = 0
    skipped_records = []
    seen_skip_ids = set()
    used_ids = set()
    used_videos = set()
    recent_videos = []      # 每格用到的影片集合，只保留最近 RECENT_FILM_WINDOW 格
    film_uses = {}          # 每部影片已经用了几个镜头（整片复用的轻罚依据）
    adjacent_same_film = 0
    reused_count = 0
    same_film_count = 0
    chained_cells = 0
    shot_total = 0
    for index, options in enumerate(candidates):
        # 先按「邻近格同片 / 整片复用」轻罚，再套用用户指定的优先影片（显式配置优先）
        options = _penalize_recent_films(
            options,
            set().union(*recent_videos[-RECENT_FILM_WINDOW:]) if recent_videos else set(),
            film_uses,
        )
        # 模型的选择在「显式配置」之前生效：priority_videos 是用户点名的，必须最后说了算
        # （广告/文字卡过滤仍会把它筛掉，届时顺延下一个候选）
        pick = llm_picks.get(index)
        policy = policies[index] if index < len(policies) else None
        if pick and policy is not None:
            picked = clip_library.get(pick)
            # 模型不知道这一格的素材需求会硬过滤画面文字，点名了违规切片就丢掉
            if is_blocked(picked, policy):
                print(
                    f"  格 {index + 1}/{total}: 模型选的 clip {pick} 与素材需求"
                    f"（{policy['material']}）冲突，已忽略"
                )
                pick = None
        options = apply_pick(options, pick, clip_library)
        options = _prioritize_options(options, priority_videos, index, total)
        (clip, score), skipped, fallback = _pick_candidate(
            options, scanner, index, total, used_ids=used_ids
        )
        shots = [
            {"clip": clip, "score": score, "duration": min(float(clip.duration), allocations[index])}
        ]
        remaining = allocations[index] - shots[0]["duration"]
        if remaining > MIN_SHOT_SECONDS:
            extra, more_skipped = _extend_chain(
                options, remaining, scanner, index, total,
                used_ids=used_ids, seen_ids={clip.clip_id},
            )
            shots.extend(extra)
            skipped = list(skipped) + more_skipped
        # 候选全部用完仍没填满：并进最后一镜，由 cut_clip 循环补足
        shots[-1]["duration"] += max(0.0, allocations[index] - sum(s["duration"] for s in shots))

        chained_cells += 1 if len(shots) > 1 else 0
        shot_total += len(shots)
        for shot in shots:
            if shot["clip"].clip_id in used_ids:
                reused_count += 1
            if shot["clip"].video_id in used_videos:
                same_film_count += 1
            used_ids.add(shot["clip"].clip_id)
            used_videos.add(shot["clip"].video_id)
            film_uses[shot["clip"].video_id] = film_uses.get(shot["clip"].video_id, 0) + 1
        cell_videos = {shot["clip"].video_id for shot in shots}
        if recent_videos and cell_videos & recent_videos[-1]:
            adjacent_same_film += 1
        recent_videos.append(cell_videos)
        fallbacks += 1 if fallback else 0
        for skipped_clip, verdict in skipped:
            if skipped_clip.clip_id in seen_skip_ids:
                continue
            seen_skip_ids.add(skipped_clip.clip_id)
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
        # 底部字幕带：这一格不要画面文字时才裁（预检已量过，这里只查缓存）
        policy = policies[index] if index < len(policies) else None
        for shot in shots:
            shot["trim"] = _subtitle_trim(shot["clip"], policy, scanner)
        cells.append({"index": index, "shots": shots, "text": texts[index]})

    print(
        f"画面预检: 抽帧 {scanner.checked} 个片段（缓存命中 {scanner.cached} 个，"
        f"共 {scanner.frames} 帧，按库内事实少抽 {scanner.saved_frames} 帧），"
        f"跳过 {ad_skipped} 个疑似广告"
        + (f"、{card_skipped} 个文字卡" if card_skipped else "")
        + (f"，{fallbacks} 个格子全部候选疑似广告（仍按最高分使用）" if fallbacks else "")
    )
    print(
        f"片段去重: {total} 格 {shot_total} 镜用了 {len(used_ids)} 个不同片段"
        + (f"，{reused_count} 镜复用已用片段（候选都撞过了）" if reused_count else "，无重复")
        + (f"，{chained_cells} 格靠接续换镜填满" if chained_cells else "")
    )
    print(
        f"影片去重: 用了 {len(used_videos)} 部影片"
        + (f"，{same_film_count} 镜复用已用影片" if same_film_count else "，无重复")
        + (f"，其中相邻格同片 {adjacent_same_film} 处" if adjacent_same_film else "")
    )

    # 画面层面的量化报告：近似帧与风格离群（纯计算，不调用模型）
    frames_dir = os.path.join(
        os.path.dirname(os.path.abspath(preview_dir or os.path.join("output", "preview"))),
        ".frames",
    )
    if visual_report or contact_sheet:
        _write_visual_report(cells, clip_db, frames_dir)

    # 选片核对图：文字评分看不见构图、色调、重复度，这两张图是为了让人用眼睛判断
    if contact_sheet:
        _write_contact_sheets(cells, candidates, llm_picks, clip_db, preview_dir)

    # 同一 clip 被多个镜头选中时只从源视频转码一次（取最长需求作母版），
    # 其余镜头从母版派生——避免反复解码 4K 源，这是切片阶段的主要耗时
    shots_flat = [shot for cell in cells for shot in cell["shots"]]
    for shot in shots_flat:
        shot["need"] = round(shot["duration"] + CUT_EPS, 3)

    destinations: List[Optional[str]] = [None] * len(shots_flat)
    # 母版按「切片 + 裁切比例」分组：同一片段在有字幕/无字幕两类段落里被选中时，
    # 裁过的和不裁的不能共用一个母版
    groups: dict = {}
    for index, shot in enumerate(shots_flat):
        groups.setdefault((shot["clip"].clip_id, shot["trim"]), []).append(index)
    for (clip_id, trim), indexes in groups.items():
        clip = shots_flat[indexes[0]]["clip"]
        master_need = max(shots_flat[i]["need"] for i in indexes)
        master = clip_cache_path(
            clip_cache_dir, clip, master_need, stage_size, fps, fit, trim_bottom=trim
        )
        cut_clip(
            clip, master, master_need, stage_size, fps,
            encoder=encoder, fit=fit, trim_bottom=trim,
        )
        for i in indexes:
            need = shots_flat[i]["need"]
            if abs(need - master_need) < 1e-6:
                destinations[i] = master
            else:
                dst = clip_cache_path(
                    clip_cache_dir, clip, need, stage_size, fps, fit, trim_bottom=trim
                )
                cut_clip_from_master(master, dst, need, fps)
                destinations[i] = dst

    trimmed = [shot for shot in shots_flat if shot["trim"] > 0]
    if trimmed:
        average = sum(shot["trim"] for shot in trimmed) / len(trimmed)
        print(
            f"字幕裁切: {len(trimmed)}/{len(shots_flat)} 镜底部裁掉字幕带"
            f"（平均 {average * 100:.1f}% 高度，裁完放大铺满）"
        )

    # 镜头时间轴：格内硬切（0），格尾用配置的转场时长；最后一镜让出这段重叠
    shot_points = [change_points[0]]
    shot_transitions = []
    for cell in cells:
        shots = cell["shots"]
        tail = cell_transitions[cell["index"]]
        for position, shot in enumerate(shots):
            last_in_cell = position == len(shots) - 1
            duration = max(0.05, shot["duration"] - tail) if last_in_cell else shot["duration"]
            shot_points.append(shot_points[-1] + duration)
            shot_transitions.append(tail if last_in_cell else 0.0)
    shot_transitions.pop()  # 最后一个接缝之后没有下一镜

    media_items = []
    for shot_index, shot in enumerate(shots_flat):
        media_items.append(
            MediaItem(
                path=destinations[shot_index],
                media_type=MediaType.VIDEO,
                name=f"clip_{shot['clip'].clip_id}",
            )
        )

    cell_first_shot = {}
    shot_index = 0
    for cell in cells:
        cell_first_shot[cell["index"]] = shot_index
        shot_index += len(cell["shots"])

    # 每格打印主选切片详情；本格接续了多个镜头时再列一条链
    for cell in cells:
        index = cell["index"]
        shots = cell["shots"]
        primary, tail_shot = shots[0], shots[-1]
        looped = tail_shot["duration"] > float(tail_shot["clip"].duration) + 1e-6
        _log_chosen_clip(
            index, total, change_points[index], change_points[index + 1],
            {"clip": primary["clip"], "score": primary["score"], "looped": looped},
        )
        if len(shots) > 1:
            chain = " → ".join(f"{shot['clip'].clip_id} {shot['duration']:.1f}s" for shot in shots)
            print(f"      接续 {len(shots)} 镜: {chain}")

    if preview_dir:
        preview_items = [
            PreviewItem(
                index=cell["index"],
                total=total,
                start=change_points[cell["index"]],
                end=change_points[cell["index"] + 1],
                clip_path=destinations[cell_first_shot[cell["index"]]],
                clip_id=cell["shots"][0]["clip"].clip_id,
                score=cell["shots"][0]["score"],
                film=cell["shots"][0]["clip"].video_name
                or os.path.basename(cell["shots"][0]["clip"].video_path),
                content=cell["shots"][0]["clip"].content or "",
                source_duration=cell["shots"][0]["clip"].duration,
                looped=cell["shots"][-1]["duration"]
                > float(cell["shots"][-1]["clip"].duration) + 1e-6,
                description=cell["shots"][0]["clip"].description,
                text=cell["text"],
                tags=cell["shots"][0]["clip"].tags,
                # 接续换镜可能跨影片，逐条列出来，预览页才知道每个片段出自哪部片
                extra_shots=tuple(
                    (
                        shot["clip"].clip_id,
                        shot["clip"].video_name
                        or os.path.basename(shot["clip"].video_path),
                    )
                    for shot in cell["shots"][1:]
                ),
            )
            for cell in cells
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
    return media_items, shot_points, shot_transitions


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


_TRACK_LABELS = {
    "music": "音乐",
    "ambience": "环境声",
    "sfx": "音效",
    "transition": "转场",
}


def _log_audio_plan(plan: AudioPlan) -> None:
    """打印音频层概况：几条轨道、每条几段、启用了哪些混音处理"""
    if plan.is_empty():
        print("音频层: 只有旁白")
        return
    print(f"音频层: 旁白 {len(plan.narration)} 段，项目总长 {plan.duration:.2f}s")
    for track in plan.tracks:
        notes = []
        if track.gain_db:
            notes.append(f"{track.gain_db:+.1f}dB")
        if track.duck_under_narration:
            notes.append("旁白闪避")
        if track.dip_under_transition:
            notes.append("转场断口")
        if track.automation:
            notes.append(f"音量自动化 {len(track.automation)} 点")
        label = _TRACK_LABELS.get(track.role, track.role)
        print(
            f"  轨道 {label}: {len(track.events)} 段"
            + (f"（{'，'.join(notes)}）" if notes else "")
        )
        for event in track.events[:2]:
            print(f"    {event.at:.2f}s {event.label or os.path.basename(event.path)}")
        if len(track.events) > 2:
            print(f"    …共 {len(track.events)} 段")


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
                     preview_dir=None, clip_fit="cover", clip_priority_videos=(),
                     clip_options=None,
                     audio_mode="llm", script_file=None, audio_spec_path=None,
                     audio_llm=None, clip_llm=None, script_only=False,
                     title_options=None, outro_options=None, contact_sheet=False,
                     visual_report=False):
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
        clip_options (dict): media.database 配置（检索口径 / 提示词载荷 / 画面文字过滤 / 抽帧预算）
        audio_mode (str): 编排模式 embedding（向量 + 启发式）| llm（模型读文稿编排），取自 config.yaml 顶层 mode
        script_file (str): 工程文件路径（两种模式都写这里；None = output/script.yaml）
        audio_spec_path (str): 现成的工程文件，给了就直接用它、不再编排
        audio_llm (LLMConfig): 模型接口参数（mode=llm 时必填）
        clip_llm (LLMConfig): 模型接口参数（mode=llm 时才让模型参与选片）
        script_only (bool): 只编排（写到 script_file）就返回，不选片、不渲染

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

    # 切片模式的项目时间轴以旁白全长为基准：--duration 只截成片，不该改写工程里旁白的长度
    # （否则一次 90 秒试跑会把工程存成 90 秒，下次跑全长就只剩 90 秒）
    narration_length = actual_duration if media_type == "database" else audio_duration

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
        switch_points = [point for point in switch_points if 0 < point < narration_length]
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
        switch_points = [point for point in switch_points if 0 < point < narration_length]
        print(
            f"按原文稿切图（段落 {len(paragraphs)} 个，段落字数 > {min_switch_chars}，"
            f"段末停顿 >= {min_pause}秒，间隔 >= {min_interval}秒）"
        )
        print(f"切换时间点: {[round(point, 2) for point in switch_points]}")
    else:
        raise ValueError("switch_mode='paragraph' 需要提供原文稿（script_text）")

    print(f"切换点数量: {len(switch_points)}")

    # ---- 项目时间轴：旁白只是其中一条轨道（media.type=database）----
    # dir 模式没有多轨音频，仍然是「旁白多长、片子多长」；切片模式则把旁白源时间映射到
    # 项目时间轴：旁白可以被摆到任意位置，留白与无人声区间各自成格。
    project = None
    project_total = audio_duration
    # 片头状态：database 分支里填充；其它模式没有片头（画面直接轮播）
    intro_seconds = 0.0
    intro_join = 0.0
    outro_dir = None
    title_item = None
    title_clip_options = None
    intro_dir = None

    if media_type == "database":
        # 模型编排要读字幕把「原文摘句」定位成秒；没有字幕就只能整段留白
        audio_cues = subtitle_cues
        if audio_cues is None:
            audio_cues = (
                load_subtitles(script_srt_path or subtitle_path)
                if (script_srt_path or subtitle_path)
                else []
            )
        project = prepare_project(
            narration_path=audio_path,
            narration_duration=narration_length,
            total_duration=narration_length,
            units=load_audio_units(clip_db),
            cut_points=switch_points,
            spec_path=audio_spec_path,
            mode=audio_mode,
            llm_config=audio_llm,
            script_text=script_text,
            cues=audio_cues,
            out_path=script_file,
            db_path=clip_db,
        )
        # ---- 片头：独立标题卡，独占 intro_seconds ----
        # 先把图渲出来再平移时间轴：渲染失败就不加片头，不能留下「音频后移了、
        # 画面没跟上」的半成品状态。此时还不知道第一镜是哪一段，先用纯色底占位，
        # 选片之后再用真实画面重画一次（见下方 intro 背景补图）。
        card_text = ""
        if title_options and title_options.get("enabled"):
            card_text = str(title_options.get("text") or "").strip()
            card_duration = float(title_options.get("duration") or 0.0)
            if card_text and card_duration > 0:
                # 片尾多留 intro_join 秒静止画面，供与正片做交叉淡化
                intro_join = intro_transition(title_options, card_duration)
                try:
                    intro_dir = tempfile.mkdtemp(prefix="genvideo-intro-")
                    title_clip_options = dict(title_options)
                    title_clip_options["duration"] = card_duration
                    title_clip_options["fade_out"] = intro_join
                    title_clip_options.pop("background_image", None)
                    card_path = render_title_clip(
                        card_text,
                        stage_size,
                        title_clip_options,
                        os.path.join(intro_dir, "title.mp4"),
                        fps=fps,
                    )
                except Exception as error:  # noqa: BLE001 - 片头失败不该阻断出片
                    card_path = None
                    print(f"警告: 片头标题卡生成失败（{error}），本次不显示片头")
                if card_path:
                    title_item = MediaItem(
                        path=card_path, media_type=MediaType.VIDEO, name="片头标题"
                    )
                    intro_seconds = card_duration
                    project.with_intro(intro_seconds)
                    print(f"片头 {intro_seconds:.2f}s（标题：{card_text}）")

        project_total = project.resolved_duration()
        if duration_limit is not None:
            # --duration 只截到正文长度：片头是额外加的一段，不该吃掉它
            project_total = min(project_total - intro_seconds, duration_limit) + intro_seconds
        switch_points = project_cells(project, switch_points, project_total)
        print(
            f"项目时间轴: 总长 {project_total:.2f}s（旁白 {narration_length:.2f}s）"
        )
        gaps = project.narration_gaps(project_total)
        if gaps:
            print("无人声区间: " + "、".join(f"{start:.2f}-{end:.2f}s" for start, end in gaps))
        print(f"切换时间点（项目时间轴）: {[round(point, 2) for point in switch_points]}")
        if script_only:
            print("只编排: 停止在编排产物，跳过选片与渲染")
            return

    change_points = [0.0] + switch_points + [project_total]

    # ---- 背景来源：semantic-video 切片（每格由一个或多个镜头接续覆盖）----
    # render_points / render_transitions 是喂给渲染层的时间轴：默认与格子一致，
    # 切片段接续换镜后变成镜头级（格内硬切、格间转场）
    render_points = change_points
    render_transitions = None
    audio_plan = None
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
        # 字幕跟着旁白挪到项目时间轴（旁白整段在 0 时就是原样，不会变）
        subtitle_cues = shift_cues(project, subtitle_cues, project_total)
        _t_clip = time.time()
        # 片头那一格已经被标题卡占用：正文从 intro 之后开始选片
        body_points = change_points[1:] if title_item else change_points
        body_items, body_points_out, body_transitions = _build_clip_media_items(
            body_points,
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
            llm_config=clip_llm,
            script_text=script_text,
            clip_options=clip_options,
            contact_sheet=contact_sheet,
            visual_report=visual_report,
        )
        # 片头底色：从正文第一镜抽一帧压暗做底，避免开场是纯黑屏
        if title_item and (title_options or {}).get("background_mode") != "color":
            # 取正文第一镜的**首帧**：片头收到清晰后与它几乎一致，
            # 交叉淡化时只有标题在淡出，画面不跳
            frame = grab_frame(body_items[0].path, at=0.0) if body_items else None
            if frame is not None:
                options = dict(title_clip_options)
                options["background_image"] = frame
                render_title_clip(card_text, stage_size, options, title_item.path, fps=fps)

        if title_item:
            # 片头 → 正文用交叉淡化（xfade）衔接：标题画面渐隐、第一镜渐显，
            # 不会「硬切」一下跳过去。超过片头 60% 就没法看清标题了，所以截断。
            body_joins = list(body_transitions or [])
            if len(body_joins) < len(body_points_out) - 1:
                body_joins += [0.0] * (len(body_points_out) - 1 - len(body_joins))
            # render_points 与 media_items 必须同时前置，否则第一格会错位
            media_items = [title_item] + list(body_items)
            render_points = [0.0] + list(body_points_out)
            render_transitions = [intro_join] + body_joins
            if intro_join > 0:
                print(f"片头过渡: {intro_join:.2f}s 交叉淡化")
        else:
            media_items = body_items
            render_points = body_points_out
            render_transitions = body_transitions

        # ---- 片尾：从最后一镜的末帧出发，失焦 + 压暗 + 标题渐现（与片头的对焦对称）----
        # 不放在 ffmpeg 滤镜里做：ffmpeg 的 gblur 不接受时间变量，做不出连续对焦。
        outro_fade = float((outro_options or {}).get("fade") or 0.0)
        if outro_fade > 0 and media_items:
            last_frame = grab_last_frame(media_items[-1].path)
            if last_frame is not None:
                # 片尾标题与片头同一份文案/字体；title.enabled=false 时只失焦压暗、不出标题
                outro_title = dict(title_options or {})
                if not outro_title.get("enabled"):
                    outro_title["text"] = ""
                try:
                    outro_dir = tempfile.mkdtemp(prefix="genvideo-outro-")
                    outro_path = render_outro_clip(
                        stage_size,
                        {
                            "duration": outro_fade,
                            "background_image": last_frame,
                            "background_blur": float(
                                outro_title.get("background_blur") or 0.0
                            ),
                            "background_dim": float(
                                outro_title.get("background_dim") or 0.0
                            ),
                            "title": outro_title,
                        },
                        os.path.join(outro_dir, "outro.mp4"),
                        fps=fps,
                    )
                except Exception as error:  # noqa: BLE001 - 片尾失败不该阻断出片
                    outro_path = None
                    print(f"警告: 片尾渲染失败（{error}），本次不做失焦收尾")
                if outro_path:
                    media_items = list(media_items) + [
                        MediaItem(path=outro_path, media_type=MediaType.VIDEO, name="片尾")
                    ]
                    render_points = list(render_points) + [render_points[-1] + outro_fade]
                    render_transitions = list(render_transitions or []) + [0.0]
                    outro_options = dict(outro_options or {})
                    outro_options["extra"] = outro_fade
                    print(f"片尾: {outro_fade:.1f}s 失焦 + 压暗 + 标题渐现")

        print(f"[计时] 切片截取: {time.time() - _t_clip:.1f}s")

        # 音频层：多轨工程编译成混音计划（旁白 / 音乐 / 环境声 / 音效 / 转场）
        audio_plan = compile_project(project, duration=project_total)
        _log_audio_plan(audio_plan)

        if preview_dir:
            print("预览模式: 只输出选片预览，不渲染成片")
            return

    n_media = len(media_items)
    controller = SlideshowController(media_items, render_points)
    if media_type != "database":
        print("轮播切换顺序:")
        for i in range(len(render_points) - 1):
            media_item = media_items[i % n_media]
            start = render_points[i]
            end = render_points[i + 1]
            print(f"媒体: {media_item.name} ({media_item.media_type.value}) | 时间区间: {start:.2f} - {end:.2f}")
    if n_media == 0:
        raise FileNotFoundError("未提供任何媒体文件，无法生成轮播视频。请在 `media` 目录添加图片或视频。")
    if n_media < len(render_points) - 1:
        print(f"媒体数量 ({n_media}) 少于切换点数量 ({len(render_points)-1})，将循环使用媒体以覆盖所有切换点。")

    # ---- ffmpeg 滤镜链后端：缩放/字幕/转场全部下推到 ffmpeg ----
    if backend == "ffmpeg":
        if media_type != "database" and any(item.media_type == MediaType.VIDEO for item in media_items):
            raise ValueError(
                "ffmpeg 后端只支持图片轮播；本地素材含视频时请用 backend: frame。"
            )
        _t_render = time.time()
        render_slideshow_ffmpeg(
            media_items=media_items,
            change_points=render_points,
            audio_path=audio_path,
            output_path=output_path,
            stage_size=stage_size,
            fps=fps,
            transition_duration=transition_duration,
            segment_transitions=render_transitions,
            audio_plan=audio_plan,
            subtitle_path=subtitle_path,
            subtitle_cues=subtitle_cues,
            subtitle_options=subtitle_options,
            encoder=encoder,
            preset=preset,
            bitrate=bitrate,
            layout_name=layout_name,
            layout_options=layout_options,
            outro=outro_options,
        )
        if outro_options and outro_options.get("extra"):
            print(
                f"片尾: {outro_options['audio_fade']:.1f}s 音频淡出"
                "（音乐/环境声，旁白不受影响）"
            )
        print(f"[计时] 渲染: {time.time() - _t_render:.1f}s")
        print(f"视频生成成功: {output_path}")
        for temp_dir in (intro_dir, outro_dir):
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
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


def _parse_bool(value):
    """命令行布尔值：true/false、1/0、yes/no、on/off"""
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"需要布尔值 true/false，收到 `{value}`")


def _extract_overrides(argv):
    """
    先摘出 ``--set``，返回 ``(覆盖字典, 剩余参数)``。

    `--set` 改的是**其它参数的默认值**，所以必须比主解析器先跑：先用一个只认
    `--set` 的解析器拆一次 argv，剩下的原样交给主解析器（顺序不变）。
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--set", dest="items", action="append", default=[])
    known, rest = probe.parse_known_args(raw)
    if not known.items:
        return {}, raw
    try:
        return parse_overrides(known.items), rest
    except ValueError as exc:
        print(f"错误: {exc}")
        raise SystemExit(1)


def main(argv=None):
    """CLI 入口：解析参数并生成视频（供 ``genvideo`` 命令与 ``python -m genvideo`` 调用）。"""
    # config.yaml 提供默认值；命令行参数可覆盖（优先级：命令行 > --set > config.yaml > 内置默认）
    try:
        CFG = load_config()
    except RuntimeError as exc:
        print(f"错误: {exc}")
        raise SystemExit(1)

    # --set 要先于其它参数解析：它改的是「其它参数的默认值」。
    # 先用一个只认 --set 的解析器把 argv 拆一次，剩下的再交给主解析器。
    overrides, argv = _extract_overrides(argv)
    if overrides:
        try:
            CFG = merge_config(CFG, overrides)
        except Exception as exc:  # noqa: BLE001 - 覆盖值不合法要给出可读提示
            print(f"错误: --set 覆盖失败（{exc}）")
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
  python generate.py --animation false

  # 覆盖 config.yaml 里的任意配置
  python generate.py --set title.duration=1.2 --set subtitle.size=0.03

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
    parser.add_argument('--set', metavar='KEY=VALUE', action='append', default=[],
                        help='覆盖 config.yaml 的任意配置（多级用点号，可重复）：'
                             '--set title.duration=0.6 --set outro.fade=0.8；'
                             '显式参数（如 --duration）优先于 --set')
    parser.add_argument('--transition', '-t', type=float, default=float(CFG["transition"]),
                        help=f'过渡效果时长（秒） (config.yaml: {CFG["transition"]})')
    parser.add_argument('--animation', dest='animation', type=_parse_bool,
                        metavar='true|false', default=bool(CFG["animation"]),
                        help='为图片启用随机缩放/平移动画（会降低编码速度）'
                             f' (config.yaml: animation = {str(bool(CFG["animation"])).lower()})')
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
    parser.add_argument('--visual-report', dest='visual_report', action='store_true',
                        help='输出画面重复（pHash）与风格离群报告（默认关）')
    parser.add_argument('--contact-sheet', dest='contact_sheet', action='store_true',
                        help='生成选片核对图：全片总览 + 每格候选对比（默认关）')
    parser.add_argument('--preview', action='store_true',
                        help='只做选片与广告过滤，输出预览（output/preview/index.html + clips_preview.mp4），不渲染成片')
    parser.add_argument('--gen-script', dest='gen_script', action='store_true',
                        help='只编排：写出编排脚本后退出，不选片、不渲染'
                             '（配合 --script 使用：先 --gen-script 出文件，改完再 --script 渲染）')
    parser.add_argument('--script', dest='script_path', default=None,
                        help='第二步：直接用一个现成的编排脚本（YAML/JSON）渲染，不再编排'
                             '（配合 --gen-script：先出文件、改完再用它渲染）')
    parser.add_argument('--subtitles', dest='subtitles', default=sub_cfg["path"],
                        help='字幕文件路径 (默认: 自动查找与音频同名的 .srt)')
    parser.add_argument('--subtitles-enabled', dest='subtitles_enabled', type=_parse_bool,
                        metavar='true|false', default=bool(sub_cfg["enabled"]),
                        help='是否叠加字幕（覆盖 config.yaml 的 subtitle.enabled）')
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

    # 编排模式：选片与音频共用 config.yaml 顶层的一个开关
    MODE = str(CFG.get("mode") or "llm").strip().lower()
    if MODE not in MODE_CHOICES:
        print(f"错误: 未知编排模式 `{MODE}`（可用: {', '.join(MODE_CHOICES)}）")
        raise SystemExit(1)

    # 音频工程：模式同 MODE，产物是编排的工程文件
    AUDIO_SPEC_PATH = args.script_path
    SCRIPT_FILE = CFG.get("script") or "output/script.yaml"

    # 只编排：两步流程的第一步（出工程文件，改完再用 --script 渲染）
    if args.gen_script:
        if MEDIA_TYPE != "database":
            print("错误: --gen-script 需要 media.type=database（dir 模式没有编排产物）")
            raise SystemExit(1)
        if args.script_path:
            print(
                "错误: --gen-script 负责编排并写工程文件，--script 负责直接用现成工程渲染，"
                "二者不能同时用"
            )
            raise SystemExit(1)
        if args.preview:
            print("错误: --gen-script 只写工程文件，不与 --preview 同用")
            raise SystemExit(1)

    # 大模型接口（音频编排与选片共用）
    LLM_CFG = {k: v for k, v in (CFG.get("llm") or {}).items() if v is not None}
    AUDIO_LLM_CFG = config_from_dict(LLM_CFG)

    # 视频选片：模式同 MODE
    CLIP_LLM = config_from_dict(LLM_CFG) if MODE == "llm" else None
    print(f"编排: {MODE}（config.yaml: mode）")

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
        font_size=float(args.subtitle_size) if args.subtitle_size else None,
        bottom_ratio=args.subtitle_bottom,
    )

    # 片头标题卡 / 片尾淡出：config.yaml 的 title / outro
    TITLE_OPTIONS = title_options(CFG, AUDIO_PATH)
    OUTRO_OPTIONS = outro_options(CFG)

    # 画面布局组件：config.yaml 的 layout 选择，命令行可覆盖
    LAYOUT_NAME = args.layout or CFG.get("layout", "fullscreen")
    if get_layout(LAYOUT_NAME) is None:
        print(f"错误: 未知布局 `{LAYOUT_NAME}`（可用: {', '.join(list_layouts())}）")
        raise SystemExit(1)
    LAYOUT_OPTIONS = dict(CFG.get("layouts", {}).get(LAYOUT_NAME, {}) or {})
    # 全片统一标题：布局自己的 title 缺省时补上默认值（标题卡也用它），
    # 所以只有 `title.text` 一处需要维护。
    if not LAYOUT_OPTIONS.get("title"):
        LAYOUT_OPTIONS["title"] = resolve_title(CFG, AUDIO_PATH)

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
        audio_desc = f"直接用 {AUDIO_SPEC_PATH}" if AUDIO_SPEC_PATH else MODE
        print(f"  编排: {audio_desc} → {SCRIPT_FILE}")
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
        title_options=TITLE_OPTIONS,
        outro_options=OUTRO_OPTIONS,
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
        clip_options=DATABASE_CFG,
        audio_mode=MODE,
        script_file=SCRIPT_FILE,
        audio_spec_path=AUDIO_SPEC_PATH,
        audio_llm=AUDIO_LLM_CFG,
        clip_llm=CLIP_LLM,
        contact_sheet=args.contact_sheet,
        visual_report=args.visual_report,
        script_only=args.gen_script,
        **SWITCH_OPTIONS,
    )

    end_time = time.time()
    elapsed_time = end_time - start_time
    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60

    print("=" * 60)
    if args.gen_script:
        print("✓ 编排脚本已生成")
        print(f"  总耗时: {minutes} 分 {seconds:.2f} 秒")
        print(f"  工程文件: {SCRIPT_FILE}")
        print(f"  下一步: python -m genvideo --script {SCRIPT_FILE}")
    elif PREVIEW_DIR:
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
