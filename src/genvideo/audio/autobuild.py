"""
按 CLAP 向量编排音频工程（``audio.mode=embedding``）。

和 LLM 模式（``audio.script``）的分工一样，只是「谁来选素材」不同：

    - 文稿段落 → 时间点：``script.paragraph_beats``（段落首句在字幕里对回秒数）
    - 选素材：段落文本向量 与 素材音频向量 点积（同一 CLAP 空间，见 ``audio.embed``）
    - 落盘：还是 ``audio/spec.py`` 的工程文件，改完 ``--script`` 直接用

三层声音的处理（和 LLM 模式的「克制」原则对齐）：

    music     整篇一条主调，循环铺满。CLAP 分数在相邻段落之间的区分度只有几分，
              逐段换曲基本是噪声，所以用「整篇段落向量的平均」选一条
    ambience  只在对得最上的那一段铺一次（环境声是「这是哪里」，一个场景一段）
    sfx       只点全片最对得上的前几处，落在段首，一次性播放不循环
    hold      按时间均匀插留白（约每 120s 一处 5s）：旁白切段后移、成片变长；
              压在环境声场景上就让环境声独占，其余让音乐铺底
    transition 按画面切点挂最短的转场素材（LLM 模式目前没有这一轨）

为什么不用绝对阈值：CLAP 的余弦值随候选池大小整体抬升（实测 sfx 池 26 条时
最低分也有 0.36，ambience 池 2 条时中位 0.28），任何固定阈值都会在某个池上失效。
所以这里只用「同一个池内的相对排名 + 配额」，配额对齐 LLM 模式的覆盖比例
（音乐铺底、环境声 1~2 个场景、音效全片 2~4 处）。

响度：音乐 / 环境声按素材自身响度归一到目标值；音效固定增益。
循环：沿用 ``script.loop_window`` —— 素材自带淡入淡出会被裁掉，内部静音多的不循环。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from genvideo.audio.embed import AudioVectors, TextVectors, check_same_space, unit_scores
from genvideo.audio.model import (
    AudioClip,
    AudioProject,
    ROLE_AMBIENCE,
    ROLE_MUSIC,
    ROLE_NARRATION,
    ROLE_SFX,
    ROLE_TRANSITION,
)
from genvideo.audio.script import (
    FALLBACK_LOUDNESS_DB,
    HOLD_DEFAULT_SECONDS,
    apply_holds,
    loop_window,
    pick_transition_sfx,
    shift_point,
    split_narration,
)
from genvideo.utils.clip_utils import AudioUnit

# 各轨道的目标电平（dBFS）：旁白实测 -14.7，音乐 -28（低 13dB）、环境声 -24、音效 -20、转场 -22
MUSIC_TARGET_LOUDNESS_DB = -28.0
AMBIENCE_TARGET_LOUDNESS_DB = -24.0
SFX_TARGET_LOUDNESS_DB = -20.0
TRANSITION_TARGET_LOUDNESS_DB = -22.0

MUSIC_FADE = (1.5, 2.0)
AMBIENCE_FADE = (2.5, 3.0)
SFX_FADE_OUT = 0.2

# 配额（不是阈值）：CLAP 绝对分随候选池大小漂移，只能用池内排名 + 数量上限
AMBIENCE_SCENES = 1      # 环境声铺几个场景
SFX_HITS = 3             # 音效全片点几处（LLM 提示词里的建议范围 2~4）
SFX_MIN_GAP = 10.0       # 两处音效至少隔开这么多秒，否则连着响就成了噪音

# 留白：embedding 模式没有模型判断，按时间均匀插（llm 模式由模型给 seconds/solo）
HOLD_EVERY_SECONDS = 120.0   # 大约每两分钟在段落边界停一拍
HOLD_SECONDS = HOLD_DEFAULT_SECONDS

# 段落文本送进 CLAP 的长度上限（CLAP 文本塔有 token 上限，长段取开头足够定性）
MAX_QUERY_CHARS = 300

# 素材标签命中段落文本时的加分：CLAP 只看整体氛围，标签能补上「具体是什么声音」
# （段落里写了「雨」，标签有「雨声」的素材就该往前排）。余弦相似度在同池内通常
# 只差 0.02~0.05，每个命中项给 0.05 就足以改变排序；最多算 3 个，避免长标签的
# 素材把向量判断彻底压掉。
TAG_BONUS = 0.05
TAG_BONUS_MAX_HITS = 3


def _pool(units: Sequence[AudioUnit], role: str, loop_only: bool) -> List[AudioUnit]:
    """按角色取候选池；音乐与环境声只留「能循环」的（段落通常比素材长）"""
    return [unit for unit in units if unit.role == role and (not loop_only or loop_window(unit))]


def _tag_names(unit: AudioUnit) -> Tuple[str, ...]:
    """素材的可信标签名（没有详情时退回 tags）"""
    details = getattr(unit, "tag_details", ()) or ()
    names = tuple(tag.name for tag in details if tag.reliable)
    return names or tuple(getattr(unit, "tags", ()) or ())


def _tag_hits(unit: AudioUnit, text: Optional[str]) -> int:
    """
    段落文本里出现了几个该素材的标签。

    先看完整包含（``雨声`` + ``雨声很大``）；中文段落很少写好标签原词，退一步看
    首尾字（``雨声`` 在「雨打屋檐的声音」里：雨 ✓ 声 ✓）。两个字的标签用这条足够，
    又不至于像单字匹配那样「人声」到处命中。
    """
    if not text:
        return 0
    hits = 0
    for name in _tag_names(unit):
        if not name:
            continue
        if name in text:
            hits += 1
        elif len(name) >= 2 and name[0] in text and name[-1] in text:
            hits += 1
        if hits >= TAG_BONUS_MAX_HITS:
            break
    return hits


def _best_match(
    pool: Sequence[AudioUnit], audio: AudioVectors, query, query_text: Optional[str] = None
) -> Tuple[Optional[AudioUnit], float]:
    """
    池内取 top-1，返回 ``(素材, 分数)``；池里没有任何向量时返回 ``(None, 0)``。

    给了 ``query_text`` 时叠加标签命中加分：向量判断的是「氛围像不像」，标签补的是
    「具体是什么声音」，段落里写了「雨」而素材标签有「雨声」，排序就该靠前。
    """
    by_id = {unit.unit_id: unit for unit in pool if unit.unit_id is not None}
    ids = list(by_id)
    hit_ids, scores = unit_scores(audio, query, ids)
    if not hit_ids:
        return None, 0.0

    def rank(index: int) -> float:
        unit = by_id[hit_ids[index]]
        return float(scores[index]) + TAG_BONUS * _tag_hits(unit, query_text)

    best = max(range(len(hit_ids)), key=rank)
    return by_id[hit_ids[best]], rank(best)


def _best_each(
    pool: Sequence[AudioUnit],
    audio: AudioVectors,
    queries,
    query_texts: Optional[Sequence[str]] = None,
) -> List[Tuple[Optional[AudioUnit], float]]:
    """逐段取 top-1（只用于排名，不下判断）；``query_texts`` 与 ``queries`` 等长"""
    texts = list(query_texts or [])
    return [
        _best_match(
            pool,
            audio,
            query,
            texts[index] if index < len(texts) else None,
        )
        for index, query in enumerate(queries)
    ]


def _top_beats(
    ranked: Sequence[Tuple[Optional[AudioUnit], float]],
    count: int,
    beats: Optional[Sequence[Dict]] = None,
    min_gap: float = 0.0,
) -> List[Tuple[int, float]]:
    """
    按分数取前 ``count`` 段：``[(段号, 分数), ...]``。

    段里没有可用素材的跳过；给了 ``min_gap`` 时两处之间至少隔这么多秒
    （音效连着响两下就成了噪音，不是标点）。
    """
    order = sorted(range(len(ranked)), key=lambda index: ranked[index][1], reverse=True)
    picked: List[int] = []
    for index in order:
        if ranked[index][0] is None:
            continue
        if beats is not None and min_gap > 0:
            start = _beat_start(beats[index])
            if any(
                abs(start - _beat_start(beats[other])) < min_gap for other in picked
            ):
                continue
        picked.append(index)
        if len(picked) >= count:
            break
    return [(index, ranked[index][1]) for index in picked]


def _beat_start(beat: Dict) -> float:
    """节拍在项目时间轴上的起点（未重排的节拍没有 timeline_start）"""
    return float(beat.get("timeline_start", beat["start"]))


def _plan_holds(beats: Sequence[Dict], scene_index: Optional[int]) -> List[Dict]:
    """
    embedding 模式的留白配额：大约每 ``HOLD_EVERY_SECONDS`` 秒，在段落边界停一拍。

    没有模型来判断内容，所以只按时间均匀铺；片尾不留（末段后面还要收画面）。
    独占的那一路：正好压在环境声场景上就让环境声独占，其余让音乐铺底。
    """
    planned: List[Dict] = []
    next_at = HOLD_EVERY_SECONDS
    last = len(beats) - 1
    for index, beat in enumerate(beats):
        item = dict(beat)
        if index == last or float(beat["end"]) < next_at:
            planned.append(item)
            continue
        item["hold"] = {
            "seconds": HOLD_SECONDS,
            "solo": ROLE_AMBIENCE if index == scene_index else ROLE_MUSIC,
            "why": "按时间均匀留白",
        }
        planned.append(item)
        next_at = float(beat["end"]) + HOLD_EVERY_SECONDS
    return planned


def _music_pieces(holds: Sequence[Dict], total: float) -> List[Tuple[float, float]]:
    """
    音乐要铺的区间：被别的声部独占的留白处断开。

    「停一拍」得靠音乐真的断了——只在留白里把音乐压小，听感还是垫着的。
    """
    pieces: List[Tuple[float, float]] = []
    cursor = 0.0
    for hold in holds:
        if hold["solo"] == ROLE_MUSIC:
            continue
        start, end = float(hold["start"]), float(hold["end"])
        if start - cursor > 0.05:
            pieces.append((cursor, start))
        cursor = max(cursor, end)
    if total - cursor > 0.05:
        pieces.append((cursor, total))
    return pieces


def _mean_query(queries):
    """段落向量的平均（再归一化）——「整篇文稿的重心」，给音乐选主调用"""
    total = queries.sum(axis=0)
    norm = float((total * total).sum() ** 0.5)
    return total / norm if norm > 0 else total


def _normalized_gain(unit: AudioUnit, target_db: float) -> float:
    """按素材响度归一到目标响度（没量到响度时按兜底值算，不留 0dB 满音量）"""
    loudness = unit.loudness_db
    if loudness is None:
        loudness = FALLBACK_LOUDNESS_DB
    return float(target_db) - float(loudness)


def _clap_selection(audio_vectors: AudioVectors, score: float, reason: str) -> Dict:
    """CLAP 模式的结构化选材依据：method + 相似度 + 向量模型版本"""
    item: Dict = {"method": "clap", "reason": reason, "score": round(float(score), 4)}
    if audio_vectors.model:
        item["model"] = audio_vectors.model
    return item


def _loop_clip(
    unit: AudioUnit,
    start: float,
    end: float,
    total: float,
    gain_db: float,
    fade: Tuple[float, float],
    warnings: List[str],
    role: str,
    selection: Optional[Dict] = None,
) -> AudioClip:
    """一段音乐 / 环境声 → 剪辑：素材不够长就循环，不适合循环就只播本身、后面留白"""
    length = min(end - start, float(total) - start)
    length = max(length, 0.05)
    loop = length > unit.duration + 1e-3
    source_start, source_length = unit.start, None
    if loop:
        window = loop_window(unit)
        if window is None:
            warnings.append(
                f"{role}「{unit.name}」只有 {unit.duration:.1f}s 且不适合循环，"
                f"{start:.1f}s 这一段只播素材本身，后面留白"
            )
            length = min(length, unit.duration)
            loop = False
        else:
            source_start, source_length = window

    fade_in, fade_out = fade
    return AudioClip(
        path=unit.path,
        duration=length,
        timeline_start=start,
        source_start=source_start,
        source_length=source_length,
        gain_db=gain_db,
        fade_in=min(fade_in, length / 2),
        fade_out=min(fade_out, length / 2),
        loop=loop,
        label=unit.name,
        asset_id=unit.asset_id,
        unit_id=unit.unit_id,
        selection=selection,
    )


def build_embedding_project(
    units: Sequence[AudioUnit],
    beats: Sequence[Dict],
    audio_vectors: AudioVectors,
    text_vectors: TextVectors,
    narration_clips: Sequence[AudioClip] = (),
    total_duration: float = 0.0,
    cut_points: Sequence[float] = (),
    name: str = "auto",
) -> Tuple[AudioProject, List[str]]:
    """
    文稿段落 + 向量 → 多轨工程。

    参数:
        units: 素材库里的音频素材（``load_audio_units``）
        beats: 已定位的段落节拍（``cue.paragraph_beats``），每项含 start/end
        audio_vectors: 音频向量池（``embed.export_audio_vectors``）
        text_vectors: 与 beats 等长的段落文本向量（``embed.encode_texts``）
        narration_clips: 旁白剪辑（至少一条）
        total_duration: 项目总时长（秒）
        cut_points: 画面切点（挂转场音效用）
        name: 工程名

    返回:
        (AudioProject, 告警列表)
    """
    warnings: List[str] = []
    total = float(total_duration) if total_duration > 0 else 0.0
    if not beats:
        project = AudioProject(name=name, duration=total if total > 0 else None)
        project.ensure_track(ROLE_NARRATION).clips.extend(narration_clips)
        warnings.append("文稿没有定位到任何段落，只保留旁白")
        return project, warnings
    if len(text_vectors) != len(beats):
        raise ValueError(
            f"文本向量条数（{len(text_vectors)}）与段落数（{len(beats)}）不一致"
        )
    check_same_space(text_vectors, audio_vectors)

    queries = text_vectors.vectors

    music = _pool(units, ROLE_MUSIC, loop_only=True)
    music_unit, music_score = (None, 0.0)
    if music:
        music_unit, music_score = _best_match(
            music,
            audio_vectors,
            _mean_query(queries),
            "".join(str(beat.get("text") or "") for beat in beats),
        )

    ambience = _pool(units, ROLE_AMBIENCE, loop_only=True)
    ranked_ambience = (
        _best_each(
            ambience,
            audio_vectors,
            queries,
            [str(beat.get("text") or "") for beat in beats],
        )
        if ambience
        else []
    )
    scenes = _top_beats(ranked_ambience, AMBIENCE_SCENES) if ranked_ambience else []

    # 留白：没有模型判断，按时间均匀插在段落边界上；独占的那一路跟着场景走
    scene_index = scenes[0][0] if scenes else None
    planned = _plan_holds(beats, scene_index)
    placed, holds, total_out = apply_holds(planned, total, warnings)
    if holds:
        inserted = total_out - total
        detail = "、".join(
            f"{hold['start']:.1f}s+{hold['seconds']:.1f}s（{hold['solo']}）"
            for hold in holds
        )
        print(f"音频编排: 留白 {len(holds)} 处共 {inserted:.1f}s：{detail}")
        print(f"音频编排: 总长 {total_out:.2f}s（旁白 {total:.2f}s + 留白 {inserted:.2f}s）")

    project = AudioProject(name=name, duration=total_out if total_out > 0 else None)
    project.ensure_track(ROLE_NARRATION).clips.extend(
        split_narration(narration_clips, total, holds, warnings)
    )

    if music_unit is None:
        warnings.append(
            "音乐池里的素材都没有向量，音乐轨留空"
            if music
            else "素材库里没有可循环的音乐，音乐轨留空"
        )
    else:
        print(f"音频编排: 音乐「{music_unit.name}」（整篇相似度 {music_score:.3f}）")
        track = project.ensure_track(ROLE_MUSIC)
        for start, end in _music_pieces(holds, total_out):
            track.clips.append(
                _loop_clip(
                    music_unit, start, end, total_out,
                    _normalized_gain(music_unit, MUSIC_TARGET_LOUDNESS_DB),
                    MUSIC_FADE, warnings, "音乐",
                    _clap_selection(audio_vectors, music_score, "整篇段落向量的平均"),
                )
            )

    if scenes:
        track = project.ensure_track(ROLE_AMBIENCE)
        for index, score in scenes:
            unit, _ = ranked_ambience[index]
            beat = placed[index]
            start = float(beat["timeline_start"])
            end = float(beat["timeline_end"])
            hold = beat.get("hold")
            if hold and hold["solo"] == ROLE_AMBIENCE:
                end = float(hold["end"])  # 这一段留白由它独占
            print(
                f"音频编排: 环境声「{unit.name}」@ {start:.1f}s"
                f"（相似度 {score:.3f}）"
            )
            track.clips.append(
                _loop_clip(
                    unit, start, end, total_out,
                    _normalized_gain(unit, AMBIENCE_TARGET_LOUDNESS_DB),
                    AMBIENCE_FADE, warnings, "环境声",
                    _clap_selection(audio_vectors, score, "CLAP 相似度最高的场景"),
                )
            )

    sfx_units = _pool(units, ROLE_SFX, loop_only=False)
    if sfx_units:
        ranked = _best_each(
            sfx_units,
            audio_vectors,
            queries,
            [str(beat.get("text") or "") for beat in beats],
        )
        clips: List[AudioClip] = []
        for index, score in _top_beats(
            ranked, SFX_HITS, beats=placed, min_gap=SFX_MIN_GAP
        ):
            unit, _ = ranked[index]
            beat = placed[index]
            start = float(beat["timeline_start"])
            length = min(unit.duration, float(beat["timeline_end"]) - start, total_out - start)
            if length <= 0.05:
                continue
            print(
                f"音频编排: 音效「{unit.name}」@ {start:.1f}s"
                f"（相似度 {score:.3f}）"
            )
            clips.append(
                AudioClip(
                    path=unit.path,
                    duration=length,
                    timeline_start=start,
                    source_start=unit.start,
                    gain_db=_normalized_gain(unit, SFX_TARGET_LOUDNESS_DB),
                    fade_out=min(SFX_FADE_OUT, length / 2),
                    loop=False,
                    label=unit.name,
                    asset_id=unit.asset_id,
                    unit_id=unit.unit_id,
                    selection=_clap_selection(audio_vectors, score, "CLAP 相似度最高的几处"),
                )
            )
        if clips:
            project.ensure_track(ROLE_SFX).clips.extend(
                sorted(clips, key=lambda clip: clip.timeline_start)
            )

    transition = pick_transition_sfx(units)
    if transition is not None and total_out > 0:
        clips = []
        for point in cut_points:
            # 切点是旁白源时间；留白之后的画面整体后移，这里跟着映射
            point = shift_point(float(point), holds)
            if point <= 0 or point >= total_out:
                continue
            start = point - transition.duration
            if start < 0:
                continue
            clips.append(
                AudioClip(
                    path=transition.path,
                    duration=transition.duration,
                    timeline_start=start,
                    source_start=transition.start,
                    gain_db=_normalized_gain(transition, TRANSITION_TARGET_LOUDNESS_DB),
                    selection={
                        "method": "rule",
                        "reason": "画面切点上挂一条中性风声",
                    },
                    label=transition.name,
                    asset_id=transition.asset_id,
                    unit_id=transition.unit_id,
                )
            )
        if clips:
            project.ensure_track(ROLE_TRANSITION).clips.extend(clips)

    return project, warnings


__all__ = [
    "AMBIENCE_FADE",
    "AMBIENCE_SCENES",
    "AMBIENCE_TARGET_LOUDNESS_DB",
    "MAX_QUERY_CHARS",
    "MUSIC_FADE",
    "MUSIC_TARGET_LOUDNESS_DB",
    "SFX_TARGET_LOUDNESS_DB",
    "TRANSITION_TARGET_LOUDNESS_DB",
    "SFX_HITS",
    "SFX_MIN_GAP",
    "build_embedding_project",
    "pick_transition_sfx",
]
