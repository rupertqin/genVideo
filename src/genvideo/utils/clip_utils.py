"""
semantic-video 切片背景

把 semantic-video 的 SQLite 当只读数据库使用（assets / units / tags 等表）：
    - load_clips: 查询视频切片（源视频路径 / 起止时间 / 语义描述 / 镜头与内容事实 / 标签）
    - load_audio_units: 查询音效素材（BGM / 音效，含响度、时长）
    - retrieval_text: 描述四段 + 库内事实 + 标签拼成的检索文本（v2 向量口径）
    - segment_texts: 按切换点切出的「格子」收集落在该格内的字幕文字
    - match_clips: 格子文字与切片描述做向量相似度打分，取 top-1
    - cut_clip: 按切片起止时间从源视频截取并转码成背景片段（带缓存）

本模块只读数据库、不写对方数据；数据不满足约定（描述为空、时间无效、
源文件缺失）时只统计并跳过，同时打印汇总，由使用者去推动对方修数据。
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from genvideo.render.encoder import build_ffmpeg_encode_args, resolve_encoder
from genvideo.utils.fit_utils import fit_filter
from genvideo.utils.subtitle_utils import SubtitleCue

# 需要的最小表集合（其余表用于补标签，缺失不影响主流程）
REQUIRED_TABLES = ("assets", "units")

EMBEDDING_CACHE_NAME = "embeddings.npz"

# 切片向量的两种文本口径（也是 cache 文件名的一部分，见 embedding_cache_path）
#   description_tags = 描述四段 + 镜头/内容事实 + 各维度标签（默认）
#   description      = 只用描述原文（具体动作/物件更锐利，也用于对照旧口径）
CLIP_TEXT_FULL = "description_tags"
CLIP_TEXT_DESCRIPTION = "description"
CLIP_TEXT_MODES = (CLIP_TEXT_FULL, CLIP_TEXT_DESCRIPTION)
CLIP_TEXT_LABELS = {
    CLIP_TEXT_FULL: "描述+事实+标签",
    CLIP_TEXT_DESCRIPTION: "仅描述",
}

# 完整口径的缓存文件名保留历史命名（embeddings_v2.npz）：改名会让已有 4000+ 条向量
# 全部失效、重新编码一遍，而它只是本地缓存布局，不影响配置语义。
EMBEDDING_CACHE_V2_NAME = "embeddings_v2.npz"

# 检索默认参数：与 config.yaml 的 media.database.retrieval 同源
DEFAULT_RETRIEVAL: Dict[str, Any] = {
    # 切片向量用哪段文本编码（见上面的 CLIP_TEXT_MODES）
    "clip_text": CLIP_TEXT_FULL,
    # 每格从 FTS 词汇索引取多少条候选（0 = 关闭词汇召回）
    "fts_recall": 30,
    # RRF 衰减常数：越大名次之间差距越小
    "rrf_k": 60,
    # FTS 第一名最多能加多少分（与时长惩罚上限 0.1 同量级）
    "fts_weight": 0.08,
}

# 切片段缓存版本：编码参数/文件名规则变化时递增，避免复用旧片导致新参数不生效
CLIP_CACHE_VERSION = "v4"

# 「只有标签没有描述」的占位描述：这类切片没有可用语义，向量只是「无」的含义，
# 却会跟任意格子凑出中等相似度（片尾字幕这类反倒容易命中），必须当描述为空处理
PLACEHOLDER_DESCRIPTIONS = {"无", "none", "n/a", "null"}

# 结构化描述（场景/人物/动作/叙事）的字段名，用于识别「四个字段全为无」的空壳单元
STRUCTURED_LABELS = ("场景", "人物", "动作", "叙事")

# 库内视频语义事实的中文写法。这些值由 semantic-video 的 CV 规则推导（不是模型幻觉），
# 拼进检索文本后，「镜头怎么动 / 节奏快慢 / 画面有没有字」也能参与匹配，
# 而不是只靠一句语义描述去猜。
CONTENT_LABELS = {
    "b_roll": "空镜/叙事画面",
    "text_overlay": "画面含文字或字幕",
    "title_card": "文字标题卡",
    "talking_head": "人物口播",
}
SHOT_LABELS = {
    "static": "固定镜头",
    "smooth": "平稳运镜",
    "dynamic": "动态镜头",
}
PACE_LABELS = {
    "fast_cut": "快切",
    "normal": "常速",
    "slow": "慢节奏",
    "long_take": "长镜头",
}
SOURCE_AUDIO_LABELS = {
    "silence": "静音",
    "speech": "带人声",
    "music": "带音乐",
    "mixed": "人声与音乐混杂",
    "no_audio": "无音轨",
}

# 视频侧参与检索与提示的标签维度（顺序即展示顺序）
VIDEO_TAG_DIMENSIONS: Tuple[str, ...] = (
    "景别", "运镜", "光线", "色调", "字幕", "内容", "动态", "情绪",
)

# 四段式描述的字段分隔（「场景：」「人物:」都认）
_DESCRIPTION_FIELD_RE = re.compile(r"(场景|人物|动作|叙事)\s*[：:]")


def _is_placeholder_description(description: str) -> bool:
    """描述为空 / 「无」/ 结构化字段全为「无」的单元，等同于没有语义"""
    text = (description or "").strip()
    if not text or text.lower() in PLACEHOLDER_DESCRIPTIONS:
        return True
    stripped = text
    for label in STRUCTURED_LABELS:
        stripped = stripped.replace(f"{label}：", "")
    stripped = re.sub(r"[\s,，、。；;：:]+", "", stripped)
    return not stripped.replace("无", "")


@dataclass
class ClipInfo:
    """semantic-video 的一个视频切片"""

    clip_id: str
    video_path: str
    start: float
    end: float
    duration: float
    description: str
    content: Optional[str] = None
    tags: Tuple[str, ...] = ()
    video_name: str = ""
    video_id: int = 0
    video_width: int = 0
    video_height: int = 0
    # 库内语义事实（semantic-video 由运动量 / 文字占比 / 音频占比等规则推导，
    # 可直接当硬事实用；老库缺这些列时留空，不影响主流程）
    unit_id: int = 0
    shot_type: str = ""            # static | smooth | dynamic
    pace: str = ""                 # fast_cut | normal | slow | long_take
    source_audio: str = ""         # silence | speech | music | mixed | no_audio（源片自带的声音）
    suggested_use: str = ""        # 库给剪辑师的使用建议文案
    text_score: Optional[float] = None       # 整幅画面的文字占比
    lower_text_score: Optional[float] = None  # 底部文字占比（≈ 字幕）
    brightness: Optional[float] = None
    motion: Optional[float] = None
    is_bw: bool = False
    thumbnail_path: str = ""
    # 结构化标签（含维度 / 来源 / 可信状态），tags 是其中可信的部分
    tag_details: Tuple["TagDetail", ...] = ()


def _open_db(db_path: Optional[str]):
    """
    只读打开 semantic-video 的 SQLite 并校验最小表集合。

    返回:
        (connection, tables)

    异常:
        ValueError: 未配置数据库路径
        FileNotFoundError: 数据库文件不存在
        RuntimeError: 表结构不符
    """
    if not db_path:
        raise ValueError(
            "未配置切片库路径（config.yaml 的 media.database.db），"
            "或把 media.type 改回 dir。"
        )
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"切片库不存在: {db_path}")

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    tables = {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    missing = [table for table in REQUIRED_TABLES if table not in tables]
    if missing:
        connection.close()
        raise RuntimeError(
            f"切片库表结构不符，缺少: {', '.join(missing)}（请让 semantic-video 侧修数据）"
        )
    return connection, tables


def _optional_float(value) -> Optional[float]:
    """库里的数值列可能为空：空值保持 None，交给调用方决定缺省"""
    return float(value) if value is not None else None


def _read_unit_tags(connection, tables) -> Dict[int, List["TagDetail"]]:
    """
    读 unit_tags → ``{unit_id: [TagDetail]}``（只排除 rejected）。

    老库可能没有 tags.category / unit_tags.source/status/score 列，缺什么降级成空串，
    这样同一次查询既能服务新库也能服务历史库。
    """
    if "unit_tags" not in tables or "tags" not in tables:
        return {}
    tag_columns = {row[1] for row in connection.execute("PRAGMA table_info(tags)")}
    link_columns = {row[1] for row in connection.execute("PRAGMA table_info(unit_tags)")}
    category_column = "t.category" if "category" in tag_columns else "''"
    source_column = "ut.source" if "source" in link_columns else "''"
    status_column = "ut.status" if "status" in link_columns else "''"
    score_column = "ut.score" if "score" in link_columns else "NULL"

    details: Dict[int, List["TagDetail"]] = {}
    for row in connection.execute(
        f"""
        SELECT ut.unit_id, t.name, {category_column}, {source_column},
               {status_column}, {score_column}
        FROM unit_tags ut
        JOIN tags t ON t.id = ut.tag_id
        WHERE COALESCE(ut.status, '') <> 'rejected'
        """
    ):
        name = (row[1] or "").strip()
        if not name:
            continue
        details.setdefault(row[0], []).append(
            TagDetail(
                name=name,
                category=(row[2] or "").strip(),
                source=(row[3] or "").strip(),
                status=(row[4] or "").strip(),
                score=_optional_float(row[5]),
            )
        )
    return details


def _video_tag_names(details: Sequence["TagDetail"]) -> List[str]:
    """
    视频标签名：可信的排前面，历史标签（status 为空、CV 规则产出）按可用处理。

    只有「没有可信度标注就不可信」的仲裁语义属于音频侧（CLAP 分差太小才 uncertain），
    视频侧 1.6 万条历史标签本来就没写 status，不能一刀切丢掉。
    """
    names = [tag.name for tag in details if tag.reliable or not tag.status]
    return list(dict.fromkeys(names)) or [tag.name for tag in details]


def load_clips(db_path: Optional[str]) -> List[ClipInfo]:
    """
    只读查询 semantic-video 的切片库。

    除了描述与标签，还读库内已标好的语义事实（镜头类型 / 节奏 / 源声 / 文字占比 /
    建议用途），供检索文本、提示词与「画面文字过滤」使用。老库缺这些列
    时按 NULL 降级，不影响主流程。

    参数:
        db_path (str): SQLite 路径

    返回:
        list[ClipInfo]: 可用切片（源文件存在、描述非空、时间有效）

    异常:
        ValueError: 未配置数据库路径
        FileNotFoundError: 数据库文件不存在
        RuntimeError: 表结构不符 / 没有可用切片
    """
    connection, tables = _open_db(db_path)
    try:
        unit_columns = {row[1] for row in connection.execute("PRAGMA table_info(units)")}

        def column(name: str) -> str:
            """老库可能没有该列：缺失时用 NULL 占位，读出来就是空值"""
            return f"u.{name}" if name in unit_columns else "NULL"

        rows = connection.execute(
            f"""
            SELECT u.id AS unit_id, u.asset_id, u.idx,
                   a.path, a.name, a.width, a.height,
                   u.start_time, u.end_time, u.description, u.content,
                   {column('shot_type')} AS shot_type,
                   {column('pace')} AS pace,
                   {column('audio')} AS source_audio,
                   {column('suggested_use')} AS suggested_use,
                   {column('text_score')} AS text_score,
                   {column('lower_text_score')} AS lower_text_score,
                   {column('brightness')} AS brightness,
                   {column('motion')} AS motion,
                   {column('is_bw')} AS is_bw,
                   {column('thumbnail_path')} AS thumbnail_path
            FROM units u
            JOIN assets a ON a.id = u.asset_id
            WHERE a.kind = 'video'
            ORDER BY u.asset_id, u.idx
            """
        ).fetchall()

        tag_map = _read_unit_tags(connection, tables)
    finally:
        connection.close()

    clips: List[ClipInfo] = []
    skipped = {"empty_description": 0, "bad_time": 0, "missing_file": 0}
    exists_cache = {}
    text_heavy = 0
    for row in rows:
        description = (row["description"] or "").strip()
        if _is_placeholder_description(description):
            skipped["empty_description"] += 1
            continue

        start, end = float(row["start_time"]), float(row["end_time"])
        if end <= start:
            skipped["bad_time"] += 1
            continue

        video_path = row["path"] or ""
        if video_path not in exists_cache:
            exists_cache[video_path] = bool(video_path) and os.path.exists(video_path)
        if not exists_cache[video_path]:
            skipped["missing_file"] += 1
            continue

        details = tuple(_sort_tags(tag_map.get(row["unit_id"], ())))
        content = row["content"]
        if content in ("text_overlay", "title_card"):
            text_heavy += 1
        clips.append(
            ClipInfo(
                clip_id=f"{row['asset_id']}-{row['idx']}",
                video_path=video_path,
                start=start,
                end=end,
                duration=end - start,
                description=description,
                content=content,
                tags=tuple(_video_tag_names(details)),
                video_name=row["name"] or os.path.basename(video_path),
                video_id=int(row["asset_id"]),
                video_width=int(row["width"] or 0),
                video_height=int(row["height"] or 0),
                unit_id=int(row["unit_id"]),
                shot_type=(row["shot_type"] or "").strip(),
                pace=(row["pace"] or "").strip(),
                source_audio=(row["source_audio"] or "").strip(),
                suggested_use=(row["suggested_use"] or "").strip(),
                text_score=_optional_float(row["text_score"]),
                lower_text_score=_optional_float(row["lower_text_score"]),
                brightness=_optional_float(row["brightness"]),
                motion=_optional_float(row["motion"]),
                is_bw=bool(row["is_bw"]),
                thumbnail_path=(row["thumbnail_path"] or "").strip(),
                tag_details=details,
            )
        )

    print(f"切片库: {db_path}")
    print(
        f"  记录 {len(rows)} 条，可用 {len(clips)} 条"
        f"（跳过: 描述为空/占位 {skipped['empty_description']} / "
        f"时间无效 {skipped['bad_time']} / 源文件缺失 {skipped['missing_file']}）"
    )
    if clips:
        print(
            f"  库内事实: 带文字/字幕 {text_heavy} 条、标题卡 "
            f"{sum(1 for clip in clips if clip.content == 'title_card')} 条"
            f"（供画面文字过滤使用）"
        )
    if not clips:
        raise RuntimeError(
            "切片库没有可用切片（源文件缺失或描述为空），请让 semantic-video 侧修数据后重试。"
        )
    return clips


def split_description(description: str) -> Dict[str, str]:
    """
    把四段式描述拆成 ``{场景/人物/动作/叙事: 内容}``；不是四段式时返回空字典。

    semantic-video 的 VLM 描述固定写「场景：…\\n人物：…\\n动作：…\\n叙事：…」，
    拆开后才能丢掉「人物：无」这类空字段、按字段分配提示词额度。
    """
    text = (description or "").strip()
    if not text:
        return {}
    matches = list(_DESCRIPTION_FIELD_RE.finditer(text))
    if not matches:
        return {}
    fields: Dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = text[match.end() : end].strip()
        if value:
            fields[match.group(1)] = value
    return fields


def _tags_by_dimension(clip: ClipInfo) -> Dict[str, List[str]]:
    """按标签维度分组（只保留视频维度，音频维度与选片无关）"""
    grouped: Dict[str, List[str]] = {}
    for tag in clip.tag_details:
        if tag.category in VIDEO_TAG_DIMENSIONS:
            grouped.setdefault(tag.category, []).append(tag.name)
    return grouped


def retrieval_text(clip: ClipInfo) -> str:
    """
    v2 检索文本：描述四段 + 库内镜头/内容事实 + 各维度标签。

    纯描述做向量时，「镜头在动 / 是慢节奏 / 画面带字」这些事实完全没参与匹配；
    拼进来之后，旁白提到「夜晚」「孤独」时对应光线/情绪标签也能贡献相似度。
    用中文短语而不是库里的英文枚举（b_roll / long_take），中文句向量模型更认这个。
    """
    parts: List[str] = []
    fields = split_description(clip.description)
    if fields:
        # 「人物：无」这类空字段不进检索文本：它对相似度只有噪声，占篇幅不占信息
        parts.extend(
            f"{name}：{value}" for name, value in fields.items() if value.strip() != "无"
        )
    if not parts and (clip.description or "").strip():
        parts.append(clip.description.strip())

    facts = []
    if clip.content:
        facts.append(CONTENT_LABELS.get(clip.content, clip.content))
    if clip.shot_type:
        facts.append(SHOT_LABELS.get(clip.shot_type, clip.shot_type))
    if clip.pace:
        facts.append(PACE_LABELS.get(clip.pace, clip.pace))
    if clip.source_audio:
        facts.append(SOURCE_AUDIO_LABELS.get(clip.source_audio, clip.source_audio))
    if facts:
        parts.append("画面：" + "、".join(facts))

    grouped = _tags_by_dimension(clip)
    for dimension in VIDEO_TAG_DIMENSIONS:
        names = grouped.get(dimension)
        if names:
            parts.append(f"{dimension}：" + "、".join(dict.fromkeys(names)))
    return "\n".join(part for part in parts if part).strip()


# 音频素材的五类角色（与 semantic-video 的 units.audio_role 对齐）
#   speech 是库里的语音素材（播客人声），不参与 BGM / 音效挑选
AUDIO_ROLES: Tuple[str, ...] = ("music", "ambience", "sfx", "transition", "speech")

# 旧写法与中文标签 → 规范角色；库里有 audio_role 时优先用库里的
ROLE_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("bgm", "music"),
    ("背景音乐", "music"),
    ("配乐", "music"),
    ("环境音", "ambience"),
    ("音效", "sfx"),
    ("转场", "transition"),
)

# 库里没有 audio_role 时的兜底：按标签 → 所在目录 → 文件名判断，中英文都要认
ROLE_HINTS: Tuple[Tuple[str, str], ...] = (
    ("环境音", "ambience"),
    ("ambience", "ambience"),
    ("转场", "transition"),
    ("transition", "transition"),
    ("音效", "sfx"),
    ("effect", "sfx"),
    ("sfx", "sfx"),
    ("fx", "sfx"),
    ("impact", "sfx"),
    ("whoosh", "sfx"),
    ("woosh", "sfx"),
    ("配乐", "music"),
    ("背景音乐", "music"),
    ("bgm", "music"),
    ("music", "music"),
    ("theme", "music"),
    ("loop", "music"),
    ("soundtrack", "music"),
)


@dataclass(frozen=True)
class TagDetail:
    """
    素材库的一条标签（音频 / 视频共用）。

    semantic-video 按维度独立排名（音频：乐器 / 事件 / 情绪 / 风格 / 质感 / 结构 /
    来源 / 用途 / 节奏 / 人声特征；视频：景别 / 运镜 / 光线 / 色调 / 字幕 / 内容 /
    动态 / 情绪），每个维度各有门槛，`status` 说明可信度：
    confirmed（人工确认）/ detected（过门槛）/ uncertain（维度内前两名太近，可疑）。
    视频侧的历史标签没有写 status，表示「没有可信度标注」而不是「不可信」。
    """

    name: str
    category: str = ""
    source: str = ""            # clap / vlm / cv / user
    status: str = ""            # confirmed / detected / uncertain（空 = 未标注）
    score: Optional[float] = None

    @property
    def reliable(self) -> bool:
        return self.status in ("confirmed", "detected")


# 音频侧长期用这个名字；泛化后保留别名，避免音频调用方跟着改名
AudioTag = TagDetail


@dataclass
class AudioUnit:
    """semantic-video 的一条音频素材（整曲或切段）"""

    audio_id: str
    path: str
    name: str
    duration: float
    role: str                  # music | ambience | sfx | transition | speech
    start: float = 0.0
    end: float = 0.0
    loudness_db: Optional[float] = None
    bpm: Optional[float] = None
    # 素材自身的入退淡与内部静音占比：判断「能不能拿来循环」用
    fade_in: Optional[float] = None
    fade_out: Optional[float] = None
    silence_ratio: Optional[float] = None
    description: str = ""
    # 标签名（只放可信的 confirmed / detected，给提示词与角色兜底用）
    tags: Tuple[str, ...] = ()
    # 完整标签（含维度 / 来源 / 置信状态），排序后使用
    tag_details: Tuple["AudioTag", ...] = ()
    # 描述来源：vlm / clap / dsp（空 = 只有技术参数，没有语义描述）
    description_source: str = ""
    # 角色来源：db = 素材库判定（权威），path = 本项目按标签/目录兜底
    role_source: str = "path"
    role_score: Optional[float] = None
    # 第一名与第二名的分差：越大说明角色判定越可靠
    role_margin: Optional[float] = None
    # 素材库里的原始 id：工程库用它做引用（跨库不建外键，只记来源）
    asset_id: Optional[int] = None
    unit_id: Optional[int] = None


# 标签维度的展示顺序：先「是什么」（乐器/事件/来源），再「什么感觉」（情绪/风格/质感），
# 最后是结构与用途——提示词里越靠前越容易被模型当作主要特征
TAG_CATEGORY_ORDER: Tuple[str, ...] = (
    "乐器",
    "事件",
    "来源",
    "情绪",
    "风格",
    "质感",
    "节奏",
    "结构",
    "用途",
    "人声特征",
    # 视频维度：先「怎么拍的」（景别/运镜），再「什么光色」，最后是文字与内容
    "景别",
    "运镜",
    "光线",
    "色调",
    "字幕",
    "内容",
    "动态",
    "镜头",
    "其他",
)


def _sort_tags(tags: Sequence["AudioTag"]) -> List["AudioTag"]:
    """可信的排前面，其次按维度顺序，同维度里分数高的在前"""
    order = {name: index for index, name in enumerate(TAG_CATEGORY_ORDER)}
    return sorted(
        tags,
        key=lambda tag: (
            0 if tag.reliable else 1,
            order.get(tag.category, len(order)),
            -(tag.score or 0.0),
        ),
    )


def _normalize_role(value: Optional[str]) -> Optional[str]:
    """库里的 audio_role（或旧写法）规范成五类之一；认不出来返回 None"""
    text = (value or "").strip().lower()
    if not text:
        return None
    if text in AUDIO_ROLES:
        return text
    for alias, role in ROLE_ALIASES:
        if alias in text:
            return role
    return None


def _audio_role(path: str, name: str, tags: Sequence[str]) -> str:
    """
    库里没有 audio_role 时的兜底：语义标签 > 所在目录 > 文件名。

    目录优先级高于文件名，是因为素材库的目录是人工整理的（配乐 / 环境音 / 音效 / 转场），
    而文件名常带 noise（如音效目录里的 "...music-notification" 其实是音效）。
    只看直接目录，避免上级目录（临时目录、项目名）里的词干扰判断。
    """
    for tag in tags:
        for hint, role in ROLE_HINTS:
            if hint in tag:
                return role

    folder = os.path.basename(os.path.dirname(path)).lower()
    for hint, role in ROLE_HINTS:
        if hint in folder:
            return role

    lowered = name.lower()
    for hint, role in ROLE_HINTS:
        if hint in lowered:
            return role
    return "sfx"  # 认不出来的一律当音效，避免误铺成背景音乐


def load_audio_units(db_path: Optional[str]) -> List[AudioUnit]:
    """
    只读查询库里的音频素材（assets.kind='audio'），供 BGM / 转场音效使用。

    参数:
        db_path (str): SQLite 路径

    返回:
        list[AudioUnit]: 源文件存在、时长有效的音频素材（按 asset_id / idx 排序）
    """
    connection, tables = _open_db(db_path)
    try:
        # 老版本库没有 audio_role 列：按需降级到标签/目录兜底
        unit_columns = {row[1] for row in connection.execute("PRAGMA table_info(units)")}
        role_column = "u.audio_role" if "audio_role" in unit_columns else "NULL"
        score_column = "u.role_score" if "role_score" in unit_columns else "NULL"
        # 入退淡与静音占比同样是老版本库可能没有的列
        fade_in_column = "u.fade_in" if "fade_in" in unit_columns else "NULL"
        fade_out_column = "u.fade_out" if "fade_out" in unit_columns else "NULL"
        silence_column = "u.silence_ratio" if "silence_ratio" in unit_columns else "NULL"
        # 描述来源（vlm / clap / dsp）与角色判定的余量，老库没有就留空
        desc_source_column = (
            "u.description_source" if "description_source" in unit_columns else "''"
        )
        role_margin_column = "u.role_margin" if "role_margin" in unit_columns else "NULL"

        rows = connection.execute(
            f"""
            SELECT u.id AS unit_id, u.asset_id, u.idx,
                   a.path, a.name,
                   u.start_time, u.end_time, u.duration,
                   u.loudness_db, u.bpm, u.description,
                   {fade_in_column} AS fade_in, {fade_out_column} AS fade_out,
                   {silence_column} AS silence_ratio,
                   {role_column} AS audio_role, {score_column} AS role_score,
                   {desc_source_column} AS description_source,
                   {role_margin_column} AS role_margin
            FROM units u
            JOIN assets a ON a.id = u.asset_id
            WHERE a.kind = 'audio'
            ORDER BY u.asset_id, u.idx
            """
        ).fetchall()

        tag_map = _read_unit_tags(connection, tables)
    finally:
        connection.close()

    units: List[AudioUnit] = []
    skipped = 0
    for row in rows:
        path = row["path"] or ""
        if not path or not os.path.exists(path):
            skipped += 1
            continue
        start = float(row["start_time"] or 0.0)
        end = float(row["end_time"] or 0.0)
        duration = float(row["duration"] or 0.0) or (end - start)
        if duration <= 0:
            skipped += 1
            continue
        details = tuple(_sort_tags(tag_map.get(row["unit_id"], [])))
        # 只有 confirmed / detected 进 tags；全都不可信时保留原名，别让角色兜底失去依据
        reliable = [tag.name for tag in details if tag.reliable]
        tags = tuple(dict.fromkeys(reliable or [tag.name for tag in details]))
        name = row["name"] or os.path.basename(path)
        # 素材库的角色是权威（CLAP + 声学特征判的），没有才退回标签/目录兜底
        db_role = _normalize_role(row["audio_role"])
        units.append(
            AudioUnit(
                audio_id=f"{row['asset_id']}-{row['idx']}",
                path=path,
                name=name,
                duration=duration,
                role=db_role or _audio_role(path, name, tags),
                start=start,
                end=end,
                loudness_db=(
                    float(row["loudness_db"]) if row["loudness_db"] is not None else None
                ),
                bpm=float(row["bpm"]) if row["bpm"] is not None else None,
                fade_in=float(row["fade_in"]) if row["fade_in"] is not None else None,
                fade_out=float(row["fade_out"]) if row["fade_out"] is not None else None,
                silence_ratio=(
                    float(row["silence_ratio"]) if row["silence_ratio"] is not None else None
                ),
                description=(row["description"] or "").strip(),
                tags=tags,
                tag_details=details,
                description_source=(row["description_source"] or "").strip(),
                role_source="db" if db_role else "path",
                role_score=(
                    float(row["role_score"]) if row["role_score"] is not None else None
                ),
                role_margin=(
                    float(row["role_margin"]) if row["role_margin"] is not None else None
                ),
                asset_id=int(row["asset_id"]),
                unit_id=int(row["unit_id"]),
            )
        )

    counts = {role: 0 for role in AUDIO_ROLES}
    for unit in units:
        counts[unit.role] = counts.get(unit.role, 0) + 1
    from_db = sum(1 for unit in units if unit.role_source == "db")
    print(
        f"音频素材: 可用 {len(units)} 条"
        f"（配乐 {counts.get('music', 0)} / 环境音 {counts.get('ambience', 0)} / "
        f"音效 {counts.get('sfx', 0)} / 转场 {counts.get('transition', 0)}"
        + (f" / 语音 {counts['speech']}" if counts.get("speech") else "")
        + f"；角色来自素材库 {from_db} 条"
        + (f"，跳过源文件缺失或时长无效 {skipped}" if skipped else "")
        + ")"
    )
    return units


def segment_texts(change_points: Sequence[float], cues: Sequence[SubtitleCue]) -> List[str]:
    """
    收集每个「格子」[t0, t1) 内的字幕文字。

    以字幕条目中点是否落在区间内归属；完全没有字幕的格子沿用相邻格文本
    （优先取后面一格，末尾格取前面一格）。

    参数:
        change_points (Sequence[float]): 切换点（含首尾）
        cues (Sequence[SubtitleCue]): 字幕条目

    返回:
        list[str]: 与格子一一对应的文本

    异常:
        ValueError: 切换点不足 / 所有格子都没有字幕
    """
    points = list(change_points)
    if len(points) < 2:
        raise ValueError("切换点不足，无法划分格子")

    texts: List[str] = []
    for start, end in zip(points, points[1:]):
        parts = []
        for cue in cues:
            middle = (cue.start + cue.end) / 2
            if start <= middle < end:
                text = (cue.text or "").strip()
                if text:
                    parts.append(text)
        texts.append("".join(parts))

    if not any(texts):
        raise ValueError(
            "所有格子都没有字幕文字：切片背景依赖字幕定位内容，请检查字幕文件是否与音频匹配。"
        )

    filled = list(texts)
    for index, text in enumerate(filled):
        if text:
            continue
        for later in range(index + 1, len(texts)):
            if texts[later]:
                filled[index] = texts[later]
                break
        else:
            for earlier in range(index - 1, -1, -1):
                if filled[earlier]:
                    filled[index] = filled[earlier]
                    break
    return filled


def _description_key(model_name: str, clip: ClipInfo) -> str:
    """「仅描述」口径的缓存 key：模型 + 切片 + 描述指纹（旧缓存原样命中）"""
    digest = hashlib.sha1(clip.description.encode("utf-8")).hexdigest()[:16]
    return f"{model_name}|{clip.clip_id}|{digest}"


def _retrieval_key(model_name: str, clip: ClipInfo) -> str:
    """「描述+事实+标签」口径的缓存 key：前缀 + 模型 + 切片 + 检索文本指纹"""
    digest = hashlib.sha1(retrieval_text(clip).encode("utf-8")).hexdigest()[:16]
    # 前缀是缓存布局标识（沿用历史的 v2），描述或标签变了指纹就会变，向量随之重编
    return f"v2|{model_name}|{clip.clip_id}|{digest}"


def normalize_clip_text(value: Optional[str]) -> str:
    """配置里的口径值规范成两种之一；认不出来时退回默认（并提示）"""
    text = (value or "").strip()
    if text in CLIP_TEXT_MODES:
        return text
    if text:
        print(
            f"警告: 未知的切片向量口径 `{text}`（可用: {' / '.join(CLIP_TEXT_MODES)}），"
            f"已按「{CLIP_TEXT_LABELS[CLIP_TEXT_FULL]}」处理"
        )
    return CLIP_TEXT_FULL


def _clip_key(model_name: str, clip: ClipInfo, clip_text: str) -> str:
    """按口径取缓存 key"""
    if clip_text == CLIP_TEXT_DESCRIPTION:
        return _description_key(model_name, clip)
    return _retrieval_key(model_name, clip)


def _cache_prefix(model_name: str, clip_text: str) -> str:
    """缓存写入时的前缀：只覆盖当前口径的条目，另一口径原样保留"""
    if clip_text == CLIP_TEXT_DESCRIPTION:
        return f"{model_name}|"
    return f"v2|{model_name}|"


def _clip_text(clip: ClipInfo, clip_text: str) -> str:
    """编码用的切片文本：仅描述 / 描述 + 库内事实 + 标签"""
    if clip_text == CLIP_TEXT_DESCRIPTION:
        return clip.description
    return retrieval_text(clip)


def embedding_cache_path(cache_dir: str, clip_text: str = CLIP_TEXT_FULL) -> str:
    """
    向量缓存文件：两种口径各存一份，互不覆盖。

    保留「仅描述」那份是为了能在 config 里把 clip_text 改回 description，
    对照旧口径、判断「描述+标签」的提升是不是标签带来的。
    它也是「FTS 与向量检索各自独立索引」的落点——FTS 直接用库里的 units_fts，
    不参与任何本地缓存。
    """
    name = (
        EMBEDDING_CACHE_NAME
        if clip_text == CLIP_TEXT_DESCRIPTION
        else EMBEDDING_CACHE_V2_NAME
    )
    return os.path.join(cache_dir, name)


def _pick_device() -> str:
    """编码设备：Apple Silicon 用 MPS（比 CPU 快 2~2.5 倍），其余平台回退 CPU"""
    try:
        import torch
    except ImportError:
        return "cpu"
    backend = getattr(torch.backends, "mps", None)
    if backend is not None and backend.is_available():
        return "mps"
    return "cpu"


def _load_encoder(model_name: str):
    """加载 sentence-transformers 编码器（缺少依赖/模型时给出可执行提示）"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            '切片背景需要 sentence-transformers，请先安装: pip install "genvideo[clips]"'
        ) from exc

    try:
        return SentenceTransformer(model_name, device=_pick_device())
    except Exception as exc:
        raise RuntimeError(
            f"加载向量模型失败: {model_name}"
            f"（首次使用需联网下载，境外站点请先执行 proxy_on）: {exc}"
        ) from exc


def _encode(encoder, texts: Sequence[str]) -> np.ndarray:
    """统一编码入口（归一化向量，便于点积当余弦）"""
    vectors = encoder.encode(
        list(texts),
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _load_cache(cache_path: Optional[str]) -> dict:
    """读取 npz 向量缓存；文件损坏时按空缓存处理"""
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        data = np.load(cache_path, allow_pickle=False)
        return {str(key): vec for key, vec in zip(data["keys"], data["vecs"])}
    except Exception:
        return {}


def _save_cache(cache_path: Optional[str], cache: dict, prefix: str = "") -> None:
    """写回 npz 向量缓存

    npz 只能存同维度的二维数组，而缓存 key 带「版本 + 模型」（``v2|模型|切片|指纹``），
    换模型或换检索口径后旧向量会和新向量混在同一个 dict 里，vstack 会因维度不一致报错。
    所以只写 ``prefix`` 命中的条目：换模型 / 换口径时旧条目随本次覆盖丢弃
    （切回去时按需重新编码即可），另一份缓存文件（v1 / v2）不受影响。
    """
    if not cache_path or not cache:
        return
    items = [(key, vec) for key, vec in cache.items() if key.startswith(prefix)]
    if not items:
        return
    directory = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(directory, exist_ok=True)
    keys = np.array([key for key, _ in items])
    vectors = np.vstack([vec for _, vec in items])
    np.savez_compressed(cache_path, keys=keys, vecs=vectors)


# 时长不足的惩罚上限（相似度分数量级 0~1）：缺口越大扣得越多，
# 但最多只扣这么多，内容匹配明显更好时仍可胜出
DURATION_PENALTY_MAX = 0.1


def _similarity_scores(
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    model_name: str,
    cache_path: Optional[str],
    encoder,
    clip_text: str = CLIP_TEXT_FULL,
) -> np.ndarray:
    """格子文本 × 切片文本的余弦相似度矩阵（切片向量走 npz 缓存，两种口径各一份）"""
    encoder = encoder or _load_encoder(model_name)
    cache = _load_cache(cache_path)
    key_of = lambda clip: _clip_key(model_name, clip, clip_text)  # noqa: E731

    missing = [(index, clip) for index, clip in enumerate(clips) if key_of(clip) not in cache]
    if missing:
        vectors = _encode(encoder, [_clip_text(clip, clip_text) for _, clip in missing])
        for (_, clip), vector in zip(missing, vectors):
            cache[key_of(clip)] = vector
        _save_cache(cache_path, cache, _cache_prefix(model_name, clip_text))
        if clip_text != CLIP_TEXT_DESCRIPTION:
            print(
                f"  检索向量: 新编码 {len(missing)} 条"
                f"（{CLIP_TEXT_LABELS.get(clip_text, clip_text)}，之后走缓存）"
            )

    clip_vectors = np.vstack([cache[key_of(clip)] for clip in clips])
    segment_vectors = _encode(encoder, texts)
    return segment_vectors @ clip_vectors.T


def _fuse_fts(
    scores: np.ndarray,
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    fts_index,
    fts_recall: int,
    rrf_k: int,
    fts_weight: float,
) -> np.ndarray:
    """
    把 FTS 词汇召回的名次按 RRF 形式加到向量分上（名次级融合，不混尺度）。

    向量的余弦在 0~1，FTS 的 bm25 无上界，直接相加会互相淹没；所以只看名次：
    第 1 名加满 ``fts_weight``，第 r 名按 (k+1)/(k+r) 衰减——权重仍然是「最多能加多少分」，
    量级与时长惩罚（上限 0.1）可比，内容匹配明显更好的切片仍能胜出。
    """
    if fts_index is None or fts_recall <= 0 or fts_weight <= 0:
        return scores
    unit_to_index = {clip.unit_id: index for index, clip in enumerate(clips) if clip.unit_id}
    if not unit_to_index:
        return scores

    fused = scores.copy()
    hits = 0
    for row, text in enumerate(texts):
        try:
            matched = fts_index.search(text, fts_recall)
        except Exception as error:  # 库表异常不该让选片整体失败
            print(f"  FTS 词汇召回失败（{error}），本格退回纯向量")
            continue
        for rank, unit_id in enumerate(matched, start=1):
            index = unit_to_index.get(int(unit_id))
            if index is None:
                continue
            fused[row, index] += fts_weight * (rrf_k + 1) / (rrf_k + rank)
            hits += 1
    if hits:
        print(f"  FTS 词汇召回: 命中 {hits} 条候选（每格最多取 {fts_recall} 条）")
    return fused


def rank_clips(
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    model_name: str,
    cache_path: Optional[str] = None,
    needs: Optional[Sequence[float]] = None,
    encoder=None,
    clip_text: str = CLIP_TEXT_FULL,
    fts_index=None,
    fts_recall: int = 0,
    rrf_k: int = 60,
    fts_weight: float = 0.0,
) -> List[List[Tuple[ClipInfo, float]]]:
    """
    每个格子按「内容相似度 + FTS 名次加分 - 时长不足惩罚」排序候选切片。

    时长项：cover = min(clip.duration / need, 1)，得分减去
    DURATION_PENALTY_MAX × (1 - cover)——够长的候选不扣分，越短扣得越多。
    这样时长够用的切片优先，但内容匹配明显更好时仍可胜出。

    参数:
        texts (Sequence[str]): 每个格子的文本
        clips (Sequence[ClipInfo]): 候选切片
        model_name (str): 向量模型名称或本地路径
        cache_path (str): 切片向量缓存（npz）；None 表示不缓存
        needs (Sequence[float]): 每个格子需要的时长（秒）；None 表示不考虑时长
        encoder: 可注入的编码器（测试用），需支持 encode(texts, ...) 返回二维数组
        clip_text (str): 切片向量用哪段文本——``description_tags``（描述+库内事实+标签）
            或 ``description``（只用描述）
        fts_index: 词汇召回索引（需实现 ``search(text, limit) -> list[unit_id]``）；
            None 表示不做词汇召回
        fts_recall (int): 每格从 FTS 取多少条（0 = 关闭）
        rrf_k (int): RRF 衰减常数，越大名次间差距越小
        fts_weight (float): FTS 第一名最多能加多少分

    返回:
        list[list[tuple[ClipInfo, float]]]: 与 texts 一一对应，每格是按得分降序的候选
    """
    if not clips:
        raise ValueError("候选切片为空")
    if not texts:
        return []
    if needs is not None and len(needs) != len(texts):
        raise ValueError(f"needs 数量({len(needs)})与格子数({len(texts)})不一致")

    scores = _similarity_scores(
        texts, clips, model_name, cache_path, encoder, clip_text=clip_text
    )
    scores = _fuse_fts(scores, texts, clips, fts_index, fts_recall, rrf_k, fts_weight)
    if needs is not None:
        durations = np.array([clip.duration for clip in clips], dtype=np.float32)
        need_array = np.array(needs, dtype=np.float32)
        safe_needs = np.where(need_array > 0, need_array, 1.0)
        cover = np.clip(durations[None, :] / safe_needs[:, None], 0.0, 1.0)
        # need <= 0 的格子不考察时长
        cover = np.where(need_array[:, None] > 0, cover, 1.0)
        scores = scores - DURATION_PENALTY_MAX * (1.0 - cover)

    ranked: List[List[Tuple[ClipInfo, float]]] = []
    for row in scores:
        order = np.argsort(-row)
        ranked.append([(clips[int(index)], float(row[int(index)])) for index in order])
    return ranked


def match_clips(
    texts: Sequence[str],
    clips: Sequence[ClipInfo],
    model_name: str,
    cache_path: Optional[str] = None,
    encoder=None,
    clip_text: str = CLIP_TEXT_FULL,
) -> List[Tuple[ClipInfo, float]]:
    """
    每个格子文本与切片文本做向量相似度打分，取分数最高的切片。

    参数:
        texts (Sequence[str]): 每个格子的文本
        clips (Sequence[ClipInfo]): 候选切片
        model_name (str): 向量模型名称或本地路径
        cache_path (str): 切片向量缓存（npz）；None 表示不缓存
        encoder: 可注入的编码器（测试用），需支持 encode(texts, ...) 返回二维数组
        clip_text (str): 切片向量用哪段文本（见 CLIP_TEXT_MODES）

    返回:
        list[tuple[ClipInfo, float]]: 与 texts 一一对应（切片, 相似度）

    需要按时长挑选候选（避免循环填充）时用 rank_clips。
    """
    return [
        options[0]
        for options in rank_clips(
            texts, clips, model_name, cache_path, encoder=encoder, clip_text=clip_text
        )
    ]


def _ffmpeg_exe() -> str:
    """优先用 imageio-ffmpeg 自带的 ffmpeg"""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def clip_cache_path(
    cache_dir: str,
    clip: ClipInfo,
    duration: float,
    stage_size: Tuple[int, int],
    fps: int,
    fit: str = "cover",
    trim_bottom: float = 0.0,
) -> str:
    """片段缓存路径（同一格、同尺寸、同帧率、同填充方式、同裁切比例重复渲染直接复用）"""
    width, height = stage_size
    trim = f"_t{trim_bottom:.3f}" if trim_bottom > 0 else ""
    name = (
        f"{CLIP_CACHE_VERSION}_{clip.clip_id}_{clip.start:.2f}_{clip.end:.2f}"
        f"_{duration:.2f}_{width}x{height}_{int(fps)}_{fit}{trim}.mp4"
    )
    return os.path.join(cache_dir, name)


_ENCODER_CACHE: dict = {}


def _resolve_encoder(encoder: str) -> str:
    """解析编码器：``auto`` 时探测硬件编码器，结果缓存避免每个片段都探测一次"""
    if encoder != "auto":
        return encoder
    if "auto" not in _ENCODER_CACHE:
        _ENCODER_CACHE["auto"] = resolve_encoder("auto")
    return _ENCODER_CACHE["auto"]


def _probe_video(path: str) -> Optional[Tuple[int, int, float]]:
    """
    探测源视频 (宽, 高, 帧率)；读不到时返回 None。

    用 PyAV 而不是 ffprobe：imageio-ffmpeg 只带 ffmpeg，没有 ffprobe。
    """
    try:
        import av

        with av.open(path) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 0.0
            return int(stream.width or 0), int(stream.height or 0), fps
    except Exception:
        return None


def _matches_stage(path: str, stage_size: Tuple[int, int], fps: int) -> bool:
    """源视频是否已是目标分辨率与帧率（可直接复制码流，无需缩放/转帧）"""
    probe = _probe_video(path)
    if not probe:
        return False
    width, height, source_fps = probe
    return (width, height) == (int(stage_size[0]), int(stage_size[1])) and abs(
        source_fps - float(fps)
    ) <= 0.01


# 源片自带黑边（letterbox / pillarbox）探测：cover 只能裁掉「缩放后多出来的部分」，
# 源片自己刻进画面的黑边会被等比放大后留在画面里，所以截取前先测出四边宽度再裁掉。
BAR_THRESHOLD = 16   # 行/列最大像素值低于它才算纯黑（暗场景的颗粒噪声一般高于此值）
BAR_SAMPLES = 15     # 沿全片均匀采样的帧数
BAR_TOLERANCE = 2    # 判「多数帧一致」的像素容差
BAR_MIN_PX = 8       # 窄于它的黑边不处理（不值得裁，也可能只是暗画面）
BAR_MARGIN = 6       # 有损编码会在黑边内侧留几像素渐变，多裁一点避免残留细边
BAR_MIN_AREA = 0.5   # 裁完至少保留一半画面，否则视为误判（整片压暗）

_BAR_CACHE: dict = {}


def _edge_bars(frame, threshold: int = BAR_THRESHOLD) -> Tuple[int, int, int, int]:
    """单帧四边连续纯黑的行/列数，返回 (上, 下, 左, 右)"""
    row_max = frame.max(axis=(1, 2))
    col_max = frame.max(axis=(0, 2))
    return (
        int((row_max < threshold).cumprod().sum()),
        int((row_max[::-1] < threshold).cumprod().sum()),
        int((col_max < threshold).cumprod().sum()),
        int((col_max[::-1] < threshold).cumprod().sum()),
    )


def _consensus(values: Sequence[int], tolerance: int = BAR_TOLERANCE) -> int:
    """
    多帧采样取「多数帧一致」的那一档黑边宽度。

    暗场景偶尔整帧发黑会让个别帧测出很大的假黑边：取中位数，并要求至少一半
    帧落在中位数 ±tolerance 内，不满足就当成没有黑边。
    """
    ordered = sorted(values)
    median = ordered[len(ordered) // 2]
    agree = sum(1 for value in values if abs(value - median) <= tolerance)
    return median if agree * 2 >= len(values) else 0


def detect_source_bars(video_path: str) -> Tuple[int, int, int, int]:
    """
    探测源片自带黑边（沿全片均匀采样），返回 (上, 下, 左, 右) 像素。

    读不到视频时返回全 0（不裁），按路径缓存，同一次运行只测一次。
    """
    cached = _BAR_CACHE.get(video_path)
    if cached is not None:
        return cached

    counts: List[Tuple[int, int, int, int]] = []
    try:
        import av

        with av.open(video_path) as container:
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            # mkv/webm 的 stream.duration 常为 None，回退到容器的总时长
            duration = float(stream.duration * time_base) if stream.duration else 0.0
            if duration <= 0 and container.duration:
                duration = float(container.duration) / av.time_base
            if duration > 0:
                for index in range(BAR_SAMPLES):
                    target = duration * (index + 0.5) / BAR_SAMPLES
                    container.seek(int(target * 1_000_000), backward=True)
                    # 取 seek 落点后的第一帧即可：多解到精确时间点要从前一个关键帧
                    # 逐帧解码（4K 源每点多花 2 秒），黑边又是全片固定的，不值得。
                    for frame in container.decode(stream):
                        counts.append(_edge_bars(frame.to_ndarray(format="rgb24")))
                        break
    except Exception:
        counts = []

    bars: Tuple[int, int, int, int] = (0, 0, 0, 0)
    if counts:
        bars = tuple(_consensus([count[i] for count in counts]) for i in range(4))
        bars = tuple(0 if value < BAR_MIN_PX else value + BAR_MARGIN for value in bars)
    _BAR_CACHE[video_path] = bars
    return bars


def _source_crop(video_path: str) -> Optional[Tuple[int, int, int, int]]:
    """
    cover 用的源片裁切框 (宽, 高, x, y)；无黑边时返回 None。

    裁后宽高与偏移都取偶数，避免 yuv420p 编码报错。
    """
    bars = detect_source_bars(video_path)
    if not any(bars):
        return None
    probe = _probe_video(video_path)
    if not probe:
        return None

    width, height, _ = probe
    top, bottom, left, right = bars
    crop_w = width - left - right
    crop_h = height - top - bottom
    if crop_w <= 0 or crop_h <= 0 or crop_w * crop_h < BAR_MIN_AREA * width * height:
        return None
    return (
        crop_w - crop_w % 2,
        crop_h - crop_h % 2,
        left - left % 2,
        top - top % 2,
    )


def _bottom_trim_crop(
    video_path: str,
    src_crop: Optional[Tuple[int, int, int, int]],
    ratio: float,
) -> Optional[Tuple[int, int, int, int]]:
    """
    在现有裁切框基础上再切掉底部 ``ratio`` 高度的画面（用于盖住烧进画面的硬字幕）。

    保持左上角不动、只减高度：cover 随后的缩放会把这部分放大铺满，观感上就是「放大
    一点点把字幕挤出画面」。宽高仍取偶数，避免 yuv420p 报错。

    参数:
        video_path (str): 源视频
        src_crop (tuple): 黑边裁切框 (宽, 高, x, y)；None 表示用整幅画面
        ratio (float): 底部要额外裁掉的比例（0~1）

    返回:
        tuple|None: 新的裁切框；探测不到尺寸或裁得过狠时原样返回
    """
    probe = _probe_video(video_path)
    if not probe:
        return src_crop
    width, height, _ = probe
    crop_w, crop_h, crop_x, crop_y = src_crop or (width, height, 0, 0)

    cut = int(round(crop_h * min(max(ratio, 0.0), 0.5)))
    cut += cut % 2
    new_h = crop_h - cut
    # 保留一半以上高度：再狠就会切到画面主体，不如不裁
    if new_h <= 0 or new_h < crop_h * 0.5:
        return src_crop
    return (crop_w - crop_w % 2, new_h - new_h % 2, crop_x, crop_y)


def _encode_args(encoder: str, fps: int) -> List[str]:
    """转码参数：只留主视频流、统一帧率、去音轨；编码器可用硬件加速"""
    args = [
        "-map", "0:v:0",
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-sn", "-dn",
        "-r", str(int(fps)),
        "-an",
    ]
    args += build_ffmpeg_encode_args(encoder, "veryfast", None)
    args += ["-pix_fmt", "yuv420p"]
    return args


def _run_ffmpeg(cmd: Sequence[str], tip: str) -> None:
    """执行 ffmpeg，失败时抛出带 stderr 摘要的异常"""
    process = subprocess.run(cmd, capture_output=True, text=True)
    if process.returncode != 0:
        detail = (process.stderr or "").strip().splitlines()
        tail = " / ".join(detail[-3:]) if detail else "无输出"
        raise RuntimeError(f"{tip}: {tail}")


def cut_clip(
    clip: ClipInfo,
    dst_path: str,
    duration: float,
    stage_size: Tuple[int, int],
    fps: int,
    ffmpeg: Optional[str] = None,
    encoder: str = "auto",
    fit: str = "cover",
    trim_bottom: float = 0.0,
) -> str:
    """
    从源视频按 [start, end) 截取片段，转码到目标尺寸并去掉音轨。

    片段短于 duration 时循环填满；目标文件已存在则直接复用。

    参数:
        clip (ClipInfo): 切片
        dst_path (str): 输出文件
        duration (float): 需要的时长（秒）
        stage_size (tuple[int, int]): 目标分辨率 (宽, 高)
        fps (int): 目标帧率
        ffmpeg (str): ffmpeg 可执行文件；None 时自动查找
        encoder (str): 编码器；``auto`` 表示探测硬件编码器（探测不到回退 libx264）
        fit (str): 画面填充方式 cover/contain/fill（与 fullscreen 的 fit 同义）
        trim_bottom (float): 额外裁掉画面底部的比例（0~0.5），用于盖住烧进画面的
            硬字幕；裁完由 cover 放大铺满。只在 cover 下生效

    返回:
        str: dst_path
    """
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return dst_path

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    exe = ffmpeg or _ffmpeg_exe()
    width, height = stage_size

    # cover 前先裁掉源片自带黑边，否则黑边会随缩放留在画面里
    src_crop = _source_crop(clip.video_path) if fit == "cover" else None
    if fit == "cover" and trim_bottom > 0:
        src_crop = _bottom_trim_crop(clip.video_path, src_crop, trim_bottom)

    # 源已是目标分辨率/帧率：直接复制码流，省掉一次全片解码 + 转码
    if (
        src_crop is None
        and clip.duration >= duration
        and _matches_stage(clip.video_path, stage_size, fps)
    ):
        _run_ffmpeg(
            [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{clip.start:.3f}",
                "-i", clip.video_path,
                "-t", f"{duration:.3f}",
                "-map", "0:v:0",
                "-map_metadata", "-1",
                "-map_chapters", "-1",
                "-sn", "-dn",
                "-an",
                "-c", "copy",
                dst_path,
            ],
            f"复制切片失败（{clip.clip_id}）",
        )
        return dst_path

    video_filter = fit_filter(width, height, fit, src_crop=src_crop)
    # 只保留主视频流：源片常带章节与字幕/数据流，MoviePy 解析章节会报错
    encode_args = _encode_args(_resolve_encoder(encoder), fps)

    if clip.duration >= duration:
        # 片段够长：一次截取到位
        _run_ffmpeg(
            [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{clip.start:.3f}",
                "-i", clip.video_path,
                "-t", f"{duration:.3f}",
                "-vf", video_filter,
                *encode_args,
                dst_path,
            ],
            f"截取切片失败（{clip.clip_id}）",
        )
        return dst_path

    # 片段偏短：先精确切出整段，再按需重复拼接（-stream_loop 会对整个文件循环，起点会错）
    segment_path = dst_path + ".seg.mp4"
    _run_ffmpeg(
        [
            exe, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{clip.start:.3f}",
            "-i", clip.video_path,
            "-t", f"{clip.duration:.3f}",
            "-vf", video_filter,
            *encode_args,
            segment_path,
        ],
        f"截取切片失败（{clip.clip_id}）",
    )

    repeats = max(1, math.ceil(duration / max(clip.duration, 0.1)) + 1)
    list_path = dst_path + ".txt"
    with open(list_path, "w", encoding="utf-8") as handle:
        for _ in range(repeats):
            handle.write(f"file '{os.path.abspath(segment_path)}'\n")
    try:
        _run_ffmpeg(
            [
                exe, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0",
                "-i", list_path,
                "-t", f"{duration:.3f}",
                "-map", "0:v:0",
                "-map_metadata", "-1",
                "-map_chapters", "-1",
                "-c", "copy",
                dst_path,
            ],
            f"拼接循环片段失败（{clip.clip_id}）",
        )
    finally:
        for path in (list_path, segment_path):
            if os.path.exists(path):
                os.remove(path)
    return dst_path


def cut_clip_from_master(
    master_path: str,
    dst_path: str,
    duration: float,
    fps: int,
    ffmpeg: Optional[str] = None,
) -> str:
    """
    从母版片段（已是目标尺寸/帧率）截出更短的片段，供同一 clip 的其它格子复用。

    母版由 ``cut_clip`` 按该 clip 的最长需求生成；这里只做解码 + 重新编码，
    不再解码 4K 源片，也不做缩放。

    参数:
        master_path (str): 母版文件（长度 >= duration）
        dst_path (str): 输出文件
        duration (float): 需要的时长（秒）
        fps (int): 目标帧率
        ffmpeg (str): ffmpeg 可执行文件；None 时自动查找

    返回:
        str: dst_path
    """
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return dst_path

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    exe = ffmpeg or _ffmpeg_exe()
    _run_ffmpeg(
        [
            exe, "-hide_banner", "-loglevel", "error", "-y",
            "-i", master_path,
            "-t", f"{duration:.3f}",
            "-map", "0:v:0",
            "-map_metadata", "-1",
            "-map_chapters", "-1",
            "-sn", "-dn",
            "-r", str(int(fps)),
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            dst_path,
        ],
        f"从母版截取片段失败（{os.path.basename(master_path)}）",
    )
    return dst_path
