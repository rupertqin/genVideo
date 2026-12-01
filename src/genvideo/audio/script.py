"""
按文稿编排声音轨道：模型出结构，本地把节拍落到时间轴。

术语：``output/script.yaml`` 是整片编排产物（当前承载声音轨道），不是原文稿；
原文稿（CosyVoice 的 text_file）在本项目里叫 ``script_text`` / ``script_utils``。

分工：
    - 模型：读全文稿 → 切叙事节拍（每个节拍给一句「原文摘句」）→ 给每段挑音乐 / 环境声 / 音效
    - 本地：摘句在字幕里定位成秒 → 生成一份可人工审核的工程规格（audio/spec.py 的 YAML）

为什么要摘句：模型看不到音频，时间它给不准；但「这段从哪句话开始」它能答，
把摘句对回字幕时间就得到了准确的秒数。

产出的就是工程文件本身（``output/script.yaml``）：想改就改它，
之后 ``--script`` 会直接用这份文件渲染，不再重新编排。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from genvideo.audio.llm import LLMConfig, chat
from genvideo.audio.model import (
    AudioClip,
    AudioProject,
    ROLE_AMBIENCE,
    ROLE_MUSIC,
    ROLE_NARRATION,
    ROLE_SFX,
    ROLE_TRANSITION,
)
from genvideo.audio.spec import save_spec
from genvideo.utils.clip_utils import AudioUnit
from genvideo.utils.script_utils import parse_paragraphs

# 模型可以选的三种声音（转场音效仍由切换点自动挂，不交给模型）
SCRIPT_ROLES = (ROLE_MUSIC, ROLE_AMBIENCE, ROLE_SFX)
_ROLE_LABELS = {ROLE_MUSIC: "音乐", ROLE_AMBIENCE: "环境声", ROLE_SFX: "音效"}
MAX_SFX_PER_BEAT = 2
# 淡入淡出默认值（秒）：音乐长一点，环境声更长，音效几乎没有
DEFAULT_FADE = {ROLE_MUSIC: (2.0, 3.0), ROLE_AMBIENCE: (3.0, 4.0), ROLE_SFX: (0.0, 0.2)}

# 「能不能拿来循环铺满更长段落」的判定（音效永不循环，不参与）：
#   1) 去掉首尾内置淡入淡出之后仍够长（音乐 30s / 环境声 15s），否则循环周期太短、听得出重复；
#      淡入淡出必须裁掉——留着的话每循环一圈都会掉一次音量
#   2) 内部没有大片静音，否则循环起来一顿一顿的
LOOP_MIN_SECONDS = {ROLE_MUSIC: 30.0, ROLE_AMBIENCE: 12.0}
LOOP_MAX_SILENCE = 0.15
GAIN_RANGE = (-40.0, 6.0)

# 各轨道的目标电平（dBFS）：旁白母带实测 -14.7，所以音乐压到 -28（低 13dB）、
# 环境声 -24、音效 -20、转场 -22。所有素材先按自身 loudness_db 归一到目标，
# 模型给的 gain_db 只当 ±3dB 微调——它看不见 loudness，给绝对值会忽大忽小。
TARGET_LOUDNESS = {
    ROLE_MUSIC: -28.0,
    ROLE_AMBIENCE: -24.0,
    ROLE_SFX: -20.0,
    ROLE_TRANSITION: -22.0,
}
# 素材没量到响度时的兜底（库里 97 条都有，仅防御）
FALLBACK_LOUDNESS_DB = -18.0
# 模型增益的微调范围
GAIN_TRIM_LIMIT = 3.0
# 摘句匹配的最短前缀（逐级降级）
QUOTE_PREFIXES = (12, 8, 6)
# 按段落切节拍时，每段取开头多少字当摘句（只用于定位，检索用整段 text）
PARAGRAPH_QUOTE_CHARS = 20
# 位置太近的两个节拍视为重复（秒）
BEAT_EPS = 0.5

# ---- 留白（hold）：段落之间插入一段「人声停、别的声音独占」，旁白整体后推 ----
# 这是成片时长大于原音频的唯一来源：插入多少秒，片子就长多少秒
HOLD_DEFAULT_SECONDS = 5.0
HOLD_MIN_SECONDS = 2.0
HOLD_MAX_SECONDS = 12.0
# 留白插入点与段落边界允许的偏差（秒）：超出就跳过这处留白，绝不切在句子中间
HOLD_SNAP_SECONDS = 2.0
# 留白期间谁在响：音乐继续铺底 / 环境声独占 / 音效独占 / 完全静音
HOLD_SOLO_CHOICES = (ROLE_MUSIC, ROLE_AMBIENCE, ROLE_SFX, "none")

# 转场音效优先用这些关键字挑素材（whoosh / 转场风声），挑不到就取最短的音效
TRANSITION_HINTS = ("whoosh", "woosh", "swish", "swoosh", "transition", "riser", "wind")

# 中性转场：只有风声 / 气流类不抢戏。鼓点、riser、喜剧音效即使压低也会盖住朗读，
# 而且与文稿内容没有任何关系（实测 llm 模式曾全片复用同一条喜剧鼓点）
NEUTRAL_TRANSITION_HINTS = ("whoosh", "woosh", "swish", "swoosh", "air", "sweep")
# 素材库把「呼啸 / 风声 / 气流」判成事件或来源标签时，比文件名更可靠
NEUTRAL_TRANSITION_TAGS = ("呼啸", "风声", "气流", "空气", "转场")

# 两处转场至少隔开这么多秒，否则连着两下 whoosh 反而更突兀
TRANSITION_MIN_GAP = 10.0


def _is_neutral_transition(unit: AudioUnit) -> bool:
    """
    中性转场：没有情绪色彩的气流声。

    先看素材库标签（``事件·呼啸`` / ``来源·风声``），再看文件名里的
    whoosh / air / sweep；鼓点、riser、喜剧音效两类都不沾，一律排除。
    """
    labels = [tag.name for tag in (unit.tag_details or ()) if tag.reliable]
    for label in labels or list(unit.tags):
        if any(hint in label for hint in NEUTRAL_TRANSITION_TAGS):
            return True
    name = unit.name.lower()
    return any(hint in name for hint in NEUTRAL_TRANSITION_HINTS)


def pick_transition_sfx(
    units: Sequence[AudioUnit], neutral_only: bool = True
) -> Optional[AudioUnit]:
    """
    挑转场音效。

    ``neutral_only``（默认）只在中性风声 / 气流类里取最短的一条，池里没有中性素材
    就不挂（返回 None）——宁可不挂，也不要拿鼓点盖朗读。关掉时退回旧规则：
    转场类里最短的 → 名字带 whoosh 的音效 → 最短音效。

    两种编排模式（llm / embedding）共用这一份规则。
    """
    transitions = [unit for unit in units if unit.role == ROLE_TRANSITION]
    if neutral_only:
        neutral = [unit for unit in transitions if _is_neutral_transition(unit)]
        if not neutral:
            # 库里没把转场单独判成一类时，退回音效里名字像风声音效的那些
            neutral = [
                unit
                for unit in units
                if unit.role == ROLE_SFX and _is_neutral_transition(unit)
            ]
        return min(neutral, key=lambda unit: unit.duration) if neutral else None
    if transitions:
        return min(transitions, key=lambda unit: unit.duration)

    candidates = [unit for unit in units if unit.role == ROLE_SFX]
    if not candidates:
        return None
    hinted = [
        unit
        for unit in candidates
        if any(hint in unit.name.lower() for hint in TRANSITION_HINTS)
    ]
    pool = hinted or candidates
    return min(pool, key=lambda unit: unit.duration)


def shift_point(point: float, holds: Sequence[Dict[str, Any]]) -> float:
    """
    旁白源时间 → 项目时间：加上它之前所有留白的累计。

    留白把后面的内容整体后推，所以画面切点、转场音效都必须走这个映射，
    否则切点会落在人声中间。
    """
    return float(point) + sum(
        float(hold["seconds"])
        for hold in holds
        if float(hold["source_at"]) <= float(point) + 1e-6
    )


_PUNCT = set(
    "，。！？、；：,.!?;:\"'“”‘’（）()[]【】《》〈〉「」『』…—～~·` \t\n\r"
)


def _excerpt(text: str, limit: int = 200) -> str:
    """报错时截一段原文，避免把整篇回复打出来"""
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def _norm(text: str) -> str:
    """去掉标点与空白，只留可比对的字（模型抄摘句时常漏标点）"""
    return "".join(ch for ch in (text or "") if ch not in _PUNCT)


# ---------------------------------------------------------------------------
# 提示词
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """你是一位给长篇解说/口播视频做声音设计的资深 sound designer。
你做的不是"配背景音乐"，而是设计一条与人声并行的第二叙事线：什么时候进、什么时候退、什么时候彻底安静。

三层声音各有职责，各自独立，不要每段都齐上：
- music    情绪底色，承担"观众此刻该有什么感受"
- ambience 空间与场景，告诉观众"这是哪里"（室内 / 街道 / 雨夜 / 人群）
- sfx      标点与动作，只在具体动作、概念强调、转折处点一下，是句号/感叹号，不是背景

必须遵守的设计原则（按重要性排序）：
1. 克制优先。全片大部分时间是「只有人声」或「人声 + 一层薄底」；三层同时叠满只允许出现在极少数关键节点。
2. 音乐要有进点与出点，不是从片头铺到片尾。论述最密、最需要观众自己思考的段落可以完全不给音乐——无声本身就是设计。
3. 一首曲子尽量覆盖 2~3 个连续节拍（在相邻节拍写同一个 unit，程序会自动接成一段、接缝处不淡出）。只在情绪或场景真正转折时换曲；全片换曲一般不超过 3~4 次。
4. 清单里的音乐与环境声都是「可以循环」的素材（时长太短、内部有大段静音的不会出现在清单里；素材自带的淡入淡出会被自动裁掉），比节拍短时会循环铺满；音效是一次性播放，按自身长度出现，不要指望它填满整段。
   清单每行依次是：编号 | 时长、响度、BPM、可循环长度、标签 | 名称（描述）。挑之前先看这些硬指标：时长为几秒的音效放不进几十秒的段；响度已经很高的素材别再抬增益；BPM 和语速差太远的曲子会打架。
5. 同一场景的环境声要延续（相邻节拍沿用同一条），场景变化时才换。
6. 音效是标点：一个节拍最多 2 个，且要落在具体动作或关键概念上；纯论述段落通常一个都不要。优先放在留白或句间停顿处——压在朗读上的音效会被自动压 6dB，冲击感白白损失。
7. 人声永远是主角，但**不要用 gain_db 去定电平**：程序已经按素材自身响度把音乐归一到 -28dB、环境声 -24dB、音效 -20dB（都低于人声），你给的 gain_db 只是 ±3dB 的微调——想更靠后给 -3，想更靠前给 +3，超出会被夹住。层次靠「给不给、给几层」控制，不要靠大幅增益。
8. 整体结构要有听觉弧线：开场建立（轻、留白多）→ 展开（一层底铺开）→ 高潮或转折（层次最满，或突然全部撤掉留白）→ 收束（收回安静）。
9. 转场留白（hold）：在章节、话题或情绪真正转折的段落后面，可以让「人声停一拍」，让某一路声音独占 3~8 秒（音乐的尾音、环境声、或一个音效）。这一拍不是静音，是换气：它把后面的人声整体往后推，成片因此比原音频更长。全片 2~5 处即可，只在真的需要停顿的地方插——每段都插会把语流拖垮。
10. 转场音效（transition）：只在章节切换、场景跳转、明显的时间/空间跳跃那一拍给 "transition": true，程序会挂一条中性风声（不带情绪、不抢朗读）。全片 3~8 处即可；普通段落切换不要给——每拍都给会盖住朗读，片子也会显得吵。

典型的覆盖比例（不是硬指标，按内容判断）：音乐大约覆盖全片 50%~70% 的时长；环境声集中在 1~2 个场景；音效全片 2~4 处；留白 2~5 处；转场音效 3~8 处；至少留 1~2 个节拍完全无声（三种都给 null）。

节拍划分跟随内容：场景切换、话题转折、情绪或论证层级变化处切开，一般 4~10 个节拍。
每个节拍的 "quote" 必须是文稿里逐字出现的一句开头文字（10~20 字），供程序定位时间；不要改写、不要加省略号、不要拼接两处。
只能从给定素材库里选，"unit" 用素材前面的编号（含 # 也行），不要编造、不要拿同一条素材当两种角色用。

先通盘设计，再输出：先用 "design" 写一段整片听觉弧线的设计说明（什么在什么时候进、为什么），然后逐节拍给选择。
只输出一个 JSON 对象，不要在 JSON 前后写任何解释文字。"""

_OUTPUT_SHAPE = """输出格式（严格 JSON）：
{
  "design": "整片听觉弧线的一段说明：开场怎么建立、哪里换曲、哪里留白、高潮怎么处理",
  "beats": [
    {
      "quote": "该节拍起点的原文摘句",
      "mood": "一句话说明这段的情绪与场景",
      "why": "这一拍为什么选这些素材（一句话，会写进工程文件备查）",
      "music":    {"unit": "素材编号", "gain_db": -8, "fade_in": 2.0, "fade_out": 3.0},
      "ambience": {"unit": "素材编号", "gain_db": -16},
      "sfx": [{"unit": "素材编号", "offset": 0.0, "gain_db": -3}],
      "hold": {"seconds": 5.0, "solo": "music | ambience | sfx | none", "unit": "solo=sfx 时占位的音效编号（可省）", "why": "为什么这里要停一拍"},
      "transition": "true 表示这一拍结束时给一个中性风声转场；不要时给 null"
    }
  ]
}
不需要的声音给 null（sfx 给 []）。节拍后面不留白时 hold 给 null；不给转场时 transition 给 null。
hold.seconds 会被限制在 2~12 秒；solo 省略时按 music 处理（音乐继续、人声停）。所有字段名保持英文。"""


def loop_window(unit: AudioUnit) -> Optional[Tuple[float, float]]:
    """
    循环用的素材窗口 (源起点, 长度)；不能循环时返回 None。

    窗口会自动裁掉素材自带的淡入淡出：循环的接缝在「尾 → 头」之间，
    留着淡出淡入每圈都会掉一次音量。
    """
    minimum = LOOP_MIN_SECONDS.get(unit.role)
    if minimum is None:
        return None
    head = max(0.0, unit.fade_in or 0.0)
    tail = max(0.0, unit.fade_out or 0.0)
    length = unit.duration - head - tail
    if length < minimum:
        return None
    if (unit.silence_ratio or 0.0) > LOOP_MAX_SILENCE:
        return None
    return (unit.start + head, length)


def loop_eligible(unit: AudioUnit) -> bool:
    """这条素材能不能循环铺满比它长的段落（音效是一次性播放，永远不算）"""
    return loop_window(unit) is not None


MAX_CATALOG_TAGS = 5
# 描述里剥掉技术参数后，最多补充多少个语义词（标签已覆盖的不再重复）
MAX_EXTRA_WORDS = 6

# 素材库的描述以技术参数为主：``时长 15.0s / 44.1kHz / 2声道 / 响度 -30.5 dBFS /
# 峰值 -4.4 dBFS / 静音 0% / 淡入 0.1s / 谱质心 2670Hz / 风格：雨声、雷声``。
# 清单里已经单独列了时长和响度，这些字段再念一遍只会把真正的语义挤掉。
DESCRIPTION_NOISE = (
    "时长",
    "kHz",
    "声道",
    "响度",
    "峰值",
    "静音",
    "淡入",
    "淡出",
    "谱质心",
    "谱滚降",
    "过零",
    "比特率",
    "采样",
    "BPM",
    "RMS",
)


def _catalog_facts(unit: AudioUnit) -> str:
    """
    清单里的硬信息：时长 / 响度 / BPM / 可循环长度 / 标签。

    模型只看得见文字，给不了它「这条音效多长、这条曲铺不铺得满」就只能瞎选：
    时长决定能不能盖住一段，响度决定要不要再加增益，可循环长度决定要不要循环。
    """
    facts: List[str] = [f"{unit.duration:.1f}s"]
    if unit.loudness_db is not None:
        facts.append(f"响度 {unit.loudness_db:.1f}dB")
    if unit.bpm is not None:
        facts.append(f"{unit.bpm:.0f}BPM")
    if unit.role == ROLE_SFX:
        facts.append("一次性")
    else:
        window = loop_window(unit)
        if window is not None:
            facts.append(f"可循环 {window[1]:.1f}s")
    labels = _tag_summary(unit)
    if labels:
        facts.append(labels)
    return " | ".join(facts)


def semantic_description(text: str) -> str:
    """
    从素材库的技术化描述里取出语义部分。

    ``时长 15.0s / 44.1kHz / … / 谱质心 877Hz / 风格：钢琴、合唱、古典``
    → ``钢琴、合唱、古典``。没有「风格：」标记时按 ``/`` 切段、丢掉含技术参数的段
    （自由文本描述会整段保留）。
    """
    raw = (text or "").strip().replace("\n", " ")
    if not raw:
        return ""
    for sep in ("风格：", "风格:"):
        if sep in raw:
            return raw.split(sep, 1)[1].strip(" /、，,")
    parts = [part.strip() for part in raw.split("/")]
    kept = [part for part in parts if part and not any(k in part for k in DESCRIPTION_NOISE)]
    return "、".join(kept)


def _description_extra(unit: AudioUnit) -> str:
    """描述里标签还没说到的语义词（避免同一件事说两遍）"""
    text = semantic_description(unit.description)
    if not text:
        return ""
    labels = {tag.name for tag in (unit.tag_details or ()) if tag.reliable} or set(unit.tags)
    words = [word.strip() for word in re.split(r"[、，,/]+", text) if word.strip()]
    extra = [word for word in words if word not in labels]
    return "、".join(extra[:MAX_EXTRA_WORDS])


def catalog_line(unit: AudioUnit) -> str:
    """素材清单的一行：``#编号 | 时长/响度/标签 | 文件名（描述补充）``"""
    extra = _description_extra(unit)
    detail = unit.name + (f"（{extra}）" if extra else "")
    return f"  #{unit.audio_id} | {_catalog_facts(unit)} | {detail}"


def _tag_summary(unit: AudioUnit) -> str:
    """
    把标签压成一行给模型看：``标签 来源·雨声、事件·滴水``。

    素材库按维度独立判定，``uncertain`` 是「维度内前两名太近」的可疑标签——
    当成事实告诉模型会让它把噪声当特征（例如把雨声说成雷声），所以只放
    confirmed / detected。维度名一起给，模型才知道「钢琴」是乐器、「沉思」是情绪。
    """
    details = [tag for tag in (unit.tag_details or ()) if tag.reliable]
    if not details:
        return ""
    # 同一维度合并：来源·雨声/雷声 比 来源·雨声、来源·雷声 省字也更好读
    grouped: Dict[str, List[str]] = {}
    for tag in details[:MAX_CATALOG_TAGS]:
        grouped.setdefault(tag.category, []).append(tag.name)
    parts = [
        f"{category}·{'/'.join(names)}" if category else "/".join(names)
        for category, names in grouped.items()
    ]
    return "标签 " + "、".join(parts)


def _catalog(units: Sequence[AudioUnit]) -> str:
    """素材清单（按角色分组），编号就是 AudioUnit.audio_id"""
    lines: List[str] = []
    for role, title in (
        (ROLE_MUSIC, "音乐 music"),
        (ROLE_AMBIENCE, "环境声 ambience"),
        (ROLE_SFX, "音效 sfx"),
    ):
        items = [
            unit
            for unit in units
            if unit.role == role and (role == ROLE_SFX or loop_eligible(unit))
        ]
        if not items:
            continue
        lines.append(f"【{title}】")
        for unit in items:
            lines.append(catalog_line(unit))
        lines.append("")
    return "\n".join(lines).strip()


def build_messages(
    script_text: str, units: Sequence[AudioUnit], total: float
) -> List[Dict[str, str]]:
    """拼两条消息：系统提示 + （素材清单 + 输出格式 + 文稿）"""
    if not (script_text or "").strip():
        raise ValueError("生成编排脚本需要原文稿（assets/audio/*.txt）")
    catalog = _catalog(units)
    if not catalog:
        raise ValueError("素材库里没有可用的音乐 / 环境声 / 音效（先跑 semantic-video 分类）")
    user = (
        f"成片总时长约 {total:.1f} 秒。\n\n"
        f"素材库：\n{catalog}\n\n"
        f"{_OUTPUT_SHAPE}\n\n"
        f"文稿：\n{script_text.strip()}"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# 解析模型输出
# ---------------------------------------------------------------------------

def parse_script(text: str) -> List[Dict[str, Any]]:
    """
    从模型回复里取出 beats 列表（不含整片设计说明）。

    容忍 ```json 代码块与前后解释文字；结构不对直接报错（不猜、不降级成默认编排）。
    """
    return parse_script_document(text)["beats"]


def parse_script_document(text: str) -> Dict[str, Any]:
    """
    解析整份编排脚本：{"design": 整片设计说明, "beats": [...]}。

    design 只给人看（会写进 YAML 注释），解析失败不影响节拍。
    """
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"模型回复里没有 JSON 对象: {_excerpt(raw)}")
    try:
        data = json.loads(raw[start : end + 1])
    except ValueError as error:
        raise ValueError(f"模型回复的 JSON 解析失败: {error}") from error

    beats = data.get("beats") if isinstance(data, dict) else None
    if not isinstance(beats, list) or not beats:
        raise ValueError("模型回复里没有 beats 数组")

    cleaned: List[Dict[str, Any]] = []
    for index, beat in enumerate(beats):
        if not isinstance(beat, dict):
            raise ValueError(f"第 {index + 1} 个节拍不是对象")
        quote = str(beat.get("quote") or "").strip()
        if not quote:
            raise ValueError(f"第 {index + 1} 个节拍缺少 quote（原文摘句）")
        cleaned.append(
            {
                "quote": quote,
                "mood": str(beat.get("mood") or "").strip(),
                "why": str(beat.get("why") or "").strip(),
                "music": _choice(beat.get("music")),
                "ambience": _choice(beat.get("ambience")),
                "sfx": _sfx_list(beat.get("sfx")),
                "hold": _hold(beat.get("hold")),
                "transition": _flag(beat.get("transition")),
            }
        )
    return {"design": str(data.get("design") or "").strip(), "beats": cleaned}


def _unit_key(value) -> str:
    """
    素材编号归一。

    清单里编号带 ``#``（``#147-0``），模型经常把这个前缀一起抄回来，
    这里剥掉再比对；全角 ``＃`` 同理。
    """
    return str(value or "").strip().lstrip("#＃").strip()


def _choice(raw) -> Optional[Dict[str, Any]]:
    """单个选择（music / ambience）；null 或不合法都当没有"""
    if not isinstance(raw, dict):
        return None
    unit = _unit_key(raw.get("unit"))
    if not unit:
        return None
    return {**raw, "unit": unit}


def _beat_reason(beat: Dict[str, Any]) -> str:
    """选材理由：模型给的 why 优先，退化到 mood"""
    return str(beat.get("why") or beat.get("mood") or "").strip()


def _selection(method: str, reason: str = "", model: str = "") -> Dict[str, Any]:
    """结构化选材依据（写进工程文件，只用于追溯）"""
    item: Dict[str, Any] = {"method": method}
    if reason:
        item["reason"] = reason
    if model:
        item["model"] = model
    return item


def _flag(raw) -> bool:
    """模型给的开关字段：true / \"true\" / 1 都算真，其余（含 null）算假"""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return raw > 0
    return str(raw or "").strip().lower() in ("true", "yes", "1", "on")


def _hold(raw) -> Optional[Dict[str, Any]]:
    """
    留白规格归一：秒数夹到 2~12，solo 认不出就按 music（音乐继续、人声停）。

    模型给 0 / 负数 / 非对象都视为「这段不留白」。
    """
    if not isinstance(raw, dict):
        return None
    seconds = _float(raw.get("seconds"), 0.0)
    if seconds <= 0:
        return None
    solo = str(raw.get("solo") or ROLE_MUSIC).strip().lower()
    if solo not in HOLD_SOLO_CHOICES:
        solo = ROLE_MUSIC
    spec: Dict[str, Any] = {
        "seconds": min(max(seconds, HOLD_MIN_SECONDS), HOLD_MAX_SECONDS),
        "solo": solo,
        "why": str(raw.get("why") or "").strip(),
    }
    unit = _unit_key(raw.get("unit"))
    if unit:
        spec["unit"] = unit
    return spec


def _sfx_list(raw) -> List[Dict[str, Any]]:
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    items: List[Dict[str, Any]] = []
    for entry in raw[:MAX_SFX_PER_BEAT]:
        choice = _choice(entry)
        if choice is not None:
            items.append(choice)
    return items


# ---------------------------------------------------------------------------
# 摘句 → 时间
# ---------------------------------------------------------------------------

def resolve_beats(
    beats: Sequence[Dict[str, Any]],
    cues: Sequence,
    total: float,
    script_text: str = "",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    把每个节拍的摘句定位成秒，得到 [{"quote", "mood", "start", "end", "length", ...}]。

    定位优先级：字幕文本 → 均分兜底（没字幕时按摘句在文稿里的位置比例估算）。
    定位不到的节拍会被丢掉并记一条告警。
    """
    chars, times = _char_timeline(cues)
    script_norm = _norm(script_text)
    warnings: List[str] = []
    located: List[Dict[str, Any]] = []

    for index, beat in enumerate(beats):
        when = _locate(beat["quote"], chars, times)
        if when is None and script_norm:
            when = _locate_by_position(beat["quote"], script_norm, total)
            if when is not None:
                warnings.append(
                    f"节拍 {index + 1}（{beat['quote'][:12]}…）没在字幕里找到，"
                    f"按文稿位置估算为 {when:.2f}s"
                )
        if when is None:
            warnings.append(f"节拍 {index + 1}（{beat['quote'][:12]}…）定位失败，已跳过")
            continue
        located.append({**beat, "start": max(0.0, min(float(when), total))})

    located.sort(key=lambda item: item["start"])
    # 位置太近的节拍只留第一个（模型偶尔把一句话拆成两拍）
    deduped: List[Dict[str, Any]] = []
    for beat in located:
        if deduped and beat["start"] - deduped[-1]["start"] < BEAT_EPS:
            warnings.append(
                f"节拍「{beat['quote'][:12]}…」与前一个太近（<{BEAT_EPS}s），已合并"
            )
            continue
        deduped.append(beat)

    for position, beat in enumerate(deduped):
        end = deduped[position + 1]["start"] if position + 1 < len(deduped) else total
        beat["end"] = max(beat["start"], min(float(end), total))
        beat["length"] = beat["end"] - beat["start"]
    return deduped, warnings


def paragraph_beats(
    script_text: str,
    cues: Sequence,
    total: float,
    quote_chars: int = PARAGRAPH_QUOTE_CHARS,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    文稿段落 → 时间节拍（``audio.mode=embedding`` 的段落来源）。

    不调模型：直接按空行切段，每段首句当「摘句」，交给 ``resolve_beats`` 在字幕里对回秒数。
    每个节拍额外带 ``text``（整段原文），供向量检索用；``quote`` 只用于定位。

    参数:
        script_text: 原文稿全文
        cues: 字幕（有则可以精确到句，没有则按文稿字符位置线性估算）
        total: 项目总时长（秒）
        quote_chars: 摘句取段首多少字（越长越不容易撞车，越短越容易命中）

    返回:
        (beats, warnings)：beats 每项含 quote / text / start / end / length
    """
    paragraphs = [line for line in parse_paragraphs(script_text or "") if line.strip()]
    beats: List[Dict[str, Any]] = [
        {"quote": line[:quote_chars], "text": line, "mood": ""}
        for line in paragraphs
    ]
    return resolve_beats(beats, cues, total, script_text=script_text)


def _char_timeline(cues: Sequence) -> Tuple[str, List[float]]:
    """字幕的「字符 → 时间」索引（去标点后逐字对齐）"""
    chars: List[str] = []
    times: List[float] = []
    for cue in cues or ():
        text = _norm(getattr(cue, "text", "") or "")
        start = float(getattr(cue, "start", 0.0) or 0.0)
        for char in text:
            chars.append(char)
            times.append(start)
    return "".join(chars), times


def _locate(quote: str, chars: str, times: Sequence[float]) -> Optional[float]:
    """在字幕字符流里找摘句（找不到就逐级缩短前缀）"""
    needle = _norm(quote)
    if not needle or not chars:
        return None
    for length in (len(needle),) + QUOTE_PREFIXES:
        if length <= 0 or length > len(needle):
            continue
        position = chars.find(needle[:length])
        if position >= 0:
            return times[position]
    return None


def _locate_by_position(quote: str, script_norm: str, total: float) -> Optional[float]:
    """没有字幕时按「摘句在文稿里的字符位置」线性估算时间"""
    needle = _norm(quote)
    if not needle or not script_norm or total <= 0:
        return None
    for length in (len(needle),) + QUOTE_PREFIXES:
        if length <= 0 or length > len(needle):
            continue
        position = script_norm.find(needle[:length])
        if position >= 0:
            return total * position / max(1, len(script_norm))
    return None


# ---------------------------------------------------------------------------
# 编排脚本 → 工程
# ---------------------------------------------------------------------------

def _paragraph_boundaries(
    script_text: str, cues: Sequence, total: float
) -> List[float]:
    """
    段落起点（旁白源时间）：留白只能插在这些位置上。

    旁白是一条连续录音，切点必须落在段落之间；模型给的节拍末尾若不在段落边界，
    由 ``apply_holds`` 吸附或跳过。
    """
    if not script_text or total <= 0:
        return []
    beats, _ = paragraph_beats(script_text, cues, total)
    return [float(beat["start"]) for beat in beats]


def apply_holds(
    beats: Sequence[Dict[str, Any]],
    total: float,
    warnings: Optional[List[str]] = None,
    boundaries: Sequence[float] = (),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """
    按节拍的 ``hold`` 插入留白，返回重排后的节拍与新的总时长。

    节拍 i 之后留白 s 秒 → 后面所有内容（旁白、音乐、音效、字幕、画面格子）
    整体后移 s 秒。成片时长 = 旁白时长 + 留白总和，这就是「转场独占时间」。

    留白只能在**段落之间**：旁白是一条连续录音，切在句子中间会听出「话被掐断」。
    给了 ``boundaries``（段落起点）就把插入点吸附到最近的段落边界；偏得太远
    （超过 ``HOLD_SNAP_SECONDS``）说明模型标错了位置，这一处直接不留白。

    参数:
        beats: 已定位的节拍（``start`` / ``end`` 为旁白源时间，可带 ``hold``）
        total: 旁白总时长（源时间）
        warnings: 告警收集
        boundaries: 段落起点（源时间），空序列表示不做吸附

    返回:
        (placed, holds, total_out)
        placed：每个节拍多出 ``timeline_start`` / ``timeline_end`` / ``hold``
        holds ：每项含 index / source_at / start / end / seconds / solo（时间轴时间）
    """
    warnings = warnings if warnings is not None else []
    placed: List[Dict[str, Any]] = []
    holds: List[Dict[str, Any]] = []

    for index, beat in enumerate(beats):
        spec = _hold(beat.get("hold"))
        if spec is None:
            continue
        end = float(beat["end"])
        at = _snap_to_boundary(end, boundaries, total, spec, index + 1, warnings)
        if at is None:
            continue
        holds.append(
            {
                "index": index,
                "source_at": at,
                "seconds": spec["seconds"],
                "solo": spec["solo"],
                "why": spec.get("why", ""),
                **({"unit": spec["unit"]} if spec.get("unit") else {}),
            }
        )

    holds.sort(key=lambda hold: hold["source_at"])

    def shift_at(point: float, inclusive: bool) -> float:
        """这个源时间点之前累计插入的留白（inclusive=False 时不含恰在此点的）"""
        if inclusive:
            return sum(h["seconds"] for h in holds if h["source_at"] <= point + 1e-6)
        return sum(h["seconds"] for h in holds if h["source_at"] < point - 1e-6)

    for hold in holds:
        hold["start"] = hold["source_at"] + shift_at(hold["source_at"], inclusive=False)
        hold["end"] = hold["start"] + hold["seconds"]

    by_index = {hold["index"]: hold for hold in holds}
    for index, beat in enumerate(beats):
        start = float(beat["start"])
        end = float(beat["end"])
        item = dict(beat)
        item["timeline_start"] = start + shift_at(start, inclusive=True)
        item["timeline_end"] = end + shift_at(end, inclusive=False)
        item["hold"] = by_index.get(index)
        placed.append(item)

    total_out = float(total) + sum(hold["seconds"] for hold in holds)
    return placed, holds, total_out


def _snap_to_boundary(
    end: float,
    boundaries: Sequence[float],
    total: float,
    spec: Dict[str, Any],
    number: int,
    warnings: List[str],
) -> Optional[float]:
    """
    把留白插入点吸附到它前面最近的段落边界（只往前吸，不往后挪）。

    只往前吸是安全的：节拍末尾比真实段落边界晚一点，说明那点尾巴本来就是段间
    静音；往后吸会把留白插进下一段已经开口的内容里，音乐也就断不干净。

    没有边界信息时原样返回；离得太远就放弃这一处留白并告警——
    宁可少一次停顿，也不要把话切在句子中间。
    """
    if not boundaries:
        return end
    candidate = None
    for boundary in boundaries:
        point = float(boundary)
        if point <= 0.0 or point >= float(total) - 1e-6:
            continue
        if point <= end + 1e-6 and (candidate is None or point > candidate):
            candidate = point
    if candidate is None:
        return end
    gap = end - candidate
    if gap <= HOLD_SNAP_SECONDS:
        return candidate
    warnings.append(
        f"第 {number} 个节拍的留白点 {end:.1f}s 不在段落边界上"
        f"（前一个段落边界是 {candidate:.1f}s，差 {gap:.1f}s），已跳过这一处留白"
    )
    return None


def split_narration(
    clips: Sequence[AudioClip],
    total: float,
    holds: Sequence[Dict[str, Any]],
    warnings: List[str],
) -> List[AudioClip]:
    """
    把旁白母带按留白切开：每段的起点 = 源起点 + 它之前的留白累计。

    旁白是单条文件，留白靠「切段 + 各自后移」实现，所以中间那几秒是真的没人声。
    """
    if not clips:
        return []
    if len(clips) > 1:
        warnings.append("旁白给了多段剪辑，留白重排只处理第一段")
    master = clips[0]
    span = min(float(master.duration), float(total)) if total > 0 else float(master.duration)
    cuts = sorted(
        {
            round(float(hold["source_at"]), 3)
            for hold in holds
            if 0.0 < float(hold["source_at"]) < span - 1e-6
        }
    )
    points = [0.0] + cuts + [span]

    pieces: List[AudioClip] = []
    for start, end in zip(points, points[1:]):
        if end - start <= 0.05:
            continue
        shift = sum(
            float(hold["seconds"])
            for hold in holds
            if float(hold["source_at"]) <= start + 1e-6
        )
        pieces.append(
            AudioClip(
                path=master.path,
                duration=end - start,
                timeline_start=start + shift,
                source_start=master.source_start + start,
                label=master.label,
            )
        )
    return pieces


def _segment_end(
    beat: Dict[str, Any],
    role: str,
    following: Optional[Dict[str, Any]],
) -> float:
    """
    这一段音乐 / 环境声该铺到哪。

    有留白时：独占的那一路铺满留白（solo == role），其他路在留白前止住——
    「停一拍」靠的就是音乐真的断了，而不是被压小。
    """
    hold = beat.get("hold")
    if hold:
        if hold["solo"] == role:
            return float(hold["end"]) if following is None else float(following["timeline_start"])
        limit = float(following["timeline_start"]) if following else float(beat["timeline_end"])
        return min(limit, float(hold["start"]))
    return float(following["timeline_start"]) if following else float(beat["timeline_end"])


def _resolve_hold_units(
    placed: Sequence[Dict[str, Any]],
    holds: Sequence[Dict[str, Any]],
    by_id: Dict[str, AudioUnit],
    warnings: List[str],
) -> None:
    """solo=sfx 的留白要有一条音效占位；给不出可用素材就降级为音乐铺底"""
    for hold in holds:
        if hold["solo"] != ROLE_SFX:
            continue
        unit = by_id.get(_unit_key(hold.get("unit"))) if hold.get("unit") else None
        if unit is None:
            beat = placed[hold["index"]]
            for choice in beat.get("sfx") or []:
                candidate = by_id.get(_unit_key(choice.get("unit")))
                if candidate is not None:
                    unit = candidate
                    break
        if unit is None:
            hold["solo"] = ROLE_MUSIC
            warnings.append(
                f"{hold['start']:.1f}s 的留白要音效独占，但没有可用的音效素材，改为音乐铺底"
            )
            continue
        hold["unit"] = str(unit.audio_id)


def script_to_project(
    beats: Sequence[Dict[str, Any]],
    units: Sequence[AudioUnit],
    name: str,
    total: float,
    narration_clips: Sequence[AudioClip] = (),
    model_name: str = "",
    boundaries: Sequence[float] = (),
) -> Tuple[AudioProject, List[str]]:
    """
    把定位好的节拍变成 AudioProject：音乐 / 环境声按节拍成段，音效挂节拍内偏移。

    先按 ``hold`` 重排时间轴（旁白切段后移、总时长变长），再落各轨道：
    音乐与环境声是「段落化」的，同一素材在相邻节拍连续出现时接成一段。

    转场音效只挂在模型标了 ``transition: true`` 的节拍上（挂在节拍末尾），
    素材从中性风声里挑；模型不标就不挂——每格都挂会盖住朗读。
    """
    by_id = {str(unit.audio_id): unit for unit in units}
    warnings: List[str] = []
    placed, holds, total_out = apply_holds(beats, total, warnings, boundaries)
    _resolve_hold_units(placed, holds, by_id, warnings)
    _print_holds(holds, float(total), total_out)

    project = AudioProject(name=name, duration=total_out if total_out > 0 else None)

    narration = project.ensure_track(ROLE_NARRATION)
    narration.clips.extend(split_narration(narration_clips, total, holds, warnings))

    for role in (ROLE_MUSIC, ROLE_AMBIENCE):
        segments = _merge_segments(placed, role, by_id, warnings)
        if not segments:
            continue
        track = project.ensure_track(role)
        for segment in segments:
            clip = _clip_from_segment(segment, role, total_out, warnings, model_name)
            track.clips.append(clip)
            _warn_repetition(clip, role, warnings)

    sfx_clips: List[AudioClip] = []
    for index, beat in enumerate(placed):
        for choice in beat.get("sfx") or []:
            unit = _unit_for(choice, by_id, warnings, f"节拍 {index + 1} 的音效")
            if unit is None:
                continue
            offset = _float(choice.get("offset"), 0.0)
            start = min(float(beat["timeline_start"]) + max(0.0, offset), total_out)
            length = min(unit.duration, float(beat["timeline_end"]) - start, total_out - start)
            if length <= 0.05:
                continue
            gain, fade_in, fade_out = _levels(choice, role=ROLE_SFX, unit=unit)
            sfx_clips.append(
                _sfx_clip(
                    unit, start, length, gain, fade_in, fade_out,
                    selection=_selection("llm", _beat_reason(beat), model_name),
                )
            )

    for hold in holds:
        if hold["solo"] != ROLE_SFX:
            continue
        unit = by_id.get(str(hold.get("unit")))
        if unit is None:
            continue
        start = float(hold["start"])
        length = min(unit.duration, float(hold["end"]) - start, total_out - start)
        if length <= 0.05:
            warnings.append(
                f"{start:.1f}s 的留白要音效独占，但素材「{unit.name}」比留白还长，已跳过"
            )
            continue
        sfx_clips.append(
            _sfx_clip(
                unit, start, length,
                _normalized_gain(unit, ROLE_SFX), 0.0, min(0.2, length / 2),
                selection=_selection("rule", "留白期间由这条音效独占"),
            )
        )

    if sfx_clips:
        project.ensure_track(ROLE_SFX).clips.extend(
            sorted(sfx_clips, key=lambda clip: clip.timeline_start)
        )

    transition = pick_transition_sfx(units)
    if transition is not None and total_out > 0:
        transition_clips: List[AudioClip] = []
        previous_at: Optional[float] = None
        for beat in placed:
            if not beat.get("transition"):
                continue
            at = float(beat["timeline_end"])
            if at <= 0 or at >= total_out:
                continue
            if previous_at is not None and at - previous_at < TRANSITION_MIN_GAP:
                continue
            previous_at = at
            start = at - transition.duration
            if start < 0:
                continue
            transition_clips.append(
                AudioClip(
                    path=transition.path,
                    duration=transition.duration,
                    timeline_start=start,
                    source_start=transition.start,
                    gain_db=_normalized_gain(transition, ROLE_TRANSITION),
                    label=transition.name,
                    asset_id=transition.asset_id,
                    unit_id=transition.unit_id,
                    selection=_selection(
                        "rule", "模型标记的转场点，取中性风声里最短的一条"
                    ),
                )
            )
        if transition_clips:
            project.ensure_track(ROLE_TRANSITION).clips.extend(transition_clips)

    return project, warnings


def _sfx_clip(
    unit: AudioUnit,
    start: float,
    length: float,
    gain_db: float,
    fade_in: float,
    fade_out: float,
    selection: Optional[Dict[str, Any]] = None,
) -> AudioClip:
    """一条一次性音效剪辑（长度已由调用方夹到段落 / 留白之内）"""
    return AudioClip(
        path=unit.path,
        duration=min(length, unit.duration),
        timeline_start=start,
        source_start=unit.start,
        gain_db=gain_db,
        fade_in=min(fade_in, 0.2),
        fade_out=min(fade_out, length / 2),
        loop=False,
        label=unit.name,
        asset_id=unit.asset_id,
        unit_id=unit.unit_id,
        selection=selection,
    )


def _print_holds(
    holds: Sequence[Dict[str, Any]], total: float, total_out: float
) -> None:
    """留白是成片变长的唯一来源，必须让人看见它插在哪、谁在响"""
    if not holds:
        return
    labels = {
        ROLE_MUSIC: "音乐铺底",
        ROLE_AMBIENCE: "环境声独占",
        ROLE_SFX: "音效独占",
        "none": "完全静音",
    }
    every = "、".join(
        f"{hold['start']:.1f}s 起 {hold['seconds']:.1f}s（{labels.get(hold['solo'], hold['solo'])}）"
        for hold in holds
    )
    inserted = total_out - total
    print(f"编排脚本留白: {len(holds)} 处共 {inserted:.1f}s：{every}")
    print(f"编排脚本总长: {total_out:.2f}s（旁白 {total:.2f}s + 留白 {inserted:.2f}s）")


def _merge_segments(
    beats: Sequence[Dict[str, Any]],
    role: str,
    by_id: Dict[str, AudioUnit],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    """逐节拍取该角色的选择，相邻同素材的接成一段（时间用重排后的时间轴）"""
    segments: List[Dict[str, Any]] = []
    for index, beat in enumerate(beats):
        choice = beat.get(role)
        if not choice:
            continue
        unit = _unit_for(
            choice, by_id, warnings, f"节拍 {index + 1} 的{_ROLE_LABELS.get(role, role)}"
        )
        if unit is None:
            continue
        gain, fade_in, fade_out = _levels(choice, role, unit)
        start = float(beat["timeline_start"])
        following = beats[index + 1] if index + 1 < len(beats) else None
        end = _segment_end(beat, role, following)
        if end - start <= 0.05:
            continue
        previous = segments[-1] if segments else None
        if (
            previous is not None
            and previous["unit"] is unit
            and abs(previous["end"] - start) < 0.02
        ):
            previous["end"] = end
            previous["fade_out"] = fade_out
            continue
        segments.append(
            {
                "unit": unit,
                "start": start,
                "end": end,
                "gain_db": gain,
                "fade_in": fade_in,
                "fade_out": fade_out,
                "reason": _beat_reason(beat),
            }
        )
    return segments


def _clip_from_segment(
    segment: Dict[str, Any],
    role: str,
    total: float,
    warnings: List[str],
    model_name: str = "",
) -> AudioClip:
    """
    一段音乐 / 环境声 → 剪辑。

    素材不够长时循环铺满；但只有「合适循环」的素材才允许循环 —— 不合适的话
    宁可放完素材本身留白，也不硬循环（循环一段带淡出的短素材很难听）。
    """
    unit: AudioUnit = segment["unit"]
    start = segment["start"]
    length = min(segment["end"] - start, float(total) - start)
    length = max(length, 0.05)
    loop = length > unit.duration + 1e-3
    source_start, source_length = unit.start, None
    if loop:
        window = loop_window(unit)
        if window is None:
            warnings.append(
                f"{_ROLE_LABELS.get(role, role)}「{unit.name}」只有 {unit.duration:.1f}s "
                f"且不适合循环，{start:.1f}s 这一段只播素材本身，后面留白"
            )
            length = unit.duration
            loop = False
        else:
            source_start, source_length = window
    return AudioClip(
        path=unit.path,
        duration=length,
        timeline_start=start,
        source_start=source_start,
        source_length=source_length,
        gain_db=segment["gain_db"],
        fade_in=min(segment["fade_in"], length / 2),
        fade_out=min(segment["fade_out"], length / 2),
        loop=loop,
        label=unit.name,
        asset_id=unit.asset_id,
        unit_id=unit.unit_id,
        selection=_selection("llm", segment.get("reason", ""), model_name),
    )


def _warn_repetition(clip: AudioClip, role: str, warnings: List[str]) -> None:
    """素材段比段落短太多时会听出明显重复，审核时提示一句"""
    if not clip.loop:
        return
    rounds = clip.duration / max(clip.material_length, 1e-6)
    if rounds >= 3.0:
        warnings.append(
            f"{_ROLE_LABELS.get(role, role)}「{clip.label}」素材段只有 "
            f"{clip.material_length:.1f}s，要在 {clip.timeline_start:.1f}s 处循环约 "
            f"{rounds:.0f} 次，听感可能单调"
        )


def _unit_for(
    choice: Dict[str, Any],
    by_id: Dict[str, AudioUnit],
    warnings: List[str],
    where: str,
) -> Optional[AudioUnit]:
    key = _unit_key(choice.get("unit"))
    unit = by_id.get(key)
    if unit is None:
        warnings.append(f"{where} 引用了不存在的素材编号 #{key}，已跳过")
    return unit


def _levels(
    choice: Dict[str, Any], role: str, unit: Optional[AudioUnit] = None
) -> Tuple[float, float, float]:
    """
    增益与淡入淡出（都做范围保护）。

    增益不采信模型给的绝对值：先按素材自身 ``loudness_db`` 归一到该轨道的目标电平，
    模型的 ``gain_db`` 只当 ±3dB 微调。否则同一部片里会忽大忽小（实测差 11dB）。
    """
    gain = _normalized_gain(unit, role, choice)
    default_in, default_out = DEFAULT_FADE.get(role, (0.0, 0.0))
    fade_in = max(0.0, _float(choice.get("fade_in"), default_in))
    fade_out = max(0.0, _float(choice.get("fade_out"), default_out))
    return gain, fade_in, fade_out


def _normalized_gain(
    unit: Optional[AudioUnit], role: str, choice: Optional[Dict[str, Any]] = None
) -> float:
    """目标电平 - 素材响度 + 模型微调（±3dB），结果夹进 GAIN_RANGE"""
    target = TARGET_LOUDNESS.get(role, -24.0)
    loudness = FALLBACK_LOUDNESS_DB
    if unit is not None and unit.loudness_db is not None:
        loudness = float(unit.loudness_db)
    trim = 0.0
    if choice is not None and choice.get("gain_db") not in (None, ""):
        trim = min(
            max(_float(choice.get("gain_db"), 0.0), -GAIN_TRIM_LIMIT), GAIN_TRIM_LIMIT
        )
    low, high = GAIN_RANGE
    return min(max(target - loudness + trim, low), high)


def _float(value, default: float) -> float:
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


# ---------------------------------------------------------------------------
# 一站式：文稿 → 规格文件
# ---------------------------------------------------------------------------

def generate_script(
    units: Sequence[AudioUnit],
    script_text: str,
    cues: Sequence,
    total: float,
    narration_path: str,
    narration_duration: float,
    name: str,
    out_path: str,
    llm_config: LLMConfig,
    chat_fn=chat,
) -> Dict[str, Any]:
    """
    调模型生成编排脚本，落盘成工程规格（给人工审核）。

    返回:
        {"path", "project", "beats", "warnings"}
    """
    messages = build_messages(script_text, units, total)
    print(f"编排脚本: 请求模型 {llm_config.model}（素材 {len(units)} 条，文稿 {len(script_text)} 字）")
    reply = chat_fn(messages, llm_config)
    document = parse_script_document(reply)
    beats, design = document["beats"], document["design"]
    print(f"编排脚本: 模型给出 {len(beats)} 个节拍")
    if design:
        print(f"编排脚本设计说明: {design}")

    located, warnings = resolve_beats(beats, cues, total, script_text=script_text)
    narration = AudioClip(
        path=narration_path,
        duration=float(narration_duration),
        timeline_start=0.0,
        label=_basename(narration_path),
    )
    project, more = script_to_project(
        located,
        units,
        name,
        total,
        [narration],
        model_name=llm_config.model,
        boundaries=_paragraph_boundaries(script_text, cues, total),
    )
    warnings.extend(more)
    path = save_spec(project, out_path)
    _prepend_comment(path, design)
    _print_summary(project, located, warnings)
    return {
        "path": path,
        "project": project,
        "beats": located,
        "design": design,
        "warnings": warnings,
    }


def _prepend_comment(path: str, text: str) -> None:
    """把设计说明写成 YAML 注释头：人看得到，导入时被忽略"""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return
    with open(path, "r", encoding="utf-8") as handle:
        body = handle.read()
    header = "".join(f"# {line}\n" for line in lines) + "#\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header + body)


def _print_summary(
    project: AudioProject, beats: Sequence[Dict[str, Any]], warnings: Sequence[str]
) -> None:
    print("编排脚本节拍：")
    for index, beat in enumerate(beats):
        mood = f"（{beat['mood']}）" if beat.get("mood") else ""
        print(f"  {index + 1:2d}. {beat['start']:7.2f}-{beat['end']:7.2f}s {beat['quote'][:20]}{mood}")
    print("编排脚本轨道：")
    for track in project.tracks:
        print(f"  {track.role}: {len(track.clips)} 段")
    for line in warnings:
        print(f"警告: {line}")


def _basename(path: str) -> str:
    return re.split(r"[\\/]", path or "")[-1]


__all__ = [
    "SCRIPT_ROLES",
    "PARAGRAPH_QUOTE_CHARS",
    "HOLD_DEFAULT_SECONDS",
    "HOLD_MAX_SECONDS",
    "HOLD_MIN_SECONDS",
    "HOLD_SOLO_CHOICES",
    "apply_holds",
    "build_messages",
    "loop_eligible",
    "loop_window",
    "paragraph_beats",
    "pick_transition_sfx",
    "script_to_project",
    "shift_point",
    "split_narration",
    "generate_script",
    "parse_script",
    "parse_script_document",
    "resolve_beats",
]
