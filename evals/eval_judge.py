"""
切片匹配度自动判分：同一批旁白，同一批候选，比较三档选片策略。

为什么不用 eval_match.py：那份标注的候选池是按「仅描述」向量建的，只能给纯向量
打分。当前链路是「描述+事实+标签」向量 + FTS + 素材策略 + 模型重排，标注池覆盖不到。

做法（与 eval_match 的盲标思路一致）：
    1. 每段取三档方案各自的候选并集作为池子（跨档去重，池子里看不出谁选的）；
    2. 一次调用让模型给池子里每个画面打 0/1/2；
    3. 三档各自从池子里取自己的选择，用同一份分数算指标，因此可比。

三档:
    纯向量        只用「描述+事实+标签」向量排序
    +素材策略     按段落素材需求过滤/降权后排序
    +模型重排     策略排序后再让模型挑一次（完整链路）

用法:
    python3 evals/eval_judge.py                 # 全部段落
    python3 evals/eval_judge.py --limit 8       # 只跑前 8 段（省钱）
    python3 evals/eval_judge.py --save out.json # 存明细，便于逐条核对

分数: 0 = 出戏 / 1 = 可接受 / 2 = 明显贴题
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from genvideo.audio.llm import chat, config_from_dict  # noqa: E402
from genvideo.clip_director import TOP_K  # noqa: E402
from genvideo.generate import _diversify_windows, _overlap_report  # noqa: E402
from genvideo.clip_director import (  # noqa: E402
    _load_json,
    apply_pick,
    clip_facts,
    describe_for_prompt,
    direct_texts,
    rerank_candidates,
)
from genvideo.config import load_config  # noqa: E402
from genvideo.utils import clip_utils as cu  # noqa: E402
from genvideo.utils.clip_policy import (  # noqa: E402
    adjust_options,
    materials_for_grids,
    resolve as resolve_policy,
)

DATASET_SIZE = 20

JUDGE_SYSTEM = """你是严格的视频剪辑审片人。给定若干段口播旁白，以及每段的候选画面，判断每个画面配那段旁白是否会出戏。

可能一次给你多段旁白：每段的候选编号形如「3-2」，前一个数表示第几段旁白，后一个数是该段内的候选序号。

判分标准：
2 = 明显贴题：画面主体、环境氛围、情绪与这段话对得上，放在这段旁白下不会有更合适的选择。
1 = 可接受：不违和，能看下去，但换一张更好的也可以。
0 = 出戏：画面主体或情绪与旁白冲突；或画面里带明显字幕/文字/水印/口播人脸，观众会注意到。

注意：这是解说片的背景画面，不要求字面复现旁白的词，气氛与场景对得上比字面对应更重要。
id 原样抄候选编号（如 "3-2"），每段的每个候选都要给分，不要漏。
只输出一个 JSON 对象：{"grades": [{"id": "3-2", "grade": 2, "why": "一句话理由"}]}
不要在 JSON 前后写任何解释。"""

# 判分时给描述更多字数：审片需要看清主体和构图，额度太小会误判「画面看不懂」
JUDGE_PROMPT = {
    "description_limits": {"场景": 60, "人物": 40, "动作": 60, "叙事": 50},
    "description_fallback_limit": 120,
    "fields": ["type", "shot", "framing", "movement", "light", "text", "audio"],
}


def _paragraphs(path: str) -> list:
    with open(path, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    lines = [line for line in lines if len(line) >= 30]
    if len(lines) <= DATASET_SIZE:
        return lines
    step = len(lines) / DATASET_SIZE
    return [lines[int(index * step)] for index in range(DATASET_SIZE)]


JUDGE_BATCH = 5   # 一次判几段：把 20 段压成 4 次调用，判分本身不该成为开销


def _body(items: list) -> str:
    """items: [(段落号, 旁白, [clip, ...]), ...]，一次请求判多段，编号是「段落-候选」"""
    lines = []
    for paragraph, (number, text, options) in enumerate(items, start=1):
        lines.append(f"【第 {number} 段旁白】{text.strip()}")
        lines.append("候选画面：")
        for position, clip in enumerate(options, start=1):
            description = describe_for_prompt(clip, JUDGE_PROMPT) or "（无描述）"
            facts = clip_facts(clip, JUDGE_PROMPT)
            film = clip.video_name or os.path.basename(clip.video_path)
            lines.append(
                f"  {number}-{position} {description} | {clip.duration:.1f}s | {film}"
            )
            if facts:
                lines.append(f"     库内事实：{facts}")
        lines.append("")
    return "\n".join(lines).strip()


def _parse(reply: str, sizes: dict) -> dict:
    """解析成 {段落号: {候选下标: (分数, 理由)}}；编号形如 "3-2"，也容忍 "3 2" / "画面3-2" """
    try:
        document = _load_json(reply, "匹配度判分")
    except Exception:
        return {}
    grades: dict = {}
    for item in document.get("grades") or []:
        numbers = re.findall(r"\d+", str(item.get("id") or ""))
        if len(numbers) < 2:
            continue
        paragraph, position = int(numbers[0]), int(numbers[1])
        if paragraph not in sizes or not 1 <= position <= sizes[paragraph]:
            continue
        try:
            grade = int(item.get("grade"))
        except (TypeError, ValueError):
            continue
        if grade not in (0, 1, 2):
            continue
        grades.setdefault(paragraph, {})[position - 1] = (
            grade,
            str(item.get("why") or "").strip(),
        )
    return grades


CALLS = {"judge": 0}


def judge_batch(items: list, llm_config) -> dict:
    """
    一次调用判多段（items: [(段落号, 旁白, [clip...])]），省 LLM 调用数。

    解析不出时补一次，仍失败就返回空——调用方只补判缺的那几段，不整批重跑。
    """
    CALLS["judge"] += 1
    sizes = {number: len(options) for number, _text, options in items}
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": _body(items)},
    ]
    grades = _parse(chat(messages, llm_config, label="匹配度判分"), sizes)
    if grades:
        return grades
    retry = messages + [
        {"role": "assistant", "content": "（上面格式不对）"},
        {
            "role": "user",
            "content": '只输出 {"grades": [{"id": "1-1", "grade": 2, "why": "…"}]} 这样的 JSON，id 是「段落-候选」。',
        },
    ]
    return _parse(chat(retry, llm_config, label="匹配度判分"), sizes)


def _variants(paragraphs, clips, database, llm_config, top_k, audio_file, batch=0, window=0,
              quota=0):
    """batch=0 用默认分批（8 格/次）；给大值则一次请求选完全部段落"""
    """三档选片各自的候选排序（都用完整候选列表，便于按同一份分数取指标）"""
    retrieval = database.get("retrieval") or {}
    clip_text = cu.normalize_clip_text(retrieval.get("clip_text"))
    cache_path = cu.embedding_cache_path(
        os.path.join(ROOT, database["cache_dir"]), clip_text
    )
    vector = cu.rank_clips(
        paragraphs, clips, database["model"], cache_path=cache_path, clip_text=clip_text
    )

    with open(audio_file, encoding="utf-8") as handle:
        script_text = handle.read()
    _texts, sections, _design = direct_texts(
        paragraphs,
        script_text,
        llm_config,
        prompt_config=database.get("prompt") or {},
        library=clips,
    )
    materials = materials_for_grids(sections, len(vector))
    policies = [
        resolve_policy(material, database.get("screen_text_filter") or {})
        for material in materials
    ]
    adjusted = []
    for options, grid_policy in zip(vector, policies):
        kept, _dropped, fallback = adjust_options(options, grid_policy)
        adjusted.append(options if fallback else kept)

    if quota >= 0 and window_or_default(window):
        size = window_or_default(window)
        before, _, _, _ = _overlap_report(adjusted, window=size)
        if quota > 0:
            adjusted, moved, _ranks = _diversify_windows(
                adjusted, window=size, max_shared=min(1.0, quota / size),
                texts=paragraphs,
            )
        else:
            moved = 0
        after, top, heavy, _ = _overlap_report(adjusted, window=size)
        print(
            f"  候选重合: 平均 {before:.0%} → {after:.0%}（最高 {top:.0%}，≥60% {heavy} 对）"
            + (f"，让位 {moved} 条共享候选" if moved else "，未去重")
        )

    rerank_kwargs = {}
    if batch > 0:
        rerank_kwargs["batch"] = batch
    if window > 0:
        rerank_kwargs["top_k"] = window   # 消融实验：强制每格候选数
    picks = rerank_candidates(
        paragraphs,
        adjusted,
        llm_config,
        library={clip.clip_id: clip for clip in clips},
        prompt_config=database.get("prompt") or {},
        **rerank_kwargs,
    )
    reranked = [
        apply_pick(options, picks.get(index), None) for index, options in enumerate(adjusted)
    ]
    print(f"  视觉策略: {len(sections)} 段意图；模型重排: 采纳 {len(picks)}/{len(adjusted)} 段")
    return {"纯向量": vector, "+素材策略": adjusted, "+模型重排": reranked}, clip_text


def window_or_default(window: int) -> int:
    """消融时用指定的窗口，不给就用生产默认 TOP_K"""
    return window if window > 0 else TOP_K


def _grid_texts_from_html(path: str) -> list:
    """从上一版预览页里取回真实格子文本：消融要在生产分布上做，不能只用示例段落"""
    import re

    with open(path, encoding="utf-8") as handle:
        html = handle.read()
    cells = re.findall(r'<div class="srt"><span class="label">字幕</span>(.*?)</div>', html, re.S)
    texts = []
    for cell in cells:
        text = re.sub(r"<[^>]+>", "", cell).split("｜画面意图")[0].strip()
        if text:
            texts.append(text)
    return texts


def run(limit: int, top_k: int, save: str | None, batch: int = 0, window: int = 0,
        quota: int = 0, texts_html: str = "") -> None:
    cfg = load_config()
    database = cfg["media"]["database"]
    clips = cu.load_clips(database["db"])
    audio_file = os.path.join(ROOT, "assets", "audio", "audio.txt")
    paragraphs = (
        _grid_texts_from_html(texts_html) if texts_html else _paragraphs(audio_file)
    )
    if limit > 0:
        paragraphs = paragraphs[:limit]

    print(f"段落 {len(paragraphs)} 段，每段取前 {top_k} 候选入池，模型 {database['model']}")
    llm_config = config_from_dict(cfg.get("llm") or {})
    # 判分用 temperature=0：判分是测量，不该自带随机性（选片仍按 config 的 0.2）
    judge_config = dataclasses.replace(llm_config, temperature=0.0)
    variants, clip_text = _variants(
        paragraphs, clips, database, llm_config, top_k, audio_file, batch, window, quota
    )

    by_id = {clip.clip_id: clip for clip in clips}
    records = []
    stats = {
        name: {"top1": 0.0, "best": 0.0, "usable": 0, "apt": 0, "cap_hit": 0, "n": 0}
        for name in variants
    }

    # 先把每段的池子建好，再按 JUDGE_BATCH 段合并成一次调用（省 LLM 交互数）
    pools = []
    for index in range(len(paragraphs)):
        pool_ids, pool = [], []
        for name in variants:
            for clip, _score in variants[name][index][:top_k]:
                if clip.clip_id not in pool_ids:
                    pool_ids.append(clip.clip_id)
                    pool.append(by_id.get(clip.clip_id, clip))
        pools.append(pool)

    graded: dict = {}
    for start in range(0, len(paragraphs), JUDGE_BATCH):
        block = range(start, min(start + JUDGE_BATCH, len(paragraphs)))
        items = [
            (index + 1, paragraphs[index], pools[index])
            for index in block
        ]
        result = judge_batch(items, judge_config)
        graded.update(result)
        print(f"  判分: 第 {start + 1}-{block[-1] + 1} 段，返回 {len(result)} 段分数")

    # 只补判缺的那几段（一次一段），不整批重跑
    missing = [index for index in range(len(paragraphs)) if index + 1 not in graded]
    if missing:
        print(f"  补判 {len(missing)} 段（批内漏判，单独再判一次）")
        for index in missing:
            result = judge_batch(
                [(index + 1, paragraphs[index], pools[index])], judge_config
            )
            graded.update(result)

    for index, text in enumerate(paragraphs):
        pool = pools[index]
        grades = graded.get(index + 1) or {}
        if not grades:
            print(f"  #{index + 1}: 判分失败（模型没给出可用分数），跳过")
            continue
        grade_of = {pool[key].clip_id: grades[key][0] for key in grades}

        row = {"index": index, "text": text, "picks": {}}
        for name, ranked in variants.items():
            chosen = ranked[index][0][0].clip_id
            grade = grade_of.get(chosen)
            if grade is None:          # 该档选中的画面没进池（理论上不会发生）
                continue
            entry = stats[name]
            entry["n"] += 1
            entry["top1"] += grade
            entry["usable"] += 1 if grade >= 1 else 0
            entry["apt"] += 1 if grade == 2 else 0
            best = max(
                (grade_of.get(clip.clip_id, -1) for clip, _s in ranked[index][:top_k]),
                default=grade,
            )
            if best < 0:
                best = grade
            entry["best"] += best
            entry["cap_hit"] += 1 if best == 2 else 0
            row["picks"][name] = {"clip": chosen, "grade": grade, "best_in_pool": best}

        marks = " ".join(
            f"{name}={row['picks'][name]['grade']}" for name in variants if name in row["picks"]
        )
        records.append(row)
        print(f"  #{index + 1}: {marks}")

    print()
    header = f"{'方案':12s} {'顶1均分':>7s} {'可用@1':>7s} {'贴切@1':>7s} {'前K上限':>7s} {'前K有贴切':>9s} {'排序损失':>8s}"
    print(header)
    print("-" * len(header))
    for name, entry in stats.items():
        n = max(entry["n"], 1)
        print(
            f"{name:12s} {entry['top1'] / n:7.2f} {entry['usable'] / n:7.1%} "
            f"{entry['apt'] / n:7.1%} {entry['best'] / n:7.2f} {entry['cap_hit'] / n:8.1%} "
            f"{(entry['best'] - entry['top1']) / n:8.2f}"
        )
    print(f"\n判分段落 {len(records)}/{len(paragraphs)}，切片向量口径「{cu.CLIP_TEXT_LABELS.get(clip_text, clip_text)}」")
    per_call = batch if batch > 0 else 8
    print(
        f"本次 LLM 调用: 判分 {CALLS['judge']} 次"
        f"（另有策略 1 次 + 重排 {max(1, (len(paragraphs) + per_call - 1) // per_call)} 次）"
    )
    print("排序损失 = 前K上限 − 顶1均分：越大说明好画面被排在后面浪费了（问题在排序，不在召回）")

    if save:
        with open(save, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "clip_text": clip_text,
                    "model": database["model"],
                    "top_k": top_k,
                    "stats": {
                        name: dict(entry, top1_mean=entry["top1"] / max(entry["n"], 1))
                        for name, entry in stats.items()
                    },
                    "records": records,
                },
                handle, ensure_ascii=False, indent=2,
            )
        print(f"明细写入 {save}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="切片匹配度自动判分（三档对照）")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 段（0 = 全部）")
    parser.add_argument("--top-k", type=int, default=3, help="每档取前几个候选入池")
    parser.add_argument("--save", default=None, help="把明细存成 json")
    parser.add_argument(
        "--window", type=int, default=0,
        help="重排时每格给几个候选（0 = 用代码默认；消融实验用）",
    )
    parser.add_argument(
        "--quota", type=int, default=0,
        help="相邻格最多共享几条候选（0 = 不去重；生产默认 4）",
    )
    parser.add_argument(
        "--texts-html", default="",
        help="从预览页取真实格子文本（在生产分布上做消融，例如 output/preview/index.html）",
    )
    parser.add_argument(
        "--batch", type=int, default=0,
        help="重排一次选几段（0 = 用默认 8 格/次；给大值就是一次全选）",
    )
    args = parser.parse_args()
    run(
        args.limit, max(args.top_k, 1), args.save, args.batch, args.window,
        args.quota, args.texts_html,
    )
