"""切片匹配评测：真实旁白段落 × 候选切片，按人工标注算相关性 + 去重指标。

库里没有 ground truth，只能人工标注「这个画面配这段旁白会不会出戏」。
标注池取候选的并集（盲标：不给出来自哪个方案），同一份标注可以公平地
给任意选片策略打分。

用法:
    python3 evals/eval_match.py build     # 生成候选池（labels 留空，待标注）
    python3 evals/eval_match.py score     # 按标注算各方案指标
    python3 evals/eval_match.py probe     # 列出未标注的选中候选（补标注用）

标注: 在 match_eval.json 的 labels 里给候选打 0（不搭）/ 1（中性可接受）/ 2（明显贴题），
键是 "段落序号|clip_id"。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from genvideo.config import load_config
from genvideo.utils import clip_utils as cu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_FILE = os.path.join(ROOT, "evals", "match_eval.json")
DATASET_SIZE = 20      # 标注段落数（从全部段落里均匀抽）
TOP_K = 5              # 建池时每个策略取前几个候选


def _paragraphs(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    lines = [line for line in lines if len(line) >= 30]
    if len(lines) <= DATASET_SIZE:
        return lines
    step = len(lines) / DATASET_SIZE
    return [lines[int(i * step)] for i in range(DATASET_SIZE)]


def _load_context():
    cfg = load_config()
    database = cfg["media"]["database"]
    clips = cu.load_clips(database["db"])
    paragraphs = _paragraphs(os.path.join(ROOT, "assets", "audio", "audio.txt"))
    # 评测基线固定在「仅描述」口径：现有 205 条标注的候选池就是按它建的，
    # 换成「描述+标签」会让标注与候选池错位、分数不可比。
    cache_path = cu.embedding_cache_path(
        os.path.join(ROOT, database["cache_dir"]), cu.CLIP_TEXT_DESCRIPTION
    )
    return database, clips, paragraphs, cache_path


def _select(ranked, used_clips, used_videos, rotate):
    """按顺序挑一个没用过的片段；rotate 时优先没出现过的影片"""
    options = ranked
    if rotate and used_videos:
        fresh = [item for item in ranked if item[0].video_id not in used_videos]
        if fresh:
            options = fresh + [item for item in ranked if item[0].video_id in used_videos]
    for clip, score in options:
        if clip.clip_id not in used_clips:
            return clip, score
    return options[0]


def _run(paragraphs, ranked, rotate):
    """按给定的选片策略走一遍全部段落，返回 (选中的 clip, 得分) 列表"""
    used_clips, used_videos = set(), set()
    picked = []
    for options in ranked:
        clip, score = _select(options, used_clips, used_videos, rotate)
        used_clips.add(clip.clip_id)
        used_videos.add(clip.video_id)
        picked.append((clip, score))
    return picked


def strategies() -> dict:
    return {"baseline": False, "rotate": True}


def build() -> None:
    if os.path.exists(EVAL_FILE):
        with open(EVAL_FILE, encoding="utf-8") as fh:
            if (json.load(fh).get("labels") or {}):
                raise SystemExit(
                    f"{EVAL_FILE} 已有标注，build 会覆盖掉。要重建请先备份或删除该文件。"
                )
    database, clips, paragraphs, cache_path = _load_context()
    ranked = cu.rank_clips(
        paragraphs, clips, database["model"], cache_path=cache_path,
        clip_text=cu.CLIP_TEXT_DESCRIPTION,
    )

    entries = []
    for index, text in enumerate(paragraphs):
        seen, pool = set(), []
        for name, rotate in strategies().items():
            picked = _run(paragraphs, ranked, rotate)
            # 单段视角：用全片策略的选中结果 + 该段原始 top-K 一起进池
            for clip, _score in ranked[index][:TOP_K]:
                if clip.clip_id in seen:
                    continue
                seen.add(clip.clip_id)
                pool.append({
                    "id": clip.clip_id,
                    "film": clip.video_name or os.path.basename(clip.video_path),
                    "desc": " ".join((clip.description or "").split())[:96],
                })
            clip, _score = picked[index]
            if clip.clip_id not in seen:
                seen.add(clip.clip_id)
                pool.append({
                    "id": clip.clip_id,
                    "film": clip.video_name or os.path.basename(clip.video_path),
                    "desc": " ".join((clip.description or "").split())[:96],
                })
        order = np.random.RandomState(20261129).permutation(len(pool))
        entries.append({
            "index": index,
            "text": text,
            "pool": [pool[int(i)] for i in order],
        })

    with open(EVAL_FILE, "w", encoding="utf-8") as fh:
        json.dump(
            {"model": database["model"], "paragraphs": entries, "labels": {}},
            fh, ensure_ascii=False, indent=2,
        )
    total = sum(len(entry["pool"]) for entry in entries)
    print(f"写入 {EVAL_FILE}")
    print(f"段落 {len(entries)} 段，候选 {total} 条")
    print('下一步: 在 labels 里给每个候选打 0/1/2，键为 "段落序号|clip_id"')


def load_eval() -> dict:
    if not os.path.exists(EVAL_FILE):
        raise SystemExit(f"缺少评测集: {EVAL_FILE}（先跑 build）")
    with open(EVAL_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def _ranked_for_eval(data):
    database, clips, paragraphs, cache_path = _load_context()
    ranked = cu.rank_clips(
        [entry["text"] for entry in data["paragraphs"]], clips, database["model"],
        cache_path=cache_path,
        clip_text=cu.CLIP_TEXT_DESCRIPTION,
    )
    return database, by_id(clips), ranked


def by_id(clips):
    return {clip.clip_id: clip for clip in clips}


def probe() -> None:
    """打印各策略选中但还没标注的候选，供补标注"""
    data = load_eval()
    labels = data.get("labels") or {}
    _database, clips_by_id, ranked = _ranked_for_eval(data)
    del clips_by_id
    for name, rotate in strategies().items():
        picked = _run([e["text"] for e in data["paragraphs"]], ranked, rotate)
        lack = []
        for entry, (clip, _score) in zip(data["paragraphs"], picked):
            if f"{entry['index']}|{clip.clip_id}" not in labels:
                lack.append((entry["index"], clip))
        print(f"\n[{name}] 未标注 {len(lack)} 条")
        for index, clip in lack:
            desc = " ".join((clip.description or "").split())[:76]
            print(f'  "{index}|{clip.clip_id}": ?,   # {desc}')


def score() -> None:
    data = load_eval()
    labels = data.get("labels") or {}
    if not labels:
        raise SystemExit("评测集还没标注（labels 为空）")

    database, _clips_by_id, ranked = _ranked_for_eval(data)
    print(f"评测集: {len(data['paragraphs'])} 段，已标注 {len(labels)} 条，模型 {database['model']}\n")
    header = (
        f"{'方案':10s} {'可用@1':>7s} {'贴切@1':>7s} {'均分@1':>7s} "
        f"{'覆盖':>6s} {'片段数':>6s} {'影片数':>6s} {'重复次':>6s} {'同片相邻':>7s}"
    )
    print(header)
    print("-" * len(header))
    for name, rotate in strategies().items():
        picked = _run([e["text"] for e in data["paragraphs"]], ranked, rotate)
        usable = apt = 0
        grade_sum = 0.0
        covered = 0
        for entry, (clip, _score) in zip(data["paragraphs"], picked):
            key = f"{entry['index']}|{clip.clip_id}"
            if key not in labels:
                continue
            covered += 1
            grade = int(labels[key])
            grade_sum += grade
            if grade >= 1:
                usable += 1
            if grade == 2:
                apt += 1
        n = len(data["paragraphs"])
        films = [clip.video_id for clip, _score in picked]
        clips_used = [clip.clip_id for clip, _score in picked]
        adjacent = sum(1 for a, b in zip(films, films[1:]) if a == b)
        reuse = max((clips_used.count(cid) for cid in set(clips_used)), default=0)
        base = max(covered, 1)
        print(
            f"{name:10s} {usable / base:7.1%} {apt / base:7.1%} {grade_sum / base:7.2f} "
            f"{covered:3d}/{n:<2d} {len(set(clips_used)):6d} {len(set(films)):6d} "
            f"{reuse:6d} {adjacent:7d}"
        )


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "score"
    if command == "build":
        build()
    elif command == "score":
        score()
    elif command == "probe":
        probe()
    else:
        raise SystemExit("用法: python3 evals/eval_match.py [build|score|probe]")
