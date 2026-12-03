"""
切片匹配度自动判分：一段旁白 × 它的前 3 个候选画面，让模型打 0/1/2。

为什么不用 eval_match.py：那份标注的候选池是按「仅描述」向量建的，只能给纯向量
打分。当前链路是「描述+事实+标签」向量 + FTS + 素材策略 + 模型重排，标注池覆盖不到。

这里换一个更直接的问题：**用户看到的这一帧，配这段旁白会不会出戏**。
同时给前 3 名打分，于是一张表里能同时读出两件事：

    顶1 分数   = 用户实际看到的质量
    前3 最好分 = 召回的上限（好画面有没有被召回来）
    两者之差   = 排序与选择的损失（召回到了但没选中）

用法:
    python3 evals/eval_judge.py                 # 全部段落，前 3 候选
    python3 evals/eval_judge.py --limit 8       # 只跑前 8 段（省钱）
    python3 evals/eval_judge.py --top-k 1       # 只看顶 1
    python3 evals/eval_judge.py --save out.json # 存明细，便于逐条核对

分数: 0 = 出戏 / 1 = 可接受 / 2 = 明显贴题
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from genvideo.audio.llm import chat, config_from_dict  # noqa: E402
from genvideo.clip_director import (  # noqa: E402
    _load_json,
    clip_facts,
    describe_for_prompt,
)
from genvideo.config import load_config  # noqa: E402
from genvideo.utils import clip_utils as cu  # noqa: E402

DATASET_SIZE = 20
JUDGE_SYSTEM = """你是严格的视频剪辑审片人。给定一段口播旁白与几个候选画面，判断每个画面配这段旁白是否会出戏。

判分标准：
2 = 明显贴题：画面主体、环境氛围、情绪与这段话对得上，放在这段旁白下不会有更合适的选择。
1 = 可接受：不违和，能看下去，但换一张更好的也可以。
0 = 出戏：画面主体或情绪与旁白冲突；或画面里带明显字幕/文字/水印/口播人脸，观众会注意到。

注意：这是解说片的背景画面，不要求字面复现旁白的词，气氛与场景对得上比字面对应更重要。
只输出一个 JSON 对象：{"grades": [{"id": "画面编号", "grade": 0, "why": "一句话理由"}]}
不要在 JSON 前后写任何解释。"""


def _paragraphs(path: str) -> list:
    with open(path, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    lines = [line for line in lines if len(line) >= 30]
    if len(lines) <= DATASET_SIZE:
        return lines
    step = len(lines) / DATASET_SIZE
    return [lines[int(index * step)] for index in range(DATASET_SIZE)]


def _body(text: str, options: list) -> str:
    lines = [f"旁白：{text.strip()}", "", "候选画面："]
    for number, (clip, _score) in enumerate(options, start=1):
        description = describe_for_prompt(clip) or "（无描述）"
        facts = clip_facts(clip)
        film = clip.video_name or os.path.basename(clip.video_path)
        lines.append(f"#{number} {description} | {clip.duration:.1f}s | {film}")
        if facts:
            lines.append(f"   库内事实：{facts}")
    return "\n".join(lines)


def judge(text: str, options: list, llm_config) -> dict:
    """一次调用判一段旁白的全部候选，返回 {编号下标: (分数, 理由)}"""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": _body(text, options)},
    ]
    reply = chat(messages, llm_config)
    document = _load_json(reply, "匹配度判分")
    grades = {}
    for item in document.get("grades") or []:
        raw = str(item.get("id") or "").strip().lstrip("#")
        if not raw.isdigit():
            continue
        index = int(raw) - 1
        if not 0 <= index < len(options):
            continue
        try:
            grade = int(item.get("grade"))
        except (TypeError, ValueError):
            continue
        if grade not in (0, 1, 2):
            continue
        grades[index] = (grade, str(item.get("why") or "").strip())
    return grades


def run(limit: int, top_k: int, save: str | None) -> None:
    cfg = load_config()
    database = cfg["media"]["database"]
    retrieval = database.get("retrieval") or {}
    clips = cu.load_clips(database["db"])
    paragraphs = _paragraphs(os.path.join(ROOT, "assets", "audio", "audio.txt"))
    if limit > 0:
        paragraphs = paragraphs[:limit]

    clip_text = cu.normalize_clip_text(retrieval.get("clip_text"))
    cache_path = cu.embedding_cache_path(
        os.path.join(ROOT, database["cache_dir"]), clip_text
    )
    print(
        f"段落 {len(paragraphs)} 段，每段前 {top_k} 候选，切片向量口径 "
        f"「{cu.CLIP_TEXT_LABELS.get(clip_text, clip_text)}」，模型 {database['model']}"
    )
    ranked = cu.rank_clips(
        paragraphs, clips, database["model"], cache_path=cache_path, clip_text=clip_text
    )
    llm_config = config_from_dict(cfg.get("llm") or {})

    records = []
    top1_sum = best_sum = 0.0
    usable = apt = recall_hit = 0
    for index, text in enumerate(paragraphs):
        options = ranked[index][:top_k]
        grades = judge(text, options, llm_config)
        if not grades:
            print(f"  #{index + 1}: 判分失败（模型没给出可用分数），跳过")
            continue
        best_index = max(grades, key=lambda key: grades[key][0])
        top1_grade = grades.get(0, (None, ""))[0]
        best_grade = grades[best_index][0]
        record = {
            "index": index,
            "text": text,
            "top1": options[0][0].clip_id if options else None,
            "grades": {
                str(key + 1): {
                    "clip": options[key][0].clip_id,
                    "film": options[key][0].video_name,
                    "grade": value[0],
                    "why": value[1],
                }
                for key, value in sorted(grades.items())
            },
        }
        records.append(record)
        if top1_grade is not None:
            top1_sum += top1_grade
            usable += 1 if top1_grade >= 1 else 0
            apt += 1 if top1_grade == 2 else 0
        best_sum += best_grade
        recall_hit += 1 if best_grade == 2 else 0
        marker = "" if best_index == 0 else f"  ← 更好的在第 {best_index + 1} 名"
        print(
            f"  #{index + 1}: 顶1={top1_grade} 前{top_k}最好={best_grade}{marker}"
            f"  {grades[best_index][1][:40]}"
        )

    total = max(len(records), 1)
    print()
    print(f"顶1 均分 {top1_sum / total:.2f} | 可用@1 {usable / total:.1%} | 贴切@1 {apt / total:.1%}")
    print(f"前{top_k} 上限均分 {best_sum / total:.2f} | 前{top_k} 内有贴切 {recall_hit / total:.1%}")
    print(f"排序损失 {(best_sum - top1_sum) / total:+.2f}（上限与顶1 之差，越大说明排在后面浪费了好画面）")

    if save:
        with open(save, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "clip_text": clip_text,
                    "model": database["model"],
                    "top_k": top_k,
                    "records": records,
                },
                handle, ensure_ascii=False, indent=2,
            )
        print(f"明细写入 {save}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="切片匹配度自动判分")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 段（0 = 全部）")
    parser.add_argument("--top-k", type=int, default=3, help="每段判前几个候选")
    parser.add_argument("--save", default=None, help="把明细存成 json")
    args = parser.parse_args()
    run(args.limit, max(args.top_k, 1), args.save)
