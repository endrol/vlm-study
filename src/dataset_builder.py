#!/usr/bin/env python3
"""Build a unified Floorplan JSON + Spatial QA dataset and push to private HF Hub.

Sources:
1. BinniesHK-AI/floorplan-vlm-sft-dataset-flat (real architectural floor plans -> structured JSON)
2. jotamunz/synthetic-floorplans-qa (512x512 floor plans -> spatial QA in JSON format)

Both sources retain their official train/validation/test splits to guarantee zero image leakage.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value, load_dataset
from huggingface_hub import HfApi
from PIL import Image

from prompts import FLOORPLAN_JSON_USER_PROMPT, SYSTEM_PROMPT, make_qa_user_prompt


def resize_rgb_jpeg(img: Image.Image, max_side: int) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, optimize=True)
    return buf.getvalue()


def summarize_binnies_floorplan(raw_json_str: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw_json_str)
    except Exception:
        return None
    walls = data.get("walls")
    rooms = data.get("rooms")
    if not isinstance(walls, list) or not isinstance(rooms, list) or not walls:
        return None

    wall_openings: dict[str, tuple[int, int]] = {}
    total_doors = 0
    total_windows = 0
    for w in walls:
        wid = str(w.get("id", ""))
        ops = w.get("openings") or []
        d = sum(1 for o in ops if str(o.get("type", "")).lower() == "door")
        win = sum(1 for o in ops if str(o.get("type", "")).lower() == "window")
        wall_openings[wid] = (d, win)
        total_doors += d
        total_windows += win

    room_entries: list[dict[str, Any]] = []
    room_counter: Counter[str] = Counter()
    for rm in rooms:
        label = str(rm.get("label", "room")).strip().lower() or "room"
        r_walls = rm.get("walls") or []
        n_doors = sum(wall_openings.get(str(wid), (0, 0))[0] for wid in r_walls)
        n_windows = sum(wall_openings.get(str(wid), (0, 0))[1] for wid in r_walls)
        room_counter[label] += 1
        room_entries.append(
            {
                "label": label,
                "num_walls": len(r_walls),
                "num_doors": n_doors,
                "num_windows": n_windows,
            }
        )

    room_entries.sort(key=lambda x: (x["label"], -x["num_walls"], -x["num_doors"], -x["num_windows"]))
    room_counts = dict(sorted(room_counter.items()))
    return {
        "room_counts": room_counts,
        "total_rooms": len(room_entries),
        "total_walls": len(walls),
        "total_doors": total_doors,
        "total_windows": total_windows,
        "rooms": room_entries,
    }


def extract_qa_pair(row: dict[str, Any], rng: random.Random) -> tuple[str, str, str, str] | None:
    qs = row.get("questions")
    convs = row.get("conversations")
    if isinstance(qs, str):
        qs = json.loads(qs)
    if isinstance(convs, str):
        convs = json.loads(convs)
    if not isinstance(qs, list) or not qs:
        return None

    # Build lookup from question text -> gpt natural explanation
    expl_by_q: dict[str, str] = {}
    if isinstance(convs, list):
        for i in range(0, len(convs) - 1, 2):
            h = convs[i]
            g = convs[i + 1]
            if isinstance(h, dict) and isinstance(g, dict):
                q_txt = str(h.get("value", "")).replace("<image>\n", "").replace("<image>", "").strip()
                expl_by_q[q_txt] = str(g.get("value", "")).strip()

    q_obj = rng.choice(qs)
    question = str(q_obj.get("question", "")).strip()
    answer = str(q_obj.get("answer", "")).strip()
    family = str(q_obj.get("family", "unknown")).strip()
    if not question or not answer:
        return None
    explanation = expl_by_q.get(question, f"The answer is {answer}.")
    return question, answer, explanation, family


def build_split(
    split_name: str,
    n_binnies: int,
    n_qa: int,
    max_side: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    print(f"[build:{split_name}] streaming BinniesHK-AI/floorplan-vlm-sft-dataset-flat (target={n_binnies})...")
    t0 = time.monotonic()
    ds_binnies = load_dataset(
        "BinniesHK-AI/floorplan-vlm-sft-dataset-flat",
        split=split_name,
        streaming=True,
    )
    binnies_count = 0
    for idx, row in enumerate(ds_binnies):
        if binnies_count >= n_binnies:
            break
        summary = summarize_binnies_floorplan(row["json_string"])
        if summary is None:
            continue
        img_bytes = resize_rgb_jpeg(row["image"], max_side=max_side)
        gold_json = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
        records.append(
            {
                "sample_id": f"binnies_{split_name}_{idx}",
                "task": "floorplan_json",
                "source": "BinniesHK-AI/floorplan-vlm-sft-dataset-flat",
                "image": {"bytes": img_bytes, "path": f"binnies_{split_name}_{idx}.jpg"},
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": FLOORPLAN_JSON_USER_PROMPT,
                "target_json": gold_json,
                "meta_json": json.dumps({"n_rooms": summary["total_rooms"], "n_walls": summary["total_walls"]}),
            }
        )
        binnies_count += 1
    print(f"[build:{split_name}] collected {binnies_count} floorplan_json rows in {time.monotonic() - t0:.1f}s")

    print(f"[build:{split_name}] streaming jotamunz/synthetic-floorplans-qa (target={n_qa})...")
    t1 = time.monotonic()
    ds_qa = load_dataset(
        "jotamunz/synthetic-floorplans-qa",
        split=split_name,
        streaming=True,
    )
    qa_count = 0
    for idx, row in enumerate(ds_qa):
        if qa_count >= n_qa:
            break
        pair = extract_qa_pair(row, rng)
        if pair is None:
            continue
        question, answer, explanation, family = pair
        img_bytes = resize_rgb_jpeg(row["image"], max_side=max_side)
        target_obj = {"answer": answer, "explanation": explanation}
        gold_json = json.dumps(target_obj, ensure_ascii=False, separators=(",", ":"))
        records.append(
            {
                "sample_id": f"jota_{split_name}_{row.get('id', idx)}",
                "task": "floorplan_qa",
                "source": "jotamunz/synthetic-floorplans-qa",
                "image": {"bytes": img_bytes, "path": f"jota_{split_name}_{idx}.jpg"},
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": make_qa_user_prompt(question),
                "target_json": gold_json,
                "meta_json": json.dumps({"family": family, "question": question}),
            }
        )
        qa_count += 1
    print(f"[build:{split_name}] collected {qa_count} floorplan_qa rows in {time.monotonic() - t1:.1f}s")

    rng.shuffle(records)
    return records


def main() -> None:
    p = argparse.ArgumentParser(description="Build & upload Floorplan JSON+QA dataset to private HF Hub")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/floorplan-json-qa-v1")
    p.add_argument("--train-per-task", type=int, default=1500)
    p.add_argument("--val-per-task", type=int, default=150)
    p.add_argument("--test-per-task", type=int, default=150)
    p.add_argument("--max-side", type=int, default=640)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local-save", type=str, default="/content/floorplan_json_qa_v1")
    p.add_argument("--skip-if-exists", action="store_true")
    args = p.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("ERROR: HF_TOKEN env var is required")

    api = HfApi(token=hf_token)
    if args.skip_if_exists:
        try:
            files = api.list_repo_files(repo_id=args.hf_dataset, repo_type="dataset")
            if any(f.endswith(".parquet") for f in files):
                print(f"[hf] dataset {args.hf_dataset} already exists with parquet files; skipping build.")
                return
        except Exception:
            pass

    features = Features(
        {
            "sample_id": Value("string"),
            "task": Value("string"),
            "source": Value("string"),
            "image": HFImage(),
            "system_prompt": Value("string"),
            "user_prompt": Value("string"),
            "target_json": Value("string"),
            "meta_json": Value("string"),
        }
    )

    splits: dict[str, Dataset] = {}
    for split_name, n_per_task, offset in [
        ("train", args.train_per_task, 0),
        ("validation", args.val_per_task, 100),
        ("test", args.test_per_task, 200),
    ]:
        rows = build_split(
            split_name=split_name,
            n_binnies=n_per_task,
            n_qa=n_per_task,
            max_side=args.max_side,
            seed=args.seed + offset,
        )
        splits[split_name] = Dataset.from_list(rows, features=features)

    ds_dict = DatasetDict(splits)
    print(f"[build] final dataset: {ds_dict}")

    out_dir = Path(args.local_save)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir))
    print(f"[build] saved locally to {out_dir}")

    t0 = time.monotonic()
    api.create_repo(repo_id=args.hf_dataset, repo_type="dataset", private=True, exist_ok=True)
    ds_dict.push_to_hub(args.hf_dataset, private=True, token=hf_token)
    print(f"[hf] pushed {args.hf_dataset} in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
