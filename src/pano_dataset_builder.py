#!/usr/bin/env python3
"""Build a unified 360-degree Panorama Room Inspection JSON + Plain-Text QA dataset
from 100% public sources and push to private HF Hub.

Sources:
1. PanoramaOrg/PAP-12K (Apache-2.0, 1,003 real indoor 360 equirectangular panoramas across
   12 room types, 6,103 binary object masks, and human-written affordance questions)
   -> Room/Property Inspection JSON + Affordance & Spatial QA (plain text)
2. Insta360-Research/Matterport3D_polished (real 2048x1024 Matterport3D indoor 360 panoramas + captions)
   -> Open-ended real-estate room description QA (plain text)

Splits are stratified strictly by panorama ID to guarantee zero image leakage.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from pano_metrics import norm_item_words, norm_label
from pano_prompts import (
    PANO_INSPECTION_USER_PROMPT,
    PANO_JSON_SYSTEM_PROMPT,
    PANO_QA_SYSTEM_PROMPT,
    make_pano_qa_user_prompt,
)

DESCRIPTION_PROMPTS = [
    "Provide a concise property inspection summary of this 360-degree room panorama, covering the room style, lighting, and main architectural features or furnishings.",
    "Describe this indoor 360-degree panorama as a property inspector, highlighting the room type, finishes, lighting, and notable features.",
    "What kind of indoor space is shown in this 360-degree panorama, and what are its main architectural details and furnishings?",
    "Summarize the layout, lighting, and key interior features visible in this 360-degree panorama.",
]

COMMON_FIXTURES = [
    "air_conditioner",
    "bed",
    "ceiling_light",
    "chair",
    "coffee_table",
    "curtains",
    "door",
    "faucet",
    "microwave",
    "mirror",
    "range_hood",
    "refrigerator",
    "sink",
    "sofa",
    "television",
    "toilet",
    "wardrobe",
    "washing_machine",
    "window",
]


def resize_equirect_jpeg(img: Image.Image, width: int = 1024, height: int = 512) -> bytes:
    img = img.convert("RGB")
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, optimize=True)
    return buf.getvalue()


def mask_to_360_location(mask_bytes: bytes) -> tuple[str, str] | None:
    """Compute equirectangular horizontal sector (circular mean azimuth) and vertical zone."""
    im = Image.open(io.BytesIO(mask_bytes)).convert("L")
    # Downsample for fast exact centroid computation.
    im_small = im.resize((256, 128), Image.Resampling.NEAREST)
    arr = np.asarray(im_small)
    ys, xs = np.nonzero(arr > 127)
    if len(xs) == 0:
        return None
    h, w = arr.shape
    # Horizontal azimuth in radians: x=0 -> -pi, x=w/2 -> 0 (center), x=w -> +pi.
    phi = ((xs.astype(np.float64) + 0.5) / float(w) - 0.5) * 2.0 * math.pi
    mean_phi = math.atan2(float(np.sin(phi).mean()), float(np.cos(phi).mean()))
    deg = math.degrees(mean_phi)
    if -45.0 <= deg <= 45.0:
        sector = "center"
    elif 45.0 < deg <= 135.0:
        sector = "right"
    elif -135.0 <= deg < -45.0:
        sector = "left"
    else:
        sector = "back"

    y_norm = float(ys.mean()) / float(h)
    if y_norm < 0.35:
        vzone = "upper"
    elif y_norm <= 0.65:
        vzone = "mid"
    else:
        vzone = "lower"
    return sector, vzone


def clean_matterport_caption(text: str) -> str:
    s = (text or "").strip()
    for prefix in [
        "This is a panorama image. ",
        "This is a panoramic image. ",
        "This is a 360-degree panorama image. ",
    ]:
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def extract_pap12k_panoramas(zip_path: Path) -> list[dict[str, Any]]:
    """Parse all panoramas, masks, and affordance questions from PAP-12K.zip."""
    panos: dict[tuple[str, str], dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        # Support either top-level `balcony/0001/...` or `PAP-12K/balcony/0001/...`.
        for name in names:
            if name.endswith("/") or "__MACOSX" in name:
                continue
            parts = [p for p in name.split("/") if p]
            if parts and parts[0] == "PAP-12K":
                parts = parts[1:]
            if len(parts) == 3 and parts[2].lower().endswith((".jpg", ".jpeg", ".png")):
                scene, sid = parts[0], parts[1]
                key = (scene, sid)
                panos.setdefault(key, {"scene": scene, "scene_id": sid, "img_member": None, "objects": {}})
                panos[key]["img_member"] = name
            elif len(parts) == 4 and parts[3] in {"mask.png", "affordance_question.txt"}:
                scene, sid, obj, fname = parts
                key = (scene, sid)
                panos.setdefault(key, {"scene": scene, "scene_id": sid, "img_member": None, "objects": {}})
                panos[key]["objects"].setdefault(obj, {})[fname] = name

        parsed: list[dict[str, Any]] = []
        for idx, ((scene, sid), info) in enumerate(sorted(panos.items())):
            if not info["img_member"] or not info["objects"]:
                continue
            items: list[dict[str, Any]] = []
            for obj_name, files in sorted(info["objects"].items()):
                mask_member = files.get("mask.png")
                if not mask_member:
                    continue
                loc = mask_to_360_location(zf.read(mask_member))
                if loc is None:
                    continue
                sector, vzone = loc
                qs: list[str] = []
                if "affordance_question.txt" in files:
                    raw_q = zf.read(files["affordance_question.txt"]).decode("utf-8", errors="replace")
                    qs = [ln.strip() for ln in raw_q.splitlines() if ln.strip()]
                items.append(
                    {
                        "name": norm_label(obj_name),
                        "sector": sector,
                        "vertical_zone": vzone,
                        "questions": qs,
                    }
                )
            if not items:
                continue
            items.sort(key=lambda x: (x["name"], x["sector"], x["vertical_zone"]))
            parsed.append(
                {
                    "room_type": norm_label(scene),
                    "scene_id": sid,
                    "img_member": info["img_member"],
                    "items": items,
                }
            )
            if (idx + 1) % 200 == 0:
                print(f"[pap12k] indexed {idx + 1}/{len(panos)} panoramas...", flush=True)
    return parsed


def build_pap12k_records_for_split(
    split_name: str,
    panos: list[dict[str, Any]],
    zf: zipfile.ZipFile,
    width: int,
    height: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for idx, p in enumerate(panos):
        img_raw = zf.read(p["img_member"])
        img = Image.open(io.BytesIO(img_raw))
        img_bytes = resize_equirect_jpeg(img, width=width, height=height)
        room = p["room_type"]
        room_words = norm_item_words(room)
        items = p["items"]
        base_id = f"pap12k_{split_name}_{room}_{p['scene_id']}"
        img_path = f"{base_id}.jpg"

        # 1. Structured Room/Property Inspection JSON
        json_obj = {
            "room_type": room,
            "total_items": len(items),
            "items": [
                {"name": it["name"], "sector": it["sector"], "vertical_zone": it["vertical_zone"]}
                for it in items
            ],
        }
        records.append(
            {
                "sample_id": f"{base_id}_json",
                "task": "pano_inspection_json",
                "source": "PanoramaOrg/PAP-12K",
                "image": {"bytes": img_bytes, "path": img_path},
                "system_prompt": PANO_JSON_SYSTEM_PROMPT,
                "user_prompt": PANO_INSPECTION_USER_PROMPT,
                "target_text": json.dumps(json_obj, ensure_ascii=False, separators=(",", ":")),
                "meta_json": json.dumps({"room_type": room, "total_items": len(items)}),
            }
        )

        # 2. Plain-text Affordance & Localization QA (human-written question from PAP-12K)
        q_candidates = [it for it in items if it["questions"]]
        if q_candidates:
            chosen_it = rng.choice(q_candidates)
            q_text = rng.choice(chosen_it["questions"])
            item_w = norm_item_words(chosen_it["name"])
            ans = (
                f"Look for the {item_w}, located in the {chosen_it['sector']} sector "
                f"at the {chosen_it['vertical_zone']} level of this {room_words}."
            )
            records.append(
                {
                    "sample_id": f"{base_id}_qa_aff",
                    "task": "pano_qa",
                    "source": "PanoramaOrg/PAP-12K",
                    "image": {"bytes": img_bytes, "path": img_path},
                    "system_prompt": PANO_QA_SYSTEM_PROMPT,
                    "user_prompt": make_pano_qa_user_prompt(q_text),
                    "target_text": ans,
                    "meta_json": json.dumps(
                        {
                            "qa_type": "affordance_loc",
                            "room_type": room,
                            "target_item": chosen_it["name"],
                            "target_sector": chosen_it["sector"],
                            "target_vertical_zone": chosen_it["vertical_zone"],
                            "question": q_text,
                        }
                    ),
                }
            )

        # 3. Plain-text Spatial Inspection QA (balanced across 4 grounded templates)
        mode_idx = idx % 4
        if mode_idx == 0:
            # Locate a specific fixture/item
            target = rng.choice(items)
            item_w = norm_item_words(target["name"])
            q_text = f"Where is the {item_w} located in this 360-degree panorama?"
            ans = (
                f"The {item_w} is in the {target['sector']} sector at the "
                f"{target['vertical_zone']} level of this {room_words}."
            )
            meta = {
                "qa_type": "locate_item",
                "room_type": room,
                "target_item": target["name"],
                "target_sector": target["sector"],
                "question": q_text,
            }
        elif mode_idx == 1:
            # Room type + key visible fixtures
            q_text = "What type of room is shown in this 360-degree panorama, and what key fixtures or items are visible?"
            listed = ", ".join(f"{norm_item_words(it['name'])} ({it['sector']})" for it in items)
            ans = f"This is a {room_words} with {len(items)} notable items visible: {listed}."
            meta = {
                "qa_type": "room_inventory",
                "room_type": room,
                "question": q_text,
            }
        elif mode_idx == 2:
            # Sector-specific inventory
            by_sec: dict[str, list[str]] = defaultdict(list)
            for it in items:
                by_sec[it["sector"]].append(norm_item_words(it["name"]))
            sec = rng.choice(sorted(by_sec.keys()))
            q_text = f"What fixtures, appliances, or furnishings are visible in the {sec} sector of this 360-degree panorama?"
            ans = f"In the {sec} sector of this {room_words}, you can see {', '.join(by_sec[sec])}."
            meta = {
                "qa_type": "sector_inventory",
                "room_type": room,
                "target_sector": sec,
                "question": q_text,
            }
        else:
            # Presence / absence check (50% present, 50% absent)
            present_names = {it["name"] for it in items}
            absent_pool = [c for c in COMMON_FIXTURES if c not in present_names]
            ask_present = (rng.random() < 0.5) or not absent_pool
            if ask_present:
                target = rng.choice(items)
                item_w = norm_item_words(target["name"])
                q_text = f"Is there a {item_w} visible in this room, and if so, where is it?"
                ans = (
                    f"Yes, there is a {item_w} visible in the {target['sector']} sector "
                    f"at the {target['vertical_zone']} level."
                )
                meta = {
                    "qa_type": "presence_check",
                    "room_type": room,
                    "target_item": target["name"],
                    "target_sector": target["sector"],
                    "expected_present": True,
                    "question": q_text,
                }
            else:
                absent_name = rng.choice(absent_pool)
                item_w = norm_item_words(absent_name)
                q_text = f"Is there a {item_w} visible in this room, and if so, where is it?"
                ans = f"No, there is no {item_w} visible in this {room_words}."
                meta = {
                    "qa_type": "presence_check",
                    "room_type": room,
                    "target_item": absent_name,
                    "expected_present": False,
                    "question": q_text,
                }

        records.append(
            {
                "sample_id": f"{base_id}_qa_sp",
                "task": "pano_qa",
                "source": "PanoramaOrg/PAP-12K",
                "image": {"bytes": img_bytes, "path": img_path},
                "system_prompt": PANO_QA_SYSTEM_PROMPT,
                "user_prompt": make_pano_qa_user_prompt(q_text),
                "target_text": ans,
                "meta_json": json.dumps(meta),
            }
        )

        if (idx + 1) % 100 == 0:
            print(f"[build:{split_name}] processed {idx + 1}/{len(panos)} PAP-12K panos", flush=True)

    return records


def collect_matterport_qa(
    n_train: int,
    n_val: int,
    n_test: int,
    width: int,
    height: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    total = n_train + n_val + n_test
    if total <= 0:
        return {"train": [], "validation": [], "test": []}

    rng = random.Random(seed)
    print(f"[matterport] streaming {total} indoor panoramas from Insta360-Research/Matterport3D_polished...", flush=True)
    t0 = time.monotonic()
    ds = load_dataset("Insta360-Research/Matterport3D_polished", split="train", streaming=True)

    collected: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(collected) >= total:
            break
        cap = clean_matterport_caption(row.get("caption", ""))
        if len(cap) < 35:
            continue
        img_bytes = resize_equirect_jpeg(row["image"], width=width, height=height)
        q_text = rng.choice(DESCRIPTION_PROMPTS)
        collected.append(
            {
                "sample_id": f"mp3d_{idx}",
                "task": "pano_qa",
                "source": "Insta360-Research/Matterport3D_polished",
                "image": {"bytes": img_bytes, "path": f"mp3d_{idx}.jpg"},
                "system_prompt": PANO_QA_SYSTEM_PROMPT,
                "user_prompt": make_pano_qa_user_prompt(q_text),
                "target_text": cap,
                "meta_json": json.dumps({"qa_type": "property_description", "question": q_text}),
            }
        )
        if len(collected) % 100 == 0:
            print(f"[matterport] collected {len(collected)}/{total} in {time.monotonic() - t0:.1f}s", flush=True)

    # Disjoint slice per split (no shuffling across shards avoids near-duplicate neighbor leakage).
    train_rows = collected[:n_train]
    val_rows = collected[n_train : n_train + n_val]
    test_rows = collected[n_train + n_val : n_train + n_val + n_test]
    return {"train": train_rows, "validation": val_rows, "test": test_rows}


def main() -> None:
    p = argparse.ArgumentParser(description="Build & upload 360 Panorama Inspection JSON + QA dataset")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/pano-inspection-qa-v1")
    p.add_argument("--mp3d-train", type=int, default=450)
    p.add_argument("--mp3d-val", type=int, default=60)
    p.add_argument("--mp3d-test", type=int, default=60)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local-save", type=str, default="/content/pano_inspection_qa_v1")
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
                print(f"[hf] dataset {args.hf_dataset} already exists with parquet files; skipping build.", flush=True)
                return
        except Exception:
            pass

    t0 = time.monotonic()
    print("[pap12k] downloading PanoramaOrg/PAP-12K/PAP-12K.zip...", flush=True)
    zip_path = Path(
        hf_hub_download(
            repo_id="PanoramaOrg/PAP-12K",
            filename="PAP-12K.zip",
            repo_type="dataset",
            token=hf_token,
        )
    )
    print(f"[pap12k] downloaded {zip_path} ({zip_path.stat().st_size / (1024**3):.2f} GiB) in {time.monotonic() - t0:.1f}s", flush=True)

    all_panos = extract_pap12k_panoramas(zip_path)
    print(f"[pap12k] parsed {len(all_panos)} valid panoramas across {len({p['room_type'] for p in all_panos})} rooms", flush=True)

    # Stratified 80 / 10 / 10 split by room_type (zero panorama leakage).
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pano in all_panos:
        by_room[pano["room_type"]].append(pano)

    rng = random.Random(args.seed)
    split_panos: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for room, group in sorted(by_room.items()):
        rng.shuffle(group)
        n = len(group)
        n_test = max(2, int(round(n * 0.10)))
        n_val = max(2, int(round(n * 0.10)))
        split_panos["test"].extend(group[:n_test])
        split_panos["validation"].extend(group[n_test : n_test + n_val])
        split_panos["train"].extend(group[n_test + n_val :])
    print(
        f"[pap12k] stratified panorama split: "
        f"train={len(split_panos['train'])} val={len(split_panos['validation'])} test={len(split_panos['test'])}",
        flush=True,
    )

    mp3d_by_split = collect_matterport_qa(
        n_train=args.mp3d_train,
        n_val=args.mp3d_val,
        n_test=args.mp3d_test,
        width=args.width,
        height=args.height,
        seed=args.seed + 999,
    )

    features = Features(
        {
            "sample_id": Value("string"),
            "task": Value("string"),
            "source": Value("string"),
            "image": HFImage(),
            "system_prompt": Value("string"),
            "user_prompt": Value("string"),
            "target_text": Value("string"),
            "meta_json": Value("string"),
        }
    )

    splits: dict[str, Dataset] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for split_name, offset in [("train", 0), ("validation", 100), ("test", 200)]:
            rows = build_pap12k_records_for_split(
                split_name=split_name,
                panos=split_panos[split_name],
                zf=zf,
                width=args.width,
                height=args.height,
                seed=args.seed + offset,
            )
            rows.extend(mp3d_by_split[split_name])
            split_rng = random.Random(args.seed + offset + 7)
            split_rng.shuffle(rows)
            n_json = sum(1 for r in rows if r["task"] == "pano_inspection_json")
            n_qa = sum(1 for r in rows if r["task"] == "pano_qa")
            print(f"[build:{split_name}] total={len(rows)} (json={n_json}, qa={n_qa})", flush=True)
            splits[split_name] = Dataset.from_list(rows, features=features)

    ds_dict = DatasetDict(splits)
    out_dir = Path(args.local_save)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir))
    print(f"[build] saved locally to {out_dir}", flush=True)

    t_push = time.monotonic()
    api.create_repo(repo_id=args.hf_dataset, repo_type="dataset", private=True, exist_ok=True)
    ds_dict.push_to_hub(args.hf_dataset, private=True, token=hf_token)
    print(f"[hf] pushed {args.hf_dataset} in {time.monotonic() - t_push:.1f}s", flush=True)
    print("[done] PANO_DATASET_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
