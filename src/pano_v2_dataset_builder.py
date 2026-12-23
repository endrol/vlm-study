#!/usr/bin/env python3
"""Build `spacely-daming/pano-spatial-v2`: a scaled-up, geometry-rich 360-degree panorama
VLM dataset combining three ungated public indoor panorama datasets (0 API cost):

1. PanoramaOrg/PAP-12K (1,003 real indoor 360 panos, 6,103 binary masks, ~12k affordance QAs)
   -> 4x lossless 360 horizontal yaw-shift augmentation on `train` (0, 90, 180, 270 deg)
2. JunweiZheng/matterport3d (772 real 1024x512 Matterport3D panos + verified 1-indexed 20-class
   semantic masks from 360BEV/OPS)
   -> 2x lossless 360 horizontal yaw-shift augmentation on `train` (0, 180 deg)
3. Insta360-Research/Matterport3D_polished (2,200 real Matterport3D panos + interior captions)

Tasks produced (all single 1024x512 equirectangular JPEGs, zero panorama leakage across splits):
- `pano_inventory_json`: room_type + items[{name, sector, yaw_deg, vertical_zone, size, bbox_2d}]
- `pano_grounding_json`: single-object existence + exact [0..1000] bbox_2d + yaw_deg + sector
- `pano_spatial_qa`: plain natural-language QA covering:
    * relative left/right spatial relations (circular azimuth difference between two objects)
    * size & vertical-height comparisons between two objects
    * presence/absence checks (50/50 positive/negative)
    * affordance localization (human-written PAP-12K questions)
    * open-ended property inspection summaries (Matterport3D_polished)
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
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image

from pano_metrics import norm_item_words, norm_label
from pano_v2_prompts import (
    MP3D_20_CLASSES,
    MP3D_SKIP_CLASSES,
    MP3D_SURFACE_CLASSES,
    PANO_V2_INVENTORY_USER_PROMPT,
    PANO_V2_JSON_SYSTEM_PROMPT,
    PANO_V2_QA_SYSTEM_PROMPT,
    make_grounding_user_prompt,
)

DESCRIPTION_PROMPTS = [
    "Provide a concise property inspection summary of this 360-degree room panorama, covering the room style, lighting, and main architectural features or furnishings.",
    "Describe this indoor 360-degree panorama as a property inspector, highlighting the room type, finishes, lighting, and notable features.",
    "What kind of indoor space is shown in this 360-degree panorama, and what are its main architectural details and furnishings?",
    "Summarize the layout, lighting, and key interior features visible in this 360-degree panorama.",
]

ABSENT_CANDIDATES_PAP = [
    "air_conditioner", "bed", "ceiling_light", "chair", "coffee_table", "curtains",
    "door", "faucet", "microwave", "mirror", "range_hood", "refrigerator",
    "sink", "sofa", "television", "toilet", "wardrobe", "washing_machine", "window",
]

ABSENT_CANDIDATES_MP3D = [
    "bathtub", "bed", "chair", "counter", "door", "mirror",
    "picture", "shelving", "shower", "sink", "sofa", "stairs", "table", "toilet", "window",
]


def resize_equirect_rgb(img: Image.Image, width: int = 1024, height: int = 512) -> Image.Image:
    im = img.convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.LANCZOS)
    return im


def pil_to_jpeg_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92, optimize=True)
    return buf.getvalue()


def roll_equirect_image(im: Image.Image, shift_deg: int) -> Image.Image:
    """Losslessly rotate a 360-degree equirectangular panorama horizontally by shift_deg.
    Positive shift_deg moves content clockwise (to the right in the image), so a feature at
    yaw_deg moves to (yaw_deg + shift_deg) % 360.
    """
    shift_deg = shift_deg % 360
    if shift_deg == 0:
        return im
    arr = np.asarray(im)
    px = int(round(arr.shape[1] * (shift_deg / 360.0)))
    rolled = np.roll(arr, shift=px, axis=1)
    return Image.fromarray(rolled)


def yaw_to_sector(yaw_deg: int) -> str:
    d = yaw_deg % 360
    if d <= 45 or d >= 315:
        return "center"
    if d <= 135:
        return "right"
    if d <= 225:
        return "back"
    return "left"


def area_pct_to_size(pct: float) -> str:
    if pct < 1.5:
        return "small"
    if pct <= 6.0:
        return "medium"
    return "large"


def binary_mask_to_geometry(mask_bool: np.ndarray) -> dict[str, Any] | None:
    """Compute exact 360 geometry (circular yaw_deg [0..359], sector, vertical_zone,
    area_pct, size bucket, and normalized [0..1000] bbox_2d) from a 2D boolean mask.
    """
    ys, xs = np.nonzero(mask_bool)
    n_px = len(xs)
    h, w = mask_bool.shape
    area_pct = 100.0 * n_px / float(h * w)
    if n_px < 12 or area_pct < 0.08:
        return None

    # Circular mean azimuth: x=w/2 -> 0 deg (center), x=3w/4 -> 90 deg (right),
    # x=0/w -> 180 deg (back), x=w/4 -> 270 deg (left).
    phi = ((xs.astype(np.float64) + 0.5) / float(w) - 0.5) * 2.0 * math.pi
    mean_phi = math.atan2(float(np.sin(phi).mean()), float(np.cos(phi).mean()))
    yaw_deg = int(round(math.degrees(mean_phi))) % 360
    sector = yaw_to_sector(yaw_deg)

    y_norm = float(ys.mean()) / float(h)
    if y_norm < 0.35:
        vzone = "upper"
    elif y_norm <= 0.65:
        vzone = "mid"
    else:
        vzone = "lower"

    # Compute normalized [0..1000] bbox_2d. If object wraps across left/right seam,
    # pick the wider horizontal half so the box stays tight instead of spanning [0, 1000].
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    if x_min < int(0.03 * w) and x_max > int(0.97 * w):
        left_xs = xs[xs < w // 2]
        right_xs = xs[xs >= w // 2]
        if len(left_xs) > 0 and len(right_xs) > 0:
            if len(right_xs) >= len(left_xs):
                x_min, x_max = int(right_xs.min()), int(right_xs.max())
                sel_ys = ys[xs >= w // 2]
            else:
                x_min, x_max = int(left_xs.min()), int(left_xs.max())
                sel_ys = ys[xs < w // 2]
            y_min, y_max = int(sel_ys.min()), int(sel_ys.max())

    bx1 = max(0, min(1000, int(round(1000.0 * x_min / float(w)))))
    by1 = max(0, min(1000, int(round(1000.0 * y_min / float(h)))))
    bx2 = max(bx1 + 1, min(1000, int(round(1000.0 * (x_max + 1) / float(w)))))
    by2 = max(by1 + 1, min(1000, int(round(1000.0 * (y_max + 1) / float(h)))))

    return {
        "sector": sector,
        "yaw_deg": yaw_deg,
        "vertical_zone": vzone,
        "y_norm": round(y_norm, 4),
        "area_pct": round(area_pct, 3),
        "size": area_pct_to_size(area_pct),
        "bbox_2d": [bx1, by1, bx2, by2],
    }


def rotate_item_geometry(item: dict[str, Any], shift_deg: int, mask_bool: np.ndarray | None = None) -> dict[str, Any]:
    """Rotate item geometry by shift_deg. Uses exact mask roll when available."""
    shift_deg = shift_deg % 360
    if shift_deg == 0:
        return dict(item)
    if mask_bool is not None:
        px = int(round(mask_bool.shape[1] * (shift_deg / 360.0)))
        rolled_mask = np.roll(mask_bool, shift=px, axis=1)
        geom = binary_mask_to_geometry(rolled_mask)
        if geom is not None:
            out = dict(item)
            out.update(geom)
            return out
    out = dict(item)
    new_yaw = (int(item["yaw_deg"]) + shift_deg) % 360
    out["yaw_deg"] = new_yaw
    out["sector"] = yaw_to_sector(new_yaw)
    shift_x = int(round(1000.0 * shift_deg / 360.0))
    x1, y1, x2, y2 = item["bbox_2d"]
    nx1 = (x1 + shift_x) % 1000
    nx2 = (x2 + shift_x) % 1000
    if nx2 <= nx1:
        # Wrapped across seam; clamp to larger visible half.
        if (1000 - nx1) >= nx2:
            nx2 = 1000
        else:
            nx1 = 0
    out["bbox_2d"] = [nx1, y1, max(nx1 + 1, nx2), y2]
    return out


def relative_lr(yaw_ref: int, yaw_other: int) -> str | None:
    """Return 'right' or 'left' if yaw_other is cleanly to the right/left of yaw_ref on 360 circle."""
    delta = (yaw_other - yaw_ref) % 360  # 0..359; 1..179 = clockwise (right), 181..359 = counter-clockwise (left)
    if 25 <= delta <= 155:
        return "right"
    if 205 <= delta <= 335:
        return "left"
    return None


def make_records_from_annotated_pano(
    *,
    base_id: str,
    source: str,
    room_type: str,
    img_bytes: bytes,
    img_path: str,
    items: list[dict[str, Any]],
    absent_pool: list[str],
    rng: random.Random,
    include_grounding: bool = True,
    n_affordance_qa: int = 2,
    n_spatial_qa: int = 2,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    room_words = norm_item_words(room_type)

    # 1. Full Existence & Inventory JSON (always sorted deterministically)
    items_sorted = sorted(items, key=lambda x: (x["name"], x["yaw_deg"]))
    inv_obj = {
        "room_type": room_type,
        "total_items": len(items_sorted),
        "items": [
            {
                "name": it["name"],
                "sector": it["sector"],
                "yaw_deg": int(it["yaw_deg"]),
                "vertical_zone": it["vertical_zone"],
                "size": it["size"],
                "bbox_2d": it["bbox_2d"],
            }
            for it in items_sorted
        ],
    }
    records.append(
        {
            "sample_id": f"{base_id}_inv",
            "task": "pano_inventory_json",
            "source": source,
            "image": {"bytes": img_bytes, "path": img_path},
            "system_prompt": PANO_V2_JSON_SYSTEM_PROMPT,
            "user_prompt": PANO_V2_INVENTORY_USER_PROMPT,
            "target_text": json.dumps(inv_obj, ensure_ascii=False, separators=(",", ":")),
            "meta_json": json.dumps({"room_type": room_type, "total_items": len(items_sorted)}),
        }
    )

    # 2. Single-object 360° Grounding JSON (70% positive, 30% negative for existence calibration)
    present_names = {it["name"] for it in items_sorted}
    absent_avail = [c for c in absent_pool if c not in present_names]
    if include_grounding and items_sorted:
        ask_pos = (rng.random() < 0.70) or not absent_avail
        if ask_pos:
            tgt = rng.choice(items_sorted)
            g_obj = {
                "item": tgt["name"],
                "present": True,
                "sector": tgt["sector"],
                "yaw_deg": int(tgt["yaw_deg"]),
                "vertical_zone": tgt["vertical_zone"],
                "size": tgt["size"],
                "bbox_2d": tgt["bbox_2d"],
            }
            q_item = norm_item_words(tgt["name"])
        else:
            ab = rng.choice(absent_avail)
            g_obj = {
                "item": ab,
                "present": False,
                "sector": None,
                "yaw_deg": None,
                "vertical_zone": None,
                "size": None,
                "bbox_2d": None,
            }
            q_item = norm_item_words(ab)
        records.append(
            {
                "sample_id": f"{base_id}_gnd",
                "task": "pano_grounding_json",
                "source": source,
                "image": {"bytes": img_bytes, "path": img_path},
                "system_prompt": PANO_V2_JSON_SYSTEM_PROMPT,
                "user_prompt": make_grounding_user_prompt(q_item),
                "target_text": json.dumps(g_obj, ensure_ascii=False, separators=(",", ":")),
                "meta_json": json.dumps({"item": g_obj["item"], "present": g_obj["present"]}),
            }
        )

    # 3. Affordance localization QA (plain English, from PAP-12K human questions)
    q_items = [it for it in items_sorted if it.get("questions")]
    rng.shuffle(q_items)
    for qi_idx, chosen in enumerate(q_items[:n_affordance_qa]):
        q_text = rng.choice(chosen["questions"])
        iw = norm_item_words(chosen["name"])
        ans = (
            f"Look for the {iw}, located in the {chosen['sector']} sector "
            f"(around {chosen['yaw_deg']} degrees yaw, {chosen['vertical_zone']} level) of this {room_words}."
        )
        records.append(
            {
                "sample_id": f"{base_id}_qa_aff{qi_idx}",
                "task": "pano_spatial_qa",
                "source": source,
                "image": {"bytes": img_bytes, "path": img_path},
                "system_prompt": PANO_V2_QA_SYSTEM_PROMPT,
                "user_prompt": q_text,
                "target_text": ans,
                "meta_json": json.dumps(
                    {
                        "qa_type": "affordance_loc",
                        "target_item": chosen["name"],
                        "target_sector": chosen["sector"],
                        "question": q_text,
                    }
                ),
            }
        )

    # 4. Relative spatial & comparison QA (plain English, exact mask-pair ground truth)
    qa_pool: list[tuple[str, str, dict[str, Any]]] = []

    # 4a. Relative left/right between two distinct items
    if len(items_sorted) >= 2:
        pairs = []
        for i in range(len(items_sorted)):
            for j in range(i + 1, len(items_sorted)):
                a, b = items_sorted[i], items_sorted[j]
                if a["name"] == b["name"]:
                    continue
                d = relative_lr(a["yaw_deg"], b["yaw_deg"])
                if d is not None:
                    pairs.append((a, b, d))
        if pairs:
            a, b, d = rng.choice(pairs)
            aw, bw = norm_item_words(a["name"]), norm_item_words(b["name"])
            q_text = f"In this 360-degree panorama, looking from the {aw}, is the {bw} located to the left or to the right?"
            ans = (
                f"The {bw} is to the {d} of the {aw} "
                f"({aw} is in the {a['sector']} sector at {a['yaw_deg']} deg; {bw} is in the {b['sector']} sector at {b['yaw_deg']} deg)."
            )
            qa_pool.append(
                (
                    q_text,
                    ans,
                    {
                        "qa_type": "relative_direction",
                        "expected_direction": d,
                        "ref_item": a["name"],
                        "target_item": b["name"],
                        "target_sector": b["sector"],
                        "question": q_text,
                    },
                )
            )

        # 4b. Size comparison (require clear >=1.6x area ratio so it's visually unambiguous)
        size_pairs = []
        for i in range(len(items_sorted)):
            for j in range(i + 1, len(items_sorted)):
                a, b = items_sorted[i], items_sorted[j]
                if a["name"] == b["name"]:
                    continue
                ra, rb = a["area_pct"], b["area_pct"]
                if ra >= rb * 1.6:
                    size_pairs.append((a, b))
                elif rb >= ra * 1.6:
                    size_pairs.append((b, a))
        if size_pairs:
            big, small = rng.choice(size_pairs)
            if rng.random() < 0.5:
                first, second = big, small
            else:
                first, second = small, big
            fw, sw = norm_item_words(first["name"]), norm_item_words(second["name"])
            bw, lw = norm_item_words(big["name"]), norm_item_words(small["name"])
            q_text = f"Which occupies a larger area in this 360-degree panorama, the {fw} or the {sw}?"
            ans = (
                f"The {bw} occupies a larger area ({big['size']} size in the {big['sector']} sector) "
                f"than the {lw} ({small['size']} size in the {small['sector']} sector)."
            )
            qa_pool.append(
                (
                    q_text,
                    ans,
                    {
                        "qa_type": "compare_size",
                        "expected_winner": big["name"],
                        "expected_loser": small["name"],
                        "question": q_text,
                    },
                )
            )

        # 4c. Vertical height comparison (require clear >=0.18 vertical separation)
        h_pairs = []
        for i in range(len(items_sorted)):
            for j in range(i + 1, len(items_sorted)):
                a, b = items_sorted[i], items_sorted[j]
                if a["name"] == b["name"]:
                    continue
                if a["y_norm"] + 0.18 <= b["y_norm"]:
                    h_pairs.append((a, b))  # a is higher (closer to ceiling)
                elif b["y_norm"] + 0.18 <= a["y_norm"]:
                    h_pairs.append((b, a))
        if h_pairs:
            high, low = rng.choice(h_pairs)
            first, second = (high, low) if rng.random() < 0.5 else (low, high)
            fw, sw = norm_item_words(first["name"]), norm_item_words(second["name"])
            hw, lw = norm_item_words(high["name"]), norm_item_words(low["name"])
            q_text = f"Which object is positioned higher toward the ceiling, the {fw} or the {sw}?"
            ans = (
                f"The {hw} is positioned higher ({high['vertical_zone']} level) "
                f"than the {lw} ({low['vertical_zone']} level)."
            )
            qa_pool.append(
                (
                    q_text,
                    ans,
                    {
                        "qa_type": "compare_height",
                        "expected_winner": high["name"],
                        "expected_loser": low["name"],
                        "question": q_text,
                    },
                )
            )

    # 4d. Presence/absence check
    if items_sorted:
        ask_pos = (rng.random() < 0.5) or not absent_avail
        if ask_pos:
            tgt = rng.choice(items_sorted)
            tw = norm_item_words(tgt["name"])
            q_text = f"Is there a {tw} visible in this panorama, and if so, where is it?"
            ans = (
                f"Yes, there is a {tw} in the {tgt['sector']} sector "
                f"(around {tgt['yaw_deg']} degrees yaw, {tgt['vertical_zone']} level)."
            )
            qa_pool.append(
                (
                    q_text,
                    ans,
                    {
                        "qa_type": "presence_check",
                        "expected_present": True,
                        "target_item": tgt["name"],
                        "target_sector": tgt["sector"],
                        "question": q_text,
                    },
                )
            )
        else:
            ab = rng.choice(absent_avail)
            aw = norm_item_words(ab)
            q_text = f"Is there a {aw} visible in this panorama, and if so, where is it?"
            ans = f"No, there is no {aw} visible in this {room_words}."
            qa_pool.append(
                (
                    q_text,
                    ans,
                    {
                        "qa_type": "presence_check",
                        "expected_present": False,
                        "target_item": ab,
                        "question": q_text,
                    },
                )
            )

    rng.shuffle(qa_pool)
    for si_idx, (q_text, ans, meta) in enumerate(qa_pool[:n_spatial_qa]):
        records.append(
            {
                "sample_id": f"{base_id}_qa_sp{si_idx}",
                "task": "pano_spatial_qa",
                "source": source,
                "image": {"bytes": img_bytes, "path": img_path},
                "system_prompt": PANO_V2_QA_SYSTEM_PROMPT,
                "user_prompt": q_text,
                "target_text": ans,
                "meta_json": json.dumps(meta),
            }
        )

    return records


def load_pap12k_panos(zip_path: Path) -> list[dict[str, Any]]:
    panos: dict[tuple[str, str], dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/") or "__MACOSX" in name:
                continue
            parts = [p for p in name.split("/") if p]
            if parts and parts[0] == "PAP-12K":
                parts = parts[1:]
            if len(parts) == 3 and parts[2].lower().endswith((".jpg", ".jpeg", ".png")):
                key = (parts[0], parts[1])
                panos.setdefault(key, {"scene": parts[0], "scene_id": parts[1], "img_member": None, "objects": {}})
                panos[key]["img_member"] = name
            elif len(parts) == 4 and parts[3] in {"mask.png", "affordance_question.txt"}:
                key = (parts[0], parts[1])
                panos.setdefault(key, {"scene": parts[0], "scene_id": parts[1], "img_member": None, "objects": {}})
                panos[key]["objects"].setdefault(parts[2], {})[parts[3]] = name

        parsed: list[dict[str, Any]] = []
        for idx, ((scene, sid), info) in enumerate(sorted(panos.items())):
            if not info["img_member"] or not info["objects"]:
                continue
            items: list[dict[str, Any]] = []
            for obj_name, files in sorted(info["objects"].items()):
                mask_member = files.get("mask.png")
                if not mask_member:
                    continue
                im_m = Image.open(io.BytesIO(zf.read(mask_member))).convert("L").resize((256, 128), Image.Resampling.NEAREST)
                mask_bool = np.asarray(im_m) > 127
                geom = binary_mask_to_geometry(mask_bool)
                if geom is None:
                    continue
                qs: list[str] = []
                if "affordance_question.txt" in files:
                    raw_q = zf.read(files["affordance_question.txt"]).decode("utf-8", errors="replace")
                    qs = [ln.strip() for ln in raw_q.splitlines() if ln.strip()]
                items.append({"name": norm_label(obj_name), "questions": qs, "mask_small": mask_bool, **geom})
            if not items:
                continue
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


def load_mp3d_semantic_panos(local_dir: Path) -> list[dict[str, Any]]:
    rgb_dir = local_dir / "val" / "rgb"
    sem_dir = local_dir / "val" / "semantic"
    rgb_files = sorted(rgb_dir.glob("*.png"))
    parsed: list[dict[str, Any]] = []
    for idx, rgb_p in enumerate(rgb_files):
        sem_p = sem_dir / rgb_p.name
        if not sem_p.exists():
            continue
        sem_im = Image.open(sem_p).convert("L").resize((256, 128), Image.Resampling.NEAREST)
        sem_arr = np.asarray(sem_im)
        items: list[dict[str, Any]] = []
        for cid in np.unique(sem_arr):
            cid_int = int(cid)
            if cid_int <= 0 or cid_int > len(MP3D_20_CLASSES):
                continue
            cname = MP3D_20_CLASSES[cid_int - 1]
            if cname in MP3D_SURFACE_CLASSES or cname in MP3D_SKIP_CLASSES:
                continue
            mask_bool = sem_arr == cid_int
            geom = binary_mask_to_geometry(mask_bool)
            if geom is None or geom["area_pct"] < 0.25:
                continue
            items.append({"name": cname, "questions": [], "mask_small": mask_bool, **geom})
        if len(items) < 2:
            continue
        parsed.append({"pano_id": rgb_p.stem, "rgb_path": rgb_p, "items": items})
        if (idx + 1) % 200 == 0:
            print(f"[mp3d-sem] indexed {idx + 1}/{len(rgb_files)} panoramas...", flush=True)
    return parsed


def collect_matterport_captions(
    n_train: int, n_val: int, n_test: int, width: int, height: int, seed: int
) -> dict[str, list[dict[str, Any]]]:
    total = n_train + n_val + n_test
    if total <= 0:
        return {"train": [], "validation": [], "test": []}
    rng = random.Random(seed)
    print(f"[mp3d-cap] streaming {total} panos from Insta360-Research/Matterport3D_polished...", flush=True)
    t0 = time.monotonic()
    ds = load_dataset("Insta360-Research/Matterport3D_polished", split="train", streaming=True)
    collected: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(collected) >= total:
            break
        cap = (row.get("caption") or "").strip()
        for prefix in ("This is a panorama image. ", "This is a panoramic image. "):
            if cap.startswith(prefix):
                cap = cap[len(prefix) :].strip()
        if len(cap) < 35:
            continue
        im = resize_equirect_rgb(row["image"], width=width, height=height)
        q_text = rng.choice(DESCRIPTION_PROMPTS)
        collected.append(
            {
                "sample_id": f"mp3dcap_{idx}",
                "task": "pano_spatial_qa",
                "source": "Insta360-Research/Matterport3D_polished",
                "image": {"bytes": pil_to_jpeg_bytes(im), "path": f"mp3dcap_{idx}.jpg"},
                "system_prompt": PANO_V2_QA_SYSTEM_PROMPT,
                "user_prompt": q_text,
                "target_text": cap,
                "meta_json": json.dumps({"qa_type": "property_description", "question": q_text}),
            }
        )
        if len(collected) % 250 == 0:
            print(f"[mp3d-cap] collected {len(collected)}/{total} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "train": collected[:n_train],
        "validation": collected[n_train : n_train + n_val],
        "test": collected[n_train + n_val : n_train + n_val + n_test],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build & upload pano-spatial-v2 dataset to private HF Hub")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/pano-spatial-v2")
    p.add_argument("--mp3d-cap-train", type=int, default=1800)
    p.add_argument("--mp3d-cap-val", type=int, default=100)
    p.add_argument("--mp3d-cap-test", type=int, default=100)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local-save", type=str, default="/content/pano_spatial_v2")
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
                print(f"[hf] dataset {args.hf_dataset} already exists; skipping.", flush=True)
                return
        except Exception:
            pass

    t0 = time.monotonic()
    print("[pap12k] downloading PanoramaOrg/PAP-12K/PAP-12K.zip...", flush=True)
    zip_path = Path(hf_hub_download("PanoramaOrg/PAP-12K", "PAP-12K.zip", repo_type="dataset", token=hf_token))
    print(f"[pap12k] ready in {time.monotonic() - t0:.1f}s", flush=True)
    pap_panos = load_pap12k_panos(zip_path)
    print(f"[pap12k] parsed {len(pap_panos)} panoramas", flush=True)

    t1 = time.monotonic()
    print("[mp3d-sem] downloading JunweiZheng/matterport3d...", flush=True)
    mp3d_sem_dir = Path(snapshot_download("JunweiZheng/matterport3d", repo_type="dataset", token=hf_token))
    print(f"[mp3d-sem] downloaded in {time.monotonic() - t1:.1f}s", flush=True)
    mp3d_sem_panos = load_mp3d_semantic_panos(mp3d_sem_dir)
    print(f"[mp3d-sem] parsed {len(mp3d_sem_panos)} valid semantic panoramas", flush=True)

    # Stratified split for PAP-12K (zero panorama leakage)
    rng = random.Random(args.seed)
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p_obj in pap_panos:
        by_room[p_obj["room_type"]].append(p_obj)
    pap_splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for _, grp in sorted(by_room.items()):
        rng.shuffle(grp)
        n_test = max(2, int(round(len(grp) * 0.10)))
        n_val = max(2, int(round(len(grp) * 0.10)))
        pap_splits["test"].extend(grp[:n_test])
        pap_splits["validation"].extend(grp[n_test : n_test + n_val])
        pap_splits["train"].extend(grp[n_test + n_val :])

    # Split JunweiZheng/matterport3d 80 / 10 / 10 by panorama ID (zero leakage)
    rng.shuffle(mp3d_sem_panos)
    n_m = len(mp3d_sem_panos)
    n_m_test = int(round(n_m * 0.10))
    n_m_val = int(round(n_m * 0.10))
    mp3d_sem_splits = {
        "test": mp3d_sem_panos[:n_m_test],
        "validation": mp3d_sem_panos[n_m_test : n_m_test + n_m_val],
        "train": mp3d_sem_panos[n_m_test + n_m_val :],
    }

    mp3d_cap_splits = collect_matterport_captions(
        args.mp3d_cap_train, args.mp3d_cap_val, args.mp3d_cap_test, args.width, args.height, args.seed + 77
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
            srng = random.Random(args.seed + offset)
            rows: list[dict[str, Any]] = []

            # 1. PAP-12K (4x lossless 360 yaw-shift on train; unshifted 0 deg on val/test)
            pap_shifts = (0, 90, 180, 270) if split_name == "train" else (0,)
            for idx, p_obj in enumerate(pap_splits[split_name]):
                base_im = resize_equirect_rgb(Image.open(io.BytesIO(zf.read(p_obj["img_member"]))), args.width, args.height)
                for sh in pap_shifts:
                    im_rot = roll_equirect_image(base_im, sh)
                    rot_items = [rotate_item_geometry(it, sh, it.get("mask_small")) for it in p_obj["items"]]
                    img_b = pil_to_jpeg_bytes(im_rot)
                    bid = f"pap12k_{split_name}_{p_obj['room_type']}_{p_obj['scene_id']}_r{sh}"
                    # Keep dataset well-balanced across yaw shifts.
                    n_aff = 2 if (sh == 0 or split_name != "train") else 1
                    n_sp = 2 if (sh == 0 or split_name != "train") else 1
                    rows.extend(
                        make_records_from_annotated_pano(
                            base_id=bid,
                            source="PanoramaOrg/PAP-12K",
                            room_type=p_obj["room_type"],
                            img_bytes=img_b,
                            img_path=f"{bid}.jpg",
                            items=rot_items,
                            absent_pool=ABSENT_CANDIDATES_PAP,
                            rng=srng,
                            include_grounding=(sh in {0, 180}),
                            n_affordance_qa=n_aff,
                            n_spatial_qa=n_sp,
                        )
                    )
                if (idx + 1) % 100 == 0:
                    print(f"[build:{split_name}] PAP-12K {idx + 1}/{len(pap_splits[split_name])}", flush=True)

            # 2. JunweiZheng/matterport3d semantic masks (2x yaw-shift on train; 0 deg on val/test)
            mp_shifts = (0, 180) if split_name == "train" else (0,)
            for idx, m_obj in enumerate(mp3d_sem_splits[split_name]):
                base_im = resize_equirect_rgb(Image.open(m_obj["rgb_path"]), args.width, args.height)
                for sh in mp_shifts:
                    im_rot = roll_equirect_image(base_im, sh)
                    rot_items = [rotate_item_geometry(it, sh, it.get("mask_small")) for it in m_obj["items"]]
                    img_b = pil_to_jpeg_bytes(im_rot)
                    bid = f"mp3dsem_{split_name}_{m_obj['pano_id'][:12]}_r{sh}"
                    rows.extend(
                        make_records_from_annotated_pano(
                            base_id=bid,
                            source="JunweiZheng/matterport3d",
                            room_type="indoor_space",
                            img_bytes=img_b,
                            img_path=f"{bid}.jpg",
                            items=rot_items,
                            absent_pool=ABSENT_CANDIDATES_MP3D,
                            rng=srng,
                            include_grounding=True,
                            n_affordance_qa=0,
                            n_spatial_qa=2,
                        )
                    )
                if (idx + 1) % 150 == 0:
                    print(f"[build:{split_name}] MP3D-sem {idx + 1}/{len(mp3d_sem_splits[split_name])}", flush=True)

            # 3. Matterport3D_polished property descriptions
            rows.extend(mp3d_cap_splits[split_name])
            srng.shuffle(rows)

            counts = defaultdict(int)
            for r in rows:
                counts[r["task"]] += 1
            print(f"[build:{split_name}] total={len(rows)} tasks={dict(counts)}", flush=True)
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
    print("[done] PANO_V2_DATASET_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
