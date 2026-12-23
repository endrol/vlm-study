"""Evaluation metrics for pano-spatial-v2:
- pano_inventory_json: strict JSON, room_type acc, item F1, circular yaw MAE (deg),
  sector acc, vertical_zone acc, size acc, mean bbox IoU & Acc@0.5.
- pano_grounding_json: presence acc, sector acc, circular yaw MAE, bbox IoU & Acc@0.5.
- pano_spatial_qa: plain-text rate, relative left/right acc, size/height comparison acc,
  presence acc, target item & sector hit rates, content token F1.
"""

from __future__ import annotations

import json
import re
from typing import Any

from metrics import parse_json_response
from pano_metrics import content_token_f1, multiset_f1_list, norm_item_words, norm_label

REQUIRED_INV_KEYS = {"room_type", "total_items", "items"}
REQUIRED_GND_KEYS = {"item", "present"}
VALID_SECTORS = {"center", "right", "back", "left"}


def circular_deg_err(pred_deg: float, gold_deg: float) -> float:
    diff = abs((float(pred_deg) - float(gold_deg)) % 360.0)
    return min(diff, 360.0 - diff)


def bbox_iou(b1: Any, b2: Any) -> float | None:
    if not (isinstance(b1, list) and isinstance(b2, list) and len(b1) == 4 and len(b2) == 4):
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in b1]
        gx1, gy1, gx2, gy2 = [float(v) for v in b2]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1 or gx2 <= gx1 or gy2 <= gy1:
        return 0.0
    ix1, iy1 = max(x1, gx1), max(y1, gy1)
    ix2, iy2 = min(x2, gx2), min(y2, gy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = (x2 - x1) * (y2 - y1)
    a2 = (gx2 - gx1) * (gy2 - gy1)
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _extract_sectors(text: str) -> set[str]:
    low = (text or "").lower()
    found = {s for s in VALID_SECTORS if re.search(rf"\b{s}\b", low)}
    if "front" in low and "center" not in found:
        found.add("center")
    if "rear" in low and "back" not in found:
        found.add("back")
    return found


def score_pano_v2_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    inv_recs = [r for r in records if r["task"] == "pano_inventory_json"]
    gnd_recs = [r for r in records if r["task"] == "pano_grounding_json"]
    qa_recs = [r for r in records if r["task"] == "pano_spatial_qa"]

    out: dict[str, Any] = {"total_samples": len(records)}

    if inv_recs:
        n = len(inv_recs)
        strict_ok = parsed_ok = schema_ok = room_ok = room_n = 0
        item_f1s: list[float] = []
        count_errs: list[float] = []
        sec_hits = sec_tot = vz_hits = sz_hits = 0
        yaw_errs: list[float] = []
        ious: list[float] = []

        for r in inv_recs:
            gold = json.loads(r["gold_text"])
            pred, is_strict = parse_json_response(r["pred_text"])
            strict_ok += int(is_strict)
            if pred is None:
                item_f1s.append(0.0)
                continue
            parsed_ok += 1
            if REQUIRED_INV_KEYS.issubset(pred.keys()) and isinstance(pred.get("items"), list):
                schema_ok += 1
            if gold.get("room_type") and gold.get("room_type") != "indoor_space":
                room_n += 1
                if norm_label(pred.get("room_type")) == norm_label(gold.get("room_type")):
                    room_ok += 1
            gold_items = gold.get("items") or []
            pred_items = [x for x in (pred.get("items") or []) if isinstance(x, dict)]
            item_f1s.append(multiset_f1_list([x.get("name", "") for x in pred_items], [x.get("name", "") for x in gold_items]))
            if isinstance(pred.get("total_items"), (int, float)):
                count_errs.append(abs(int(pred["total_items"]) - int(gold["total_items"])))

            pred_by_name: dict[str, dict[str, Any]] = {}
            for it in pred_items:
                nm = norm_label(it.get("name"))
                if nm and nm not in pred_by_name:
                    pred_by_name[nm] = it
            for git in gold_items:
                nm = norm_label(git.get("name"))
                if nm in pred_by_name:
                    pit = pred_by_name[nm]
                    sec_tot += 1
                    sec_hits += int(norm_label(pit.get("sector")) == norm_label(git.get("sector")))
                    vz_hits += int(norm_label(pit.get("vertical_zone")) == norm_label(git.get("vertical_zone")))
                    sz_hits += int(norm_label(pit.get("size")) == norm_label(git.get("size")))
                    if isinstance(pit.get("yaw_deg"), (int, float)) and isinstance(git.get("yaw_deg"), (int, float)):
                        yaw_errs.append(circular_deg_err(pit["yaw_deg"], git["yaw_deg"]))
                    iou = bbox_iou(pit.get("bbox_2d"), git.get("bbox_2d"))
                    if iou is not None:
                        ious.append(iou)

        out["pano_inventory_json"] = {
            "num_samples": n,
            "strict_json_rate": round(strict_ok / n, 4),
            "schema_valid_rate": round(schema_ok / n, 4),
            "room_type_acc": round(room_ok / room_n, 4) if room_n else None,
            "item_f1": round(sum(item_f1s) / n, 4),
            "matched_items_n": sec_tot,
            "sector_acc": round(sec_hits / sec_tot, 4) if sec_tot else None,
            "vertical_zone_acc": round(vz_hits / sec_tot, 4) if sec_tot else None,
            "size_acc": round(sz_hits / sec_tot, 4) if sec_tot else None,
            "yaw_mae_deg": round(sum(yaw_errs) / len(yaw_errs), 2) if yaw_errs else None,
            "bbox_mean_iou": round(sum(ious) / len(ious), 4) if ious else None,
            "bbox_acc_05": round(sum(1 for v in ious if v >= 0.5) / len(ious), 4) if ious else None,
            "total_items_mae": round(sum(count_errs) / len(count_errs), 3) if count_errs else None,
        }

    if gnd_recs:
        n = len(gnd_recs)
        strict_ok = pres_ok = sec_hits = sec_tot = 0
        yaw_errs = []
        ious = []
        for r in gnd_recs:
            gold = json.loads(r["gold_text"])
            pred, is_strict = parse_json_response(r["pred_text"])
            strict_ok += int(is_strict)
            if pred is None or not REQUIRED_GND_KEYS.issubset(pred.keys()):
                continue
            p_pres = bool(pred.get("present"))
            g_pres = bool(gold.get("present"))
            pres_ok += int(p_pres == g_pres)
            if g_pres and p_pres:
                sec_tot += 1
                sec_hits += int(norm_label(pred.get("sector")) == norm_label(gold.get("sector")))
                if isinstance(pred.get("yaw_deg"), (int, float)) and isinstance(gold.get("yaw_deg"), (int, float)):
                    yaw_errs.append(circular_deg_err(pred["yaw_deg"], gold["yaw_deg"]))
                iou = bbox_iou(pred.get("bbox_2d"), gold.get("bbox_2d"))
                if iou is not None:
                    ious.append(iou)
        out["pano_grounding_json"] = {
            "num_samples": n,
            "strict_json_rate": round(strict_ok / n, 4),
            "presence_acc": round(pres_ok / n, 4),
            "sector_acc_on_tp": round(sec_hits / sec_tot, 4) if sec_tot else None,
            "yaw_mae_deg_on_tp": round(sum(yaw_errs) / len(yaw_errs), 2) if yaw_errs else None,
            "bbox_mean_iou_on_tp": round(sum(ious) / len(ious), 4) if ious else None,
            "bbox_acc_05_on_tp": round(sum(1 for v in ious if v >= 0.5) / len(ious), 4) if ious else None,
            "tp_n": sec_tot,
        }

    if qa_recs:
        n = len(qa_recs)
        plain_ok = 0
        tok_f1s: list[float] = []
        rel_hits = rel_tot = cmp_hits = cmp_tot = pres_hits = pres_tot = sec_hits = sec_tot = 0
        by_type: dict[str, list[float]] = {}

        for r in qa_recs:
            pred = (r["pred_text"] or "").strip()
            gold = (r["gold_text"] or "").strip()
            meta = r.get("meta") or {}
            qtype = meta.get("qa_type", "unknown")

            parsed_json, _ = parse_json_response(pred)
            if parsed_json is None and pred:
                plain_ok += 1

            f1 = content_token_f1(pred, gold)
            tok_f1s.append(f1)
            by_type.setdefault(qtype, []).append(f1)
            low = pred.lower().replace("_", " ")

            if qtype == "relative_direction" and meta.get("expected_direction"):
                rel_tot += 1
                exp_dir = meta["expected_direction"]  # "left" or "right"
                other_dir = "right" if exp_dir == "left" else "left"
                # Check which direction is stated first / exclusively.
                m_exp = re.search(rf"\b{exp_dir}\b", low)
                m_oth = re.search(rf"\b{other_dir}\b", low)
                if m_exp and (not m_oth or m_exp.start() < m_oth.start()):
                    rel_hits += 1
            elif qtype in {"compare_size", "compare_height"} and meta.get("expected_winner"):
                cmp_tot += 1
                win = norm_item_words(meta["expected_winner"])
                lose = norm_item_words(meta.get("expected_loser", ""))
                m_w = low.find(win)
                m_l = low.find(lose) if lose else -1
                if m_w >= 0 and (m_l < 0 or m_w < m_l):
                    cmp_hits += 1
            elif qtype == "presence_check" and "expected_present" in meta:
                pres_tot += 1
                exp = bool(meta["expected_present"])
                if (exp and re.match(r"^\s*yes\b", low)) or ((not exp) and re.match(r"^\s*no\b", low)):
                    pres_hits += 1

            if meta.get("target_sector"):
                sec_tot += 1
                if meta["target_sector"] in _extract_sectors(pred):
                    sec_hits += 1

        out["pano_spatial_qa"] = {
            "num_samples": n,
            "plain_text_rate": round(plain_ok / n, 4),
            "token_f1": round(sum(tok_f1s) / n, 4),
            "relative_dir_acc": round(rel_hits / rel_tot, 4) if rel_tot else None,
            "relative_dir_n": rel_tot,
            "comparison_acc": round(cmp_hits / cmp_tot, 4) if cmp_tot else None,
            "comparison_n": cmp_tot,
            "presence_acc": round(pres_hits / pres_tot, 4) if pres_tot else None,
            "presence_n": pres_tot,
            "sector_hit_rate": round(sec_hits / sec_tot, 4) if sec_tot else None,
            "sector_n": sec_tot,
            "token_f1_by_type": {
                k: {"n": len(v), "token_f1": round(sum(v) / len(v), 4)}
                for k, v in sorted(by_type.items())
            },
        }

    return out
