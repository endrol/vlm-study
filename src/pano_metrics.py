"""Evaluation metrics for 360-degree panorama inspection JSON and plain-text QA."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from metrics import parse_json_response

REQUIRED_PANO_KEYS = {"room_type", "total_items", "items"}
VALID_SECTORS = {"center", "right", "back", "left"}
VALID_ZONES = {"upper", "mid", "lower"}

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "in", "on", "at", "of",
    "to", "for", "with", "by", "from", "and", "or", "it", "its", "this", "that", "these", "those",
    "there", "here", "you", "can", "see", "located", "visible", "area", "level", "sector", "room",
    "panorama", "360", "degree", "image", "photo", "shows", "has", "have",
}


def norm_label(s: Any) -> str:
    s = str(s or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    if s == "livingroom":
        return "living_room"
    if s == "others":
        return "other"
    return s


def norm_item_words(s: Any) -> str:
    return norm_label(s).replace("_", " ")


def multiset_f1_list(pred_items: list[str], gold_items: list[str]) -> float:
    pc = Counter(norm_label(x) for x in pred_items if norm_label(x))
    gc = Counter(norm_label(x) for x in gold_items if norm_label(x))
    if not pc and not gc:
        return 1.0
    if not pc or not gc:
        return 0.0
    tp = sum(min(pc[k], gc[k]) for k in set(pc) | set(gc))
    p_tot = sum(pc.values())
    g_tot = sum(gc.values())
    if tp == 0:
        return 0.0
    prec = tp / p_tot
    rec = tp / g_tot
    return 2.0 * prec * rec / (prec + rec)


def content_token_f1(pred: str, gold: str) -> float:
    def tok(txt: str) -> Counter[str]:
        words = re.findall(r"[a-z0-9]+", (txt or "").lower())
        return Counter(w for w in words if w not in _STOPWORDS and len(w) > 1)

    pc = tok(pred)
    gc = tok(gold)
    if not pc and not gc:
        return 1.0
    if not pc or not gc:
        return 0.0
    tp = sum(min(pc[k], gc[k]) for k in set(pc) | set(gc))
    if tp == 0:
        return 0.0
    prec = tp / sum(pc.values())
    rec = tp / sum(gc.values())
    return 2.0 * prec * rec / (prec + rec)


def _extract_sector_mentions(text: str) -> set[str]:
    low = (text or "").lower()
    found = set()
    for sec in VALID_SECTORS:
        if re.search(rf"\b{sec}\b", low):
            found.add(sec)
    if "front" in low and "center" not in found:
        found.add("center")
    if "rear" in low and "back" not in found:
        found.add("back")
    return found


def score_pano_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score mixed `pano_inspection_json` and plain-text `pano_qa` predictions."""
    json_recs = [r for r in records if r["task"] == "pano_inspection_json"]
    qa_recs = [r for r in records if r["task"] == "pano_qa"]

    out: dict[str, Any] = {"total_samples": len(records)}

    if json_recs:
        n = len(json_recs)
        strict_ok = 0
        parsed_ok = 0
        schema_ok = 0
        room_ok = 0
        item_f1s: list[float] = []
        count_errs: list[float] = []
        sector_hits = 0
        sector_total = 0
        zone_hits = 0
        zone_total = 0

        for r in json_recs:
            gold = json.loads(r["gold_text"])
            pred, is_strict = parse_json_response(r["pred_text"])
            strict_ok += int(is_strict)
            if pred is None:
                item_f1s.append(0.0)
                continue
            parsed_ok += 1
            if REQUIRED_PANO_KEYS.issubset(pred.keys()) and isinstance(pred.get("items"), list):
                schema_ok += 1

            if norm_label(pred.get("room_type")) == norm_label(gold.get("room_type")):
                room_ok += 1

            gold_items = gold.get("items") or []
            pred_items_raw = pred.get("items") if isinstance(pred.get("items"), list) else []
            pred_items = [x for x in pred_items_raw if isinstance(x, dict)]

            gold_names = [x.get("name", "") for x in gold_items]
            pred_names = [x.get("name", "") for x in pred_items]
            item_f1s.append(multiset_f1_list(pred_names, gold_names))

            if isinstance(pred.get("total_items"), (int, float)):
                count_errs.append(abs(int(pred["total_items"]) - int(gold["total_items"])))

            # Evaluate 360 sector & vertical zone accuracy on matched items.
            pred_by_name: dict[str, dict[str, Any]] = {}
            for it in pred_items:
                nm = norm_label(it.get("name"))
                if nm and nm not in pred_by_name:
                    pred_by_name[nm] = it
            for git in gold_items:
                nm = norm_label(git.get("name"))
                if nm in pred_by_name:
                    pit = pred_by_name[nm]
                    sector_total += 1
                    zone_total += 1
                    if norm_label(pit.get("sector")) == norm_label(git.get("sector")):
                        sector_hits += 1
                    if norm_label(pit.get("vertical_zone")) == norm_label(git.get("vertical_zone")):
                        zone_hits += 1

        out["pano_inspection_json"] = {
            "num_samples": n,
            "strict_json_rate": round(strict_ok / n, 4),
            "parsed_json_rate": round(parsed_ok / n, 4),
            "schema_valid_rate": round(schema_ok / n, 4),
            "room_type_acc": round(room_ok / n, 4),
            "item_f1": round(sum(item_f1s) / n, 4),
            "sector_acc_on_matched": round(sector_hits / sector_total, 4) if sector_total else None,
            "sector_matched_n": sector_total,
            "vertical_zone_acc_on_matched": round(zone_hits / zone_total, 4) if zone_total else None,
            "total_items_mae": round(sum(count_errs) / len(count_errs), 3) if count_errs else None,
            "total_items_scored_n": len(count_errs),
        }

    if qa_recs:
        n = len(qa_recs)
        plain_ok = 0
        tok_f1s: list[float] = []
        item_hits = 0
        item_total = 0
        sec_hits = 0
        sec_total = 0
        yesno_hits = 0
        yesno_total = 0
        by_type: dict[str, list[float]] = {}

        for r in qa_recs:
            pred = (r["pred_text"] or "").strip()
            gold = (r["gold_text"] or "").strip()
            meta = r.get("meta") or {}
            qtype = meta.get("qa_type", "unknown")

            parsed_as_json, _ = parse_json_response(pred)
            if parsed_as_json is None and len(pred) > 0:
                plain_ok += 1

            f1 = content_token_f1(pred, gold)
            tok_f1s.append(f1)
            by_type.setdefault(qtype, []).append(f1)

            low_pred = pred.lower().replace("_", " ")
            target_item = meta.get("target_item")
            if target_item and qtype != "presence_check":
                item_total += 1
                item_phrase = norm_item_words(target_item)
                # Match either full phrase or all non-trivial words.
                words = [w for w in item_phrase.split() if len(w) > 2]
                if item_phrase in low_pred or (words and all(w in low_pred for w in words)):
                    item_hits += 1

            target_sec = meta.get("target_sector")
            if target_sec:
                sec_total += 1
                if target_sec in _extract_sector_mentions(pred):
                    sec_hits += 1

            if qtype == "presence_check" and "expected_present" in meta:
                yesno_total += 1
                exp = bool(meta["expected_present"])
                starts_yes = bool(re.match(r"^\s*yes\b", low_pred))
                starts_no = bool(re.match(r"^\s*no\b", low_pred))
                if (exp and starts_yes) or ((not exp) and starts_no):
                    yesno_hits += 1

        out["pano_qa"] = {
            "num_samples": n,
            "plain_text_rate": round(plain_ok / n, 4),
            "token_f1": round(sum(tok_f1s) / n, 4),
            "target_item_hit_rate": round(item_hits / item_total, 4) if item_total else None,
            "target_item_n": item_total,
            "sector_hit_rate": round(sec_hits / sec_total, 4) if sec_total else None,
            "sector_n": sec_total,
            "presence_acc": round(yesno_hits / yesno_total, 4) if yesno_total else None,
            "presence_n": yesno_total,
            "token_f1_by_type": {
                k: {"n": len(v), "token_f1": round(sum(v) / len(v), 4)}
                for k, v in sorted(by_type.items())
            },
        }

    return out
