"""Evaluation metrics for Floorplan JSON extraction and Spatial Floorplan QA."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

REQUIRED_FLOORPLAN_KEYS = {
    "room_counts",
    "total_rooms",
    "total_walls",
    "total_doors",
    "total_windows",
    "rooms",
}


def parse_json_response(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse JSON from model output; returns (parsed_obj, was_strict_json)."""
    raw = text.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass

    # Fallback: strip markdown fences or extract outermost JSON object
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, False
    except Exception:
        pass

    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            pass
    return None, False


def normalize_answer(val: Any) -> str:
    s = str(val).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".!,;:")
    if s in {"yes", "true"}:
        return "true"
    if s in {"no", "false"}:
        return "false"
    if s in {"equal", "tied", "same", "neither", "both"}:
        return "same"
    return s


def multiset_f1(pred_counts: dict[str, int], gold_counts: dict[str, int]) -> float:
    p = Counter({str(k).strip().lower(): max(0, int(v)) for k, v in pred_counts.items() if isinstance(v, (int, float))})
    g = Counter({str(k).strip().lower(): max(0, int(v)) for k, v in gold_counts.items() if isinstance(v, (int, float))})
    tp = sum((p & g).values())
    p_tot = sum(p.values())
    g_tot = sum(g.values())
    if p_tot == 0 and g_tot == 0:
        return 1.0
    if tp == 0:
        return 0.0
    prec = tp / p_tot
    rec = tp / g_tot
    return 2.0 * prec * rec / (prec + rec)


def score_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute task-specific metrics over a list of prediction dicts.

    Each record must contain:
      task: "floorplan_json" | "floorplan_qa"
      gold_json: str
      pred_text: str
      meta: dict (optional, e.g. {"family": ...})
    """
    fp_records = [r for r in records if r["task"] == "floorplan_json"]
    qa_records = [r for r in records if r["task"] == "floorplan_qa"]

    out: dict[str, Any] = {"total_samples": len(records)}

    if fp_records:
        strict_json = 0
        parsed_json = 0
        schema_valid = 0
        room_f1s: list[float] = []
        abs_errs: dict[str, list[float]] = defaultdict(list)

        for r in fp_records:
            gold = json.loads(r["gold_json"])
            pred, is_strict = parse_json_response(r["pred_text"])
            strict_json += int(is_strict)
            if pred is None:
                room_f1s.append(0.0)
                continue
            parsed_json += 1
            has_schema = REQUIRED_FLOORPLAN_KEYS.issubset(pred.keys()) and isinstance(
                pred.get("room_counts"), dict
            ) and isinstance(pred.get("rooms"), list)
            schema_valid += int(has_schema)

            pred_rc = pred.get("room_counts") if isinstance(pred.get("room_counts"), dict) else {}
            room_f1s.append(multiset_f1(pred_rc, gold["room_counts"]))

            for k in ("total_rooms", "total_walls", "total_doors", "total_windows"):
                pv = pred.get(k)
                if isinstance(pv, (int, float)):
                    abs_errs[k].append(abs(float(pv) - float(gold[k])))

        n = len(fp_records)
        fp_summary: dict[str, Any] = {
            "num_samples": n,
            "strict_json_rate": round(strict_json / n, 4),
            "parsed_json_rate": round(parsed_json / n, 4),
            "schema_valid_rate": round(schema_valid / n, 4),
            "room_count_f1": round(sum(room_f1s) / n, 4),
        }
        for k in ("total_rooms", "total_walls", "total_doors", "total_windows"):
            vals = abs_errs[k]
            fp_summary[f"{k}_mae"] = round(sum(vals) / len(vals), 3) if vals else None
            fp_summary[f"{k}_scored_n"] = len(vals)
        out["floorplan_json"] = fp_summary

    if qa_records:
        strict_json = 0
        parsed_json = 0
        exact_match = 0
        by_family: dict[str, list[int]] = defaultdict(list)

        for r in qa_records:
            gold = json.loads(r["gold_json"])
            gold_ans = normalize_answer(gold["answer"])
            pred, is_strict = parse_json_response(r["pred_text"])
            strict_json += int(is_strict)
            fam = str((r.get("meta") or {}).get("family", "unknown"))
            if pred is None or "answer" not in pred:
                by_family[fam].append(0)
                continue
            parsed_json += 1
            ok = int(normalize_answer(pred["answer"]) == gold_ans)
            exact_match += ok
            by_family[fam].append(ok)

        n = len(qa_records)
        out["floorplan_qa"] = {
            "num_samples": n,
            "strict_json_rate": round(strict_json / n, 4),
            "parsed_json_rate": round(parsed_json / n, 4),
            "exact_match": round(exact_match / n, 4),
            "correct": exact_match,
            "by_family": {
                fam: {
                    "n": len(vals),
                    "em": round(sum(vals) / len(vals), 4),
                }
                for fam, vals in sorted(by_family.items())
            },
        }

    return out
