#!/usr/bin/env python3
"""Print a clean side-by-side comparison table across all saved eval JSON reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from metrics import parse_json_response  # noqa: E402


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def label_for(path: Path, data: dict[str, Any]) -> str:
    if path.name == "eval_before.json":
        return "Qwen3-VL-8B (base)"
    if path.name == "eval_after.json":
        return "Qwen3-VL-8B (ours, LoRA)"
    return f"{data.get('provider', '?')}:{data.get('model_id', path.stem)}"


def main() -> None:
    out_dir = REPO_ROOT / "outputs"
    files = []
    for fixed in ["eval_before.json", "eval_after.json"]:
        p = out_dir / fixed
        if p.exists():
            files.append(p)
    for p in sorted(out_dir.glob("eval_*.json")):
        if p.name not in {"eval_before.json", "eval_after.json"}:
            files.append(p)

    reports = [(label_for(p, d), d) for p in files for d in [load_report(p)]]
    if not reports:
        raise SystemExit("No eval JSONs found in outputs/")

    print("=== Floorplan JSON (60 held-out real architectural plans) ===")
    hdr = f"{'Model':<28} | {'JSON%':>6} | {'RoomF1':>6} | {'RoomsMAE':>8} | {'WallsMAE':>8} | {'DoorsMAE':>8} | {'WinMAE':>7} | {'Lat(s)':>6}"
    print(hdr)
    print("-" * len(hdr))
    for name, d in reports:
        fp = d["metrics"].get("floorplan_json", {})
        perf = d.get("perf", {})
        print(
            f"{name:<28} | {fp.get('strict_json_rate', 0)*100:5.1f}% | {fp.get('room_count_f1', 0):6.3f} | "
            f"{str(fp.get('total_rooms_mae')):>8} | {str(fp.get('total_walls_mae')):>8} | "
            f"{str(fp.get('total_doors_mae')):>8} | {str(fp.get('total_windows_mae')):>7} | "
            f"{perf.get('avg_latency_sec', 0):6.2f}"
        )

    print("\n=== Spatial Floorplan QA (60 held-out spatial questions) ===")
    hdr2 = f"{'Model':<28} | {'JSON%':>6} | {'ExactMatch':>10} | {'Correct':>9}"
    print(hdr2)
    print("-" * len(hdr2))
    for name, d in reports:
        qa = d["metrics"].get("floorplan_qa", {})
        print(
            f"{name:<28} | {qa.get('strict_json_rate', 0)*100:5.1f}% | "
            f"{qa.get('exact_match', 0)*100:9.1f}% | {qa.get('correct', 0):>4}/{qa.get('num_samples', 0):<4}"
        )

    # Also compute matched-valid Floorplan JSON MAE across all models
    fp_maps = [
        (name, {r["sample_id"]: r for r in d["all_predictions"] if r["task"] == "floorplan_json"})
        for name, d in reports
    ]
    common_valid_ids = set(fp_maps[0][1].keys())
    for _, mp in fp_maps:
        valid_here = {sid for sid, r in mp.items() if parse_json_response(r["pred_text"])[0] is not None}
        common_valid_ids &= valid_here

    if common_valid_ids:
        print(f"\n=== Matched Valid-JSON Subset MAE (n={len(common_valid_ids)} plans valid across ALL models) ===")
        hdr3 = f"{'Model':<28} | {'RoomsMAE':>8} | {'WallsMAE':>8} | {'DoorsMAE':>8} | {'WinMAE':>7}"
        print(hdr3)
        print("-" * len(hdr3))
        for name, mp in fp_maps:
            errs = {k: [] for k in ("total_rooms", "total_walls", "total_doors", "total_windows")}
            for sid in common_valid_ids:
                pred, _ = parse_json_response(mp[sid]["pred_text"])
                gold = json.loads(mp[sid]["gold_json"])
                for k in errs:
                    if isinstance((pred or {}).get(k), (int, float)):
                        errs[k].append(abs(float(pred[k]) - float(gold[k])))
            vals = {k: (f"{sum(v)/len(v):.2f}" if v else "n/a") for k, v in errs.items()}
            print(
                f"{name:<28} | {vals['total_rooms']:>8} | {vals['total_walls']:>8} | "
                f"{vals['total_doors']:>8} | {vals['total_windows']:>7}"
            )


if __name__ == "__main__":
    main()
