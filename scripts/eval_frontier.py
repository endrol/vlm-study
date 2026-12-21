#!/usr/bin/env python3
"""Evaluate OpenAI and Google Vertex AI (Gemini) models on the exact same 120 held-out
Floorplan JSON + Spatial QA test samples used for Qwen3-VL-8B before/after evaluation.

Run with:
  uv run --with pyarrow --with pillow --with openai --with google-genai \
      python3 scripts/eval_frontier.py --provider openai --model gpt-4.1
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from metrics import score_predictions  # noqa: E402


def load_dotenv_file(path: Path, override: bool = False) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if override or k not in os.environ:
            os.environ[k] = v


def ensure_test_parquet(cache_path: Path, hf_dataset: str) -> Path:
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        return cache_path
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("ERROR: HF_TOKEN required to download private test split parquet")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{hf_dataset}/resolve/main/data/test-00000-of-00001.parquet"
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {hf_token}", "User-Agent": "vlm-study"}
    )
    print(f"[data] downloading {hf_dataset} test parquet...", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp:
        cache_path.write_bytes(resp.read())
    print(f"[data] saved {cache_path} ({cache_path.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return cache_path


def load_matched_samples(parquet_path: Path, reference_eval_json: Path, limit: int = 0) -> list[dict[str, Any]]:
    ref = json.loads(reference_eval_json.read_text(encoding="utf-8"))
    ref_ids = [r["sample_id"] for r in ref["all_predictions"]]
    if limit > 0:
        # Take half floorplan_json and half floorplan_qa for balanced smoke checks.
        fp_ids = [r["sample_id"] for r in ref["all_predictions"] if r["task"] == "floorplan_json"][: max(1, limit // 2)]
        qa_ids = [r["sample_id"] for r in ref["all_predictions"] if r["task"] == "floorplan_qa"][: max(1, limit - len(fp_ids))]
        ref_ids = fp_ids + qa_ids

    table = pq.read_table(parquet_path)
    rows_by_id: dict[str, dict[str, Any]] = {}
    for row in table.to_pylist():
        rows_by_id[row["sample_id"]] = row

    samples = []
    for sid in ref_ids:
        row = rows_by_id[sid]
        img_field = row["image"]
        img_bytes = img_field["bytes"] if isinstance(img_field, dict) else img_field
        samples.append(
            {
                "sample_id": sid,
                "task": row["task"],
                "image_bytes": img_bytes,
                "system_prompt": row["system_prompt"],
                "user_prompt": row["user_prompt"],
                "target_json": row["target_json"],
                "meta": json.loads(row["meta_json"]),
            }
        )
    return samples


def call_openai(client: Any, model: str, sample: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    b64 = base64.b64encode(sample["image_bytes"]).decode("ascii")
    max_toks = 768 if sample["task"] == "floorplan_json" else 256
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sample["system_prompt"]},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": sample["user_prompt"]},
                ],
            },
        ],
    }
    # Reasoning/newer OpenAI models use max_completion_tokens and omit temperature=0.
    if model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        kwargs["max_completion_tokens"] = 4096
    else:
        kwargs["max_tokens"] = max_toks
        kwargs["temperature"] = 0.0

    resp = client.chat.completions.create(**kwargs)
    text = (resp.choices[0].message.content or "").strip()
    usage = resp.usage
    meta = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }
    return text, meta


def call_vertex_gemini(
    client: Any, model: str, sample: dict[str, Any], thinking_level: str = ""
) -> tuple[str, dict[str, Any]]:
    from google.genai import types

    is_newer = "gemini-4" in model or "gemini-3" in model
    max_toks = 16384 if is_newer else (1024 if sample["task"] == "floorplan_json" else 384)
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": sample["system_prompt"],
        "temperature": 0.0,
        "max_output_tokens": max_toks,
        "response_mime_type": "application/json",
    }
    if thinking_level:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level.upper())
    elif "2.5-flash" in model:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    resp = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=sample["image_bytes"], mime_type="image/jpeg"),
            sample["user_prompt"],
        ],
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    text = (resp.text or "").strip()
    um = getattr(resp, "usage_metadata", None)
    meta = {
        "prompt_tokens": getattr(um, "prompt_token_count", None),
        "completion_tokens": getattr(um, "candidates_token_count", None),
    }
    return text, meta


def eval_one(
    provider: str,
    client: Any,
    model: str,
    sample: dict[str, Any],
    retries: int = 4,
    thinking_level: str = "",
) -> dict[str, Any]:
    last_err = ""
    for attempt in range(retries):
        t0 = time.monotonic()
        try:
            if provider == "openai":
                text, usage = call_openai(client, model, sample)
            else:
                text, usage = call_vertex_gemini(client, model, sample, thinking_level=thinking_level)
            dt = time.monotonic() - t0
            return {
                "sample_id": sample["sample_id"],
                "task": sample["task"],
                "gold_json": sample["target_json"],
                "pred_text": text,
                "meta": sample["meta"],
                "latency_sec": round(dt, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "error": None,
            }
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries - 1:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
    return {
        "sample_id": sample["sample_id"],
        "task": sample["task"],
        "gold_json": sample["target_json"],
        "pred_text": "",
        "meta": sample["meta"],
        "latency_sec": 0.0,
        "prompt_tokens": None,
        "output_tokens": None,
        "error": last_err,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark OpenAI / Vertex Gemini on exact 120 floorplan test samples")
    p.add_argument("--provider", choices=["openai", "gemini"], required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--vertex-location", type=str, default="us-central1")
    p.add_argument("--thinking-level", type=str, default="", help="Optional Gemini thinking level (low/medium/high)")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/floorplan-json-qa-v1")
    p.add_argument("--ref-eval", type=str, default=str(REPO_ROOT / "outputs/eval_after.json"))
    p.add_argument("--cache-parquet", type=str, default=str(REPO_ROOT / "outputs/test_split.parquet"))
    p.add_argument("--limit", type=int, default=0, help="0 = all 120 samples; >0 for smoke test")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    load_dotenv_file(REPO_ROOT / ".env", override=False)
    load_dotenv_file(Path("/Users/damingluo/workspace/colab_projs/.env"), override=False)

    parquet_path = ensure_test_parquet(Path(args.cache_parquet), args.hf_dataset)
    samples = load_matched_samples(parquet_path, Path(args.ref_eval), limit=args.limit)
    print(f"[eval] provider={args.provider} model={args.model} n={len(samples)} workers={args.workers}", flush=True)

    if args.provider == "openai":
        from openai import OpenAI

        client = OpenAI()
    else:
        from google import genai

        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise SystemExit("ERROR: GOOGLE_CLOUD_PROJECT not set in .env")
        client = genai.Client(vertexai=True, project=project, location=args.vertex_location)

    t_start = time.monotonic()
    results_by_id: dict[str, dict[str, Any]] = {}
    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                eval_one, args.provider, client, args.model, s, 4, args.thinking_level
            ): s["sample_id"]
            for s in samples
        }
        for fut in as_completed(futs):
            rec = fut.result()
            results_by_id[rec["sample_id"]] = rec
            done += 1
            if rec.get("error"):
                errors += 1
                print(f"[err] {rec['sample_id']}: {rec['error'][:160]}", flush=True)
            if done % 20 == 0 or done == len(samples):
                ordered_so_far = [results_by_id[s["sample_id"]] for s in samples if s["sample_id"] in results_by_id]
                partial = score_predictions(ordered_so_far)
                fp = partial.get("floorplan_json", {})
                qa = partial.get("floorplan_qa", {})
                print(
                    f"[eval] {done}/{len(samples)} elapsed={time.monotonic() - t_start:.1f}s errs={errors} "
                    f"fp_json={fp.get('strict_json_rate')} room_f1={fp.get('room_count_f1')} "
                    f"qa_em={qa.get('exact_match')}",
                    flush=True,
                )

    ordered = [results_by_id[s["sample_id"]] for s in samples]
    metrics = score_predictions(ordered)
    lats = [r["latency_sec"] for r in ordered if r["latency_sec"] > 0]
    prompt_toks = sum(r["prompt_tokens"] or 0 for r in ordered)
    out_toks = sum(r["output_tokens"] or 0 for r in ordered)

    safe_model = args.model.replace("/", "_").replace(":", "_")
    out_path = Path(args.out_json) if args.out_json else (REPO_ROOT / "outputs" / f"eval_{args.provider}_{safe_model}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "provider": args.provider,
        "model_id": args.model,
        "metrics": metrics,
        "perf": {
            "total_sec": round(time.monotonic() - t_start, 2),
            "avg_latency_sec": round(sum(lats) / max(1, len(lats)), 3),
            "total_prompt_tokens": prompt_toks,
            "total_output_tokens": out_toks,
            "num_errors": errors,
        },
        "examples_floorplan_json": [r for r in ordered if r["task"] == "floorplan_json"][:5],
        "examples_floorplan_qa": [r for r in ordered if r["task"] == "floorplan_qa"][:5],
        "all_predictions": ordered,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] saved {out_path}", flush=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
