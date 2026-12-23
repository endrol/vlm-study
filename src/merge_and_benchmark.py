#!/usr/bin/env python3
"""Merge LoRA adapter into standalone bf16 Qwen3-VL-8B weights, push to private HF Hub,
and benchmark live OpenAI-compatible serving on held-out test floorplans.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from metrics import parse_json_response, score_predictions


def merge_lora_to_bf16(
    base_model_id: str,
    adapter_repo: str,
    adapter_subfolder: str,
    merged_dir: Path,
    push_repo: str,
    hf_token: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    print(f"[merge] loading base {base_model_id} in bf16 on CPU...", flush=True)
    processor = AutoProcessor.from_pretrained(base_model_id, token=hf_token)
    base = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        token=hf_token,
    )
    print(f"[merge] loading adapter {adapter_repo}/{adapter_subfolder}...", flush=True)
    if Path(adapter_repo).exists():
        peft_model = PeftModel.from_pretrained(base, adapter_repo)
    else:
        peft_model = PeftModel.from_pretrained(
            base, adapter_repo, subfolder=adapter_subfolder, token=hf_token
        )
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    processor.save_pretrained(merged_dir)
    merge_sec = time.monotonic() - t0
    print(f"[merge] saved merged bf16 weights to {merged_dir} in {merge_sec:.1f}s", flush=True)

    del merged, peft_model, base
    gc.collect()

    push_sec = 0.0
    if push_repo:
        t1 = time.monotonic()
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=push_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=push_repo,
            repo_type="model",
            commit_message="merged bf16 Qwen3-VL-8B floorplan JSON/QA model",
        )
        push_sec = time.monotonic() - t1
        print(f"[merge] uploaded merged model to {push_repo} in {push_sec:.1f}s", flush=True)

    return {
        "merged_dir": str(merged_dir),
        "push_repo": push_repo,
        "merge_sec": round(merge_sec, 1),
        "push_sec": round(push_sec, 1),
    }


def wait_for_health(base_url: str, timeout_sec: int = 300) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = str(e)
            time.sleep(2)
    raise RuntimeError(f"Server did not become healthy within {timeout_sec}s: {last_err}")


def pil_to_data_url(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def benchmark_live_server(
    model_path: str,
    hf_dataset: str,
    local_dataset: str,
    hf_token: str,
    num_samples: int = 12,
    port: int = 8000,
) -> dict[str, Any]:
    serve_script = Path(__file__).resolve().parent / "serve_openai.py"
    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token

    cmd = [
        sys.executable,
        str(serve_script),
        "--model-id",
        model_path,
        "--served-name",
        "qwen3-vl-8b-floorplan",
        "--quant",
        "auto",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    print(f"[serve] starting OpenAI-compatible server on port {port}...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    try:
        health = wait_for_health(base_url, timeout_sec=360)
        print(f"[serve] healthy: {health}", flush=True)

        local_ds_path = Path(local_dataset)
        if local_ds_path.exists() and (local_ds_path / "dataset_dict.json").exists():
            ds = load_from_disk(str(local_ds_path))["test"]
        else:
            ds = load_dataset(hf_dataset, split="test", token=hf_token)

        per_task = max(1, num_samples // 2)
        chosen: list[dict[str, Any]] = []
        counts = {"floorplan_json": 0, "floorplan_qa": 0}
        for i in range(len(ds)):
            r = ds[i]
            t = r["task"]
            if t in counts and counts[t] < per_task:
                chosen.append(r)
                counts[t] += 1
            if all(c >= per_task for c in counts.values()):
                break

        records: list[dict[str, Any]] = []
        latencies: list[float] = []
        tok_rates: list[float] = []
        for idx, row in enumerate(chosen):
            payload = {
                "model": "qwen3-vl-8b-floorplan",
                "temperature": 0.0,
                "max_tokens": 448 if row["task"] == "floorplan_json" else 160,
                "messages": [
                    {"role": "system", "content": row["system_prompt"]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": pil_to_data_url(row["image"])}},
                            {"type": "text", "text": row["user_prompt"]},
                        ],
                    },
                ],
            }
            t0 = time.monotonic()
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.monotonic() - t0
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            comp_toks = int(usage.get("completion_tokens", 0))
            tps = comp_toks / max(1e-6, dt)
            # Exclude first warmup request from steady-state latency stats.
            if idx > 0:
                latencies.append(dt)
                tok_rates.append(tps)
            parsed, is_strict = parse_json_response(content)
            records.append(
                {
                    "sample_id": row["sample_id"],
                    "task": row["task"],
                    "gold_json": row["target_json"],
                    "pred_text": content,
                    "meta": json.loads(row["meta_json"]),
                    "latency_sec": round(dt, 3),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": comp_toks,
                    "tok_per_sec": round(tps, 1),
                    "valid_json": parsed is not None,
                    "strict_json": is_strict,
                }
            )
            print(
                f"[serve] {idx + 1}/{len(chosen)} task={row['task']} "
                f"lat={dt:.2f}s tok/s={tps:.1f} valid_json={parsed is not None}",
                flush=True,
            )

        lat_sorted = sorted(latencies)
        p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
        p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0
        return {
            "health": health,
            "num_requests": len(records),
            "steady_state_p50_latency_sec": round(p50, 3),
            "steady_state_p95_latency_sec": round(p95, 3),
            "steady_state_avg_tok_per_sec": round(sum(tok_rates) / max(1, len(tok_rates)), 1),
            "scores": score_predictions(records),
            "sample_responses": records[:4],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    p = argparse.ArgumentParser(description="Merge LoRA and benchmark live OpenAI serving")
    p.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--adapter-repo", type=str, default="spacely-daming/qwen3-vl-8b-floorplan-lora")
    p.add_argument("--adapter-subfolder", type=str, default="best")
    p.add_argument("--merged-dir", type=str, default="/content/qwen3_vl_8b_floorplan_merged")
    p.add_argument("--push-merged-repo", type=str, default="spacely-daming/qwen3-vl-8b-floorplan-merged")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/floorplan-json-qa-v1")
    p.add_argument("--local-dataset", type=str, default="/content/floorplan_json_qa_v1")
    p.add_argument("--out-json", type=str, default="/content/serve_benchmark.json")
    p.add_argument("--num-samples", type=int, default=12)
    p.add_argument("--skip-serve", action="store_true", help="Only merge & push bf16 weights without running floorplan serve benchmark")
    args = p.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("ERROR: HF_TOKEN is required")

    merge_info = merge_lora_to_bf16(
        base_model_id=args.base_model_id,
        adapter_repo=args.adapter_repo,
        adapter_subfolder=args.adapter_subfolder,
        merged_dir=Path(args.merged_dir),
        push_repo=args.push_merged_repo,
        hf_token=hf_token,
    )
    serve_info = None
    if not args.skip_serve:
        serve_info = benchmark_live_server(
            model_path=args.merged_dir,
            hf_dataset=args.hf_dataset,
            local_dataset=args.local_dataset,
            hf_token=hf_token,
            num_samples=args.num_samples,
        )
    report = {"merge": merge_info, "serve_benchmark": serve_info}
    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    api = HfApi(token=hf_token)
    api.upload_file(
        path_or_fileobj=str(out_path),
        path_in_repo="serve_benchmark.json",
        repo_id=args.adapter_repo,
        repo_type="model",
        commit_message="upload serve benchmark report",
    )
    print(f"[done] MERGE_AND_SERVE_COMPLETE report={out_path}", flush=True)


if __name__ == "__main__":
    main()
