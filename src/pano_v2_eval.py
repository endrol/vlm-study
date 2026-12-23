#!/usr/bin/env python3
"""Evaluate base or LoRA-finetuned Qwen3-VL (32B / 8B) on held-out pano-spatial-v2 test split."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from pano_v2_metrics import score_pano_v2_predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Qwen3-VL on pano-spatial-v2")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-32B-Instruct")
    p.add_argument("--adapter", type=str, default="", help="HF repo or local dir of LoRA adapter (empty = base)")
    p.add_argument("--adapter-subfolder", type=str, default="best")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/pano-spatial-v2")
    p.add_argument("--local-dataset", type=str, default="/content/pano_spatial_v2")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--per-task", type=int, default=40, help="Samples per task (inventory, grounding, spatial_qa)")
    p.add_argument("--quant", type=str, choices=["auto", "4bit", "bf16"], default="auto")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--upload-repo", type=str, default="")
    p.add_argument("--upload-path", type=str, default="")
    return p.parse_args()


def main() -> None:
    t_start = time.monotonic()
    args = parse_args()
    hf_token = os.environ.get("HF_TOKEN")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    is_large = any(tag in args.model_id.lower() for tag in ("27b", "30b", "32b", "70b", "72b"))
    use_4bit = (vram_gib < 35.0 or (is_large and vram_gib < 95.0)) if args.quant == "auto" else (args.quant == "4bit")
    compute_dtype = torch.bfloat16 if props.major >= 8 else torch.float16
    print(
        f"[eval] model={args.model_id} gpu={props.name} vram={vram_gib:.2f}GiB "
        f"quant={'4bit' if use_4bit else 'bf16'} compute_dtype={compute_dtype} adapter={args.adapter or 'BASE'}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model_id, token=hf_token)
    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_id,
            quantization_config=bnb_cfg,
            dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
            token=hf_token,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_id,
            dtype=compute_dtype,
            attn_implementation="sdpa",
            token=hf_token,
        ).to(device)

    if args.adapter:
        local_adapter = Path(args.adapter)
        if local_adapter.exists():
            model = PeftModel.from_pretrained(model, str(local_adapter))
        else:
            model = PeftModel.from_pretrained(
                model, args.adapter, subfolder=args.adapter_subfolder, token=hf_token
            )
    model.eval()
    model.config.use_cache = True

    local_ds_path = Path(args.local_dataset)
    if local_ds_path.exists() and (local_ds_path / "dataset_dict.json").exists():
        ds_all = load_from_disk(str(local_ds_path))
    else:
        ds_all = load_dataset(args.hf_dataset, token=hf_token)
    split_ds = ds_all[args.split]

    selected: list[dict[str, Any]] = []
    counts = {"pano_inventory_json": 0, "pano_grounding_json": 0, "pano_spatial_qa": 0}
    for i in range(len(split_ds)):
        row = split_ds[i]
        t = row["task"]
        if t in counts and counts[t] < args.per_task:
            selected.append(row)
            counts[t] += 1
        if all(c >= args.per_task for c in counts.values()):
            break
    print(f"[eval] selected={counts} total={len(selected)}", flush=True)

    records: list[dict[str, Any]] = []
    gen_times: list[float] = []
    out_tokens_total = 0

    for idx, row in enumerate(selected):
        img = row["image"].convert("RGB")
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": row["system_prompt"]}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": row["user_prompt"]},
                ],
            },
        ]
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(device)

        max_new = 512 if row["task"] == "pano_inventory_json" else 160
        t0 = time.monotonic()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        dt = time.monotonic() - t0
        gen_times.append(dt)
        new_ids = gen[0][inputs["input_ids"].shape[1] :]
        out_tokens_total += int(new_ids.shape[0])
        pred_text = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        records.append(
            {
                "sample_id": row["sample_id"],
                "task": row["task"],
                "source": row["source"],
                "gold_text": row["target_text"],
                "pred_text": pred_text,
                "meta": json.loads(row["meta_json"]),
                "latency_sec": round(dt, 3),
                "output_tokens": int(new_ids.shape[0]),
            }
        )
        if (idx + 1) % 20 == 0 or (idx + 1) == len(selected):
            partial = score_pano_v2_predictions(records)
            print(
                f"[eval] {idx + 1}/{len(selected)} elapsed={(time.monotonic() - t_start) / 60:.1f}m "
                f"partial={json.dumps({k: v for k, v in partial.items() if k != 'total_samples'})}",
                flush=True,
            )

    metrics = score_pano_v2_predictions(records)
    report = {
        "model_id": args.model_id,
        "adapter": args.adapter or "BASE",
        "adapter_subfolder": args.adapter_subfolder if args.adapter else "",
        "gpu": props.name,
        "quant": "4bit-nf4" if use_4bit else "bf16",
        "split": args.split,
        "metrics": metrics,
        "perf": {
            "total_sec": round(time.monotonic() - t_start, 2),
            "avg_latency_sec": round(sum(gen_times) / max(1, len(gen_times)), 3),
            "avg_tok_per_sec": round(out_tokens_total / max(1e-6, sum(gen_times)), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        },
        "all_predictions": records,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] PANO_V2_EVAL_COMPLETE metrics={json.dumps(metrics, indent=2)}", flush=True)

    if args.upload_repo and args.upload_path and hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.upload_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=args.upload_path,
            repo_id=args.upload_repo,
            repo_type="model",
            commit_message=f"upload {args.upload_path}",
        )
        print(f"[hf] uploaded {args.upload_path} to {args.upload_repo}", flush=True)


if __name__ == "__main__":
    main()
