#!/usr/bin/env python3
"""LoRA / QLoRA fine-tuning of Qwen3-VL-8B-Instruct on Floorplan JSON + Spatial QA.

Features:
- Auto-selects 4-bit NF4 QLoRA on <35 GiB GPUs (L4) and bf16 LoRA on >=35 GiB GPUs (A100).
- Exact assistant-only loss masking verified on batch 0.
- Rolling `latest/` + `best/` checkpoints pushed to private HF Hub with auto-resume.
- Graceful SIGUSR1 handler: finishes current step, pushes `latest/` to HF Hub, exits 0
  for zero-loss L4 -> A100 migration.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

STOP_REQUESTED = False


def _handle_sigusr1(_signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\n[signal] SIGUSR1 received: will checkpoint to HF Hub after current step and exit cleanly.", flush=True)


class FloorplanVLMDataset(Dataset):
    def __init__(self, hf_split: Any):
        self.ds = hf_split

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.ds[idx]


def make_vlm_collate_fn(processor: Any, verify_first_batch: bool = True):
    verified = {"done": not verify_first_batch}

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = [item["image"].convert("RGB") for item in batch]
        prompt_texts: list[str] = []
        full_texts: list[str] = []

        for item, img in zip(batch, images):
            prompt_msgs = [
                {"role": "system", "content": [{"type": "text", "text": item["system_prompt"]}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": item["user_prompt"]},
                    ],
                },
            ]
            target_txt = item["target_text"] if "target_text" in item else item["target_json"]
            full_msgs = prompt_msgs + [
                {"role": "assistant", "content": [{"type": "text", "text": target_txt}]}
            ]
            prompt_texts.append(
                processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            )
            full_texts.append(
                processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            )

        # Compute exact prompt token length per sample (including image placeholder expansion).
        prompt_lens: list[int] = []
        prompt_id_checks: list[torch.Tensor] = []
        for p_txt, img in zip(prompt_texts, images):
            p_in = processor(text=[p_txt], images=[img], return_tensors="pt")
            prompt_lens.append(int(p_in["input_ids"].shape[1]))
            if not verified["done"]:
                prompt_id_checks.append(p_in["input_ids"][0])

        inputs = processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        labels = inputs["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        for i, p_len in enumerate(prompt_lens):
            if not verified["done"]:
                expected = prompt_id_checks[i]
                actual = inputs["input_ids"][i, :p_len]
                if not torch.equal(expected, actual):
                    raise RuntimeError(
                        f"Prompt prefix mismatch on sample {i}: expected len {len(expected)}, "
                        f"diff count={(expected != actual).sum().item()}"
                    )
            labels[i, :p_len] = -100
        if pad_id is not None:
            labels[labels == pad_id] = -100
        labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels

        if not verified["done"]:
            n_sup = int((labels != -100).sum().item())
            print(
                f"[collate] verified exact assistant-only masking: seq_len={inputs['input_ids'].shape[1]} "
                f"prompt_lens={prompt_lens} supervised_tokens={n_sup}",
                flush=True,
            )
            verified["done"] = True
        return inputs

    return collate


@torch.no_grad()
def evaluate_val_loss(
    model: Any, val_loader: DataLoader, device: torch.device, compute_dtype: torch.dtype = torch.bfloat16
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=device.type == "cuda"):
            out = model(**batch)
        total_loss += float(out.loss.item())
        total_batches += 1
    model.train()
    return total_loss / max(1, total_batches)


def maybe_download_latest(hf_repo: str, token: str, work_dir: Path) -> Path | None:
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=["latest/*"],
            local_dir=str(work_dir),
            token=token,
        )
    except (RepositoryNotFoundError, HfHubHTTPError) as e:
        print(f"[hf] could not fetch latest/ from {hf_repo}: {e}", flush=True)
        return None
    latest_dir = work_dir / "latest"
    if (latest_dir / "adapter_config.json").exists() and (latest_dir / "trainer_state.pt").exists():
        print(f"[hf] downloaded resumable checkpoint from {hf_repo}/latest", flush=True)
        return latest_dir
    print(f"[hf] no existing latest/ checkpoint in {hf_repo}; starting fresh", flush=True)
    return None


def save_and_upload_checkpoint(
    model: Any,
    processor: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    ckpt_dir: Path,
    global_step: int,
    best_val_loss: float,
    history: list[dict[str, Any]],
    hf_repo: str | None,
    hf_token: str | None,
    subdir: str = "latest",
) -> None:
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    if subdir == "latest":
        torch.save(
            {
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history[-1000:],
            },
            ckpt_dir / "trainer_state.pt",
        )
    if hf_repo and hf_token:
        t0 = time.monotonic()
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(ckpt_dir),
            path_in_repo=subdir,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"{subdir} checkpoint step {global_step}",
        )
        print(f"[hf] uploaded {subdir}/ (step={global_step}) to {hf_repo} in {time.monotonic() - t0:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Qwen3-VL-8B-Instruct on Floorplan JSON + QA")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--hf-dataset", type=str, default="spacely-daming/floorplan-json-qa-v1")
    p.add_argument("--local-dataset", type=str, default="/content/floorplan_json_qa_v1")
    p.add_argument("--hf-repo", type=str, default="spacely-daming/qwen3-vl-8b-floorplan-lora")
    p.add_argument("--out-dir", type=str, default="/content/vlm_ckpt")
    p.add_argument("--quant", type=str, choices=["auto", "4bit", "bf16"], default="auto")
    p.add_argument("--optim", type=str, choices=["adamw", "paged_adamw_8bit"], default="adamw")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--effective-batch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto (1 on L4/4bit, 2 on A100/bf16)")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--val-samples", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    signal.signal(signal.SIGUSR1, _handle_sigusr1)
    run_start = time.monotonic()
    args = parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("ERROR: HF_TOKEN env var is required")

    work_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    print(
        f"[env] python={platform.python_version()} torch={torch.__version__} "
        f"gpu={props.name} vram={vram_gib:.2f}GiB bf16={torch.cuda.is_bf16_supported()}",
        flush=True,
    )

    is_large = any(tag in args.model_id.lower() for tag in ("27b", "30b", "32b", "70b", "72b"))
    use_4bit = (vram_gib < 35.0 or (is_large and vram_gib < 95.0)) if args.quant == "auto" else (args.quant == "4bit")
    compute_dtype = torch.bfloat16 if props.major >= 8 else torch.float16
    micro_bs = args.batch_size if args.batch_size > 0 else (1 if (use_4bit or is_large) else 2)
    grad_accum = max(1, args.effective_batch_size // micro_bs)
    print(
        f"[cfg] model={args.model_id} quant={'4bit-nf4' if use_4bit else 'bf16'} "
        f"compute_dtype={compute_dtype} micro_bs={micro_bs} grad_accum={grad_accum} "
        f"eff_bs={micro_bs * grad_accum} epochs={args.epochs} lr={args.lr}",
        flush=True,
    )

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model_id, token=hf_token)
    processor.tokenizer.padding_side = "right"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model_id,
            quantization_config=bnb_cfg,
            dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
            token=hf_token,
        )
        base_model.config.use_cache = False
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            token=hf_token,
        ).to(device)
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    print(f"[load] base model loaded in {time.monotonic() - t0:.1f}s", flush=True)

    resume_dir = maybe_download_latest(args.hf_repo, hf_token, work_dir)
    if resume_dir is not None:
        model = PeftModel.from_pretrained(base_model, str(resume_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    print("[data] loading dataset...", flush=True)
    local_ds_path = Path(args.local_dataset)
    if local_ds_path.exists() and (local_ds_path / "dataset_dict.json").exists():
        ds = load_from_disk(str(local_ds_path))
        print(f"[data] loaded from local disk: {local_ds_path}", flush=True)
    else:
        ds = load_dataset(args.hf_dataset, token=hf_token)
        print(f"[data] loaded from HF Hub: {args.hf_dataset}", flush=True)

    train_split = ds["train"]
    val_split = ds["validation"].select(range(min(args.val_samples, len(ds["validation"]))))
    print(f"[data] train={len(train_split)} val={len(val_split)}", flush=True)

    collate_fn = make_vlm_collate_fn(processor, verify_first_batch=True)
    val_loader = DataLoader(
        FloorplanVLMDataset(val_split),
        batch_size=micro_bs,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    samples_per_epoch = (len(train_split) // micro_bs) * micro_bs
    steps_per_epoch = (len(train_split) // micro_bs) // grad_accum
    planned_steps = steps_per_epoch * args.epochs
    total_steps = min(planned_steps, args.max_steps) if args.max_steps > 0 else planned_steps
    warmup_steps = max(1, int(0.05 * total_steps))
    print(f"[sched] steps_per_epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    global_step = 0
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume_dir is not None:
        state = torch.load(resume_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        global_step = int(state["global_step"])
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        history = list(state.get("history", []))
        try:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            print(f"[resume] restored optimizer+scheduler at step={global_step} best_val={best_val_loss:.4f}", flush=True)
        except Exception as e:
            print(f"[resume] optimizer state mismatch ({e}); fast-forwarding scheduler to step={global_step}", flush=True)
            for _ in range(global_step):
                scheduler.step()

    if global_step == 0:
        val_loss_0 = evaluate_val_loss(model, val_loader, device, compute_dtype)
        print(f"[eval:step0] val_loss={val_loss_0:.4f}", flush=True)
        best_val_loss = val_loss_0

    scaler = torch.amp.GradScaler("cuda", enabled=(compute_dtype == torch.float16))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    stop_reason = "completed"
    train_t0 = time.monotonic()
    running_loss = 0.0
    micro_step = 0
    samples_seen = 0
    skip_samples = global_step * args.effective_batch_size

    metrics_path = work_dir / "train_metrics.jsonl"

    for epoch in range(args.epochs):
        gen = torch.Generator()
        gen.manual_seed(args.seed + epoch)
        perm = torch.randperm(len(train_split), generator=gen).tolist()[:samples_per_epoch]
        if skip_samples >= len(perm):
            skip_samples -= len(perm)
            print(f"[resume] skipping completed epoch {epoch + 1}", flush=True)
            continue
        if skip_samples > 0:
            perm = perm[skip_samples:]
            print(f"[resume] fast-skipped {skip_samples} samples in epoch {epoch + 1} (remaining={len(perm)})", flush=True)
            skip_samples = 0

        epoch_ds = FloorplanVLMDataset(train_split.select(perm))
        train_loader = DataLoader(
            epoch_ds,
            batch_size=micro_bs,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=True,
            num_workers=0,
        )
        for batch in train_loader:
            if global_step >= total_steps:
                break

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            samples_seen += int(batch["input_ids"].shape[0])
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=True):
                loss = model(**batch).loss / grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item())
            micro_step += 1

            if micro_step % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % args.log_every == 0 or global_step == total_steps:
                    dt = max(1e-6, time.monotonic() - train_t0)
                    sps = samples_seen / dt
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed_min = (time.monotonic() - run_start) / 60.0
                    vram_now = torch.cuda.max_memory_allocated() / (1024**3)
                    print(
                        f"[train] step={global_step:4d}/{total_steps} ep={epoch + 1} "
                        f"loss={running_loss:.4f} lr={lr_now:.2e} samp/s={sps:.2f} "
                        f"peak_vram={vram_now:.2f}GiB elapsed={elapsed_min:.1f}m",
                        flush=True,
                    )
                    rec = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "loss": round(running_loss, 5),
                        "lr": lr_now,
                        "samp_s": round(sps, 3),
                        "peak_vram_gib": round(vram_now, 2),
                        "gpu": props.name,
                    }
                    history.append(rec)
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")

                if STOP_REQUESTED:
                    stop_reason = "sigusr1_preempt"
                    save_and_upload_checkpoint(
                        model, processor, optimizer, scheduler,
                        work_dir / "latest", global_step, best_val_loss, history,
                        args.hf_repo, hf_token, subdir="latest",
                    )
                    print(f"[train] graceful_preempt_saved step={global_step}", flush=True)
                    return

                if args.eval_every > 0 and global_step % args.eval_every == 0 and global_step < total_steps:
                    val_loss = evaluate_val_loss(model, val_loader, device, compute_dtype)
                    print(f"[eval] step={global_step} val_loss={val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_and_upload_checkpoint(
                            model, processor, optimizer, scheduler,
                            work_dir / "best", global_step, best_val_loss, history,
                            args.hf_repo, hf_token, subdir="best",
                        )
                    gc.collect()
                    torch.cuda.empty_cache()

                if args.save_every > 0 and global_step % args.save_every == 0 and global_step < total_steps:
                    save_and_upload_checkpoint(
                        model, processor, optimizer, scheduler,
                        work_dir / "latest", global_step, best_val_loss, history,
                        args.hf_repo, hf_token, subdir="latest",
                    )

                running_loss = 0.0

        if global_step >= total_steps:
            break

    final_val_loss = evaluate_val_loss(model, val_loader, device, compute_dtype)
    print(f"[eval:final] step={global_step} val_loss={final_val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
    if final_val_loss <= best_val_loss or not (work_dir / "best").exists():
        best_val_loss = min(best_val_loss, final_val_loss)
        save_and_upload_checkpoint(
            model, processor, optimizer, scheduler,
            work_dir / "best", global_step, best_val_loss, history,
            args.hf_repo, hf_token, subdir="best",
        )
    save_and_upload_checkpoint(
        model, processor, optimizer, scheduler,
        work_dir / "latest", global_step, best_val_loss, history,
        args.hf_repo, hf_token, subdir="latest",
    )

    summary = {
        "model_id": args.model_id,
        "hf_dataset": args.hf_dataset,
        "hf_repo": args.hf_repo,
        "gpu": props.name,
        "quant": "4bit-nf4" if use_4bit else "bf16",
        "global_step": global_step,
        "total_steps": total_steps,
        "final_val_loss": round(final_val_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "elapsed_min": round((time.monotonic() - run_start) / 60.0, 2),
        "stop_reason": stop_reason,
        "history": history,
    }
    summary_path = work_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    api = HfApi(token=hf_token)
    api.upload_file(
        path_or_fileobj=str(summary_path),
        path_in_repo="train_summary.json",
        repo_id=args.hf_repo,
        repo_type="model",
        commit_message=f"train summary step {global_step}",
    )
    print(f"[done] TRAINING_COMPLETE step={global_step}/{total_steps} best_val={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
