#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions server for Qwen3-VL-8B Floorplan model.

Supports base64 data-URI images, bf16 (A100/H200) or 4-bit NF4 (L4/24GB), and
exposes /health, /v1/models, and /v1/chat/completions.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

app = FastAPI(title="Qwen3-VL-8B Floorplan OpenAI-Compatible Server")
STATE: dict[str, Any] = {}


class ChatRequest(BaseModel):
    model: str = "qwen3-vl-8b-floorplan"
    messages: list[dict[str, Any]]
    max_tokens: int = 512
    temperature: float = 0.0


def decode_image_url(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise HTTPException(status_code=400, detail="Only data: base64 image URLs are supported by this server")


def parse_openai_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    hf_msgs: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, str):
            hf_msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
        elif isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                ptype = part.get("type")
                if ptype == "text":
                    parts.append({"type": "text", "text": part.get("text", "")})
                elif ptype == "image_url":
                    img_url = part.get("image_url", {})
                    url = img_url.get("url", "") if isinstance(img_url, dict) else str(img_url)
                    img = decode_image_url(url)
                    images.append(img)
                    parts.append({"type": "image", "image": img})
            hf_msgs.append({"role": role, "content": parts})
    return hf_msgs, images


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": STATE.get("model_name"),
        "quant": STATE.get("quant"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": STATE.get("model_name", "qwen3-vl-8b-floorplan"), "object": "model"}],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest) -> dict[str, Any]:
    t0 = time.monotonic()
    model = STATE["model"]
    processor = STATE["processor"]
    device = STATE["device"]

    hf_msgs, images = parse_openai_messages(req.messages)
    prompt_text = processor.apply_chat_template(hf_msgs, tokenize=False, add_generation_prompt=True)
    if images:
        inputs = processor(text=[prompt_text], images=images, return_tensors="pt").to(device)
    else:
        inputs = processor(text=[prompt_text], return_tensors="pt").to(device)

    prompt_tokens = int(inputs["input_ids"].shape[1])
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": req.max_tokens,
        "do_sample": req.temperature > 0.0,
    }
    if req.temperature > 0.0:
        gen_kwargs["temperature"] = req.temperature

    with torch.no_grad():
        gen = model.generate(**inputs, **gen_kwargs)

    out_ids = gen[0][prompt_tokens:]
    completion_tokens = int(out_ids.shape[0])
    text = processor.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    dt = time.monotonic() - t0

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "timing": {
            "latency_sec": round(dt, 3),
            "tok_per_sec": round(completion_tokens / max(1e-6, dt), 1),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Qwen3-VL-8B Floorplan model over OpenAI API")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--adapter", type=str, default="")
    p.add_argument("--adapter-subfolder", type=str, default="best")
    p.add_argument("--served-name", type=str, default="qwen3-vl-8b-floorplan")
    p.add_argument("--quant", type=str, choices=["auto", "4bit", "bf16"], default="auto")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device.type == "cuda" else 0.0
    use_4bit = (vram_gib < 35.0) if args.quant == "auto" else (args.quant == "4bit")

    processor = AutoProcessor.from_pretrained(args.model_id, token=hf_token)
    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_id,
            quantization_config=bnb_cfg,
            attn_implementation="sdpa",
            device_map={"": 0},
            token=hf_token,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            token=hf_token,
        ).to(device)

    if args.adapter:
        if os.path.isdir(args.adapter):
            model = PeftModel.from_pretrained(model, args.adapter)
        else:
            model = PeftModel.from_pretrained(
                model, args.adapter, subfolder=args.adapter_subfolder, token=hf_token
            )
    model.eval()
    model.config.use_cache = True

    STATE["model"] = model
    STATE["processor"] = processor
    STATE["device"] = device
    STATE["model_name"] = args.served_name
    STATE["quant"] = "4bit-nf4" if use_4bit else "bf16"

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
