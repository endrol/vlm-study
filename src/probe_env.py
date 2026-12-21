#!/usr/bin/env python3
"""Quick Colab VM environment and Qwen3-VL processor probe."""

from __future__ import annotations

import importlib
import platform
import shutil
from pathlib import Path

import torch
from PIL import Image

print(f"python={platform.python_version()} torch={torch.__version__} cuda={torch.version.cuda}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu={p.name} vram={p.total_memory / (1024**3):.2f}GiB bf16={torch.cuda.is_bf16_supported()}")
total, used, free = shutil.disk_usage("/content")
print(f"disk(/content)={free / (1024**3):.1f}GiB free / {total / (1024**3):.1f}GiB total")

for pkg in ["transformers", "peft", "accelerate", "datasets", "huggingface_hub", "bitsandbytes", "trl", "vllm", "qwen_vl_utils"]:
    try:
        mod = importlib.import_module(pkg)
        print(f"pkg {pkg}={getattr(mod, '__version__', 'installed')}")
    except Exception as e:
        print(f"pkg {pkg}=MISSING ({type(e).__name__})")

from transformers import AutoProcessor, AutoModelForImageTextToText

proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
print(f"processor={type(proc).__name__} image_processor={type(proc.image_processor).__name__}")
for attr in ["min_pixels", "max_pixels", "patch_size", "merge_size", "size"]:
    if hasattr(proc.image_processor, attr):
        print(f"  image_processor.{attr}={getattr(proc.image_processor, attr)}")

img = Image.new("RGB", (512, 512), color=(240, 240, 240))
msgs_prompt = [
    {"role": "system", "content": [{"type": "text", "text": "Output JSON only."}]},
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "Count rooms."},
        ],
    },
]
msgs_full = msgs_prompt + [{"role": "assistant", "content": [{"type": "text", "text": '{"rooms": 3}'}]}]

p_txt = proc.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
f_txt = proc.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
print("prompt_tail:", repr(p_txt[-120:]))
print("full_tail:", repr(f_txt[-120:]))

p_in = proc(text=[p_txt], images=[img], return_tensors="pt")
f_in = proc(text=[f_txt], images=[img], return_tensors="pt")
print("p_in keys:", {k: tuple(v.shape) for k, v in p_in.items() if hasattr(v, "shape")})
print("f_in keys:", {k: tuple(v.shape) for k, v in f_in.items() if hasattr(v, "shape")})
p_len = p_in["input_ids"].shape[1]
prefix_match = torch.equal(p_in["input_ids"][0], f_in["input_ids"][0, :p_len])
print(f"p_len={p_len} f_len={f_in['input_ids'].shape[1]} prefix_exact_match={prefix_match}")
print("decoded_assistant_slice:", repr(proc.tokenizer.decode(f_in["input_ids"][0, p_len:], skip_special_tokens=False)))
