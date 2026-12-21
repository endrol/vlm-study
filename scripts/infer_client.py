#!/usr/bin/env python3
"""OpenAI-compatible multimodal inference client for testing a served Floorplan VLM."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from prompts import FLOORPLAN_JSON_USER_PROMPT, SYSTEM_PROMPT, make_qa_user_prompt


def encode_image_data_url(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def main() -> None:
    p = argparse.ArgumentParser(description="Query an OpenAI-compatible VLM endpoint with a floorplan image")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default="qwen3-vl-8b-floorplan")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--question", type=str, default="", help="If set, runs QA mode; otherwise runs full JSON extraction")
    p.add_argument("--max-tokens", type=int, default=512)
    args = p.parse_args()

    img_url = encode_image_data_url(Path(args.image))
    user_prompt = make_qa_user_prompt(args.question) if args.question else FLOORPLAN_JSON_USER_PROMPT

    payload = {
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
    }

    t0 = time.monotonic()
    req = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0

    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    print(f"[latency={dt:.2f}s usage={usage}]")
    print(content)


if __name__ == "__main__":
    main()
