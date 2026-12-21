#!/usr/bin/env python3
"""Create/update the private Hugging Face ZeroGPU Space and configure Space secrets.

Reads HF_TOKEN, OPENAI_API_KEY, GOOGLE_CLOUD_PROJECT, and GOOGLE_APPLICATION_CREDENTIALS
from local .env files in memory only and never prints secret values.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    p = argparse.ArgumentParser(description="Deploy Floorplan VLM Arena to a private HF ZeroGPU Space")
    p.add_argument("--space-id", type=str, default="spacely-daming/floorplan-vlm-arena")
    p.add_argument("--hardware", type=str, default="zero-a10g")
    p.add_argument("--public", action="store_true", help="Make Space public (default: private)")
    args = p.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(Path("/Users/damingluo/workspace/colab_projs/.env"))

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("ERROR: HF_TOKEN not found")

    api = HfApi(token=hf_token)
    private = not args.public

    print(f"[space] creating/updating {args.space_id} (private={private}, hardware={args.hardware})...", flush=True)
    url = api.create_repo(
        repo_id=args.space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=args.hardware,
        private=private,
        exist_ok=True,
    )
    print(f"[space] repo url: {url}", flush=True)

    # Configure Space secrets (values are never logged).
    secrets: dict[str, str] = {"HF_TOKEN": hf_token}
    if os.environ.get("OPENAI_API_KEY"):
        secrets["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
    if os.environ.get("GOOGLE_CLOUD_PROJECT"):
        secrets["GOOGLE_CLOUD_PROJECT"] = os.environ["GOOGLE_CLOUD_PROJECT"]
    sa_path_str = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if sa_path_str and Path(sa_path_str).exists():
        secrets["GOOGLE_APPLICATION_CREDENTIALS_JSON"] = Path(sa_path_str).read_text(encoding="utf-8")

    for key, val in secrets.items():
        api.add_space_secret(repo_id=args.space_id, key=key, value=val)
        print(f"[space] configured secret: {key}", flush=True)

    # Ensure ZeroGPU hardware is set even if Space already existed.
    try:
        api.request_space_hardware(repo_id=args.space_id, hardware=args.hardware)
        print(f"[space] requested hardware: {args.hardware}", flush=True)
    except Exception as e:
        print(f"[space] hardware request note: {type(e).__name__}: {e}", flush=True)

    space_dir = REPO_ROOT / "space"
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=args.space_id,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc", ".DS_Store"],
        commit_message="deploy Floorplan VLM Arena with 10 val cases and Qwen/GPT/Gemini endpoints",
    )
    print(f"[space] uploaded {space_dir} -> https://huggingface.co/spaces/{args.space_id}", flush=True)

    rt = api.get_space_runtime(repo_id=args.space_id)
    print(f"[space] runtime stage={rt.stage} hardware={rt.hardware}", flush=True)


if __name__ == "__main__":
    main()
