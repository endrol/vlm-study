#!/usr/bin/env python3
"""Helper CLI wrapping google-colab-cli and private Hugging Face checks for vlm-study.

Reads HF_TOKEN from .env (local repo or ../colab_projs/.env) in memory only and
never prints secret values.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

COLAB_BIN = shutil.which("colab") or "/Users/damingluo/.local/bin/colab"
ENV_CANDIDATES = [
    Path("/Users/damingluo/workspace/vlm-study/.env"),
    Path("/Users/damingluo/workspace/colab_projs/.env"),
]


def load_hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for p in ENV_CANDIDATES:
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "HF_TOKEN":
                    return v.strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN not found in environment or .env files")


def run_colab(
    args: list[str],
    *,
    extra_env: dict[str, str] | None = None,
    stdin_bytes: bytes | None = None,
    timeout: int = 120,
    capture: bool = True,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [COLAB_BIN, *args],
        input=stdin_bytes,
        capture_output=capture,
        timeout=timeout,
        env=env,
    )


def cmd_preflight(_args: argparse.Namespace) -> int:
    print("=== colab usage ===")
    u = run_colab(["usage"], timeout=30)
    sys.stdout.write(u.stdout.decode("utf-8", errors="replace"))
    if u.stderr:
        sys.stderr.write(u.stderr.decode("utf-8", errors="replace"))

    print("=== colab sessions ===")
    s = run_colab(["sessions"], timeout=30)
    sys.stdout.write(s.stdout.decode("utf-8", errors="replace"))
    if s.stderr:
        sys.stderr.write(s.stderr.decode("utf-8", errors="replace"))

    print("=== huggingface whoami ===")
    token = load_hf_token()
    req = urllib.request.Request(
        "https://huggingface.co/api/whoami-v2",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "vlm-study"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    print(f"user={info.get('name')} isPro={info.get('isPro')} type={info.get('type')}")
    return 0


def cmd_usage(_args: argparse.Namespace) -> int:
    u = run_colab(["usage"], timeout=30)
    sys.stdout.write(u.stdout.decode("utf-8", errors="replace"))
    return u.returncode


def cmd_sessions(_args: argparse.Namespace) -> int:
    s = run_colab(["sessions"], timeout=30)
    sys.stdout.write(s.stdout.decode("utf-8", errors="replace"))
    return s.returncode


def cmd_new(args: argparse.Namespace) -> int:
    gpu = args.gpu.upper()
    if gpu not in {"T4", "L4", "A100", "G4", "CPU"}:
        raise SystemExit(f"unsupported gpu: {gpu}")
    extra_env = {"COLAB_CLI_ASSIGN_RETRIES": str(args.retries)}
    cmd = ["new", "-s", args.session]
    if gpu != "CPU":
        cmd += ["--gpu", gpu]
    res = run_colab(cmd, extra_env=extra_env, timeout=args.timeout)
    sys.stdout.write(res.stdout.decode("utf-8", errors="replace"))
    if res.stderr:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
    return res.returncode


def cmd_probe_a100(args: argparse.Namespace) -> int:
    extra_env = {"COLAB_CLI_ASSIGN_RETRIES": "0"}
    res = run_colab(["new", "-s", args.session, "--gpu", "A100"], extra_env=extra_env, timeout=75)
    out = res.stdout.decode("utf-8", errors="replace").strip()
    err = res.stderr.decode("utf-8", errors="replace").strip()
    if res.returncode == 0:
        print(f"A100_AVAILABLE:{args.session}")
        if not args.keep:
            run_colab(["stop", "-s", args.session], timeout=45)
            print(f"A100_RELEASED:{args.session}")
        return 0
    print(f"A100_UNAVAILABLE:{(err or out).splitlines()[-1] if (err or out) else res.returncode}")
    return 1


def cmd_stop(args: argparse.Namespace) -> int:
    res = run_colab(["stop", "-s", args.session], timeout=60)
    sys.stdout.write(res.stdout.decode("utf-8", errors="replace"))
    if res.stderr:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
    return res.returncode


def cmd_stop_all(_args: argparse.Namespace) -> int:
    r = run_colab(["stop", "--all"], timeout=90)
    sys.stdout.write(r.stdout.decode("utf-8", errors="replace"))
    s = run_colab(["sessions"], timeout=30)
    text = s.stdout.decode("utf-8", errors="replace")
    sys.stdout.write(text)
    # Also stop any untracked server-side `[?] <endpoint>` sessions.
    for line in text.splitlines():
        m = re.match(r"^\s*\[\?\]\s+(\S+)", line)
        if m:
            ep = m.group(1)
            rr = run_colab(["stop", "-s", ep], timeout=60)
            print(f"stopped untracked endpoint {ep} (rc={rr.returncode})")
    s2 = run_colab(["sessions"], timeout=30)
    sys.stdout.write(s2.stdout.decode("utf-8", errors="replace"))
    u = run_colab(["usage"], timeout=30)
    sys.stdout.write(u.stdout.decode("utf-8", errors="replace"))
    return 0


def cmd_ssh(args: argparse.Namespace) -> int:
    res = run_colab(
        ["ssh", "-s", args.session, "--", "bash", "-c", args.command],
        timeout=args.timeout,
    )
    sys.stdout.write(res.stdout.decode("utf-8", errors="replace"))
    if res.stderr:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
    return res.returncode


def cmd_put(args: argparse.Namespace) -> int:
    data = Path(args.local).read_bytes()
    remote_dir = str(Path(args.remote).parent)
    remote_cmd = f"mkdir -p '{remote_dir}' && cat > '{args.remote}'"
    res = run_colab(
        ["ssh", "-s", args.session, "--", "bash", "-c", remote_cmd],
        stdin_bytes=data,
        timeout=120,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
        return res.returncode
    print(f"uploaded {args.local} -> {args.session}:{args.remote} ({len(data)} bytes)")
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    res = run_colab(
        ["ssh", "-s", args.session, "--", "bash", "-c", f"cat '{args.remote}'"],
        timeout=120,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
        return res.returncode
    local_path = Path(args.local)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(res.stdout)
    print(f"downloaded {args.session}:{args.remote} -> {args.local} ({len(res.stdout)} bytes)")
    return 0


def cmd_push_env(args: argparse.Namespace) -> int:
    """Write HF_TOKEN into chmod-600 /content/.vlm_env on the Colab VM without echoing it."""
    token = load_hf_token()
    payload = (
        f"export HF_TOKEN='{token}'\n"
        "export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'\n"
        "export TOKENIZERS_PARALLELISM='false'\n"
    ).encode("utf-8")
    res = run_colab(
        [
            "ssh",
            "-s",
            args.session,
            "--",
            "bash",
            "-c",
            "umask 077 && cat > /content/.vlm_env && chmod 600 /content/.vlm_env",
        ],
        stdin_bytes=payload,
        timeout=60,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
        return res.returncode
    print(f"configured /content/.vlm_env on {args.session}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    res = run_colab(["status", "-s", args.session], timeout=30)
    sys.stdout.write(res.stdout.decode("utf-8", errors="replace"))
    if res.stderr:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
    return res.returncode


def cmd_hf_commits(args: argparse.Namespace) -> int:
    token = load_hf_token()
    url = f"https://huggingface.co/api/models/{args.repo}/commits/main"
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}", "User-Agent": "vlm-study"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        commits = json.loads(resp.read().decode("utf-8"))
    for c in commits[:10]:
        print(f"{c.get('date')} | {c.get('title')}")
    return 0


def cmd_hf_get(args: argparse.Namespace) -> int:
    token = load_hf_token()
    url = f"https://huggingface.co/{args.repo}/resolve/main/{args.remote_path}"
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {token}", "User-Agent": "vlm-study"}
    )
    local_path = Path(args.local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    local_path.write_bytes(data)
    print(f"downloaded hf://{args.repo}/{args.remote_path} -> {local_path} ({len(data)} bytes)")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Colab + HF ops helper for vlm-study")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight").set_defaults(func=cmd_preflight)
    sub.add_parser("usage").set_defaults(func=cmd_usage)
    sub.add_parser("sessions").set_defaults(func=cmd_sessions)
    sub.add_parser("stop-all").set_defaults(func=cmd_stop_all)

    p_new = sub.add_parser("new")
    p_new.add_argument("session")
    p_new.add_argument("gpu")
    p_new.add_argument("--retries", type=int, default=2)
    p_new.add_argument("--timeout", type=int, default=180)
    p_new.set_defaults(func=cmd_new)

    p_probe = sub.add_parser("probe-a100")
    p_probe.add_argument("session", default="vlm-a100", nargs="?")
    p_probe.add_argument("--keep", action="store_true")
    p_probe.set_defaults(func=cmd_probe_a100)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("session")
    p_stop.set_defaults(func=cmd_stop)

    p_status = sub.add_parser("status")
    p_status.add_argument("session")
    p_status.set_defaults(func=cmd_status)

    p_ssh = sub.add_parser("ssh")
    p_ssh.add_argument("session")
    p_ssh.add_argument("command")
    p_ssh.add_argument("--timeout", type=int, default=120)
    p_ssh.set_defaults(func=cmd_ssh)

    p_put = sub.add_parser("put")
    p_put.add_argument("session")
    p_put.add_argument("local")
    p_put.add_argument("remote")
    p_put.set_defaults(func=cmd_put)

    p_get = sub.add_parser("get")
    p_get.add_argument("session")
    p_get.add_argument("remote")
    p_get.add_argument("local")
    p_get.set_defaults(func=cmd_get)

    p_env = sub.add_parser("push-env")
    p_env.add_argument("session")
    p_env.set_defaults(func=cmd_push_env)

    p_hfc = sub.add_parser("hf-commits")
    p_hfc.add_argument("repo")
    p_hfc.set_defaults(func=cmd_hf_commits)

    p_hfg = sub.add_parser("hf-get")
    p_hfg.add_argument("repo")
    p_hfg.add_argument("remote_path")
    p_hfg.add_argument("local_path")
    p_hfg.set_defaults(func=cmd_hf_get)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
