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
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
ENV_CANDIDATES = [
    REPO_ROOT / ".env",
    REPO_ROOT.parent / "colab_projs" / ".env",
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
        print(f"A100_AVAILABLE:{args.session}", flush=True)
        if not args.keep:
            run_colab(["stop", "-s", args.session], timeout=45)
            print(f"A100_RELEASED:{args.session}", flush=True)
        return 0
    print(f"A100_UNAVAILABLE:{(err or out).splitlines()[-1] if (err or out) else res.returncode}", flush=True)
    return 1


def cmd_wait_high_gpu(args: argparse.Namespace) -> int:
    """Poll high-end GPUs (A100, A100 --high-mem, G4, H100) every `interval` seconds
    until one allocates (keeps session) or max_minutes reached.
    Automatically stops retrying any GPU that returns a permanent entitlement error.
    """
    candidates: list[tuple[str, list[str]]] = [
        ("A100", ["--gpu", "A100"]),
        ("A100-hm", ["--gpu", "A100", "--high-mem"]),
        ("G4", ["--gpu", "G4"]),
        ("H100", ["--gpu", "H100"]),
    ]
    disabled: set[str] = set()
    deadline = time.monotonic() + args.max_minutes * 60.0
    extra_env = {"COLAB_CLI_ASSIGN_RETRIES": "0"}
    attempt = 0

    while True:
        attempt += 1
        for label, flags in candidates:
            if label in disabled:
                continue
            ts = time.strftime("%H:%M:%S")
            res = run_colab(["new", "-s", args.session, *flags], extra_env=extra_env, timeout=75)
            out = res.stdout.decode("utf-8", errors="replace").strip()
            err = res.stderr.decode("utf-8", errors="replace").strip()
            msg = (err or out).splitlines()[-1] if (err or out) else str(res.returncode)
            if res.returncode == 0:
                print(f"[{ts}] ALLOCATED:{label}:{args.session} (attempt {attempt})", flush=True)
                return 0
            print(f"[{ts}] {label} unavailable (attempt {attempt}): {msg}", flush=True)
            low = (out + "\n" + err).lower()
            if any(k in low for k in ("ineligible", "not entitled", "entitlement", "not allowed", "forbidden", "403", "unrecognized")):
                print(f"[{ts}] disabling {label} (entitlement/unsupported)", flush=True)
                disabled.add(label)
        if len(disabled) == len(candidates):
            print("all candidate GPUs disabled due to entitlement", flush=True)
            return 1
        if time.monotonic() >= deadline:
            print(f"wait-high-gpu timed out after {attempt} cycles", flush=True)
            return 1
        print(f"[{time.strftime('%H:%M:%S')}] cycle {attempt} done; sleeping {args.interval}s...", flush=True)
        time.sleep(args.interval)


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


def cmd_setup_pano_v2(args: argparse.Namespace) -> int:
    """Push .vlm_env, all pano-v2 scripts, and install bitsandbytes in one clean command."""
    repo_root = Path(__file__).resolve().parent.parent
    rc = cmd_push_env(argparse.Namespace(session=args.session))
    if rc != 0:
        return rc
    files = [
        "src/metrics.py",
        "src/pano_prompts.py",
        "src/pano_metrics.py",
        "src/pano_v2_prompts.py",
        "src/pano_v2_metrics.py",
        "src/pano_v2_eval.py",
        "src/train_vlm.py",
        "src/merge_and_benchmark.py",
    ]
    for rel in files:
        rc = cmd_put(
            argparse.Namespace(
                session=args.session,
                local=str(repo_root / rel),
                remote=f"/content/vlm_study/{rel}",
            )
        )
        if rc != 0:
            return rc
    return cmd_ssh(
        argparse.Namespace(
            session=args.session,
            command="pip install -q bitsandbytes && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && free -h | head -n 2",
            timeout=180,
        )
    )


def cmd_launch_bg(args: argparse.Namespace) -> int:
    """Write a remote script and launch it detached under nohup so SSH returns immediately."""
    script_path = f"/content/run_{args.name}.sh"
    log_path = f"/content/{args.name}.log"
    body = f"#!/usr/bin/env bash\nset -euo pipefail\nsource /content/.vlm_env\nexec {args.command}\n"
    write_res = run_colab(
        [
            "ssh",
            "-s",
            args.session,
            "--",
            "bash",
            "-c",
            f"cat > '{script_path}' && chmod +x '{script_path}' && wc -c '{script_path}'",
        ],
        stdin_bytes=body.encode("utf-8"),
        timeout=60,
    )
    sys.stdout.write(write_res.stdout.decode("utf-8", errors="replace"))
    if write_res.stderr:
        sys.stderr.write(write_res.stderr.decode("utf-8", errors="replace"))
    if write_res.returncode != 0:
        return write_res.returncode

    launch_cmd = (
        f"nohup '{script_path}' </dev/null >'{log_path}' 2>&1 & "
        f"PID=$!; echo BG_PID=$PID; sleep 2; "
        f"ps -p $PID -o pid,etime,cmd || (echo '[process exited early]'; tail -n 30 '{log_path}' 2>/dev/null || true)"
    )
    res = run_colab(
        ["ssh", "-s", args.session, "--", "bash", "-c", launch_cmd],
        timeout=60,
    )
    sys.stdout.write(res.stdout.decode("utf-8", errors="replace"))
    if res.stderr:
        sys.stderr.write(res.stderr.decode("utf-8", errors="replace"))
    return res.returncode


def cmd_tail_log(args: argparse.Namespace) -> int:
    """Check process health and tail a remote log cleanly (handles tqdm carriage returns)."""
    cmd = (
        f"ps -ef | grep -E '{args.grep}' | grep -v grep || echo '[no matching process]'; "
        f"echo '--- LOG {args.log} ---'; "
        f"tail -n {args.lines} '{args.log}' 2>/dev/null | tr '\\r' '\\n' | tail -n {args.lines}"
    )
    return cmd_ssh(argparse.Namespace(session=args.session, command=cmd, timeout=60))


def cmd_watch(args: argparse.Namespace) -> int:
    """Keep a Colab session warm by polling a background job every `interval` seconds until it exits."""
    consecutive_ssh_errors = 0
    while True:
        ts = time.strftime("%H:%M:%S")
        cmd = (
            f"if ps -ef | grep -E '{args.grep}' | grep -v grep >/dev/null; then "
            f"echo STATUS=RUNNING; "
            f"else echo STATUS=EXITED; fi; "
            f"tail -n {args.lines} '{args.log}' 2>/dev/null | tr '\\r' '\\n' | tail -n {args.lines}"
        )
        try:
            res = run_colab(["ssh", "-s", args.session, "--", "bash", "-c", cmd], timeout=60)
        except subprocess.TimeoutExpired:
            consecutive_ssh_errors += 1
            print(f"[{ts}] ssh timeout ({consecutive_ssh_errors}/3)", flush=True)
            if consecutive_ssh_errors >= 3:
                return 2
            time.sleep(30)
            continue

        out = res.stdout.decode("utf-8", errors="replace")
        err = res.stderr.decode("utf-8", errors="replace")
        if res.returncode != 0:
            consecutive_ssh_errors += 1
            print(f"[{ts}] ssh rc={res.returncode} ({consecutive_ssh_errors}/3): {(err or out).strip()}", flush=True)
            if "not found" in (err + out).lower() or consecutive_ssh_errors >= 3:
                return 2
            time.sleep(30)
            continue

        consecutive_ssh_errors = 0
        lines = [ln for ln in out.splitlines() if ln.strip()]
        status = "UNKNOWN"
        if lines and lines[0].startswith("STATUS="):
            status = lines[0].split("=", 1)[1].strip()
            log_lines = lines[1:]
        else:
            log_lines = lines

        summary_line = log_lines[-1] if log_lines else "(empty log)"
        print(f"[{ts}] {status} | {summary_line}", flush=True)
        if status == "EXITED":
            print(f"=== FINAL LOG ({args.log}) ===", flush=True)
            for ln in log_lines[-args.lines :]:
                print(ln, flush=True)
            return 0
        time.sleep(args.interval)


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

    p_wait = sub.add_parser("wait-high-gpu")
    p_wait.add_argument("session", default="pano32b", nargs="?")
    p_wait.add_argument("--interval", type=int, default=180)
    p_wait.add_argument("--max-minutes", type=int, default=300)
    p_wait.set_defaults(func=cmd_wait_high_gpu)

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

    p_sp2 = sub.add_parser("setup-pano-v2")
    p_sp2.add_argument("session")
    p_sp2.set_defaults(func=cmd_setup_pano_v2)

    p_bg = sub.add_parser("launch-bg")
    p_bg.add_argument("session")
    p_bg.add_argument("name")
    p_bg.add_argument("command")
    p_bg.set_defaults(func=cmd_launch_bg)

    p_tl = sub.add_parser("tail-log")
    p_tl.add_argument("session")
    p_tl.add_argument("log")
    p_tl.add_argument("--grep", default="python3")
    p_tl.add_argument("--lines", type=int, default=25)
    p_tl.set_defaults(func=cmd_tail_log)

    p_w = sub.add_parser("watch")
    p_w.add_argument("session")
    p_w.add_argument("log")
    p_w.add_argument("--grep", default="python3")
    p_w.add_argument("--interval", type=int, default=240)
    p_w.add_argument("--lines", type=int, default=35)
    p_w.set_defaults(func=cmd_watch)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
