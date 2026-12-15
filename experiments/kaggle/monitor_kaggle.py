#!/usr/bin/env python3
"""Check status of Kaggle kernels and download outputs cleanly."""
import argparse
import os
import pathlib
import subprocess
import sys


def get_env() -> dict:
    env = os.environ.copy()
    tok_path = pathlib.Path.home() / ".kaggle" / "access_token"
    if tok_path.exists():
        env["KAGGLE_API_TOKEN"] = tok_path.read_text().strip()
    return env


def kernel_status(ref: str, env: dict) -> str:
    r = subprocess.run(
        ["kaggle", "kernels", "status", ref],
        env=env,
        capture_output=True,
        text=True,
    )
    out = (r.stdout + "\n" + r.stderr).strip()
    lines = [ln for ln in out.splitlines() if not ln.startswith("Warning:")]
    return " | ".join(lines) if lines else out


def download_output(ref: str, out_dir: pathlib.Path, env: dict, pattern: str | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "kernels", "output", ref, "-p", str(out_dir), "-o"]
    if pattern:
        cmd.extend(["--file-pattern", pattern])
    r = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
    )
    print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "download"])
    ap.add_argument("refs", nargs="+", help="Kernel refs like dathoang2006/slug")
    ap.add_argument("--out_root", default="experiments/outputs")
    ap.add_argument("--pattern", default=None, help="Optional --file-pattern regex")
    args = ap.parse_args()

    env = get_env()
    for ref in args.refs:
        if args.action == "status":
            print(f"{ref} => {kernel_status(ref, env)}")
        else:
            slug = ref.split("/")[-1]
            out_dir = pathlib.Path(args.out_root) / slug
            print(f"Downloading {ref} -> {out_dir}")
            rc = download_output(ref, out_dir, env, pattern=args.pattern)
            print(f"  rc={rc}")


if __name__ == "__main__":
    main()
