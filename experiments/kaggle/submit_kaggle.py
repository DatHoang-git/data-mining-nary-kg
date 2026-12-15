#!/usr/bin/env python3
"""Bundle modular Python files into a self-contained Kaggle GPU script and push it."""
import argparse
import base64
import json
import os
import pathlib
import subprocess
import sys


def read_kaggle_token() -> str:
    tok_path = pathlib.Path.home() / ".kaggle" / "access_token"
    if tok_path.exists():
        return tok_path.read_text().strip()
    return os.environ.get("KAGGLE_API_TOKEN", "")


def build_bundle(entry_script: pathlib.Path, helper_files: list[pathlib.Path], cli_args: list[str]) -> str:
    lines = [
        "import base64, os, pathlib, sys, subprocess, time",
        "WORK_CODE = pathlib.Path('/tmp/dm_exp_code')",
        "WORK_CODE.mkdir(parents=True, exist_ok=True)",
    ]
    all_files = helper_files + [entry_script]
    for fp in all_files:
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        lines.append(f"(WORK_CODE / {fp.name!r}).write_bytes(base64.b64decode({b64!r}))")

    cmd = ["sys.executable", "-u", f"str(WORK_CODE / {entry_script.name!r})"]
    args_repr = repr(cli_args)
    lines.extend([
        "print('=== GPU & Environment Info ===', flush=True)",
        "import torch, numpy as np",
        "print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'NumPy:', np.__version__, flush=True)",
        "if torch.cuda.is_available():",
        "    print('Device:', torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), flush=True)",
        "env = os.environ.copy()",
        "env['PYTHONPATH'] = str(WORK_CODE) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')",
        "env['PYTHONUNBUFFERED'] = '1'",
        f"cmd = [sys.executable, '-u', str(WORK_CODE / {entry_script.name!r})] + {args_repr}",
        "print('Running:', ' '.join(cmd), flush=True)",
        "t0 = time.time()",
        "rc = subprocess.call(cmd, env=env)",
        "print(f'Finished with rc={rc} in {time.time() - t0:.1f}s', flush=True)",
        "if rc != 0:",
        "    sys.exit(rc)",
    ])
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, help="Kaggle kernel slug (without username)")
    ap.add_argument("--entry", required=True, help="Main entry .py file")
    ap.add_argument("--helpers", nargs="*", default=[], help="Additional .py helper files")
    ap.add_argument("--kernel_sources", nargs="*", default=[], help="Additional Kaggle kernel_sources refs")
    ap.add_argument("--stage_dir", required=True, help="Directory to write Kaggle push bundle")
    ap.add_argument("--enable_internet", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="Run on CPU instead of GPU")
    ap.add_argument("--accelerator", default=None, help="Optional Kaggle accelerator name")
    ap.add_argument("--push", action="store_true", help="Actually push to Kaggle")
    ap.add_argument("--args", nargs=argparse.REMAINDER, default=[], help="CLI args passed to entry script")
    args = ap.parse_args()

    cli_args = list(args.args)
    if cli_args and cli_args[0] == "--":
        cli_args = cli_args[1:]

    entry_path = pathlib.Path(args.entry).resolve()
    helper_paths = [pathlib.Path(h).resolve() for h in args.helpers]
    stage = pathlib.Path(args.stage_dir).resolve()
    stage.mkdir(parents=True, exist_ok=True)

    code_file = stage / f"{args.slug}.py"
    code_file.write_text(build_bundle(entry_path, helper_paths, cli_args))

    meta = {
        "id": f"dathoang2006/{args.slug}",
        "title": args.slug,
        "code_file": code_file.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not bool(args.cpu),
        "enable_tpu": False,
        "enable_internet": bool(args.enable_internet),
        "keywords": [],
        "dataset_sources": ["dathoang2006/dm-nary-kg-data"],
        "kernel_sources": list(args.kernel_sources),
        "competition_sources": [],
        "model_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Staged Kaggle kernel at {stage} ({code_file.stat().st_size} bytes)")

    if args.push:
        env = os.environ.copy()
        tok = read_kaggle_token()
        if tok:
            env["KAGGLE_API_TOKEN"] = tok
        cmd = ["kaggle", "kernels", "push", "-p", str(stage)]
        if args.accelerator:
            cmd.extend(["--accelerator", args.accelerator])
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()
