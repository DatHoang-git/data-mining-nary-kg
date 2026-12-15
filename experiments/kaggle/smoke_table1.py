#!/usr/bin/env python3
"""Run 30-second Kaggle GPU smoke tests for both GRAN-hete and UniHR on WD50K(100)."""
import pathlib
import subprocess
import sys
import time

CODE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = "/kaggle/input/datasets/dathoang2006/dm-nary-kg-data/wd50k_100"
OUT_DIR = "/kaggle/working/smoke_out"

for script in ["run_gran_wd50k100.py", "run_unihr_wd50k100.py"]:
    print(f"\n================ SMOKE TEST: {script} ================", flush=True)
    t0 = time.time()
    cmd = [
        sys.executable,
        "-u",
        str(CODE_DIR / script),
        "--data_dir",
        DATA_DIR,
        "--output_dir",
        OUT_DIR,
        "--smoke_test",
    ]
    rc = subprocess.call(cmd)
    print(f"=== {script} finished rc={rc} in {time.time() - t0:.1f}s ===", flush=True)
    if rc != 0:
        sys.exit(rc)

print("\nALL TABLE 1 SMOKE TESTS PASSED!", flush=True)
