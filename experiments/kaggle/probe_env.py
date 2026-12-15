import os, pathlib, sys
import numpy as np
import torch

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}, VRAM={p.total_memory / 1e9:.2f} GB")

root = pathlib.Path("/kaggle/input")
print("\n=== /kaggle/input tree ===")
if root.exists():
    for p in sorted(root.rglob("*")):
        if p.is_file():
            print(f"  {p} ({p.stat().st_size} bytes)")
else:
    print("  /kaggle/input does not exist")

# Verify scatter_reduce_('amax') on CUDA (used by our pure-PyTorch GATv2Conv)
if torch.cuda.is_available():
    x = torch.tensor([1.0, 3.0, 2.0, -5.0], device="cuda")
    idx = torch.tensor([0, 0, 1, 1], device="cuda")
    out = torch.full((2,), float("-inf"), device="cuda")
    out.scatter_reduce_(0, idx, x, reduce="amax", include_self=True)
    print("\nCUDA scatter_reduce_ amax test:", out.tolist())
    assert out.tolist() == [3.0, 2.0]
    print("ALL PROBE CHECKS PASSED")
