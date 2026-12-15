#!/usr/bin/env python3
"""Audit downloaded Kaggle JSON results and format verified Table 1 & Table 2 summaries."""
import json
import pathlib
import sys


def check_ranking_sanity(label: str, m: dict) -> list[str]:
    errs = []
    mrr = m.get("mrr")
    h1 = m.get("hits1")
    h3 = m.get("hits3")
    h5 = m.get("hits5")
    h10 = m.get("hits10")
    if mrr is None or not (0.0 <= mrr <= 1.0):
        errs.append(f"{label}: invalid MRR={mrr}")
    vals = [(k, v) for k, v in [("h1", h1), ("h3", h3), ("h5", h5), ("h10", h10)] if v is not None]
    for (k1, v1), (k2, v2) in zip(vals, vals[1:]):
        if v1 > v2 + 1e-6:
            errs.append(f"{label}: monotonicity violated {k1}={v1} > {k2}={v2}")
    return errs


def load_json_if_exists(path: pathlib.Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main():
    out_root = pathlib.Path("/mnt/lamviec/PROJECTS/Data Mining/experiments/outputs")
    found = sorted(out_root.rglob("*results*.json"))
    if not found:
        print("No *results*.json files found yet under", out_root)
        sys.exit(0)
    for p in found:
        print(f"=== {p.relative_to(out_root)} ===")
        data = json.loads(p.read_text())
        print(json.dumps(data, indent=2)[:4000])


if __name__ == "__main__":
    main()
