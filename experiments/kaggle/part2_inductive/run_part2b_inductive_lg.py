#!/usr/bin/env python3
"""
Part 2B: Inductive Local vs Global Ablation for UniHR (+ MetaNIR Feature Init)
on JF-Ext, Wiki-Ext, WD-Ext.

Directly derived from the verified Table 2 staged script (`dm-table2-unihr-inductive`)
for 100% apples-to-apples comparability with Mục 1 Table 2 numbers.

100% Pure PyTorch + NumPy 2.x compatible:
  - ZERO dgl, ZERO torch_scatter, ZERO torch_geometric
  - ZERO np.int / np.Inf, NO torch.autograd.set_detect_anomaly(True)

3 Controlled Ablation Variants (default):
  1. unihr_local_only : use_global=False, pattern_mode="all"
     (disables HiSL Global MP on train/support graphs; keeps MetaNIRFeatureInit + 2L Local Decoder)
  2. unihr_mz_only    : use_global=True,  pattern_mode="mz_only"
     (keeps HiSL Global MP; restricts Role Graph pattern_g to 7 intra-fact Local patterns m^z: etype 0..6)
  3. unihr_mw_only    : use_global=True,  pattern_mode="mw_only"
     (keeps HiSL Global MP; restricts Role Graph pattern_g to 9 inter-fact Global patterns m^w: etype 7..15)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import pickle
import random
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR


# =============================================================================
# 1. Reproducibility, Variant Registry & Dataset Discovery
# =============================================================================

VALID_PATTERN_MODES: Tuple[str, ...] = ("all", "mz_only", "mw_only")

PART2B_VARIANTS: Dict[str, Dict[str, object]] = {
    "unihr_local_only": {"use_global": False, "pattern_mode": "all"},
    "unihr_mz_only": {"use_global": True, "pattern_mode": "mz_only"},
    "unihr_mw_only": {"use_global": True, "pattern_mode": "mw_only"},
    "unihr_full": {"use_global": True, "pattern_mode": "all"},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DATASET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "jf-ext": ("jf-ext", "jf_ext", "ijf17k"),
    "wiki-ext": ("wiki-ext", "wiki_ext", "iwikipeople"),
    "wd-ext": ("wd-ext", "wd_ext", "iwd50k"),
}


def resolve_dataset_pkl(dataset_name: str, data_dir: str, data_num: str = "_0") -> Path:
    """Recursively discover test_data{data_num}.pkl under data_dir (with Kaggle fallback)."""
    key = dataset_name.strip().lower()
    aliases = DATASET_ALIASES.get(key, (key,))
    target_filename = f"test_data{data_num}.pkl"

    search_roots: List[Path] = []
    for cand in [
        data_dir,
        "/kaggle/input/datasets/dathoang2006/dm-nary-kg-data/metanir",
        "/kaggle/input/datasets/dathoang2006/dm-nary-kg-data",
        "/kaggle/input/dm-nary-kg-data/metanir",
        "/kaggle/input/dm-nary-kg-data",
        "/mnt/lamviec/PROJECTS/Data Mining/experiments/data/metanir",
    ]:
        if cand:
            p = Path(cand)
            if p.exists() and p not in search_roots:
                search_roots.append(p)

    # First pass: exact directory alias + exact filename
    for root in search_roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            dname = Path(dirpath).name.lower()
            if dname in aliases:
                if target_filename in filenames:
                    return Path(dirpath) / target_filename
                pkl_files = sorted(f for f in filenames if f.endswith(".pkl"))
                if pkl_files:
                    return Path(dirpath) / pkl_files[0]

    # Second pass: any path whose parent parts contain an alias
    for root in search_roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            parts_lower = {p.lower() for p in Path(dirpath).parts}
            if any(a in parts_lower for a in aliases):
                if target_filename in filenames:
                    return Path(dirpath) / target_filename

    raise FileNotFoundError(
        f"Could not locate {target_filename} for dataset '{dataset_name}' "
        f"(aliases={aliases}) under search roots: {[str(r) for r in search_roots]}"
    )


# =============================================================================
# 2. Exact MetaNIR Role Graph Export (16 Position-Pattern Meta-Relations)
# =============================================================================


def _index2fea(ind: int, kind: str) -> str:
    if kind == "extra":
        if ind == 1:
            return "h"
        elif ind == 3:
            return "t"
        else:
            return "e"
    else:  # 'inter'
        if ind == 0:
            return "r_h"
        elif ind == 2:
            return "r_t"
        else:
            return "q"


# Intra-fact (Local, same-fact) position patterns m^z: edge types 0..6 (7 patterns)
# Inter-fact (Global, cross-fact) position patterns m^w: edge types 7..15 (9 patterns)
_FEA2TYPE: Dict[Tuple[str, str], int] = {
    ("r_h", "r_t"): 0,
    ("r_t", "r_h"): 1,
    ("r_h", "q"): 2,
    ("q", "r_h"): 3,
    ("r_t", "q"): 4,
    ("q", "r_t"): 5,
    ("q", "q"): 6,
    ("h", "h"): 7,
    ("t", "t"): 8,
    ("e", "e"): 9,
    ("h", "t"): 10,
    ("h", "e"): 11,
    ("t", "h"): 12,
    ("t", "e"): 13,
    ("e", "h"): 14,
    ("e", "t"): 15,
}


def filter_metagraph_by_pattern_mode(
    edge_index_rm: np.ndarray,
    edge_type_rm: np.ndarray,
    pattern_mode: str = "all",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter Role Graph `pattern_g` edges by `pattern_mode`:
      - "all"     : keep all 16 position patterns (etype in 0..15)
      - "mz_only" : keep ONLY 7 intra-fact (Local) patterns m^z (etype in 0..6)
      - "mw_only" : keep ONLY 9 inter-fact (Global) patterns m^w (etype in 7..15)
    """
    if pattern_mode not in VALID_PATTERN_MODES:
        raise ValueError(f"Unsupported pattern_mode '{pattern_mode}'. Expected one of {VALID_PATTERN_MODES}.")
    if edge_type_rm.size == 0 or pattern_mode == "all":
        return edge_index_rm, edge_type_rm

    if pattern_mode == "mz_only":
        mask = (edge_type_rm >= 0) & (edge_type_rm <= 6)
    else:  # "mw_only"
        mask = (edge_type_rm >= 7) & (edge_type_rm <= 15)

    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    return edge_index_rm[mask].copy(), edge_type_rm[mask].copy()


def get_rel_metagraph(
    facts_list: Sequence[Sequence[int]],
    u_redu: bool = False,
    pattern_mode: str = "all",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Indexed O(sum_e deg(e)^2) exact equivalent of MetaNIR/Code/subgraph.py:204-322,
    extended with clean `pattern_mode` filtering ("all" | "mz_only" | "mw_only").

    Input: raw facts `[r_h, h, r_t, t, q_r1, q_v1, ...]` (even indices = roles, odd = entities).
    Returns:
      edge_index_rm: np.ndarray of shape [E, 2] (dtype=np.int64), cols = [src_rel, dst_rel]
      edge_type_rm:  np.ndarray of shape [E]    (dtype=np.int64), values in:
                     0..15 ("all"), 0..6 ("mz_only"), or 7..15 ("mw_only")
    """
    if pattern_mode not in VALID_PATTERN_MODES:
        raise ValueError(f"Unsupported pattern_mode '{pattern_mode}'. Expected one of {VALID_PATTERN_MODES}.")

    fact_tuples = [tuple(f) for f in facts_list]

    # Pre-index first occurrence of each entity per fact for cross-fact meta-relations.
    # Exact match to subgraph.py:296-300:
    #   second_ent_ind = second_fact[1::2].index(ent) * 2 + 1
    #   related_rel    = second_fact[second_ent_ind - 1]
    ent_to_occ: Dict[int, List[Tuple[Tuple[int, ...], int, int]]] = defaultdict(list)
    fact_ent_first_ind: List[Dict[int, int]] = []
    fact_rel_first_ind: List[Dict[int, int]] = []

    for ft in fact_tuples:
        e_first: Dict[int, int] = {}
        r_first: Dict[int, int] = {}
        for pos, val in enumerate(ft):
            if pos % 2 == 0:
                if val not in r_first:
                    r_first[val] = pos
            else:
                if val not in e_first:
                    e_first[val] = pos
                    ent_to_occ[val].append((ft, pos, ft[pos - 1]))
        fact_ent_first_ind.append(e_first)
        fact_rel_first_ind.append(r_first)

    inter_meta_relation: Dict[Tuple[int, int], List[Tuple[str, str]]] = {}
    extra_meta_relation: Dict[Tuple[int, int], List[Tuple[str, str]]] = {}
    inter_seen: Dict[Tuple[int, int], set] = {}
    extra_seen: Dict[Tuple[int, int], set] = {}

    for ft, e_first, r_first in zip(fact_tuples, fact_ent_first_ind, fact_rel_first_ind):
        for rel, rel_index in r_first.items():
            # Intra-fact meta-relations m^z (0..6)
            src_inter = _index2fea(rel_index, "inter")
            for ind in range(0, len(ft), 2):
                if ind != rel_index:
                    ele = ft[ind]
                    pair = (src_inter, _index2fea(ind, "inter"))
                    key = (rel, ele)
                    if key not in inter_meta_relation:
                        inter_meta_relation[key] = [pair]
                        if not u_redu:
                            inter_seen[key] = {pair}
                    else:
                        if u_redu:
                            inter_meta_relation[key].append(pair)
                        elif pair not in inter_seen[key]:
                            inter_seen[key].add(pair)
                            inter_meta_relation[key].append(pair)

            # Cross-fact meta-relations m^w (7..15)
            ent = ft[rel_index + 1]
            first_ent_ind = e_first[ent]
            src_extra = _index2fea(first_ent_ind, "extra")
            for sec_ft, sec_ent_ind, related_rel in ent_to_occ[ent]:
                if sec_ft == ft:
                    continue
                pair = (src_extra, _index2fea(sec_ent_ind, "extra"))
                key = (rel, related_rel)
                if key not in extra_meta_relation:
                    extra_meta_relation[key] = [pair]
                    if not u_redu:
                        extra_seen[key] = {pair}
                else:
                    if u_redu:
                        extra_meta_relation[key].append(pair)
                    elif pair not in extra_seen[key]:
                        extra_seen[key].add(pair)
                        extra_meta_relation[key].append(pair)

    edge_index_rm: List[Tuple[int, int]] = []
    edge_type_rm: List[int] = []
    # Match subgraph.py:310-320: merge inter + extra preserving lists
    all_keys = list(inter_meta_relation.keys())
    seen_keys = set(all_keys)
    for k in extra_meta_relation.keys():
        if k not in seen_keys:
            all_keys.append(k)
            seen_keys.add(k)

    for key in all_keys:
        vals = inter_meta_relation.get(key, []) + extra_meta_relation.get(key, [])
        for pair in vals:
            edge_index_rm.append(key)
            edge_type_rm.append(_FEA2TYPE[pair])

    if not edge_index_rm:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    ei_all = np.asarray(edge_index_rm, dtype=np.int64)
    et_all = np.asarray(edge_type_rm, dtype=np.int64)
    return filter_metagraph_by_pattern_mode(ei_all, et_all, pattern_mode=pattern_mode)


def compute_pattern_diagnostics(
    raw_facts: Sequence[Sequence[int]],
    num_rel: int,
    seen_rel_ids: Set[int],
    ind_query_raw: Optional[Sequence[Sequence[int]]] = None,
    u_redu: bool = False,
) -> Dict[str, object]:
    """
    Compute full Role Graph (`pattern_g`) diagnostics across `all`, `mz_only`, `mw_only`:
      - Exact edge counts retained for each mode
      - Edge-type range verification
      - Fraction of roles (and unseen roles) with zero in-degree in `pattern_g`
    """
    ei_all, et_all = get_rel_metagraph(raw_facts, u_redu=u_redu, pattern_mode="all")
    total_all = int(et_all.size)

    roles_in_facts: Set[int] = {int(r) for fact in raw_facts for r in fact[0::2]}
    unseen_roles_in_facts: Set[int] = roles_in_facts - seen_rel_ids

    unseen_query_roles: Optional[Set[int]] = None
    if ind_query_raw is not None:
        q_roles = {int(r) for fact in ind_query_raw for r in fact[0::2]}
        unseen_query_roles = q_roles - seen_rel_ids

    per_mode: Dict[str, Dict[str, object]] = {}
    for mode in VALID_PATTERN_MODES:
        ei_m, et_m = filter_metagraph_by_pattern_mode(ei_all, et_all, pattern_mode=mode)
        n_edges = int(et_m.size)
        in_deg = np.zeros(num_rel, dtype=np.int64)
        if n_edges > 0:
            np.add.at(in_deg, ei_m[:, 1], 1)

        fact_zero = sum(1 for r in roles_in_facts if in_deg[r] == 0)
        unseen_zero = sum(1 for r in unseen_roles_in_facts if in_deg[r] == 0)

        entry: Dict[str, object] = {
            "edges_retained": n_edges,
            "retained_frac": round(n_edges / max(1, total_all), 6),
            "etype_min": int(et_m.min()) if n_edges > 0 else None,
            "etype_max": int(et_m.max()) if n_edges > 0 else None,
            "unique_etypes": [int(x) for x in np.unique(et_m).tolist()] if n_edges > 0 else [],
            "roles_in_facts": len(roles_in_facts),
            "roles_in_facts_zero_indeg": fact_zero,
            "roles_in_facts_zero_indeg_frac": round(fact_zero / max(1, len(roles_in_facts)), 6),
            "unseen_roles_in_facts": len(unseen_roles_in_facts),
            "unseen_roles_zero_indeg": unseen_zero,
            "unseen_roles_zero_indeg_frac": round(
                unseen_zero / len(unseen_roles_in_facts), 6
            )
            if len(unseen_roles_in_facts) > 0
            else 0.0,
        }
        if unseen_query_roles is not None:
            uq_zero = sum(1 for r in unseen_query_roles if in_deg[r] == 0)
            entry["unseen_query_roles"] = len(unseen_query_roles)
            entry["unseen_query_roles_zero_indeg"] = uq_zero
            entry["unseen_query_roles_zero_indeg_frac"] = (
                round(uq_zero / len(unseen_query_roles), 6) if len(unseen_query_roles) > 0 else 0.0
            )
        per_mode[mode] = entry

    return {
        "all_edges": per_mode["all"]["edges_retained"],
        "mz_edges": per_mode["mz_only"]["edges_retained"],
        "mw_edges": per_mode["mw_only"]["edges_retained"],
        "modes": per_mode,
    }


def get_ent_bipartite_edges(
    facts_list: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract (ent_dst, role_etype) from raw facts `[r_h, h, r_t, t, q_r1, q_v1, ...]`.
    Exact match to MetaNIR Data.get_train_g + dgl.reverse(g) in Model.init_ent.
    """
    ent_dst: List[int] = []
    ent_etype: List[int] = []
    for fact in facts_list:
        for pos in range(1, len(fact), 2):
            ent_dst.append(fact[pos])
            ent_etype.append(fact[pos - 1])
    if not ent_dst:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    return np.asarray(ent_dst, dtype=np.int64), np.asarray(ent_etype, dtype=np.int64)


# =============================================================================
# 3. Pure-PyTorch UniHR Hypergraph Construction (HiDR)
# =============================================================================


class InductiveGraphBundle:
    """Holds pure-PyTorch graph tensors for MetaNIR init + UniHR Global MP."""

    def __init__(
        self,
        raw_facts: Sequence[Sequence[int]],
        sliced_facts: Sequence[Sequence[int]],
        num_ent: int,
        num_rel: int,
        u_redu: bool = False,
        hyperedge_dropout: float = 0.0,
        pattern_mode: str = "all",
    ) -> None:
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.pattern_mode = pattern_mode

        # 1. MetaNIR pattern_g (Role Graph, built on raw facts with pattern_mode filtering)
        pat_ei, pat_et = get_rel_metagraph(raw_facts, u_redu=u_redu, pattern_mode=pattern_mode)
        if pattern_mode == "mz_only" and pat_et.size > 0:
            assert int(pat_et.min()) >= 0 and int(pat_et.max()) <= 6, "mz_only must keep only etypes 0..6"
        elif pattern_mode == "mw_only" and pat_et.size > 0:
            assert int(pat_et.min()) >= 7 and int(pat_et.max()) <= 15, "mw_only must keep only etypes 7..15"

        self.pattern_dst = torch.from_numpy(pat_ei[:, 1].copy()) if len(pat_ei) > 0 else torch.zeros(0, dtype=torch.long)
        self.pattern_etype = torch.from_numpy(pat_et.copy()) if len(pat_et) > 0 else torch.zeros(0, dtype=torch.long)

        # 2. MetaNIR entity-role bipartite edges (built on raw facts)
        e_dst, e_et = get_ent_bipartite_edges(raw_facts)
        self.ent_dst = torch.from_numpy(e_dst.copy())
        self.ent_etype = torch.from_numpy(e_et.copy())

        # 3. UniHR Global hypergraph (built on sliced facts [h, r, t, a_1, v_1, ...])
        selected_facts = list(sliced_facts)
        if hyperedge_dropout > 0.0 and len(selected_facts) > 1:
            keep = max(1, int((1.0 - hyperedge_dropout) * len(selected_facts)))
            selected_facts = selected_facts[:keep]

        self.num_facts = len(selected_facts)
        self.num_nodes = num_ent + num_rel + self.num_facts

        triples: List[List[int]] = []
        s_gat: List[int] = []
        t_gat: List[int] = []
        s_fwd: List[int] = []
        t_fwd: List[int] = []
        r_fwd: List[int] = []
        atom_fwd: List[float] = []

        s_inv: List[int] = []
        t_inv: List[int] = []
        r_inv: List[int] = []
        atom_inv: List[float] = []

        for j, fact in enumerate(selected_facts):
            h, r, t = fact[0], fact[1], fact[2]
            triples.append([h, r, t])
            h_node = num_ent + num_rel + j
            r_node = num_ent + r

            # Forward GATv2 edges (H -> h, r_node, t, v_i)
            s_gat.extend([h_node, h_node, h_node])
            t_gat.extend([h, r_node, t])

            # Forward CompGCN edges
            s_fwd.extend([h_node, h_node, h_node, h])
            t_fwd.extend([h, r_node, t, t])
            r_fwd.extend([2 * num_rel, 2 * num_rel + 1, 2 * num_rel + 2, r])
            atom_fwd.extend([0.0, 0.0, 0.0, 1.0])

            # Inverse GATv2 edges (h, r_node, t -> H)
            s_gat.extend([h, r_node, t])
            t_gat.extend([h_node, h_node, h_node])

            # Inverse CompGCN edges
            s_inv.extend([h, r_node, t, t])
            t_inv.extend([h_node, h_node, h_node, h])
            r_inv.extend([2 * num_rel + 3, 2 * num_rel + 4, 2 * num_rel + 5, r + num_rel])
            atom_inv.extend([0.0, 0.0, 0.0, 1.0])

            # Auxiliary qualifier pairs (a_i, v_i)
            for pos in range(3, len(fact) - 1, 2):
                a_id = fact[pos]
                v_id = fact[pos + 1]
                s_gat.append(h_node)
                t_gat.append(v_id)
                s_gat.append(v_id)
                t_gat.append(h_node)

                s_fwd.append(h_node)
                t_fwd.append(v_id)
                r_fwd.append(a_id)
                atom_fwd.append(0.0)

                s_inv.append(v_id)
                t_inv.append(h_node)
                r_inv.append(a_id + num_rel)
                atom_inv.append(0.0)

        # First half = all forward edges, second half = all inverse edges (exact UniHR CompGCN layout)
        assert len(s_fwd) == len(s_inv), "Forward/inverse CompGCN edge counts must match"
        s_all = s_fwd + s_inv
        t_all = t_fwd + t_inv
        r_all = r_fwd + r_inv
        atom_all = atom_fwd + atom_inv

        self.triples = torch.tensor(triples, dtype=torch.long) if triples else torch.zeros((0, 3), dtype=torch.long)
        self.gat_src = torch.tensor(s_gat, dtype=torch.long)
        self.gat_dst = torch.tensor(t_gat, dtype=torch.long)
        self.src = torch.tensor(s_all, dtype=torch.long)
        self.dst = torch.tensor(t_all, dtype=torch.long)
        self.edge_type = torch.tensor(r_all, dtype=torch.long)
        self.is_atomic = torch.tensor(atom_all, dtype=torch.float32)

        # Exact UniHR degree norm: node_norm = in_deg^(-1), edge_norm = node_norm[dst] * node_norm[src]
        in_deg = torch.zeros(self.num_nodes, dtype=torch.float32)
        if self.dst.numel() > 0:
            in_deg.index_add_(0, self.dst, torch.ones(self.dst.numel(), dtype=torch.float32))
        node_norm = torch.where(in_deg > 0, in_deg.clamp(min=1.0).pow(-1.0), torch.zeros_like(in_deg))
        self.edge_norm = node_norm[self.dst] * node_norm[self.src] if self.dst.numel() > 0 else torch.zeros(0, dtype=torch.float32)

    def to(self, device: torch.device) -> "InductiveGraphBundle":
        self.pattern_dst = self.pattern_dst.to(device)
        self.pattern_etype = self.pattern_etype.to(device)
        self.ent_dst = self.ent_dst.to(device)
        self.ent_etype = self.ent_etype.to(device)
        self.triples = self.triples.to(device)
        self.gat_src = self.gat_src.to(device)
        self.gat_dst = self.gat_dst.to(device)
        self.src = self.src.to(device)
        self.dst = self.dst.to(device)
        self.edge_type = self.edge_type.to(device)
        self.is_atomic = self.is_atomic.to(device)
        self.edge_norm = self.edge_norm.to(device)
        return self


# =============================================================================
# 4. Pure-PyTorch MetaNIR Feature Representation Module (+ init)
# =============================================================================


class MetaNIRFeatureInit(nn.Module):
    """
    Pure-PyTorch exact port of MetaNIR/Code/model.py:52-85 (`init_rel` & `init_ent`).
    Uses `index_add_` + degree mean-pooling and non-in-place `torch.where` overwrite
    for seen `train_rels` / `train_ents`.
    Zero-edge `pattern_g` and zero-in-degree roles cleanly yield zero vectors (no NaN/crash).
    """

    def __init__(self, num_ent: int, num_rel: int, dim: int) -> None:
        super().__init__()
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.dim = dim

        self.rel_feat = nn.Parameter(torch.empty(num_rel, dim))
        nn.init.xavier_uniform_(self.rel_feat)

        self.ent_feat = nn.Parameter(torch.empty(num_ent, dim))
        nn.init.xavier_uniform_(self.ent_feat)

        self.pattern_rel_feat = nn.Parameter(torch.empty(16, dim))
        nn.init.xavier_uniform_(self.pattern_rel_feat)

        self.rel2ent_feat = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_uniform_(self.rel2ent_feat)

        self.act = nn.GELU()

    def init_rel(
        self,
        pattern_dst: torch.Tensor,
        pattern_etype: torch.Tensor,
        seen_rel_mask: torch.Tensor,
    ) -> torch.Tensor:
        device = self.rel_feat.device
        dtype = self.rel_feat.dtype
        agg = torch.zeros((self.num_rel, self.dim), device=device, dtype=dtype)
        if pattern_dst.numel() > 0:
            msg = self.pattern_rel_feat[pattern_etype]
            agg.index_add_(0, pattern_dst, msg)
            deg = torch.zeros(self.num_rel, device=device, dtype=dtype)
            deg.index_add_(0, pattern_dst, torch.ones(pattern_dst.numel(), device=device, dtype=dtype))
            agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        rel_coef = torch.where(seen_rel_mask.unsqueeze(-1), self.rel_feat, agg)
        return self.act(rel_coef)

    def init_ent(
        self,
        ent_dst: torch.Tensor,
        ent_etype: torch.Tensor,
        init_rel_feat: torch.Tensor,
        seen_ent_mask: torch.Tensor,
    ) -> torch.Tensor:
        device = self.ent_feat.device
        dtype = self.ent_feat.dtype
        proj_rel = torch.matmul(init_rel_feat, self.rel2ent_feat)
        agg = torch.zeros((self.num_ent, self.dim), device=device, dtype=dtype)
        if ent_dst.numel() > 0:
            msg = proj_rel[ent_etype]
            agg.index_add_(0, ent_dst, msg)
            deg = torch.zeros(self.num_ent, device=device, dtype=dtype)
            deg.index_add_(0, ent_dst, torch.ones(ent_dst.numel(), device=device, dtype=dtype))
            agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        ent_coef = torch.where(seen_ent_mask.unsqueeze(-1), self.ent_feat, agg)
        return self.act(ent_coef)

    def forward(
        self,
        graph: InductiveGraphBundle,
        seen_ent_mask: torch.Tensor,
        seen_rel_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rel_init = self.init_rel(graph.pattern_dst, graph.pattern_etype, seen_rel_mask)
        ent_init = self.init_ent(graph.ent_dst, graph.ent_etype, rel_init, seen_ent_mask)
        return ent_init, rel_init


# =============================================================================
# 5. Pure-PyTorch UniHR Global (GATv2Conv + CompGCNCov + HiDR)
# =============================================================================


class PureGATv2Conv(nn.Module):
    """
    100% Pure-PyTorch exact port of DGL's GATv2Conv(dim, dim // heads, num_heads=heads,
    allow_zero_in_degree=True, feat_drop=dropout).
    """

    def __init__(
        self,
        in_feats: int,
        out_feats: int,
        num_heads: int,
        feat_drop: float = 0.1,
        attn_drop: float = 0.0,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.out_feats = out_feats
        self.negative_slope = negative_slope

        self.fc_src = nn.Linear(in_feats, out_feats * num_heads, bias=True)
        self.fc_dst = nn.Linear(in_feats, out_feats * num_heads, bias=True)
        self.attn = nn.Parameter(torch.empty(1, num_heads, out_feats))
        self.bias = nn.Parameter(torch.zeros(num_heads, out_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
        nn.init.xavier_normal_(self.attn, gain=gain)
        nn.init.zeros_(self.fc_src.bias)
        nn.init.zeros_(self.fc_dst.bias)
        nn.init.zeros_(self.bias)

    def forward(self, src: torch.Tensor, dst: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        num_nodes = feat.shape[0]
        h = self.feat_drop(feat)
        h_src = self.fc_src(h).view(num_nodes, self.num_heads, self.out_feats)
        h_dst = self.fc_dst(h).view(num_nodes, self.num_heads, self.out_feats)

        out = torch.zeros((num_nodes, self.num_heads, self.out_feats), device=feat.device, dtype=feat.dtype)
        if src.numel() > 0:
            # Edge attention logits: [E, H]
            el = h_src[src]  # [E, H, D_h]
            er = h_dst[dst]  # [E, H, D_h]
            e = (self.leaky_relu(el + er) * self.attn).sum(dim=-1)  # [E, H]

            # Numerically stable pure-PyTorch segment softmax grouped by dst
            dst_exp = dst.unsqueeze(-1).expand(-1, self.num_heads)
            with torch.no_grad():
                max_per_dst = torch.zeros((num_nodes, self.num_heads), device=feat.device, dtype=feat.dtype)
                max_per_dst.scatter_reduce_(0, dst_exp, e.detach(), reduce="amax", include_self=False)
            exp_e = torch.exp(e - max_per_dst[dst])
            sum_exp = torch.zeros((num_nodes, self.num_heads), device=feat.device, dtype=feat.dtype)
            sum_exp.index_add_(0, dst, exp_e)
            alpha = exp_e / sum_exp[dst].clamp(min=1e-12)
            alpha = self.attn_drop(alpha)

            msg = el * alpha.unsqueeze(-1)  # [E, H, D_h]
            out.index_add_(0, dst, msg)

        out = out + self.bias.unsqueeze(0)
        return out.reshape(num_nodes, self.num_heads * self.out_feats)


class PureCompGCNCov(nn.Module):
    """
    100% Pure-PyTorch exact port of UniHR/src/transformer.py:CompGCNCov.
    Uses autograd-safe torch.conj() instead of in-place `.imag = -a.imag`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        drop_rate: float = 0.1,
        opn: str = "corr",
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.opn = opn

        self.in_w = self._get_param(in_channels, out_channels)
        self.out_w = self._get_param(in_channels, out_channels)
        self.loop_w = self._get_param(in_channels, out_channels)
        self.w_rel = self._get_param(in_channels, out_channels)
        self.atomic = self._get_param(2, 1)
        self.drop = nn.Dropout(drop_rate)
        self.bn = nn.BatchNorm1d(out_channels)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    @staticmethod
    def _get_param(*shape: int) -> nn.Parameter:
        param = nn.Parameter(torch.empty(*shape))
        nn.init.xavier_normal_(param, gain=nn.init.calculate_gain("relu"))
        return param

    def comp(self, h: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        if self.opn == "mult":
            return h * rel
        elif self.opn == "sub":
            return h - rel
        elif self.opn == "corr":
            # Circular correlation via rfft/irfft (pure float32 for cuFFT stability)
            orig_dtype = h.dtype
            a = torch.fft.rfft(h.float(), dim=-1)
            b = torch.fft.rfft(rel.float(), dim=-1)
            out = torch.fft.irfft(torch.conj(a) * b, n=h.shape[-1], dim=-1)
            return out.to(orig_dtype)
        else:
            raise KeyError(f"Unknown composition op: {self.opn}")

    def forward(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        num_nodes: int,
        x: torch.Tensor,
        rel_repr: torch.Tensor,
        edge_type: torch.Tensor,
        edge_norm: torch.Tensor,
        is_atomic: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = torch.zeros((num_nodes, self.out_channels), device=x.device, dtype=x.dtype)
        if src.numel() > 0:
            edge_num = edge_type.shape[0]
            half = edge_num // 2
            edge_data = self.comp(x[src], rel_repr[edge_type])
            msg = torch.cat(
                [
                    torch.matmul(edge_data[:half], self.in_w),
                    torch.matmul(edge_data[half:], self.out_w),
                ],
                dim=0,
            )
            a0 = torch.sigmoid(self.atomic[0])
            a1 = torch.sigmoid(self.atomic[1])
            weight = edge_norm * (is_atomic * a0 + (1.0 - is_atomic) * a1)
            msg = msg * weight.unsqueeze(-1)
            out.index_add_(0, dst, msg)

        out = self.drop(out) / 3.0 + torch.matmul(x, self.loop_w) / 3.0
        if self.bias is not None:
            out = out + self.bias
        if out.shape[0] > 1:
            out = self.bn(out)
        return torch.tanh(out), torch.matmul(rel_repr, self.w_rel)


def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    elif name == "relu":
        return nn.ReLU()
    elif name == "elu":
        return nn.ELU()
    elif name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class PureUniHRGlobal(nn.Module):
    """
    Pure-PyTorch inductive adaptation of UniHR's `Global` (HiDR + GATv2Conv + CompGCNCov).
    Accepts initialized `ent_init` [num_ent, D] and `rel_init` [num_rel, D] from MetaNIRFeatureInit
    and runs message passing over any graph (`train` during training, `support` during valid/test).
    """

    def __init__(
        self,
        num_ent: int,
        num_rel: int,
        dim: int,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        activation: str = "elu",
        use_global: bool = True,
    ) -> None:
        super().__init__()
        assert dim % heads == 0, f"dim ({dim}) must be divisible by global_heads ({heads})"
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.dim = dim
        self.num_layers = num_layers
        self.use_global = use_global

        self.layers0 = nn.ModuleList(
            [PureGATv2Conv(dim, dim // heads, num_heads=heads, feat_drop=dropout) for _ in range(num_layers)]
        )
        self.layers1 = nn.ModuleList(
            [PureCompGCNCov(dim, dim, drop_rate=dropout, opn="corr", bias=True) for _ in range(num_layers)]
        )

        self.rel_node_emb = nn.Parameter(torch.empty(dim, dim))
        self.W1 = nn.Parameter(torch.empty(dim, dim))
        self.W2 = nn.Parameter(torch.empty(dim, dim))
        self.W3 = nn.Parameter(torch.empty(dim, dim))
        for p in (self.rel_node_emb, self.W1, self.W2, self.W3):
            nn.init.normal_(p, mean=0.0, std=0.02)

        # Inductive-safe generation of inverse relations + 6 structural hyperedge types
        self.inv_rel_proj = nn.Linear(dim, dim, bias=False)
        nn.init.xavier_uniform_(self.inv_rel_proj.weight)
        self.struct_rel_emb = nn.Parameter(torch.empty(6, dim))
        nn.init.normal_(self.struct_rel_emb, mean=0.0, std=0.02)

        self.activate = _get_activation(activation)

    def get_fact_emb(
        self,
        triples: torch.Tensor,
        x_r: torch.Tensor,
        ent_emb: torch.Tensor,
    ) -> torch.Tensor:
        if triples.shape[0] == 0:
            return torch.zeros((0, self.dim), device=ent_emb.device, dtype=ent_emb.dtype)
        sub_emb = ent_emb[triples[:, 0]]
        r_emb = x_r[triples[:, 1]]
        obj_emb = ent_emb[triples[:, 2]]
        return (
            torch.matmul(sub_emb, self.W1)
            + torch.matmul(r_emb, self.W2)
            + torch.matmul(obj_emb, self.W3)
        )

    def forward(
        self,
        ent_init: torch.Tensor,
        rel_init: torch.Tensor,
        graph: InductiveGraphBundle,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_global:
            return ent_init, rel_init

        inv_rel = self.inv_rel_proj(rel_init)
        rel_all = torch.cat([rel_init, inv_rel, self.struct_rel_emb], dim=0)  # [2*num_rel + 6, D]
        x_r = torch.matmul(rel_all, self.rel_node_emb)
        fact_emb = self.get_fact_emb(graph.triples, x_r, ent_init)
        node_emb = torch.cat([ent_init, x_r[: self.num_rel], fact_emb], dim=0)  # [N, D]

        for i in range(self.num_layers):
            tmp = self.activate(self.layers0[i](graph.gat_src, graph.gat_dst, node_emb))
            node_emb = node_emb + tmp
            tmp1, tmp2 = self.layers1[i](
                graph.src,
                graph.dst,
                node_emb.shape[0],
                node_emb,
                rel_all,
                graph.edge_type,
                graph.edge_norm,
                graph.is_atomic,
            )
            node_emb = node_emb + self.activate(tmp1)
            rel_all = rel_all + self.activate(tmp2)

        return node_emb[: self.num_ent], rel_all[: self.num_rel]


# =============================================================================
# 6. Pure-PyTorch UniHR Local Transformer Decoder
# =============================================================================


def build_unihr_edge_labels(max_arity: int) -> torch.Tensor:
    """Exact 14-type edge label matrix from UniHR/src/reader.py:243-251."""
    max_aux = max_arity - 2
    edge_labels: List[List[int]] = []
    edge_labels.append([0, 1, 2] + [3, 4] * max_aux)
    edge_labels.append([1, 0, 5] + [6, 7] * max_aux)
    edge_labels.append([2, 5, 0] + [8, 9] * max_aux)
    for idx in range(max_aux):
        edge_labels.append([3, 6, 8] + [11, 12] * idx + [0, 10] + [11, 12] * (max_aux - idx - 1))
        edge_labels.append([4, 7, 9] + [12, 13] * idx + [10, 0] + [12, 13] * (max_aux - idx - 1))
    return torch.tensor(edge_labels, dtype=torch.long)


class PrepareForMultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, bias: bool, use_node: bool, max_seq_len: int) -> None:
        super().__init__()
        self.heads = heads
        self.use_node = use_node
        if use_node:
            self.layer_s = nn.Linear(hidden_dim, hidden_dim)
            self.layer_r = nn.Linear(hidden_dim, hidden_dim)
            self.layer_o = nn.Linear(hidden_dim, hidden_dim)
            self.layer_a = nn.Linear(hidden_dim, hidden_dim)
            self.layer_v = nn.Linear(hidden_dim, hidden_dim)
            n_aux = (max_seq_len - 3) // 2
            self.register_buffer("mask_s", torch.tensor([1] + [0] * (max_seq_len - 1), dtype=torch.float32))
            self.register_buffer("mask_r", torch.tensor([0, 1] + [0] * (max_seq_len - 2), dtype=torch.float32))
            self.register_buffer("mask_o", torch.tensor([0, 0, 1] + [0] * (max_seq_len - 3), dtype=torch.float32))
            self.register_buffer("mask_a", torch.tensor([0, 0, 0] + [1, 0] * n_aux, dtype=torch.float32))
            self.register_buffer("mask_v", torch.tensor([0, 0, 0] + [0, 1] * n_aux, dtype=torch.float32))
        else:
            self.linear = nn.Linear(hidden_dim, hidden_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1]
        seq_len = x.size(1)
        if not self.use_node:
            out = self.linear(x)
        else:
            ms = self.mask_s[:seq_len].view(1, seq_len, 1)
            mr = self.mask_r[:seq_len].view(1, seq_len, 1)
            mo = self.mask_o[:seq_len].view(1, seq_len, 1)
            ma = self.mask_a[:seq_len].view(1, seq_len, 1)
            mv = self.mask_v[:seq_len].view(1, seq_len, 1)
            out = (
                self.layer_s(x * ms)
                + self.layer_r(x * mr)
                + self.layer_o(x * mo)
                + self.layer_a(x * ma)
                + self.layer_v(x * mv)
            )
        return out.reshape(*shape, self.heads, -1)


class UniHRMultiHeadAttention(nn.Module):
    """Exact UniHR edge-aware 4-term attention."""

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dropout_prob: float,
        use_edge: bool,
        use_node: bool,
        max_seq_len: int,
    ) -> None:
        super().__init__()
        assert hidden_dim % heads == 0
        self.dim = hidden_dim // heads
        self.heads = heads
        self.use_edge = use_edge
        self.scale = 1.0 / math.sqrt(self.dim)

        self.query = PrepareForMultiHeadAttention(hidden_dim, heads, bias=True, use_node=use_node, max_seq_len=max_seq_len)
        self.key = PrepareForMultiHeadAttention(hidden_dim, heads, bias=True, use_node=use_node, max_seq_len=max_seq_len)
        self.value = PrepareForMultiHeadAttention(hidden_dim, heads, bias=True, use_node=use_node, max_seq_len=max_seq_len)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        edge_key: Optional[torch.Tensor],
        edge_value: Optional[torch.Tensor],
        edge_query: Optional[torch.Tensor],
    ) -> torch.Tensor:
        shape = x.shape[:-1]
        q = self.query(x)  # [B, L, H, D_h]
        k = self.key(x)
        v = self.value(x)

        if self.use_edge and edge_key is not None and edge_value is not None:
            assert edge_query is not None
            scores = (
                torch.einsum("bqhd,bkhd->bhqk", q, k)
                + torch.einsum("bqhd,qkd->bhqk", q, edge_key)
                + torch.einsum("kqd,bkhd->bhqk", edge_query, k)
                + torch.einsum("kqd,qkd->qk", edge_query, edge_key).unsqueeze(0).unsqueeze(0)
            )
            scores = scores * self.scale
            scores = scores.masked_fill(~attn_mask.unsqueeze(1), -1e5)
            attn = self.dropout(F.softmax(scores, dim=-1))
            out = torch.einsum("bhqk,bkhd->bqhd", attn, v) + torch.einsum("bhqk,qkd->bqhd", attn, edge_value)
        else:
            scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * self.scale
            scores = scores.masked_fill(~attn_mask.unsqueeze(1), -1e5)
            attn = self.dropout(F.softmax(scores, dim=-1))
            out = torch.einsum("bhqk,bkhd->bqhd", attn, v)

        return self.output(out.reshape(*shape, -1))


class UniHRTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dropout_prob: float,
        activation: str,
        use_edge: bool,
        use_node: bool,
        max_seq_len: int,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = UniHRMultiHeadAttention(
            hidden_dim=hidden_dim,
            heads=heads,
            dropout_prob=dropout_prob,
            use_edge=use_edge,
            use_node=use_node,
            max_seq_len=max_seq_len,
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            _get_activation(activation),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        edge_key: Optional[torch.Tensor],
        edge_value: Optional[torch.Tensor],
        edge_query: Optional[torch.Tensor],
    ) -> torch.Tensor:
        attn = self.attention(x, attn_mask, edge_key, edge_value, edge_query)
        x = self.norm_attention(x + self.dropout(attn))
        ff = self.ffn(x)
        x = self.norm_ffn(x + self.dropout(ff))
        return x


class InductiveNaryModel(nn.Module):
    """
    Pure-PyTorch Inductive UniHR Model:
      MetaNIRFeatureInit + [optional PureUniHRGlobal (GATv2 + CompGCN + HiDR)] + UniHR Masked Local Transformer
    When `use_global=False`, `self.global_encoder` is omitted (`None`) so `#Params` and AdamW
    reflect only active trainable weights.
    """

    def __init__(
        self,
        num_ent: int,
        num_rel: int,
        hidden_dim: int,
        max_arity: int = 8,
        global_layers: int = 2,
        global_heads: int = 4,
        global_dropout: float = 0.1,
        global_activation: str = "elu",
        local_layers: int = 2,
        local_heads: int = 4,
        local_dropout: float = 0.1,
        decoder_activation: str = "gelu",
        use_global: bool = True,
        use_edge: bool = True,
        use_node: bool = True,
    ) -> None:
        super().__init__()
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.hidden_dim = hidden_dim
        self.max_arity = max_arity
        self.max_seq_len = 2 * (max_arity - 2) + 3
        self.use_global = use_global
        self.use_edge = use_edge

        # 1. MetaNIR Feature Representation Module (+ init)
        self.feature_init = MetaNIRFeatureInit(num_ent=num_ent, num_rel=num_rel, dim=hidden_dim)

        # 2. UniHR Global MP (omitted cleanly when use_global=False)
        if use_global:
            self.global_encoder: Optional[PureUniHRGlobal] = PureUniHRGlobal(
                num_ent=num_ent,
                num_rel=num_rel,
                dim=hidden_dim,
                num_layers=global_layers,
                heads=global_heads,
                dropout=global_dropout,
                activation=global_activation,
                use_global=True,
            )
        else:
            self.global_encoder = None

        edge_mat = build_unihr_edge_labels(max_arity)
        num_edge_types = 14
        self.register_buffer("edge_labels", edge_mat)

        # 3. Masked Local Transformer Decoder
        self.mask_emb = nn.Parameter(torch.empty(1, hidden_dim))
        nn.init.normal_(self.mask_emb, mean=0.0, std=0.02)
        self.pad_emb = nn.Parameter(torch.zeros(1, hidden_dim))

        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_dropout = nn.Dropout(p=local_dropout)

        head_dim = hidden_dim // local_heads
        self.edge_key_embedding = nn.Embedding(num_edge_types, head_dim, padding_idx=0)
        self.edge_value_embedding = nn.Embedding(num_edge_types, head_dim, padding_idx=0)
        self.edge_query_embedding = nn.Embedding(num_edge_types, head_dim, padding_idx=0)

        self.layers = nn.ModuleList(
            [
                UniHRTransformerLayer(
                    hidden_dim=hidden_dim,
                    heads=local_heads,
                    dropout_prob=local_dropout,
                    activation=decoder_activation,
                    use_edge=use_edge,
                    use_node=use_node,
                    max_seq_len=self.max_seq_len,
                    ffn_mult=2,
                )
                for _ in range(local_layers)
            ]
        )

        self.output_linear = nn.Linear(hidden_dim, hidden_dim)
        self.output_act = nn.GELU()
        self.output_norm = nn.LayerNorm(hidden_dim)

        self._init_decoder_params()

    def _init_decoder_params(self) -> None:
        for name, param in self.named_parameters():
            if name.startswith("feature_init.") or name.startswith("global_encoder."):
                continue
            if "norm" in name:
                continue
            elif "bias" in name:
                nn.init.zeros_(param)
            elif name == "pad_emb":
                nn.init.zeros_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=0.02)
        # Keep padding_idx=0 edge embeddings strictly zero
        with torch.no_grad():
            self.edge_key_embedding.weight[0].zero_()
            self.edge_value_embedding.weight[0].zero_()
            self.edge_query_embedding.weight[0].zero_()

    def encode_graph(
        self,
        graph: InductiveGraphBundle,
        seen_ent_mask: torch.Tensor,
        seen_rel_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ent_emb, rel_emb = self.feature_init(graph, seen_ent_mask, seen_rel_mask)
        if self.global_encoder is not None:
            ent_emb, rel_emb = self.global_encoder(ent_emb, rel_emb, graph)
        return ent_emb, rel_emb

    def decode_hidden(
        self,
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        mask_pos: torch.Tensor,
        ent_emb: torch.Tensor,
        rel_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        input_ids:  [B, L] (even positions = entity IDs, odd positions = role IDs)
        input_mask: [B, L] bool (True for valid tokens)
        mask_pos:   [B] long
        Returns:    [B, D] output hidden representation at `mask_pos`
        """
        bsz, seq_len = input_ids.shape
        dim = self.hidden_dim

        ent_x = F.embedding(input_ids[:, 0::2], ent_emb)  # [B, (L+1)//2, D]
        rel_x = F.embedding(input_ids[:, 1::2], rel_emb)  # [B, L//2, D]
        if rel_x.shape[1] < ent_x.shape[1]:
            pad_tail = torch.zeros((bsz, 1, dim), device=ent_emb.device, dtype=ent_emb.dtype)
            rel_x = torch.cat([rel_x, pad_tail], dim=1)
        x = torch.stack([ent_x, rel_x], dim=2).reshape(bsz, -1, dim)[:, :seq_len, :]

        x = torch.where(input_mask.unsqueeze(-1), x, self.pad_emb.view(1, 1, dim))
        pos_arange = torch.arange(seq_len, device=x.device).unsqueeze(0)
        is_masked = pos_arange == mask_pos.unsqueeze(1)
        x = torch.where(is_masked.unsqueeze(-1), self.mask_emb.view(1, 1, dim), x)

        x = self.input_dropout(self.input_norm(x))

        attn_mask = input_mask.unsqueeze(2) & input_mask.unsqueeze(1)  # [B, L, L]
        el = self.edge_labels[:seq_len, :seq_len]
        edge_key = self.edge_key_embedding(el)
        edge_value = self.edge_value_embedding(el)
        edge_query = self.edge_query_embedding(el)

        for layer in self.layers:
            x = layer(x, attn_mask, edge_key, edge_value, edge_query)

        h = x[torch.arange(bsz, device=x.device), mask_pos]
        h = self.output_norm(self.output_act(self.output_linear(h)))
        return h

    def param_breakdown(self) -> Dict[str, int]:
        init_p = sum(p.numel() for p in self.feature_init.parameters() if p.requires_grad)
        glob_p = (
            sum(p.numel() for p in self.global_encoder.parameters() if p.requires_grad)
            if self.global_encoder is not None
            else 0
        )
        total_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total_p,
            "feature_init": init_p,
            "global_encoder": glob_p,
            "decoder": total_p - init_p - glob_p,
        }


# =============================================================================
# 7. Data Preparation & Exact MetaNIR Filtered Evaluation Harness
# =============================================================================


def build_ques2ans(sliced_facts: Sequence[Sequence[int]]) -> Dict[Tuple[int, ...], set]:
    """
    Exact match to MetaNIR/Code/data.py:61-71 (`get_ques2ans`),
    applied to sliced facts `fact[1:16]` across `support + query`.
    Uses `-1` sentinel to avoid any token-ID collision.
    """
    ques2ans: Dict[Tuple[int, ...], set] = defaultdict(set)
    for fact in sliced_facts:
        for i in range(len(fact)):
            key = tuple(fact[:i]) + (-1,) + tuple(fact[i + 1 :])
            ques2ans[key].add(fact[i])
    return ques2ans


def build_masked_tensors(
    sliced_facts: Sequence[Sequence[int]],
    max_seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand every fact into len(fact) masked instances for training."""
    in_ids: List[List[int]] = []
    in_masks: List[List[bool]] = []
    m_pos: List[int] = []
    m_lbl: List[int] = []
    q_type: List[int] = []

    for fact in sliced_facts:
        L = len(fact)
        assert L <= max_seq_len and L >= 3 and L % 2 == 1, f"Unexpected sliced fact len {L}"
        padded = list(fact) + [0] * (max_seq_len - L)
        mask = [True] * L + [False] * (max_seq_len - L)
        for k in range(L):
            in_ids.append(padded)
            in_masks.append(mask)
            m_pos.append(k)
            m_lbl.append(fact[k])
            q_type.append(1 if k % 2 == 0 else -1)

    return (
        torch.tensor(in_ids, dtype=torch.long),
        torch.tensor(in_masks, dtype=torch.bool),
        torch.tensor(m_pos, dtype=torch.long),
        torch.tensor(m_lbl, dtype=torch.long),
        torch.tensor(q_type, dtype=torch.long),
    )


def _empty_metric_accum() -> Dict[str, float]:
    return {"count": 0.0, "mr": 0.0, "mrr": 0.0, "hits1": 0.0, "hits3": 0.0, "hits5": 0.0, "hits10": 0.0}


def _finalize_metrics(acc: Dict[str, float]) -> Dict[str, float]:
    cnt = acc["count"]
    if cnt <= 0:
        return {"count": 0, "mr": 0.0, "mrr": 0.0, "hits1": 0.0, "hits3": 0.0, "hits5": 0.0, "hits10": 0.0}
    return {
        "count": int(round(cnt)),
        "mr": round(acc["mr"] / cnt, 4),
        "mrr": round(100.0 * acc["mrr"] / cnt, 2),
        "hits1": round(100.0 * acc["hits1"] / cnt, 2),
        "hits3": round(100.0 * acc["hits3"] / cnt, 2),
        "hits5": round(100.0 * acc["hits5"] / cnt, 2),
        "hits10": round(100.0 * acc["hits10"] / cnt, 2),
    }


def _update_accum(acc: Dict[str, float], ranks: np.ndarray) -> None:
    if ranks.size == 0:
        return
    acc["count"] += float(ranks.size)
    acc["mr"] += float(np.sum(ranks))
    acc["mrr"] += float(np.sum(1.0 / ranks))
    acc["hits1"] += float(np.sum(ranks <= 1.0))
    acc["hits3"] += float(np.sum(ranks <= 3.0))
    acc["hits5"] += float(np.sum(ranks <= 5.0))
    acc["hits10"] += float(np.sum(ranks <= 10.0))


def _mid_rank_1d(scores: np.ndarray, truth_idx: int) -> float:
    """Standard filtered mid-rank (exact match to argsort when distinct, fair on ties)."""
    target = scores[truth_idx]
    greater = int(np.sum(scores > target))
    equal = int(np.sum(scores == target))
    return 1.0 + greater + 0.5 * max(0, equal - 1)


@torch.no_grad()
def evaluate_split(
    model: InductiveNaryModel,
    support_graph: InductiveGraphBundle,
    seen_ent_mask: torch.Tensor,
    seen_rel_mask: torch.Tensor,
    query_splits: Dict[str, List[List[int]]],
    ques2ans: Dict[Tuple[int, ...], set],
    num_ent: int,
    num_rel: int,
    max_seq_len: int,
    device: torch.device,
    eval_batch_size: int = 512,
    num_sample_cand: int = 50,
    eval_times: int = 5,
    compute_full_vocab: bool = True,
    eval_seed: int = 12345,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Exact MetaNIR Table 2 & Table 3 Evaluation Harness:
      - Encodes support graph ONCE via `init_rel` + `init_ent` + [optional UniHR `Global` MP].
      - Evaluates `uent`, `urel`, `uboth` (combining into `entity`, `relation`, `total`,
        plus `arity2_ent/rel` and `arity3plus_ent/rel`).
      - Computes BOTH:
          (1) `cand50`: 50 candidates (1 truth + 49 filtered negatives), repeated `eval_times` times & averaged.
          (2) `full_vocab`: full filtered ranking over all real entities [2..num_ent-1] / roles [2..num_rel-1].
    """
    model.eval()
    ent_emb, rel_emb = model.encode_graph(support_graph, seen_ent_mask, seen_rel_mask)
    ent_emb_T = ent_emb.transpose(0, 1).contiguous()
    rel_emb_T = rel_emb.transpose(0, 1).contiguous()

    keys = [
        "total",
        "entity",
        "relation",
        "uent_ent",
        "uent_rel",
        "urel_ent",
        "urel_rel",
        "uboth_ent",
        "uboth_rel",
        "arity2_ent",
        "arity2_rel",
        "arity3plus_ent",
        "arity3plus_rel",
    ]
    acc_50 = {k: _empty_metric_accum() for k in keys}
    acc_full = {k: _empty_metric_accum() for k in keys}

    rng = random.Random(eval_seed)
    all_ent_pool = list(range(2, num_ent))
    all_rel_pool = list(range(2, num_rel))

    for utype in ("uent", "urel", "uboth"):
        facts = query_splits.get(utype, [])
        if not facts:
            continue

        in_ids_list: List[List[int]] = []
        in_masks_list: List[List[bool]] = []
        m_pos_list: List[int] = []
        meta_list: List[Tuple[bool, bool, int, set]] = []

        for fact in facts:
            L = len(fact)
            is_arity2 = L == 3
            padded = list(fact) + [0] * (max_seq_len - L)
            mask = [True] * L + [False] * (max_seq_len - L)
            for k in range(L):
                is_ent = (k % 2 == 0)
                qkey = tuple(fact[:k]) + (-1,) + tuple(fact[k + 1 :])
                true_set = ques2ans.get(qkey, {fact[k]})
                in_ids_list.append(padded)
                in_masks_list.append(mask)
                m_pos_list.append(k)
                meta_list.append((is_ent, is_arity2, fact[k], true_set))

        total_q = len(meta_list)
        in_ids_t = torch.tensor(in_ids_list, dtype=torch.long)
        in_masks_t = torch.tensor(in_masks_list, dtype=torch.bool)
        m_pos_t = torch.tensor(m_pos_list, dtype=torch.long)

        for start in range(0, total_q, eval_batch_size):
            end = min(start + eval_batch_size, total_q)
            b_ids = in_ids_t[start:end].to(device)
            b_masks = in_masks_t[start:end].to(device)
            b_pos = m_pos_t[start:end].to(device)
            b_meta = meta_list[start:end]

            h_out = model.decode_hidden(b_ids, b_masks, b_pos, ent_emb, rel_emb)

            is_ent_flags = torch.tensor([m[0] for m in b_meta], dtype=torch.bool, device=device)
            ent_scores_np: Optional[np.ndarray] = None
            rel_scores_np: Optional[np.ndarray] = None
            ent_idx_map: Dict[int, int] = {}
            rel_idx_map: Dict[int, int] = {}

            if is_ent_flags.any():
                ent_local = torch.nonzero(is_ent_flags, as_tuple=True)[0]
                ent_scores_np = torch.mm(h_out[ent_local], ent_emb_T).cpu().numpy()
                for row_i, orig_i in enumerate(ent_local.tolist()):
                    ent_idx_map[orig_i] = row_i

            if (~is_ent_flags).any():
                rel_local = torch.nonzero(~is_ent_flags, as_tuple=True)[0]
                rel_scores_np = torch.mm(h_out[rel_local], rel_emb_T).cpu().numpy()
                for row_i, orig_i in enumerate(rel_local.tolist()):
                    rel_idx_map[orig_i] = row_i

            for local_i, (is_ent, is_arity2, truth, true_set) in enumerate(b_meta):
                if is_ent:
                    assert ent_scores_np is not None
                    row_scores = ent_scores_np[ent_idx_map[local_i]]
                    pool = all_ent_pool
                    role_tag = "entity"
                    u_tag = f"{utype}_ent"
                    a_tag = "arity2_ent" if is_arity2 else "arity3plus_ent"
                else:
                    assert rel_scores_np is not None
                    row_scores = rel_scores_np[rel_idx_map[local_i]]
                    pool = all_rel_pool
                    role_tag = "relation"
                    u_tag = f"{utype}_rel"
                    a_tag = "arity2_rel" if is_arity2 else "arity3plus_rel"

                signs = ("total", role_tag, u_tag, a_tag)

                # (A) Full-vocab filtered ranking
                if compute_full_vocab:
                    filt_scores = row_scores.copy()
                    target_val = filt_scores[truth]
                    filt_scores[0] = -np.inf
                    filt_scores[1] = -np.inf
                    for ans in true_set:
                        filt_scores[ans] = -np.inf
                    filt_scores[truth] = target_val
                    r_full = _mid_rank_1d(filt_scores, truth)
                    r_arr = np.asarray([r_full], dtype=np.float64)
                    for s in signs:
                        _update_accum(acc_full[s], r_arr)

                # (B) MetaNIR 50-candidate evaluation (1 truth + 49 filtered negatives), repeated eval_times
                if num_sample_cand > 0:
                    total_negatives = [c for c in pool if c not in true_set]
                    k_sample = min(num_sample_cand, len(total_negatives))
                    r_50_list: List[float] = []
                    for _ in range(eval_times):
                        eval_cands = rng.sample(total_negatives, k_sample)
                        eval_cands[0] = truth
                        cand_scores = row_scores[eval_cands]
                        r_50_list.append(_mid_rank_1d(cand_scores, 0))
                    r_50_arr = np.asarray(r_50_list, dtype=np.float64)
                    for s in signs:
                        _update_accum(acc_50[s], r_50_arr)

    out: Dict[str, Dict[str, Dict[str, float]]] = {
        "cand50": {k: _finalize_metrics(acc_50[k]) for k in keys},
    }
    if compute_full_vocab:
        out["full_vocab"] = {k: _finalize_metrics(acc_full[k]) for k in keys}
    return out


# =============================================================================
# 8. Training & Experiment Runner per (Variant, Dataset)
# =============================================================================


def format_metrics_line(label: str, m: Dict[str, float]) -> str:
    return (
        f"  {label:<16s} | n={m['count']:<6d} | "
        f"MRR={m['mrr']:6.2f}% | H@1={m['hits1']:6.2f}% | "
        f"H@5={m['hits5']:6.2f}% | H@10={m['hits10']:6.2f}%"
    )


def sample_seen_mask(
    base_ids: torch.Tensor,
    total_size: int,
    mask_rate: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Build boolean seen mask of shape [total_size].
    When mask_rate > 0 during training, randomly hides `mask_rate` of `base_ids`
    so MetaNIR's `init_rel` (`pattern_rel_feat`) and `init_ent` (`rel2ent_feat`)
    actively receive gradients and align unseen representations with learned embeddings.
    """
    mask = torch.zeros(total_size, dtype=torch.bool, device=device)
    if base_ids.numel() == 0:
        return mask
    if mask_rate <= 0.0:
        mask[base_ids] = True
        return mask
    keep = torch.rand(base_ids.numel(), device=device) >= mask_rate
    if not keep.any():
        keep[0] = True
    mask[base_ids[keep]] = True
    return mask


def compute_smoothed_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    active_vocab_mask: torch.Tensor,
    soft_eps: float,
) -> torch.Tensor:
    """
    Label-smoothed cross-entropy restricted to `active_vocab_mask` (training entities/roles).
    Prevents spurious negative pressure on zero-degree unseen test entities during training.
    """
    bsz = logits.shape[0]
    if bsz == 0:
        return logits.new_zeros(())
    num_active = int(active_vocab_mask.sum().item())
    masked_logits = logits.masked_fill(~active_vocab_mask.unsqueeze(0), -1e4)
    if num_active <= 1 or soft_eps <= 0.0:
        return F.cross_entropy(masked_logits, targets, reduction="none")

    smooth_val = soft_eps / float(num_active - 1)
    target_dist = active_vocab_mask.unsqueeze(0).expand(bsz, -1).to(logits.dtype) * smooth_val
    target_dist = target_dist.clone()
    target_dist[torch.arange(bsz, device=logits.device), targets] = 1.0 - soft_eps
    log_probs = F.log_softmax(masked_logits, dim=-1)
    return -(target_dist * log_probs).sum(dim=-1)


def log_pattern_diagnostics(tag: str, pattern_stats: Dict[str, object], active_mode: str) -> None:
    print(f"[{tag}] Role Graph (`pattern_g`) Diagnostics (active pattern_mode='{active_mode}'):")
    for split_key in ("train", "valid_support", "test_support"):
        s = pattern_stats[split_key]
        print(
            f"  {split_key:<13s} | all={s['all_edges']} (mz[0..6]={s['mz_edges']}, mw[7..15]={s['mw_edges']})"
        )
        for m in VALID_PATTERN_MODES:
            ms = s["modes"][m]
            marker = " <-- ACTIVE" if m == active_mode else ""
            if split_key == "train":
                zero_str = (
                    f"roles_0deg={ms['roles_in_facts_zero_indeg']}/{ms['roles_in_facts']} "
                    f"({100.0 * ms['roles_in_facts_zero_indeg_frac']:.2f}%)"
                )
            else:
                zero_str = (
                    f"unseen_sup_0deg={ms['unseen_roles_zero_indeg']}/{ms['unseen_roles_in_facts']} "
                    f"({100.0 * ms['unseen_roles_zero_indeg_frac']:.2f}%)"
                )
                if "unseen_query_roles" in ms:
                    zero_str += (
                        f", unseen_q_0deg={ms['unseen_query_roles_zero_indeg']}/{ms['unseen_query_roles']} "
                        f"({100.0 * ms['unseen_query_roles_zero_indeg_frac']:.2f}%)"
                    )
            rng_str = (
                f"[{ms['etype_min']}..{ms['etype_max']}]"
                if ms["etype_min"] is not None
                else "[empty]"
            )
            print(
                f"    mode={m:<7s} | edges={ms['edges_retained']:<6d} ({100.0 * ms['retained_frac']:5.1f}%) "
                f"| etypes={rng_str:<8s} | {zero_str}{marker}"
            )


def run_single_ablation(
    variant_name: str,
    use_global: bool,
    pattern_mode: str,
    dataset_name: str,
    pkl_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    """Train, validate, checkpoint, and test one controlled ablation variant on one dataset."""
    tag = f"{dataset_name}[{variant_name}]"
    print("=" * 90)
    print(
        f"[{tag}] Loading {pkl_path} | use_global={use_global} | pattern_mode='{pattern_mode}'"
    )

    with open(pkl_path, "rb") as f:
        raw_data = pickle.load(f)

    num_ent = len(raw_data["ent2id"])
    num_rel = len(raw_data["rel2id"])
    train_ent_ids_list = sorted(set(int(x) for x in raw_data["train_ents"]))
    train_rel_ids_list = sorted(set(int(x) for x in raw_data["train_rels"]))
    seen_rel_set = set(train_rel_ids_list)

    train_raw = [list(f[:16]) for f in raw_data["train"]["triples"]]
    valid_sup_raw = [list(f[:16]) for f in raw_data["valid"]["support"]]
    test_sup_raw = [list(f[:16]) for f in raw_data["test"]["support"]]

    valid_query_all_raw = [list(f[:16]) for f in raw_data["valid"]["query"]]
    test_query_all_raw = [list(f[:16]) for f in raw_data["test"]["query"]]

    valid_splits_raw = {
        "uent": [list(f[:16]) for f in raw_data["valid"]["query_uent"]],
        "urel": [list(f[:16]) for f in raw_data["valid"]["query_urel"]],
        "uboth": [list(f[:16]) for f in raw_data["valid"]["query_uboth"]],
    }
    test_splits_raw = {
        "uent": [list(f[:16]) for f in raw_data["test"]["query_uent"]],
        "urel": [list(f[:16]) for f in raw_data["test"]["query_urel"]],
        "uboth": [list(f[:16]) for f in raw_data["test"]["query_uboth"]],
    }

    if args.smoke_test:
        train_raw = train_raw[:256]
        valid_splits_raw = {k: v[:64] for k, v in valid_splits_raw.items()}
        test_splits_raw = {k: v[:64] for k, v in test_splits_raw.items()}

    # Compute exact Role Graph (`pattern_g`) diagnostics across all / mz_only / mw_only
    valid_ind_raw = valid_splits_raw["uent"] + valid_splits_raw["urel"] + valid_splits_raw["uboth"]
    test_ind_raw = test_splits_raw["uent"] + test_splits_raw["urel"] + test_splits_raw["uboth"]
    pattern_stats: Dict[str, object] = {
        "active_pattern_mode": pattern_mode,
        "train": compute_pattern_diagnostics(
            train_raw, num_rel=num_rel, seen_rel_ids=seen_rel_set, ind_query_raw=None, u_redu=args.u_redu
        ),
        "valid_support": compute_pattern_diagnostics(
            valid_sup_raw, num_rel=num_rel, seen_rel_ids=seen_rel_set, ind_query_raw=valid_ind_raw, u_redu=args.u_redu
        ),
        "test_support": compute_pattern_diagnostics(
            test_sup_raw, num_rel=num_rel, seen_rel_ids=seen_rel_set, ind_query_raw=test_ind_raw, u_redu=args.u_redu
        ),
    }
    log_pattern_diagnostics(tag, pattern_stats, active_mode=pattern_mode)

    # Slice fact[1:16] -> [h, r_t, t, q_r1, q_v1, ...] (exact MetaNIR baseline / UniHR format)
    train_sliced = [f[1:16] for f in train_raw]
    valid_sup_sliced = [f[1:16] for f in valid_sup_raw]
    test_sup_sliced = [f[1:16] for f in test_sup_raw]
    valid_query_all_sliced = [f[1:16] for f in valid_query_all_raw]
    test_query_all_sliced = [f[1:16] for f in test_query_all_raw]
    valid_splits_sliced = {k: [f[1:16] for f in v] for k, v in valid_splits_raw.items()}
    test_splits_sliced = {k: [f[1:16] for f in v] for k, v in test_splits_raw.items()}

    max_arity = 8
    max_seq_len = 2 * (max_arity - 2) + 3  # 15

    # Exact MetaNIR filtered ques2ans across support + query (no valid/test leakage!)
    valid_ques2ans = build_ques2ans(valid_sup_sliced + valid_query_all_sliced)
    test_ques2ans = build_ques2ans(test_sup_sliced + test_query_all_sliced)

    # Build pure-PyTorch graph bundles (MetaNIR role/ent graphs + UniHR Global hypergraphs)
    t_g0 = time.perf_counter()
    train_graph = InductiveGraphBundle(
        raw_facts=train_raw,
        sliced_facts=train_sliced,
        num_ent=num_ent,
        num_rel=num_rel,
        u_redu=args.u_redu,
        hyperedge_dropout=args.hyperedge_dropout if use_global else 0.0,
        pattern_mode=pattern_mode,
    ).to(device)
    valid_graph = InductiveGraphBundle(
        raw_facts=valid_sup_raw,
        sliced_facts=valid_sup_sliced,
        num_ent=num_ent,
        num_rel=num_rel,
        u_redu=args.u_redu,
        hyperedge_dropout=0.0,
        pattern_mode=pattern_mode,
    ).to(device)
    test_graph = InductiveGraphBundle(
        raw_facts=test_sup_raw,
        sliced_facts=test_sup_sliced,
        num_ent=num_ent,
        num_rel=num_rel,
        u_redu=args.u_redu,
        hyperedge_dropout=0.0,
        pattern_mode=pattern_mode,
    ).to(device)
    graph_build_sec = time.perf_counter() - t_g0

    # Sanity-assert graph bundle retained edge counts match diagnostics exactly
    assert int(train_graph.pattern_dst.numel()) == int(pattern_stats["train"]["modes"][pattern_mode]["edges_retained"])
    assert int(valid_graph.pattern_dst.numel()) == int(pattern_stats["valid_support"]["modes"][pattern_mode]["edges_retained"])
    assert int(test_graph.pattern_dst.numel()) == int(pattern_stats["test_support"]["modes"][pattern_mode]["edges_retained"])

    # Pre-pack training instances into contiguous tensors
    tr_ids, tr_masks, tr_pos, tr_lbl, tr_qtype = build_masked_tensors(train_sliced, max_seq_len)
    num_train_inst = tr_ids.shape[0]

    train_ent_ids = torch.tensor(train_ent_ids_list, dtype=torch.long, device=device)
    train_rel_ids = torch.tensor(train_rel_ids_list, dtype=torch.long, device=device)

    full_seen_ent_mask = torch.zeros(num_ent, dtype=torch.bool, device=device)
    full_seen_ent_mask[train_ent_ids] = True
    full_seen_rel_mask = torch.zeros(num_rel, dtype=torch.bool, device=device)
    full_seen_rel_mask[train_rel_ids] = True

    if args.smoke_test:
        active_tr_e = sorted({e for f in train_sliced for e in f[0::2]})
        active_tr_r = sorted({r for f in train_sliced for r in f[1::2]})
        train_vocab_ent_mask = torch.zeros(num_ent, dtype=torch.bool, device=device)
        train_vocab_ent_mask[torch.tensor(active_tr_e, dtype=torch.long, device=device)] = True
        train_vocab_rel_mask = torch.zeros(num_rel, dtype=torch.bool, device=device)
        train_vocab_rel_mask[torch.tensor(active_tr_r, dtype=torch.long, device=device)] = True
    else:
        train_vocab_ent_mask = full_seen_ent_mask
        train_vocab_rel_mask = full_seen_rel_mask

    # Instantiate model (identical hyperparameters to Mục 1 dm-table2-unihr-inductive)
    set_seed(args.seed)
    hidden_dim = args.hidden_dim
    local_layers = args.local_layers
    epochs = 2 if args.smoke_test else args.epochs
    lr = args.lr
    init_mask_rate = args.init_mask_rate
    ent_soft = args.entity_soft
    rel_soft = args.relation_soft
    batch_size = min(args.batch_size, 256) if args.smoke_test else args.batch_size

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = InductiveNaryModel(
        num_ent=num_ent,
        num_rel=num_rel,
        hidden_dim=hidden_dim,
        max_arity=max_arity,
        global_layers=args.global_layers,
        global_heads=args.global_heads,
        global_dropout=args.global_dropout,
        global_activation=args.global_activation,
        local_layers=local_layers,
        local_heads=args.local_heads,
        local_dropout=args.local_dropout,
        decoder_activation=args.decoder_activation,
        use_global=use_global,
        use_edge=args.use_edge,
        use_node=args.use_node,
    ).to(device)

    param_counts = model.param_breakdown()
    steps_per_epoch = max(1, math.ceil(num_train_inst / batch_size))
    total_steps = max(5, epochs * steps_per_epoch + 1)
    pct_start = min(0.4, max(args.warmup_proportion, 2.5 / float(total_steps)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy="linear",
        cycle_momentum=False,
    )

    test_ind_facts = test_splits_sliced["uent"] + test_splits_sliced["urel"] + test_splits_sliced["uboth"]
    ds_stats = {
        "num_ent": num_ent,
        "num_rel": num_rel,
        "train_ents": len(train_ent_ids_list),
        "train_rels": len(train_rel_ids_list),
        "train_facts": len(train_sliced),
        "train_instances": num_train_inst,
        "valid_support": len(valid_sup_sliced),
        "valid_query_inductive": sum(len(v) for v in valid_splits_sliced.values()),
        "test_support": len(test_sup_sliced),
        "test_query_inductive": len(test_ind_facts),
        "test_query_uent": len(test_splits_sliced["uent"]),
        "test_query_urel": len(test_splits_sliced["urel"]),
        "test_query_uboth": len(test_splits_sliced["uboth"]),
        "test_arity2": sum(1 for f in test_ind_facts if len(f) == 3),
        "test_arity3plus": sum(1 for f in test_ind_facts if len(f) > 3),
        "graph_build_sec": round(graph_build_sec, 3),
    }

    print(
        f"[{tag}] Stats: |E|={num_ent} (seen {len(train_ent_ids_list)}), "
        f"|R|={num_rel} (seen {len(train_rel_ids_list)}), "
        f"train={len(train_sliced)} ({num_train_inst} inst), "
        f"test_sup={len(test_sup_sliced)}, test_ind={len(test_ind_facts)} "
        f"(uent={ds_stats['test_query_uent']}, urel={ds_stats['test_query_urel']}, uboth={ds_stats['test_query_uboth']})"
    )
    print(
        f"[{tag}] Params: total={param_counts['total']:,} "
        f"(init={param_counts['feature_init']:,}, global={param_counts['global_encoder']:,}, "
        f"decoder={param_counts['decoder']:,}) | graph_build={graph_build_sec:.2f}s"
    )

    ckpt_dir = Path(args.output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    safe_ds = dataset_name.replace("/", "_")
    best_ckpt_path = ckpt_dir / f"{safe_ds}_{variant_name}_best.pt"

    best_valid_mrr = -1.0
    best_epoch = 0
    bad_evals = 0
    eval_every = 1 if args.smoke_test else args.eval_every

    epoch_times: List[float] = []
    t_train_start = time.perf_counter()
    step_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t_ep0 = time.perf_counter()
        perm = torch.randperm(num_train_inst)
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, num_train_inst, batch_size):
            idx = perm[start : start + batch_size]
            b_ids = tr_ids[idx].to(device)
            b_masks = tr_masks[idx].to(device)
            b_pos = tr_pos[idx].to(device)
            b_lbl = tr_lbl[idx].to(device)
            b_qt = tr_qtype[idx].to(device)

            # Random seen-masking during training so MetaNIR's +init module is jointly trained
            step_seen_e = sample_seen_mask(train_ent_ids, num_ent, init_mask_rate, device)
            step_seen_r = sample_seen_mask(train_rel_ids, num_rel, init_mask_rate, device)

            ent_emb, rel_emb = model.encode_graph(train_graph, step_seen_e, step_seen_r)
            h_out = model.decode_hidden(b_ids, b_masks, b_pos, ent_emb, rel_emb)

            ent_sel = b_qt == 1
            rel_sel = b_qt == -1

            losses: List[torch.Tensor] = []
            if ent_sel.any():
                ent_logits = torch.mm(h_out[ent_sel], ent_emb.transpose(0, 1))
                losses.append(
                    compute_smoothed_ce_loss(ent_logits, b_lbl[ent_sel], train_vocab_ent_mask, ent_soft)
                )
            if rel_sel.any():
                rel_logits = torch.mm(h_out[rel_sel], rel_emb.transpose(0, 1))
                losses.append(
                    compute_smoothed_ce_loss(rel_logits, b_lbl[rel_sel], train_vocab_rel_mask, rel_soft)
                )
            loss = torch.cat(losses, dim=0).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()

            ep_loss += float(loss.item())
            n_batches += 1

        ep_sec = time.perf_counter() - t_ep0
        epoch_times.append(ep_sec)
        avg_loss = ep_loss / max(1, n_batches)

        if epoch == 1 or epoch % eval_every == 0 or epoch == epochs:
            val_res = evaluate_split(
                model=model,
                support_graph=valid_graph,
                seen_ent_mask=full_seen_ent_mask,
                seen_rel_mask=full_seen_rel_mask,
                query_splits=valid_splits_sliced,
                ques2ans=valid_ques2ans,
                num_ent=num_ent,
                num_rel=num_rel,
                max_seq_len=max_seq_len,
                device=device,
                eval_batch_size=args.eval_batch_size,
                num_sample_cand=args.num_sample_cand,
                eval_times=1,
                compute_full_vocab=False,
                eval_seed=args.seed + 1000,
            )["cand50"]

            val_tot_mrr = val_res["total"]["mrr"]
            val_ent_mrr = val_res["entity"]["mrr"]
            val_rel_mrr = val_res["relation"]["mrr"]

            improved = val_tot_mrr > best_valid_mrr
            if improved:
                best_valid_mrr = val_tot_mrr
                best_epoch = epoch
                bad_evals = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "variant": variant_name,
                        "use_global": use_global,
                        "pattern_mode": pattern_mode,
                        "dataset": dataset_name,
                        "best_valid_mrr": best_valid_mrr,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                bad_evals += 1

            mark = " *BEST*" if improved else ""
            print(
                f"[{tag}] Ep {epoch:3d}/{epochs} | loss={avg_loss:.4f} | {ep_sec:.2f}s | "
                f"Valid(50c) Tot={val_tot_mrr:5.2f}% Ent={val_ent_mrr:5.2f}% Rel={val_rel_mrr:5.2f}% "
                f"(best={best_valid_mrr:5.2f}% @ep{best_epoch}){mark}"
            )

            if bad_evals >= args.patience and not args.smoke_test:
                print(f"[{tag}] Early stopping at epoch {epoch} (patience={args.patience})")
                break

    total_train_sec = time.perf_counter() - t_train_start
    sec_per_epoch = float(np.mean(epoch_times)) if epoch_times else 0.0

    # Reload best valid checkpoint for final Test evaluation
    if best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    test_eval_times = 2 if args.smoke_test else args.eval_times
    t_eval0 = time.perf_counter()
    test_results = evaluate_split(
        model=model,
        support_graph=test_graph,
        seen_ent_mask=full_seen_ent_mask,
        seen_rel_mask=full_seen_rel_mask,
        query_splits=test_splits_sliced,
        ques2ans=test_ques2ans,
        num_ent=num_ent,
        num_rel=num_rel,
        max_seq_len=max_seq_len,
        device=device,
        eval_batch_size=args.eval_batch_size,
        num_sample_cand=args.num_sample_cand,
        eval_times=test_eval_times,
        compute_full_vocab=True,
        eval_seed=args.seed + 2025,
    )
    eval_sec = time.perf_counter() - t_eval0

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 4)
        if device.type == "cuda"
        else 0.0
    )

    print(f"\n[{tag}] FINAL TEST RESULTS (best_ep={best_epoch}, eval_times={test_eval_times}, eval={eval_sec:.2f}s):")
    print("  --- 50-Candidate Filtered Ranking (MetaNIR Table 2 & 3 Protocol) ---")
    for k in (
        "total",
        "entity",
        "relation",
        "uent_ent",
        "urel_ent",
        "uboth_ent",
        "uent_rel",
        "urel_rel",
        "uboth_rel",
        "arity2_ent",
        "arity3plus_ent",
        "arity2_rel",
        "arity3plus_rel",
    ):
        print(format_metrics_line(k, test_results["cand50"][k]))

    print("  --- Full-Vocabulary Filtered Ranking (Same Best Checkpoint) ---")
    for k in ("total", "entity", "relation", "uent_ent", "urel_ent", "uboth_ent", "arity2_ent", "arity3plus_ent"):
        print(format_metrics_line(k, test_results["full_vocab"][k]))

    return {
        "variant": variant_name,
        "dataset": dataset_name,
        "use_global": use_global,
        "pattern_mode": pattern_mode,
        "pkl_path": str(pkl_path),
        "dataset_stats": ds_stats,
        "pattern_stats": pattern_stats,
        "hyperparams": {
            "hidden_dim": hidden_dim,
            "global_layers": args.global_layers if use_global else 0,
            "global_heads": args.global_heads if use_global else 0,
            "local_layers": local_layers,
            "local_heads": args.local_heads,
            "use_global": use_global,
            "pattern_mode": pattern_mode,
            "use_edge": args.use_edge,
            "use_node": args.use_node,
            "lr": lr,
            "weight_decay": args.weight_decay,
            "batch_size": batch_size,
            "epochs_configured": epochs,
            "epochs_ran": len(epoch_times),
            "eval_every": eval_every,
            "patience": args.patience,
            "init_mask_rate": init_mask_rate,
            "entity_soft": ent_soft,
            "relation_soft": rel_soft,
            "hyperedge_dropout": args.hyperedge_dropout if use_global else 0.0,
            "num_sample_cand": args.num_sample_cand,
            "eval_times": test_eval_times,
            "u_redu": args.u_redu,
            "seed": args.seed,
        },
        "efficiency": {
            "params": param_counts,
            "sec_per_epoch": round(sec_per_epoch, 4),
            "total_train_sec": round(total_train_sec, 2),
            "test_eval_sec": round(eval_sec, 2),
            "peak_vram_gb": peak_vram_gb,
        },
        "best_epoch": best_epoch,
        "best_valid_total_mrr_50cand": best_valid_mrr,
        "best_checkpoint": str(best_ckpt_path),
        "test_50cand": test_results["cand50"],
        "test_full_vocab": test_results["full_vocab"],
    }


# =============================================================================
# 9. CLI Entrypoint
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Part 2B: Pure-PyTorch Inductive Local vs Global Ablation for UniHR (+ MetaNIR init)"
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=["unihr_local_only", "unihr_mz_only", "unihr_mw_only"],
        choices=list(PART2B_VARIANTS.keys()),
        help="Controlled ablation variants to run sequentially.",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["JF-Ext", "Wiki-Ext", "WD-Ext"],
        help="Datasets to run sequentially.",
    )
    p.add_argument(
        "--pattern_mode",
        type=str,
        default=None,
        choices=list(VALID_PATTERN_MODES),
        help="Optional CLI override for Role Graph pattern_mode ('all', 'mz_only', 'mw_only'). "
        "When omitted, each variant uses its canonical pattern_mode.",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default="/kaggle/input/datasets/dathoang2006/dm-nary-kg-data/metanir",
        help="Root directory containing MetaNIR dataset folders (with automatic fallbacks).",
    )
    p.add_argument("--data_num", type=str, default="_0", help="Suffix for test_data{data_num}.pkl.")
    p.add_argument(
        "--output_dir",
        type=str,
        default="/kaggle/working/part2b_inductive_lg",
        help="Directory to save JSON results and best checkpoints.",
    )

    # UniHR architecture (exact Mục 1 dm-table2-unihr-inductive defaults)
    p.add_argument("--hidden_dim", type=int, default=200)
    p.add_argument("--global_layers", type=int, default=2)
    p.add_argument("--global_heads", type=int, default=4)
    p.add_argument("--global_dropout", type=float, default=0.1)
    p.add_argument("--global_activation", type=str, default="elu")
    p.add_argument("--local_layers", type=int, default=2)
    p.add_argument("--local_heads", type=int, default=4)
    p.add_argument("--local_dropout", type=float, default=0.1)
    p.add_argument("--decoder_activation", type=str, default="gelu")
    p.add_argument("--no_global", action="store_true", help="Force-disable UniHR Global MP across selected variants.")
    p.add_argument("--no_edge", action="store_true", help="Disable edge-aware attention.")
    p.add_argument("--no_node", action="store_true", help="Disable role-specific node projections.")

    # Optimization & Inductive Init (exact Mục 1 dm-table2-unihr-inductive defaults)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_proportion", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--entity_soft", type=float, default=0.2)
    p.add_argument("--relation_soft", type=float, default=0.1)
    p.add_argument("--hyperedge_dropout", type=float, default=0.1)
    p.add_argument(
        "--init_mask_rate",
        type=float,
        default=0.3,
        help="Fraction of train_ents/train_rels hidden from learned overwrite per training step.",
    )
    p.add_argument("--u_redu", action="store_true", help="Allow duplicate meta-relations in role graph (default False).")
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--num_sample_cand", type=int, default=50)
    p.add_argument("--eval_times", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda:0', or 'cpu'.")
    p.add_argument("--smoke_test", action="store_true", help="Quick 2-epoch run on 256 train facts, eval_times=2.")

    args = p.parse_args()
    args.use_edge = not args.no_edge
    args.use_node = not args.no_node
    return args


def print_summary_table(results: Dict[str, Dict[str, Dict[str, object]]]) -> None:
    print("\n" + "=" * 145)
    print("PART 2B INDUCTIVE LOCAL vs GLOBAL ABLATION SUMMARY (50-Candidate Filtered, MetaNIR Table 2/3 Protocol):")
    header = (
        f"{'Variant':<18s} | {'Dataset':<9s} | {'EntMRR':>6s} | {'RelMRR':>6s} | "
        f"{'uEnt':>6s} | {'uRel':>6s} | {'uBoth':>6s} | {'Ar2':>6s} | {'Ar3+':>6s} | "
        f"{'FullEnt':>7s} | {'#Params':>10s} | {'s/ep':>6s} | {'VRAM':>6s}"
    )
    print(header)
    print("-" * 145)
    for variant, ds_map in results.items():
        for ds, r in ds_map.items():
            c50 = r["test_50cand"]
            fv = r["test_full_vocab"]
            eff = r["efficiency"]
            print(
                f"{variant:<18s} | {ds:<9s} | "
                f"{c50['entity']['mrr']:6.2f} | {c50['relation']['mrr']:6.2f} | "
                f"{c50['uent_ent']['mrr']:6.2f} | {c50['urel_ent']['mrr']:6.2f} | {c50['uboth_ent']['mrr']:6.2f} | "
                f"{c50['arity2_ent']['mrr']:6.2f} | {c50['arity3plus_ent']['mrr']:6.2f} | "
                f"{fv['entity']['mrr']:7.2f} | {eff['params']['total']:10,d} | "
                f"{eff['sec_per_epoch']:6.2f} | {eff['peak_vram_gb']:5.2f}G"
            )
    print("=" * 145)


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "part2b_inductive_lg_results.json"

    print(
        f"Environment: torch={torch.__version__}, numpy={np.__version__}, "
        f"device={device}"
        + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
    )
    print(f"Variants: {args.variants} | Datasets: {args.datasets} | Smoke test: {args.smoke_test}")

    resolved_variants: Dict[str, Dict[str, object]] = {}
    for v in args.variants:
        spec = dict(PART2B_VARIANTS[v])
        if args.no_global:
            spec["use_global"] = False
        if args.pattern_mode is not None:
            spec["pattern_mode"] = args.pattern_mode
        resolved_variants[v] = spec

    payload: Dict[str, object] = {
        "env": {
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "cli_args": vars(args),
        "variants_spec": resolved_variants,
        "results": {},
    }

    for variant_name in args.variants:
        spec = resolved_variants[variant_name]
        use_global = bool(spec["use_global"])
        pattern_mode = str(spec["pattern_mode"])
        payload["results"][variant_name] = {}

        for ds in args.datasets:
            pkl_path = resolve_dataset_pkl(ds, args.data_dir, args.data_num)
            res = run_single_ablation(
                variant_name=variant_name,
                use_global=use_global,
                pattern_mode=pattern_mode,
                dataset_name=ds,
                pkl_path=pkl_path,
                args=args,
                device=device,
            )
            payload["results"][variant_name][ds] = res
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(f"Saved incremental results ({variant_name} / {ds}) -> {out_json}", flush=True)

    print_summary_table(payload["results"])
    print(f"\nAll Part 2B results written to: {out_json}")


if __name__ == "__main__":
    main()
