#!/usr/bin/env python3
"""
Table 2 inductive link prediction with UniHR and MetaNIR feature initialization.

MetaNIR MaskTrainDatasetMarginLoss and BaselineTestDataset slice facts [1:16].
For [r_h, h, r_t, t, q_r1, q_v1, ...], HiDR uses (h, r_t, t) as the
primary triple and (q_ri, q_vi) as qualifier pairs. The masked decoder predicts
every retained entity or role. The initializers use the complete raw facts,
including r_h, as in MetaNIR. Predicting r_h would instead follow the MNKGE
TestDataset convention and change the role-prediction denominator.

Following i_stare in meta_trainer.py, train HiSL on training facts and rebuild
HiDR on the corresponding support facts for validation and test. Query facts
only enter the decoder and the split-local filtered-answer index. We keep the
pickle split assignments and remove support facts that duplicate a query
under the baseline projection. i_gran uses the same feature init and filtered
evaluation. It has no HiSL encoder.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import pickle
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR


# =============================================================================
# 1. Reproducibility & Dataset Discovery
# =============================================================================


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
DATASET_NAMES = ("JF-Ext", "WIKI-Ext", "WD-Ext")
MAX_RAW_LEN = 16


def resolve_dataset_pkl(dataset_name: str, data_dir: str, data_num: str = "_0") -> Path:
    """Recursively discover test_data{data_num}.pkl under data_dir (with Kaggle fallback)."""
    key = dataset_name.strip().lower()
    aliases = DATASET_ALIASES.get(key, (key,))
    target_filename = f"test_data{data_num}.pkl"

    search_roots: List[Path] = []
    for cand in [
        data_dir,
        "/kaggle/input/datasets/dathoang2006/dm-nary-kg-data/metanir",
        "/kaggle/input/dm-nary-kg-data/metanir",
        "/kaggle/input",
        Path(__file__).resolve().parents[2] / "data" / "metanir",
    ]:
        if cand:
            p = Path(cand)
            if p.exists() and p not in search_roots:
                search_roots.append(p)

    for root in search_roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            if target_filename in filenames and any(p.lower() in aliases for p in Path(dirpath).parts):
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


def get_rel_metagraph(
    facts_list: Sequence[Sequence[int]],
    u_redu: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Indexed O(sum_e deg(e)^2) exact equivalent of MetaNIR/Code/subgraph.py:204-322.

    Input: raw facts `[r_h, h, r_t, t, q_r1, q_v1, ...]` (even indices = roles, odd = entities).
    Returns:
      edge_index_rm: np.ndarray of shape [E, 2] (dtype=np.int64), cols = [src_rel, dst_rel]
      edge_type_rm:  np.ndarray of shape [E]    (dtype=np.int64), values in 0..15
    """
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

    role_to_occ = defaultdict(list)
    cur_rels = set()
    for ft, e_first, r_first in zip(fact_tuples, fact_ent_first_ind, fact_rel_first_ind):
        for rel in ft[0::2]:
            cur_rels.add(rel)
        for rel, rel_index in r_first.items():
            role_to_occ[rel].append((ft, e_first, rel_index))

    for rel in cur_rels:
        for ft, e_first, rel_index in role_to_occ[rel]:
            # Intra-fact meta-relations (0..6)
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

            # Cross-fact meta-relations (7..15)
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
    return (
        np.asarray(edge_index_rm, dtype=np.int64),
        np.asarray(edge_type_rm, dtype=np.int64),
    )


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
    ) -> None:
        self.num_ent = num_ent
        self.num_rel = num_rel

        # 1. MetaNIR pattern_g (Role Graph, built on raw facts)
        pat_ei, pat_et = get_rel_metagraph(raw_facts, u_redu=u_redu)
        self.pattern_edges = torch.from_numpy(pat_ei.T.copy())
        self.pattern_etype = torch.from_numpy(pat_et)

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
        self.pattern_edges = self.pattern_edges.to(device)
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
        rel_init = self.init_rel(graph.pattern_edges[1], graph.pattern_etype, seen_rel_mask)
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
        self.fc_src = nn.Linear(in_feats, out_feats * num_heads, bias=True)
        self.fc_dst = nn.Linear(in_feats, out_feats * num_heads, bias=True)
        self.attn = nn.Parameter(torch.empty(1, num_heads, out_feats))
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
# 6. Pure-PyTorch UniHR Local Transformer Decoder (+ GRAN Decoder for Sanity)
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


def build_gran_edge_labels(max_arity: int) -> torch.Tensor:
    """Exact 5-type edge label matrix from MetaNIR/Code/meta_trainer.py:214-222."""
    max_aux = max_arity - 2
    edge_labels: List[List[int]] = []
    edge_labels.append([0, 1, 2] + [3, 0] * max_aux)
    edge_labels.append([1] + [0] * (max_aux * 2 + 2))
    edge_labels.append([2] + [0] * (max_aux * 2 + 2))
    for idx in range(max_aux):
        edge_labels.append([3, 0, 0] + [0, 0] * idx + [0, 4] + [0, 0] * (max_aux - idx - 1))
        edge_labels.append([0, 0, 0] + [0, 0] * idx + [4, 0] + [0, 0] * (max_aux - idx - 1))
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
    """Exact UniHR edge-aware 4-term attention (or 2-term GRAN attention when mode='gran')."""

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dropout_prob: float,
        use_edge: bool,
        use_node: bool,
        max_seq_len: int,
        mode: str = "unihr",
    ) -> None:
        super().__init__()
        assert hidden_dim % heads == 0
        self.dim = hidden_dim // heads
        self.heads = heads
        self.use_edge = use_edge
        self.mode = mode
        self.scale = 1.0 / math.sqrt(self.dim)

        bias = mode != "gran"
        self.query = PrepareForMultiHeadAttention(hidden_dim, heads, bias=bias, use_node=use_node, max_seq_len=max_seq_len)
        self.key = PrepareForMultiHeadAttention(hidden_dim, heads, bias=bias, use_node=use_node, max_seq_len=max_seq_len)
        self.value = PrepareForMultiHeadAttention(hidden_dim, heads, bias=bias, use_node=use_node, max_seq_len=max_seq_len)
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
        # x: [B, L, D], attn_mask: [B, L, L] bool, edge_*: [L, L, D_h]
        shape = x.shape[:-1]
        q = self.query(x)  # [B, L, H, D_h]
        k = self.key(x)
        v = self.value(x)

        if self.use_edge and edge_key is not None and edge_value is not None:
            if self.mode == "gran":
                # 2-term GRAN attention (MetaNIR/Code/meta_trainer.py:2514)
                scores = torch.einsum("bqhd,bkhd->bhqk", q, k) + torch.einsum("bqhd,qkd->bhqk", q, edge_key)
            else:
                # 4-term UniHR attention (UniHR/src/transformer.py:291)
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
        mode: str = "unihr",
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
            mode=mode,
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
    Unified Pure-PyTorch Inductive N-ary Model supporting:
      - mode="unihr": MetaNIRFeatureInit + PureUniHRGlobal (GATv2 + CompGCN + HiDR) + UniHR Masked Transformer
      - mode="gran":  MetaNIRFeatureInit + GRAN 2-term Edge-Aware Masked Transformer (sanity baseline)
    All parameters live inside this nn.Module so AdamW optimizes 100% of trainable weights
    (fixing MetaNIR/Code/meta_trainer.py:238's missing-scorer optimizer bug).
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
        mode: str = "unihr",
    ) -> None:
        super().__init__()
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.hidden_dim = hidden_dim
        self.max_arity = max_arity
        self.max_seq_len = 2 * (max_arity - 2) + 3
        self.mode = mode
        self.use_edge = use_edge

        # 1. MetaNIR Feature Representation Module (+ init)
        self.feature_init = MetaNIRFeatureInit(num_ent=num_ent, num_rel=num_rel, dim=hidden_dim)

        # 2. UniHR Global MP (disabled for GRAN sanity baseline)
        if mode == "unihr":
            self.global_encoder: Optional[PureUniHRGlobal] = PureUniHRGlobal(
                num_ent=num_ent,
                num_rel=num_rel,
                dim=hidden_dim,
                num_layers=global_layers,
                heads=global_heads,
                dropout=global_dropout,
                activation=global_activation,
                use_global=use_global,
            ) if use_global else None
            edge_mat = build_unihr_edge_labels(max_arity)
            num_edge_types = 14
            decoder_use_node = use_node
            ffn_mult = 2
        elif mode == "gran":
            self.global_encoder = None
            edge_mat = build_gran_edge_labels(max_arity)
            num_edge_types = 5
            decoder_use_node = False
            ffn_mult = 1  # MetaNIR's FeedForward_gran uses hid_dim = dim
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.register_buffer("edge_labels", edge_mat)

        # 3. Masked Local Transformer Decoder
        self.mask_emb = nn.Parameter(torch.empty(1, hidden_dim))
        nn.init.normal_(self.mask_emb, mean=0.0, std=0.02)
        if mode == "unihr":
            self.ent_bias = nn.Parameter(torch.zeros(num_ent))
            self.rel_bias = nn.Parameter(torch.zeros(num_rel))
        else:
            self.register_parameter("ent_bias", None)
            self.register_parameter("rel_bias", None)

        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_dropout = nn.Dropout(p=local_dropout)

        head_dim = hidden_dim // local_heads
        self.edge_key_embedding = nn.Embedding(num_edge_types, head_dim, padding_idx=0)
        self.edge_value_embedding = nn.Embedding(num_edge_types, head_dim, padding_idx=0)
        if mode == "unihr":
            self.edge_query_embedding: Optional[nn.Embedding] = nn.Embedding(num_edge_types, head_dim, padding_idx=0)
        else:
            self.edge_query_embedding = None

        self.layers = nn.ModuleList(
            [
                UniHRTransformerLayer(
                    hidden_dim=hidden_dim,
                    heads=local_heads,
                    dropout_prob=local_dropout,
                    activation="elu" if mode == "gran" else decoder_activation,
                    use_edge=use_edge,
                    use_node=decoder_use_node,
                    max_seq_len=self.max_seq_len,
                    ffn_mult=ffn_mult,
                    mode=mode,
                )
                for _ in range(local_layers)
            ]
        )

        self.output_linear = nn.Linear(hidden_dim, hidden_dim)
        self.output_act = nn.GELU()
        self.output_norm = nn.LayerNorm(hidden_dim)

        self._init_decoder_params()

    def _init_decoder_params(self) -> None:
        if self.mode == "gran":
            nn.init.xavier_uniform_(self.mask_emb, gain=nn.init.calculate_gain("relu"))
            return
        for name, param in self.named_parameters():
            if name.startswith("feature_init.") or name.startswith("global_encoder."):
                continue
            if "norm" in name:
                continue
            elif "bias" in name:
                nn.init.zeros_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=0.02)

    def encode_graph(
        self,
        graph: InductiveGraphBundle,
        seen_ent_mask: torch.Tensor,
        seen_rel_mask: torch.Tensor,
        support_mp: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ent_emb, rel_emb = self.feature_init(graph, seen_ent_mask, seen_rel_mask)
        if self.global_encoder is not None and support_mp:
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

        x = x.masked_fill(~input_mask.unsqueeze(-1), 0.0)
        pos_arange = torch.arange(seq_len, device=x.device).unsqueeze(0)
        is_masked = pos_arange == mask_pos.unsqueeze(1)
        # MetaNIR's GRAN replaces the selected token after input norm/dropout.
        if self.mode == "unihr":
            x = torch.where(is_masked.unsqueeze(-1), self.mask_emb, x)
        x = self.input_dropout(self.input_norm(x))
        if self.mode == "gran":
            x = torch.where(is_masked.unsqueeze(-1), self.mask_emb, x)

        attn_mask = input_mask.unsqueeze(2) & input_mask.unsqueeze(1)  # [B, L, L]
        el = self.edge_labels[:seq_len, :seq_len]
        edge_key = self.edge_key_embedding(el)
        edge_value = self.edge_value_embedding(el)
        edge_query = self.edge_query_embedding(el) if self.edge_query_embedding is not None else None

        for layer in self.layers:
            x = layer(x, attn_mask, edge_key, edge_value, edge_query)

        h = x[torch.arange(bsz, device=x.device), mask_pos]
        h = self.output_norm(self.output_act(self.output_linear(h)))
        return h

    def score(
        self,
        hidden: torch.Tensor,
        embeddings: torch.Tensor,
        predict_entity: bool,
        candidate_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bias = self.ent_bias if predict_entity else self.rel_bias
        if candidate_ids is not None:
            embeddings = embeddings[candidate_ids]
            if bias is not None:
                bias = bias[candidate_ids]
        scores = hidden @ embeddings.T
        # UniHR output bias is learned only for seen training candidates.
        return scores if bias is None else scores + bias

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


def sample_candidate_ids(
    vocab_size: int, positives: set[int], truth: int, count: int, rng: random.Random
) -> List[int]:
    """Sample from the ordered complement of positives without scanning the vocabulary."""
    excluded = sorted(positives | {truth})
    available = vocab_size - len(excluded)
    if available < count - 1:
        raise ValueError(f"Cannot draw {count - 1} filtered negatives from {available} IDs")
    # An excluded ID x at index i shifts indices in the compressed pool starting at x-i.
    offsets = [idx - i for i, idx in enumerate(excluded)]
    sample = rng.sample(range(available), min(count, available))
    # Match MetaNIR: draw count negatives and replace slot 0 with the truth.
    negatives = sample[1:] if len(sample) == count else sample
    return [truth, *(i + bisect_right(offsets, i) for i in negatives)]


def rank_truth(scores: torch.Tensor, truth_index: torch.Tensor) -> torch.Tensor:
    # MetaNIR uses two argsorts, including for tied logits.
    order = scores.argsort(dim=-1, descending=True)
    ranks = order.argsort(dim=-1).gather(-1, truth_index)
    return ranks.squeeze(-1) + 1


@torch.no_grad()
def evaluate_split(
    model: InductiveNaryModel,
    support_graph: InductiveGraphBundle,
    seen_ent_mask: torch.Tensor,
    seen_rel_mask: torch.Tensor,
    query_splits: Dict[str, List[List[int]]],
    ques2ans: Dict[Tuple[int, ...], set],
    max_seq_len: int,
    device: torch.device,
    eval_batch_size: int = 512,
    num_sample_cand: int = 50,
    eval_times: int = 5,
    compute_full_vocab: bool = True,
    eval_seed: int = 12345,
    support_mp: bool = True,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Score each masked slot once, then rank the same logits across candidate draws."""
    model.eval()
    ent_emb, rel_emb = model.encode_graph(
        support_graph, seen_ent_mask, seen_rel_mask, support_mp=support_mp
    )
    keys = ["total", "entity", "relation"]
    for group in ("uent", "urel", "uboth", "arity2", "arity3plus"):
        keys.extend((f"{group}_ent", f"{group}_rel"))
    acc_sampled = {key: _empty_metric_accum() for key in keys}
    acc_full = {key: _empty_metric_accum() for key in keys}
    rng = random.Random(eval_seed)

    for utype in ("urel", "uent", "uboth"):
        facts = query_splits.get(utype, [])
        if not facts:
            continue
        ids, masks, positions, labels, types = build_masked_tensors(facts, max_seq_len)
        positives = [
            ques2ans[tuple(fact[:pos]) + (-1,) + tuple(fact[pos + 1 :])]
            for fact in facts
            for pos in range(len(fact))
        ]
        binary = masks.sum(dim=1) == 3

        for is_ent, emb, label, kind in (
            (True, ent_emb, "entity", "ent"),
            (False, rel_emb, "relation", "rel"),
        ):
            rows = (types == (1 if is_ent else -1)).nonzero(as_tuple=True)[0]
            vocab_size = emb.size(0)
            for batch in rows.split(eval_batch_size):
                if not batch.numel():
                    continue
                answers = [positives[i] for i in batch.tolist()]
                target_ids = labels[batch].tolist()
                hidden = model.decode_hidden(
                    ids[batch].to(device), masks[batch].to(device), positions[batch].to(device),
                    ent_emb, rel_emb,
                )
                logits = model.score(hidden, emb, is_ent)
                # Match sampled MetaNIR ranking over its entire ID table, including IDs 0/1.
                sampled = torch.tensor(
                    [
                        [
                            sample_candidate_ids(vocab_size, true_set, truth, num_sample_cand, rng)
                            for _ in range(eval_times)
                        ]
                        for true_set, truth in zip(answers, target_ids)
                    ],
                    dtype=torch.long,
                    device=device,
                )
                sampled_scores = logits.gather(1, sampled.flatten(1)).reshape_as(sampled)
                first = torch.zeros((*sampled.shape[:-1], 1), dtype=torch.long, device=device)
                sampled_ranks = rank_truth(sampled_scores, first).cpu().numpy()

                groups = ("total", label, f"{utype}_{kind}")
                is_binary = binary[batch].numpy()
                for key in groups:
                    _update_accum(acc_sampled[key], sampled_ranks)
                _update_accum(acc_sampled[f"arity2_{kind}"], sampled_ranks[is_binary])
                _update_accum(acc_sampled[f"arity3plus_{kind}"], sampled_ranks[~is_binary])

                if compute_full_vocab:
                    # Full-vocabulary statistics only rank real entity/role IDs (2 and up).
                    exclude = [
                        (row, ans)
                        for row, (true_set, truth) in enumerate(zip(answers, target_ids))
                        for ans in true_set
                        if ans != truth
                    ]
                    if exclude:
                        filter_rows, filter_ids = torch.tensor(exclude, device=device).T
                        logits[filter_rows, filter_ids] = -float("inf")
                    truth_index = labels[batch].to(device).unsqueeze(1) - 2
                    full_ranks = rank_truth(logits[:, 2:], truth_index).cpu().numpy()
                    for key in groups:
                        _update_accum(acc_full[key], full_ranks)
                    _update_accum(acc_full[f"arity2_{kind}"], full_ranks[is_binary])
                    _update_accum(acc_full[f"arity3plus_{kind}"], full_ranks[~is_binary])

    result = {"cand50": {key: _finalize_metrics(acc) for key, acc in acc_sampled.items()}}
    if compute_full_vocab:
        result["full_vocab"] = {key: _finalize_metrics(acc) for key, acc in acc_full.items()}
    return result


# =============================================================================
# 8. Training & Experiment Runner per Dataset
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
    logits: torch.Tensor, targets: torch.Tensor, soft_eps: float, gran: bool
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    truth = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    vocab_size = logits.size(1)
    if gran:
        # MaskTrainDatasetMarginLoss sets negatives to 0.8 / N and overwrites truth with 0.2.
        return -(1.0 - soft_eps) * truth - (soft_eps / vocab_size) * (log_probs.sum(1) - truth)
    if vocab_size == 1:
        return -truth
    return -(1.0 - soft_eps) * truth - (soft_eps / (vocab_size - 1)) * (log_probs.sum(1) - truth)


def validate_facts(
    facts: Sequence[Sequence[int]], num_ent: int, num_rel: int, split: str
) -> None:
    for i, fact in enumerate(facts):
        if len(fact) < 4 or len(fact) % 2:
            raise ValueError(f"{split} fact {i} must have at least two role-entity pairs: {fact}")
        if any(not 2 <= ent < num_ent for ent in fact[1::2]):
            raise ValueError(f"{split} fact {i} contains an invalid entity ID: {fact}")
        if any(not 2 <= role < num_rel for role in fact[0::2]):
            raise ValueError(f"{split} fact {i} contains an invalid role ID: {fact}")


def run_single_experiment(
    dataset_name: str,
    pkl_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    mode: str = "unihr",
) -> Dict[str, object]:
    """Train, validate, checkpoint, and test one model (`unihr` or `gran`) on one dataset."""
    is_gran = mode == "gran"
    tag = f"{dataset_name}[{mode.upper()}+init]"
    print("=" * 80)
    print(f"[{tag}] Loading {pkl_path}")

    with open(pkl_path, "rb") as f:
        raw_data = pickle.load(f)

    num_ent = len(raw_data["ent2id"])
    num_rel = len(raw_data["rel2id"])
    train_ent_ids_list = sorted(set(int(x) for x in raw_data["train_ents"]))
    train_rel_ids_list = sorted(set(int(x) for x in raw_data["train_rels"]))

    for vocab in ("ent2id", "rel2id"):
        ids = raw_data[vocab]
        if ids.get("PAD") != 0 or ids.get("MASK") != 1 or set(ids.values()) != set(range(len(ids))):
            raise ValueError(f"{vocab} must contain contiguous IDs, with PAD=0 and MASK=1")
    if any(not 2 <= i < num_ent for i in train_ent_ids_list):
        raise ValueError("train_ents contains a reserved or out-of-range entity ID")
    if any(not 2 <= i < num_rel for i in train_rel_ids_list):
        raise ValueError("train_rels contains a reserved or out-of-range role ID")

    train_raw = [list(f) for f in raw_data["train"]["triples"]]
    validate_facts(train_raw, num_ent, num_rel, "train")
    if not train_raw:
        raise ValueError("Training split is empty")
    if any(i not in set(train_ent_ids_list) for i in {e for fact in train_raw for e in fact[1::2]}):
        raise ValueError("Training facts contain entity IDs missing from train_ents")
    if any(i not in set(train_rel_ids_list) for i in {r for fact in train_raw for r in fact[0::2]}):
        raise ValueError("Training facts contain role IDs missing from train_rels")
    if args.smoke_test:
        train_raw = train_raw[:256]

    max_arity = MAX_RAW_LEN // 2
    max_seq_len = MAX_RAW_LEN - 1
    train_sliced = [f[1:MAX_RAW_LEN] for f in train_raw]
    train_facts = {tuple(f) for f in train_sliced}
    evaluation_data = {}
    for split in ("valid", "test"):
        snapshot = raw_data[split]
        for name in ("support", "query", "query_uent", "query_urel", "query_uboth"):
            validate_facts(snapshot[name], num_ent, num_rel, f"{split}.{name}")
        support = snapshot["support"]
        sliced_support = [list(f[1:MAX_RAW_LEN]) for f in support]
        sliced_query = [list(f[1:MAX_RAW_LEN]) for f in snapshot["query"]]
        slices = {
            group: [list(f[1:MAX_RAW_LEN]) for f in snapshot[f"query_{group}"]]
            for group in ("uent", "urel", "uboth")
        }
        query_facts = {tuple(f) for f in sliced_query}
        scored_facts = {tuple(f) for facts in slices.values() for f in facts}
        if not scored_facts or not scored_facts <= query_facts:
            raise ValueError(f"Invalid or empty query groups in {split}")
        if scored_facts & train_facts:
            raise ValueError(f"{split} contains scored queries indistinguishable from training facts")
        # Keep the official filtered-answer pool while withholding duplicate query facts from MP.
        clean_support = [list(f) for f, view in zip(support, sliced_support) if tuple(view) not in query_facts]
        removed = len(support) - len(clean_support)
        if removed:
            print(f"[{tag}] {split}: removed {removed} support facts matching query facts")
        if args.smoke_test:
            slices = {group: facts[:64] for group, facts in slices.items()}
        evaluation_data[split] = (
            clean_support, slices, build_ques2ans(sliced_support + sliced_query), removed
        )

    valid_sup_raw, valid_splits_sliced, valid_ques2ans, valid_overlap = evaluation_data["valid"]
    test_sup_raw, test_splits_sliced, test_ques2ans, test_overlap = evaluation_data["test"]
    valid_sup_sliced = [f[1:MAX_RAW_LEN] for f in valid_sup_raw]
    test_sup_sliced = [f[1:MAX_RAW_LEN] for f in test_sup_raw]

    # Build pure-PyTorch graph bundles (MetaNIR role/ent graphs + UniHR Global hypergraphs)
    t_g0 = time.perf_counter()
    train_graph = InductiveGraphBundle(
        raw_facts=train_raw,
        sliced_facts=train_sliced,
        num_ent=num_ent,
        num_rel=num_rel,
        u_redu=args.u_redu,
        hyperedge_dropout=0.0 if is_gran else args.hyperedge_dropout,
    ).to(device)
    valid_graph = InductiveGraphBundle(
        raw_facts=valid_sup_raw,
        sliced_facts=valid_sup_sliced,
        num_ent=num_ent,
        num_rel=num_rel,
        u_redu=args.u_redu,
        hyperedge_dropout=0.0,
    ).to(device)
    test_graph = InductiveGraphBundle(
        raw_facts=test_sup_raw,
        sliced_facts=test_sup_sliced,
        num_ent=num_ent,
        num_rel=num_rel,
        u_redu=args.u_redu,
        hyperedge_dropout=0.0,
    ).to(device)
    graph_build_sec = time.perf_counter() - t_g0

    # Pre-pack training instances into contiguous tensors
    tr_ids, tr_masks, tr_pos, tr_lbl, tr_qtype = build_masked_tensors(train_sliced, max_seq_len)
    num_train_inst = tr_ids.shape[0]

    train_ent_ids = torch.tensor(train_ent_ids_list, dtype=torch.long, device=device)
    train_rel_ids = torch.tensor(train_rel_ids_list, dtype=torch.long, device=device)

    full_seen_ent_mask = torch.zeros(num_ent, dtype=torch.bool, device=device)
    full_seen_ent_mask[train_ent_ids] = True
    full_seen_rel_mask = torch.zeros(num_rel, dtype=torch.bool, device=device)
    full_seen_rel_mask[train_rel_ids] = True

    if is_gran:
        # MetaNIR trains GRAN against its whole ID table, with all seen rows overwritten.
        train_e_candidates = torch.arange(num_ent, device=device)
        train_r_candidates = torch.arange(num_rel, device=device)
    else:
        train_e_candidates = torch.tensor(
            sorted({e for f in train_sliced for e in f[0::2]}), dtype=torch.long, device=device
        )
        train_r_candidates = torch.tensor(
            sorted({r for f in train_sliced for r in f[1::2]}), dtype=torch.long, device=device
        )
    target_e = torch.full((num_ent,), -1, dtype=torch.long, device=device)
    target_r = torch.full((num_rel,), -1, dtype=torch.long, device=device)
    target_e[train_e_candidates] = torch.arange(train_e_candidates.numel(), device=device)
    target_r[train_r_candidates] = torch.arange(train_r_candidates.numel(), device=device)

    # Instantiate model
    set_seed(args.seed)
    hidden_dim = args.gran_dim if is_gran else args.hidden_dim
    local_layers = args.gran_layers if is_gran else args.local_layers
    epochs = args.gran_epochs if is_gran else args.epochs
    lr = args.gran_lr if is_gran else args.lr
    init_mask_rate = args.gran_init_mask_rate if is_gran else args.init_mask_rate
    ent_soft = 0.8 if is_gran else args.entity_soft
    rel_soft = 0.8 if is_gran else args.relation_soft
    batch_size = args.batch_size
    if args.smoke_test:
        epochs = 2
        batch_size = min(batch_size, 256)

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
        use_global=False if is_gran else args.use_global,
        use_edge=args.use_edge,
        use_node=False if is_gran else args.use_node,
        mode=mode,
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
    best_ckpt_path = ckpt_dir / f"{safe_ds}_{mode}_best.pt"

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
                        "mode": mode,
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
    for k in ("total", "entity", "relation", "uent_ent", "uboth_ent", "arity2_ent", "arity3plus_ent"):
        print(format_metrics_line(k, test_results["full_vocab"][k]))

    return {
        "dataset": dataset_name,
        "mode": mode,
        "pkl_path": str(pkl_path),
        "dataset_stats": ds_stats,
        "hyperparams": {
            "hidden_dim": hidden_dim,
            "global_layers": 0 if is_gran else args.global_layers,
            "global_heads": 0 if is_gran else args.global_heads,
            "local_layers": local_layers,
            "local_heads": args.local_heads,
            "use_global": False if is_gran else args.use_global,
            "use_edge": args.use_edge,
            "use_node": False if is_gran else args.use_node,
            "lr": lr,
            "batch_size": batch_size,
            "epochs_configured": epochs,
            "epochs_ran": len(epoch_times),
            "init_mask_rate": init_mask_rate,
            "entity_soft": ent_soft,
            "relation_soft": rel_soft,
            "hyperedge_dropout": 0.0 if is_gran else args.hyperedge_dropout,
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
        description="Pure-PyTorch UniHR (+ MetaNIR init) Inductive N-ary KG Experiment (Table 2)"
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["JF-Ext", "Wiki-Ext", "WD-Ext"],
        help="Datasets to run sequentially (supports Wiki-Ext / WIKI-Ext).",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default="/kaggle/input/dm-nary-kg-data/metanir",
        help="Root directory containing MetaNIR dataset folders (falls back to /kaggle/input/dm-nary-kg-data).",
    )
    p.add_argument("--data_num", type=str, default="_0", help="Suffix for test_data{data_num}.pkl.")
    p.add_argument(
        "--output_dir",
        type=str,
        default="/kaggle/working/table2_inductive",
        help="Directory to save JSON results and best checkpoints.",
    )

    # UniHR architecture
    p.add_argument("--hidden_dim", type=int, default=200)
    p.add_argument("--global_layers", type=int, default=2)
    p.add_argument("--global_heads", type=int, default=4)
    p.add_argument("--global_dropout", type=float, default=0.1)
    p.add_argument("--global_activation", type=str, default="elu")
    p.add_argument("--local_layers", type=int, default=2)
    p.add_argument("--local_heads", type=int, default=4)
    p.add_argument("--local_dropout", type=float, default=0.1)
    p.add_argument("--decoder_activation", type=str, default="gelu")
    p.add_argument("--no_global", action="store_true", help="Disable UniHR Global MP (ablation).")
    p.add_argument("--no_edge", action="store_true", help="Disable edge-aware attention (ablation).")
    p.add_argument("--no_node", action="store_true", help="Disable role-specific node projections (ablation).")

    # Optimization & Inductive Init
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
        help="Fraction of train_ents/train_rels hidden from learned overwrite per training step "
        "so MetaNIR's pattern_rel_feat & rel2ent_feat receive gradients (0.0 = exact static baseline_train).",
    )
    p.add_argument("--u_redu", action="store_true", help="Allow duplicate meta-relations in role graph (default False).")
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--num_sample_cand", type=int, default=50)
    p.add_argument("--eval_times", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda:0', or 'cpu'.")

    # Optional GRAN (+ init) sanity verification on WD-Ext
    p.add_argument(
        "--run_gran_sanity",
        action="store_true",
        help="Also run GRAN (+ init) on WD-Ext in the exact same evaluation harness for Table 2 sanity check.",
    )
    p.add_argument("--gran_dim", type=int, default=128)
    p.add_argument("--gran_layers", type=int, default=2)
    p.add_argument("--gran_epochs", type=int, default=100)
    p.add_argument("--gran_lr", type=float, default=1e-4)
    p.add_argument("--gran_init_mask_rate", type=float, default=0.0)

    p.add_argument("--smoke_test", action="store_true", help="Quick 2-epoch end-to-end verification run.")

    args = p.parse_args()
    args.use_global = not args.no_global
    args.use_edge = not args.no_edge
    args.use_node = not args.no_node
    return args


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "unihr_inductive_results.json"

    print(
        f"Environment: torch={torch.__version__}, numpy={np.__version__}, "
        f"device={device}"
        + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
    )

    payload: Dict[str, object] = {
        "env": {
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "cli_args": vars(args),
        "results": {},
    }

    for ds in args.datasets:
        pkl_path = resolve_dataset_pkl(ds, args.data_dir, args.data_num)
        res = run_single_experiment(ds, pkl_path, args, device, mode="unihr")
        payload["results"][ds] = res
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved intermediate results -> {out_json}")

    if args.run_gran_sanity:
        wd_pkl = resolve_dataset_pkl("WD-Ext", args.data_dir, args.data_num)
        gran_res = run_single_experiment("WD-Ext", wd_pkl, args, device, mode="gran")
        payload["gran_sanity_WD-Ext"] = gran_res
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved GRAN sanity verification -> {out_json}")

    print("\n" + "=" * 80)
    print("SUMMARY (50-Candidate Filtered, MetaNIR Table 2 Protocol):")
    print(f"{'Run':<22s} | {'Ent MRR':>8s} | {'Ent H@1':>8s} | {'Ent H@10':>8s} | {'Rel MRR':>8s} | {'Rel H@1':>8s} | {'Rel H@10':>8s} | {'Full Ent MRR':>12s}")
    print("-" * 105)
    for ds, r in payload["results"].items():
        e50 = r["test_50cand"]["entity"]
        r50 = r["test_50cand"]["relation"]
        ef = r["test_full_vocab"]["entity"]
        print(
            f"{ds + ' (UniHR+init)':<22s} | {e50['mrr']:7.2f}% | {e50['hits1']:7.2f}% | {e50['hits10']:7.2f}% | "
            f"{r50['mrr']:7.2f}% | {r50['hits1']:7.2f}% | {r50['hits10']:7.2f}% | {ef['mrr']:11.2f}%"
        )
    if "gran_sanity_WD-Ext" in payload:
        gr = payload["gran_sanity_WD-Ext"]
        e50 = gr["test_50cand"]["entity"]
        r50 = gr["test_50cand"]["relation"]
        ef = gr["test_full_vocab"]["entity"]
        print(
            f"{'WD-Ext (GRAN+init)':<22s} | {e50['mrr']:7.2f}% | {e50['hits1']:7.2f}% | {e50['hits10']:7.2f}% | "
            f"{r50['mrr']:7.2f}% | {r50['hits1']:7.2f}% | {r50['hits10']:7.2f}% | {ef['mrr']:11.2f}%"
        )
    print(f"\nAll results written to: {out_json}")


if __name__ == "__main__":
    main()
