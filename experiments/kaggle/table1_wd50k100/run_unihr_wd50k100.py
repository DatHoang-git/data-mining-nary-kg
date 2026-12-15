#!/usr/bin/env python3
"""Standalone pure-PyTorch UniHR (Liu et al., AAAI 2026) on Transductive WD50K(100).

Exact port of UniHR/src/{graph.py, transformer.py, reader.py, run.py} with ZERO DGL,
ZERO torch_geometric, and ZERO torch_scatter dependencies:
  - PurePyTorchGATv2Conv: exact match to DGL GATv2Conv(dim, dim // heads, num_heads=heads,
    allow_zero_in_degree=True, feat_drop=dropout) via numerically stable segment softmax.
  - PurePyTorchCompGCNCov: exact match to UniHR CompGCNCov (circular correlation via
    torch.fft.rfft/irfft, in_w/out_w split at E//2, atomic sigmoid gating, edge_norm,
    sum aggregation / 3 + dropout, + x @ loop_w / 3, BatchNorm1d, tanh, rel @ w_rel).
  - Trains strictly on train.json (fair against StarE/HINGE, zero valid/test leakage),
    validates on valid.json every 10 epochs, saves best_unihr_wd50k100.pt, and evaluates
    the best checkpoint on test.json under all 4 protocols + per-arity breakdown.
  - Supports --use_global True/False (reusable for ablation studies) and --smoke_test.
"""

import argparse
import json
import math
import os
import sys
import time
from functools import partial
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

# Ensure sibling common_wd50k100.py is importable from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_wd50k100 import (  # noqa: E402
    EvalContext,
    NaryDataset,
    NaryExample,
    Vocabulary,
    build_vocab_masks,
    collate_queries,
    compute_label_smoothed_loss,
    evaluate_all_protocols,
    format_eval_summary,
    make_output_mask,
    read_examples,
    resolve_data_dir,
    set_seed,
    str2bool,
)


def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "elu":
        return nn.ELU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}")


def build_unihr_graph(
    vocabulary: Vocabulary,
    examples: Sequence[NaryExample],
    hyperedge_dropout: float,
) -> Dict[str, torch.Tensor]:
    """Pure-PyTorch exact port of UniHR/src/graph.py:build_graph.

    Node IDs (total = num_entities + num_relations + selected):
      [0, num_entities)                                 : entity nodes
      [num_entities, num_entities + num_relations)      : relation nodes
      [num_entities + num_relations, total)             : hyperedge (fact) nodes

    Relation IDs for CompGCNCov (total = 2 * num_relations + 6):
      [0, num_relations)            : forward primary/qualifier relations
      [num_relations, 2*num_rel)    : inverse primary/qualifier relations
      2*num_rel + {0, 1, 2}         : forward hyperedge -> {head, rel, tail}
      2*num_rel + {3, 4, 5}         : inverse {head, rel, tail} -> hyperedge
    """
    num_ent = vocabulary.num_entities
    num_rel = vocabulary.num_relations
    if not 0.0 <= hyperedge_dropout <= 1.0:
        raise ValueError("hyperedge_dropout must be in [0, 1]")
    selected = int((1.0 - hyperedge_dropout) * len(examples))
    sel_examples = examples[:selected]

    triple_train = []
    s_gat, t_gat = [], []
    s_comp, t_comp, r_comp, is_atomic = [], [], [], []

    # Forward edges (first half of comp edges)
    for he_idx, ex in enumerate(sel_examples):
        h_ent = vocabulary.vocab[ex.head] - 2 - num_rel
        r_id = vocabulary.vocab[ex.relation] - 2
        t_ent = vocabulary.vocab[ex.tail] - 2 - num_rel
        r_node = r_id + num_ent
        he_node = he_idx + num_ent + num_rel

        triple_train.append([h_ent, r_id, t_ent])

        # GATv2 hyperedge incidence edges (forward)
        s_gat.extend([he_node, he_node, he_node])
        t_gat.extend([h_ent, r_node, t_ent])

        # CompGCN hyperedge incidence edges (forward, non-atomic)
        s_comp.extend([he_node, he_node, he_node])
        t_comp.extend([h_ent, r_node, t_ent])
        r_comp.extend([num_rel * 2, num_rel * 2 + 1, num_rel * 2 + 2])
        is_atomic.extend([0, 0, 0])

        # CompGCN atomic triple edge: head -> tail
        s_comp.append(h_ent)
        t_comp.append(t_ent)
        r_comp.append(r_id)
        is_atomic.append(1)

        if ex.auxiliary_info:
            for k, vals in ex.auxiliary_info.items():
                k_id = vocabulary.vocab[k] - 2
                for v in vals:
                    v_ent = vocabulary.vocab[v] - 2 - num_rel
                    s_gat.append(he_node)
                    t_gat.append(v_ent)
                    s_comp.append(he_node)
                    t_comp.append(v_ent)
                    r_comp.append(k_id)
                    is_atomic.append(0)

    # Inverse edges (second half of comp edges — exact mirror count!)
    for he_idx, ex in enumerate(sel_examples):
        h_ent = vocabulary.vocab[ex.head] - 2 - num_rel
        r_id = vocabulary.vocab[ex.relation] - 2
        t_ent = vocabulary.vocab[ex.tail] - 2 - num_rel
        r_node = r_id + num_ent
        he_node = he_idx + num_ent + num_rel

        # GATv2 hyperedge incidence edges (inverse)
        s_gat.extend([h_ent, r_node, t_ent])
        t_gat.extend([he_node, he_node, he_node])

        # CompGCN hyperedge incidence edges (inverse, non-atomic)
        s_comp.extend([h_ent, r_node, t_ent])
        t_comp.extend([he_node, he_node, he_node])
        r_comp.extend([num_rel * 2 + 3, num_rel * 2 + 4, num_rel * 2 + 5])
        is_atomic.extend([0, 0, 0])

        # CompGCN atomic inverse triple edge: tail -> head
        s_comp.append(t_ent)
        t_comp.append(h_ent)
        r_comp.append(r_id + num_rel)
        is_atomic.append(1)

        if ex.auxiliary_info:
            for k, vals in ex.auxiliary_info.items():
                k_id = vocabulary.vocab[k] - 2
                for v in vals:
                    v_ent = vocabulary.vocab[v] - 2 - num_rel
                    s_gat.append(v_ent)
                    t_gat.append(he_node)
                    s_comp.append(v_ent)
                    t_comp.append(he_node)
                    r_comp.append(k_id + num_rel)
                    is_atomic.append(0)

    num_nodes = num_ent + num_rel + selected
    assert len(s_comp) % 2 == 0, "CompGCN edges must be split evenly into forward and inverse halves"

    comp_src_t = torch.tensor(s_comp, dtype=torch.long)
    comp_dst_t = torch.tensor(t_comp, dtype=torch.long)

    # Degree normalization matching UniHR/src/graph.py:comp_deg_norm(graph, -1) & node_norm_to_edge_norm
    in_deg = torch.bincount(comp_dst_t, minlength=num_nodes).float()
    node_norm = torch.where(in_deg > 0, in_deg.pow(-1.0), torch.zeros_like(in_deg))
    edge_norm_t = node_norm[comp_dst_t] * node_norm[comp_src_t]

    return {
        "triple_train": torch.tensor(triple_train, dtype=torch.long).reshape(-1, 3),
        "gat_src": torch.tensor(s_gat, dtype=torch.long),
        "gat_dst": torch.tensor(t_gat, dtype=torch.long),
        "comp_src": comp_src_t,
        "comp_dst": comp_dst_t,
        "edge_type": torch.tensor(r_comp, dtype=torch.long),
        "edge_norm": edge_norm_t,
        "is_atomic": torch.tensor(is_atomic, dtype=torch.long),
        "selected": selected,
        "num_nodes": num_nodes,
    }


class PurePyTorchGATv2Conv(nn.Module):
    """Exact pure-PyTorch equivalent of DGL GATv2Conv.

    Matches:
      dgl.nn.GATv2Conv(in_feats, out_feats, num_heads=num_heads,
                       feat_drop=feat_drop, attn_drop=attn_drop,
                       negative_slope=0.2, allow_zero_in_degree=True, bias=True, share_weights=False)
    """

    def __init__(
        self,
        in_feats: int,
        out_feats: int,
        num_heads: int,
        feat_drop: float = 0.0,
        attn_drop: float = 0.0,
        negative_slope: float = 0.2,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.num_heads = num_heads

        self.fc_src = nn.Linear(in_feats, out_feats * num_heads, bias=bias)
        self.fc_dst = nn.Linear(in_feats, out_feats * num_heads, bias=bias)
        self.attn = nn.Parameter(torch.empty(1, num_heads, out_feats))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
        nn.init.xavier_normal_(self.attn, gain=gain)
        if self.fc_src.bias is not None:
            nn.init.zeros_(self.fc_src.bias)
        if self.fc_dst.bias is not None:
            nn.init.zeros_(self.fc_dst.bias)

    def forward(self, src: torch.Tensor, dst: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: (E,) long source node indices
            dst: (E,) long destination node indices
            feat: (N, in_feats) node features
        Returns:
            out: (N, num_heads, out_feats) updated node features (0 for zero-in-degree nodes)
        """
        num_nodes = feat.shape[0]
        h = self.feat_drop(feat)
        feat_src = self.fc_src(h).view(num_nodes, self.num_heads, self.out_feats)
        feat_dst = self.fc_dst(h).view(num_nodes, self.num_heads, self.out_feats)

        # Dynamic attention: e_{uv} = a^T LeakyReLU(W_src h_u + W_dst h_v)
        el = feat_src[src] + feat_dst[dst]  # (E, H, D_h)
        e = (self.leaky_relu(el) * self.attn).sum(dim=-1)  # (E, H)

        # Numerically stable segment softmax over dst (max detached: invariant to constant shift)
        with torch.no_grad():
            max_e = torch.full(
                (num_nodes, self.num_heads), float("-inf"), device=e.device, dtype=e.dtype
            )
            max_e.scatter_reduce_(
                0,
                dst.unsqueeze(1).expand(-1, self.num_heads),
                e.detach(),
                reduce="amax",
                include_self=False,
            )
            max_per_edge = max_e[dst]

        exp_e = torch.exp(e - max_per_edge)  # (E, H)
        sum_exp = torch.zeros((num_nodes, self.num_heads), device=e.device, dtype=e.dtype)
        sum_exp.index_add_(0, dst, exp_e)
        # A destination indexed here has an edge with exp(0) = 1.
        alpha = exp_e / sum_exp[dst]
        alpha = self.attn_drop(alpha)

        # Aggregate weighted source features into destination nodes
        msg = feat_src[src] * alpha.unsqueeze(-1)  # (E, H, D_h)
        out = torch.zeros(
            (num_nodes, self.num_heads, self.out_feats), device=feat.device, dtype=msg.dtype
        )
        out.index_add_(0, dst, msg)
        return out


class PurePyTorchCompGCNCov(nn.Module):
    """Exact pure-PyTorch port of UniHR/src/transformer.py:CompGCNCov."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        act=torch.tanh,
        bias: bool = True,
        drop_rate: float = 0.0,
        opn: str = "corr",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.act = act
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

    def comp(self, h: torch.Tensor, rel_e: torch.Tensor) -> torch.Tensor:
        if self.opn == "corr":
            # Circular correlation: irfft(conj(rfft(h)) * rfft(rel_e), n=D)
            # cuFFT requires power-of-two lengths for half precision. UniHR uses D=200.
            if h.dtype in (torch.float16, torch.bfloat16):
                h = h.float()
            if rel_e.dtype in (torch.float16, torch.bfloat16):
                rel_e = rel_e.float()
            return torch.fft.irfft(
                torch.conj(torch.fft.rfft(h, dim=-1)) * torch.fft.rfft(rel_e, dim=-1),
                n=h.shape[-1],
                dim=-1,
            )
        if self.opn == "mult":
            return h * rel_e
        if self.opn == "sub":
            return h - rel_e
        raise KeyError(f"Unsupported composition operator: {self.opn!r}")

    def forward(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        x: torch.Tensor,
        rel_repr: torch.Tensor,
        edge_type: torch.Tensor,
        edge_norm: torch.Tensor,
        is_atomic: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_num = edge_type.shape[0]
        half = edge_num // 2
        loop = torch.mm(x, self.loop_w)
        agg = x.new_zeros((x.shape[0], self.out_channels))
        if edge_num:
            edge_data = self.comp(x[src], rel_repr[edge_type])
            msg = torch.cat(
                (edge_data[:half] @ self.in_w, edge_data[half:] @ self.out_w),
                dim=0,
            )
            gates = self.atomic.sigmoid().flatten()
            scale = edge_norm * gates[1 - is_atomic]
            agg.index_add_(0, dst, msg.to(agg.dtype) * scale.to(agg.dtype).unsqueeze(1))

        out = self.drop(agg) / 3.0 + loop / 3.0
        if self.bias is not None:
            out = out + self.bias
        out = self.bn(out)

        return self.act(out), torch.matmul(rel_repr, self.w_rel)


class UniHRGlobal(nn.Module):
    """Exact pure-PyTorch port of UniHR/src/transformer.py:Global (HiRL)."""

    def __init__(
        self,
        graph_data: Optional[Dict[str, torch.Tensor]],
        ent_num: int,
        rel_num: int,
        dim: int,
        use_global: bool,
        num_layers: int,
        heads: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.ent_num = ent_num
        self.rel_num = rel_num
        self.dim = dim
        self.use_global = use_global
        self.num_layers = num_layers

        self.special_embedding = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.special_embedding, mean=0.0, std=0.02)

        self.ent_embedding = nn.Parameter(torch.empty(ent_num, dim))
        nn.init.normal_(self.ent_embedding, mean=0.0, std=0.02)

        rel_rows = rel_num * 2 + 6 if use_global else rel_num
        self.rel_embedding = nn.Parameter(torch.empty(rel_rows, dim))
        nn.init.normal_(self.rel_embedding, mean=0.0, std=0.02)

        if self.use_global:
            assert graph_data is not None, "graph_data is required when use_global=True"
            assert dim % heads == 0, "hidden_dim must be divisible by global_heads"

            self.register_buffer("triple_train", graph_data["triple_train"], persistent=False)
            self.register_buffer("gat_src", graph_data["gat_src"], persistent=False)
            self.register_buffer("gat_dst", graph_data["gat_dst"], persistent=False)
            self.register_buffer("comp_src", graph_data["comp_src"], persistent=False)
            self.register_buffer("comp_dst", graph_data["comp_dst"], persistent=False)
            self.register_buffer("edge_type", graph_data["edge_type"], persistent=False)
            self.register_buffer("edge_norm", graph_data["edge_norm"], persistent=False)
            self.register_buffer("is_atomic", graph_data["is_atomic"], persistent=False)

            self.layers0 = nn.ModuleList(
                [
                    PurePyTorchGATv2Conv(
                        dim, dim // heads, num_heads=heads, feat_drop=dropout
                    )
                    for _ in range(num_layers)
                ]
            )
            self.layers1 = nn.ModuleList(
                [
                    PurePyTorchCompGCNCov(
                        dim, dim, act=torch.tanh, bias=True, drop_rate=dropout, opn="corr"
                    )
                    for _ in range(num_layers)
                ]
            )

            self.rel_node_emb = nn.Parameter(torch.empty(dim, dim))
            self.W1 = nn.Parameter(torch.empty(dim, dim))
            self.W2 = nn.Parameter(torch.empty(dim, dim))
            self.W3 = nn.Parameter(torch.empty(dim, dim))
            for p in (self.rel_node_emb, self.W1, self.W2, self.W3):
                nn.init.normal_(p, mean=0.0, std=0.02)

            self.activate = _get_activation(activation)

    def get_fact_emb(
        self, triple_train: torch.Tensor, rel_emb: torch.Tensor, ent_emb: torch.Tensor
    ) -> torch.Tensor:
        sub_emb = ent_emb[triple_train[:, 0]]
        r_emb = rel_emb[triple_train[:, 1]]
        obj_emb = ent_emb[triple_train[:, 2]]
        return (
            torch.matmul(sub_emb, self.W1)
            + torch.matmul(r_emb, self.W2)
            + torch.matmul(obj_emb, self.W3)
        )

    def forward(self) -> torch.Tensor:
        ent_embedding = self.ent_embedding
        rel_embedding = self.rel_embedding

        if self.use_global:
            x_r = torch.matmul(self.rel_embedding, self.rel_node_emb)
            fact_emb = self.get_fact_emb(self.triple_train, x_r, self.ent_embedding)
            ent_embedding = torch.cat(
                (ent_embedding, x_r[: self.rel_num], fact_emb), dim=0
            )
            for i in range(self.num_layers):
                tmp = self.layers0[i](self.gat_src, self.gat_dst, ent_embedding).reshape(
                    ent_embedding.shape[0], -1
                )
                tmp = self.activate(tmp)
                ent_embedding = ent_embedding + tmp

                tmp1, tmp2 = self.layers1[i](
                    self.comp_src,
                    self.comp_dst,
                    ent_embedding,
                    rel_embedding,
                    self.edge_type,
                    self.edge_norm,
                    self.is_atomic,
                )
                tmp1 = self.activate(tmp1)
                tmp2 = self.activate(tmp2)
                ent_embedding = ent_embedding + tmp1
                rel_embedding = rel_embedding + tmp2

        return torch.cat(
            [
                self.special_embedding,
                rel_embedding[: self.rel_num],
                ent_embedding[: self.ent_num],
            ],
            dim=0,
        )


class RoleProjection(nn.Module):
    """UniHR use_node projection for [s, r, o, a1, v1, ...]."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.layer_s = nn.Linear(hidden_dim, hidden_dim)
        self.layer_r = nn.Linear(hidden_dim, hidden_dim)
        self.layer_o = nn.Linear(hidden_dim, hidden_dim)
        self.layer_a = nn.Linear(hidden_dim, hidden_dim)
        self.layer_v = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        subject = F.linear(x[:, :1], self.layer_s.weight)
        relation = F.linear(x[:, 1:2], self.layer_r.weight)
        object_ = F.linear(x[:, 2:3], self.layer_o.weight)
        keys = F.linear(x[:, 3::2], self.layer_a.weight)
        values = F.linear(x[:, 4::2], self.layer_v.weight)
        qualifiers = torch.stack((keys, values), dim=2).flatten(1, 2)
        projected = torch.cat((subject, relation, object_, qualifiers), dim=1)
        # The reference adds five linear projections of role-masked inputs.
        # Each of the five biases therefore contributes at every position.
        bias = (
            self.layer_s.bias + self.layer_r.bias + self.layer_o.bias
            + self.layer_a.bias + self.layer_v.bias
        )
        return projected + bias.to(projected.dtype)


class LocalMultiHeadAttention(nn.Module):
    """UniHR local attention with use_node=True and the WD50K use_edge=False default."""

    def __init__(self, hidden_dim: int, heads: int, dropout_prob: float) -> None:
        super().__init__()
        assert hidden_dim % heads == 0
        self.head_dim = hidden_dim // heads
        self.heads = heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.query = RoleProjection(hidden_dim)
        self.key = RoleProjection(hidden_dim)
        self.value = RoleProjection(hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x: torch.Tensor, input_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.query(x).view(bsz, seq_len, self.heads, self.head_dim)
        k = self.key(x).view(bsz, seq_len, self.heads, self.head_dim)
        v = self.value(x).view(bsz, seq_len, self.heads, self.head_dim)

        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * self.scale
        scores = scores.masked_fill(~input_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.einsum("bhqk,bkhd->bqhd", attn, v).reshape(bsz, seq_len, -1)
        return self.output(out)


class LocalTransformerLayer(nn.Module):
    """Exact port of UniHR/src/transformer.py:TransformerLayer (times=2 FFN)."""

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dropout_prob: float,
        activation: str,
        times: int = 2,
    ) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = LocalMultiHeadAttention(hidden_dim, heads, dropout_prob)
        self.dropout = nn.Dropout(dropout_prob)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * times),
            _get_activation(activation),
            nn.Linear(hidden_dim * times, hidden_dim),
        )

    def forward(self, x: torch.Tensor, input_mask: torch.Tensor) -> torch.Tensor:
        attn = self.attention(x, input_mask)
        x = self.norm_attention(x + self.dropout(attn))
        ff = self.ffn(x)
        x = self.norm_ffn(x + self.dropout(ff))
        return x


class UniHRModel(nn.Module):
    """Pure-PyTorch UniHR (Global HiRL + Local Transformer + Tied Projection)."""

    def __init__(
        self,
        graph_data: Optional[Dict[str, torch.Tensor]],
        ent_num: int,
        rel_num: int,
        vocab_size: int,
        hidden_dim: int = 200,
        global_layers: int = 2,
        global_heads: int = 4,
        global_dropout: float = 0.1,
        global_activation: str = "elu",
        local_layers: int = 2,
        local_heads: int = 4,
        local_dropout: float = 0.1,
        decoder_activation: str = "gelu",
        use_global: bool = True,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            [
                LocalTransformerLayer(
                    hidden_dim=hidden_dim,
                    heads=local_heads,
                    dropout_prob=local_dropout,
                    activation=decoder_activation,
                    times=ffn_mult,
                )
                for _ in range(local_layers)
            ]
        )
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_dropout = nn.Dropout(p=local_dropout)
        self.output_linear = nn.Linear(hidden_dim, hidden_dim)
        self.output_act = nn.GELU()
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))

        # Initialize local Transformer BEFORE constructing Global (matches UniHR/src/transformer.py:385-386)
        self._init_local_params()

        self.globl = UniHRGlobal(
            graph_data=graph_data,
            ent_num=ent_num,
            rel_num=rel_num,
            dim=hidden_dim,
            use_global=use_global,
            num_layers=global_layers,
            heads=global_heads,
            dropout=global_dropout,
            activation=global_activation,
        )

    def _init_local_params(self) -> None:
        for name, param in self.named_parameters():
            if "norm" in name:
                continue
            if "bias" in name:
                nn.init.zeros_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=0.02)

    def evaluation_predictor(self):
        # The fixed graph and eval-mode layers produce the same embedding for every batch.
        return partial(self.forward, embedding=self.globl())

    def forward(
        self,
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        mask_position: torch.Tensor,
        mask_output: torch.Tensor,
        *,
        embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if embedding is None:
            embedding = self.globl()
        x = F.embedding(input_ids, embedding)
        x = self.input_dropout(self.input_norm(x))

        for layer in self.layers:
            x = layer(x, input_mask)

        x = x[torch.arange(x.shape[0], device=x.device), mask_position]
        x = self.output_norm(self.output_act(self.output_linear(x)))
        logits = torch.mm(x, embedding.t()) + self.output_bias
        logits = logits.masked_fill(~mask_output, -100000.0)
        return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-PyTorch UniHR on WD50K(100)")
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/dm-nary-kg-data/wd50k_100")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--max_arity", type=int, default=24)
    parser.add_argument("--max_seq_len", type=int, default=47)

    # UniHR WD50K architecture hyperparameters
    parser.add_argument("--hidden_dim", type=int, default=200)
    parser.add_argument("--global_layers", type=int, default=2)
    parser.add_argument("--global_heads", type=int, default=4)
    parser.add_argument("--global_dropout", type=float, default=0.1)
    parser.add_argument("--global_activation", type=str, default="elu")
    parser.add_argument("--local_layers", type=int, default=2)
    parser.add_argument("--local_heads", type=int, default=4)
    parser.add_argument("--local_dropout", type=float, default=0.1)
    parser.add_argument("--decoder_activation", type=str, default="gelu")
    parser.add_argument("--ffn_mult", type=int, default=2)
    parser.add_argument("--use_global", type=str2bool, default=True)
    parser.add_argument("--hyperedge_dropout", type=float, default=0.1)

    # Optimization
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_proportion", type=float, default=0.1)
    parser.add_argument("--entity_soft", type=float, default=0.2)
    parser.add_argument("--relation_soft", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--results_filename",
        type=str,
        default="unihr_wd50k100_results.json",
        help="Output JSON filename inside --output_dir",
    )
    parser.add_argument(
        "--ckpt_filename",
        type=str,
        default="best_unihr_wd50k100.pt",
        help="Best checkpoint filename inside --output_dir",
    )
    parser.add_argument("--smoke_test", action="store_true", help="2 epochs on 64 train / 32 valid / 32 test facts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assert args.max_seq_len == 2 * (args.max_arity - 2) + 3, (
        f"max_seq_len ({args.max_seq_len}) must equal 2*(max_arity-2)+3"
    )
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)
    tag = "UniHR" if args.use_global else "UniHR(no-global)"
    print(f"[{tag}] Resolved data_dir: {data_dir}")
    print(f"[{tag}] Using device: {device} | use_global={args.use_global}")

    vocabulary = Vocabulary(os.path.join(data_dir, "vocab.txt"))
    print(
        f"[{tag}] Vocab loaded: size={vocabulary.vocab_size}, "
        f"relations={vocabulary.num_relations}, entities={vocabulary.num_entities}"
    )

    train_examples, _ = read_examples(os.path.join(data_dir, "train.json"), args.max_arity)
    valid_examples, _ = read_examples(os.path.join(data_dir, "valid.json"), args.max_arity)
    test_examples, _ = read_examples(os.path.join(data_dir, "test.json"), args.max_arity)

    if args.smoke_test:
        print(f"[{tag}] SMOKE TEST MODE: 2 epochs on 64 train / 32 valid / 32 test facts")
        train_examples = train_examples[:64]
        valid_examples = valid_examples[:32]
        test_examples = test_examples[:32]
        args.epochs = 2
        args.eval_every = 1
        args.batch_size = min(args.batch_size, 64)
        args.eval_batch_size = min(args.eval_batch_size, 64)
        args.num_workers = 0

    train_dataset = NaryDataset(vocabulary, train_examples, args.max_arity, args.max_seq_len)
    valid_dataset = NaryDataset(vocabulary, valid_examples, args.max_arity, args.max_seq_len)
    test_dataset = NaryDataset(vocabulary, test_examples, args.max_arity, args.max_seq_len)
    print(
        f"[{tag}] Facts: train={len(train_examples)} ({len(train_dataset)} queries), "
        f"valid={len(valid_examples)} ({len(valid_dataset)} queries), "
        f"test={len(test_examples)} ({len(test_dataset)} queries)"
    )

    # Build global graph STRICTLY from train_examples (zero valid/test leakage)
    graph_data = None
    if args.use_global:
        g_t0 = time.perf_counter()
        graph_data = build_unihr_graph(vocabulary, train_examples, args.hyperedge_dropout)
        g_dt = time.perf_counter() - g_t0
        print(
            f"[{tag}] Built train-only global graph in {g_dt:.2f}s: "
            f"nodes={graph_data['num_nodes']:,} (selected hyperedges={graph_data['selected']:,}), "
            f"gat_edges={graph_data['gat_src'].numel():,}, "
            f"comp_edges={graph_data['comp_src'].numel():,}"
        )

    eval_ctx = EvalContext(
        all_json_path=os.path.join(data_dir, "all.json"),
        vocabulary=vocabulary,
        max_arity=args.max_arity,
        max_seq_length=args.max_seq_len,
    )
    print(
        f"[{tag}] EvalContext ready: S/O entities={eval_ctx.num_so_entities}, "
        f"non-S/O entities masked under ENT_POS_FILTERED={eval_ctx.num_non_so_entities}"
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_queries,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_queries,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        collate_fn=collate_queries,
    )

    model = UniHRModel(
        graph_data=graph_data,
        ent_num=vocabulary.num_entities,
        rel_num=vocabulary.num_relations,
        vocab_size=vocabulary.vocab_size,
        hidden_dim=args.hidden_dim,
        global_layers=args.global_layers,
        global_heads=args.global_heads,
        global_dropout=args.global_dropout,
        global_activation=args.global_activation,
        local_layers=args.local_layers,
        local_heads=args.local_heads,
        local_dropout=args.local_dropout,
        decoder_activation=args.decoder_activation,
        use_global=args.use_global,
        ffn_mult=args.ffn_mult,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{tag}] Trainable parameters: {num_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(2, args.epochs * len(train_loader))
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=args.warmup_proportion,
        anneal_strategy="linear",
        cycle_momentum=False,
    )

    ent_mask, rel_mask = build_vocab_masks(vocabulary, device)
    ckpt_path = os.path.join(args.output_dir, args.ckpt_filename)

    best_valid_mrr = -1.0
    best_valid_epoch = 0
    total_train_sec = 0.0
    valid_history = []
    step_count = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            input_ids, token_mask, mask_position, mask_label, query_type = batch
            input_ids = input_ids.to(device, non_blocking=True)
            token_mask = token_mask.to(device, non_blocking=True)
            mask_position = mask_position.to(device, non_blocking=True)
            mask_label = mask_label.to(device, non_blocking=True)
            query_type = query_type.to(device, non_blocking=True)

            mask_output = make_output_mask(query_type, ent_mask, rel_mask)
            input_mask = token_mask.unsqueeze(2) & token_mask.unsqueeze(1)

            logits = model(input_ids, input_mask, mask_position, mask_output)
            loss = compute_label_smoothed_loss(
                logits=logits,
                mask_label=mask_label,
                mask_output=mask_output,
                query_type=query_type,
                num_entities=vocabulary.num_entities,
                num_relations=vocabulary.num_relations,
                entity_soft=args.entity_soft,
                relation_soft=args.relation_soft,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        total_train_sec += dt
        avg_loss = epoch_loss / max(1, n_batches)
        cur_lr = scheduler.get_last_lr()[0]

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            print(
                f"[{tag}] Epoch {epoch:03d}/{args.epochs:03d} | "
                f"loss={avg_loss:.4f} | lr={cur_lr:.6f} | epoch_sec={dt:.2f}s"
            )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_t0 = time.perf_counter()
            val_res = evaluate_all_protocols(model, valid_loader, valid_dataset.features, eval_ctx, device)
            val_dt = time.perf_counter() - val_t0
            val_ht_mrr = float(val_res["strict_full"]["ht"]["mrr"])
            val_ent_mrr = float(val_res["strict_full"]["entity"]["mrr"])
            val_stare_mrr = float(val_res["strict_ent_pos"]["ht"]["mrr"])
            valid_history.append(
                {
                    "epoch": epoch,
                    "strict_full_ht_mrr": val_ht_mrr,
                    "strict_full_entity_mrr": val_ent_mrr,
                    "strict_ent_pos_ht_mrr": val_stare_mrr,
                    "eval_sec": round(val_dt, 2),
                }
            )
            print(
                f"  -> Valid @ ep {epoch:03d} ({val_dt:.1f}s): "
                f"strict_full ht MRR={val_ht_mrr:.4f} | entity MRR={val_ent_mrr:.4f} | "
                f"strict_ent_pos ht MRR={val_stare_mrr:.4f}"
            )
            if val_ht_mrr > best_valid_mrr:
                best_valid_mrr = val_ht_mrr
                best_valid_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "best_valid_mrr": best_valid_mrr,
                        "model_state_dict": model.state_dict(),
                        "args": vars(args),
                    },
                    ckpt_path,
                )
                print(f"  -> Saved new best checkpoint to {ckpt_path} (valid ht MRR={best_valid_mrr:.4f})")

    sec_per_epoch = total_train_sec / max(1, args.epochs)

    print(f"\n[{tag}] Loading best checkpoint (epoch {best_valid_epoch}, valid ht MRR={best_valid_mrr:.4f})...")
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_t0 = time.perf_counter()
    test_results = evaluate_all_protocols(model, test_loader, test_dataset.features, eval_ctx, device)
    test_dt = time.perf_counter() - test_t0
    print(format_eval_summary(test_results, title=f"{tag} Test Results (eval {test_dt:.1f}s)"))
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if pin_mem else 0.0

    output_payload: Dict = {
        "model": tag,
        "dataset": "wd50k_100",
        "use_global": bool(args.use_global),
        "#Params": int(num_params),
        "num_params": int(num_params),
        "sec_per_epoch": round(float(sec_per_epoch), 3),
        "total_train_sec": round(float(total_train_sec), 2),
        "test_eval_sec": round(float(test_dt), 2),
        "peak_vram_gb": round(float(peak_vram_gb), 3),
        "best_valid_epoch": int(best_valid_epoch),
        "best_valid_mrr": float(best_valid_mrr),
        "valid_history": valid_history,
        "test_metrics": test_results,
        "config": vars(args),
    }

    out_json_path = os.path.join(args.output_dir, args.results_filename)
    with open(out_json_path, "w", encoding="utf-8") as fw:
        json.dump(output_payload, fw, indent=2)
    print(f"[{tag}] Saved full results JSON to {out_json_path}")


if __name__ == "__main__":
    main()
