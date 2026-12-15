#!/usr/bin/env python3
"""Standalone pure-PyTorch GRAN-hete (Wang et al., ACL 2021) on Transductive WD50K(100).

Zero external graph libraries (no DGL, no PyTorch Geometric, no torch_scatter, no PaddlePaddle).
Architecture:
  - L=12 layers, H=4 heads, d=256, GELU FFN (4*d = 1024)
  - 4 heterogeneous edge types (0=no edge, 1=s-r, 2=o-r, 3=r-a, 4=a-v) aligned to [s, r, o, a1, v1, ...]
  - Shared (edge_key, edge_value) embeddings across layers and heads (padding_idx=0 strictly zero)
  - 2-term edge-biased attention: scores = q @ (k + e_k)^T / sqrt(d_h), out = attn @ (v + e_v)
  - Tied output projection + separate entity/relation label smoothing
  - AdamW + linear warmup/decay (OneCycleLR with anneal_strategy='linear')
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

# Ensure sibling common_wd50k100.py is importable from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_wd50k100 import (  # noqa: E402
    EvalContext,
    NaryDataset,
    Vocabulary,
    build_vocab_masks,
    compute_label_smoothed_loss,
    evaluate_all_protocols,
    format_eval_summary,
    make_output_mask,
    read_examples,
    resolve_data_dir,
    set_seed,
)


def build_gran_hete_edge_labels(max_arity: int) -> torch.Tensor:
    """Build the symmetric (max_seq_len, max_seq_len) GRAN-hete edge-type matrix.

    Input token sequence layout (matching common_wd50k100 / HAHE / UniHR):
      pos 0        : subject (s)
      pos 1        : primary relation (r)
      pos 2        : object (o)
      pos 3 + 2*i  : qualifier attribute i (a_i)
      pos 4 + 2*i  : qualifier value i (v_i)

    GRAN-hete edge types (Wang et al., ACL 2021, Eq. 1-3):
      0: no edge
      1: s <-> r  (positions 0 <-> 1)
      2: o <-> r  (positions 2 <-> 1)
      3: r <-> a_i (position 1 <-> 3 + 2*i)
      4: a_i <-> v_i (positions 3 + 2*i <-> 4 + 2*i)
    """
    max_aux = max_arity - 2
    seq_len = 2 * max_aux + 3
    edge_labels = torch.zeros((seq_len, seq_len), dtype=torch.long)

    # 1: s <-> r
    edge_labels[0, 1] = 1
    edge_labels[1, 0] = 1
    # 2: o <-> r
    edge_labels[1, 2] = 2
    edge_labels[2, 1] = 2

    for idx in range(max_aux):
        a_pos = 3 + 2 * idx
        v_pos = 4 + 2 * idx
        # 3: r <-> a_i
        edge_labels[1, a_pos] = 3
        edge_labels[a_pos, 1] = 3
        # 4: a_i <-> v_i
        edge_labels[a_pos, v_pos] = 4
        edge_labels[v_pos, a_pos] = 4

    return edge_labels


class EdgeBiasedMultiHeadAttention(nn.Module):
    """GRAN-hete 2-term edge-biased multi-head self-attention (Wang et al., ACL 2021)."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.query = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        input_mask: torch.Tensor,
        edge_key: torch.Tensor,
        edge_value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
            input_mask: (B, L, L) bool (True where both query and key tokens are non-PAD)
            edge_key: (L, L, head_dim) shared across layers/heads
            edge_value: (L, L, head_dim) shared across layers/heads
        """
        bsz, seq_len, _ = x.shape
        q = self.query(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.key(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        v = self.value(x).view(bsz, seq_len, self.num_heads, self.head_dim)

        # 2-term edge-biased attention scores: q @ k^T + q @ e_k^T
        scores = (
            torch.einsum("bqhd,bkhd->bhqk", q, k)
            + torch.einsum("bqhd,qkd->bhqk", q, edge_key)
        ) * self.scale

        mask = input_mask.unsqueeze(1)  # (B, 1, L, L) broadcasts across heads
        scores = scores.float().masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        attn = self.attn_dropout(attn)

        # 2-term value aggregation: attn @ v + attn @ e_v
        out = (
            torch.einsum("bhqk,bkhd->bqhd", attn, v)
            + torch.einsum("bhqk,qkd->bqhd", attn, edge_value)
        )
        out = out.reshape(bsz, seq_len, self.hidden_dim)
        return self.output(out)


class GRANTransformerLayer(nn.Module):
    """Post-LN Transformer block with edge-biased attention and GELU FFN."""

    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.attention = EdgeBiasedMultiHeadAttention(hidden_dim, num_heads, dropout)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        input_mask: torch.Tensor,
        edge_key: torch.Tensor,
        edge_value: torch.Tensor,
    ) -> torch.Tensor:
        attn_out = self.attention(x, input_mask, edge_key, edge_value)
        x = self.norm_attention(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm_ffn(x + self.dropout(ffn_out))
        return x


class GRANHeteModel(nn.Module):
    """Pure-PyTorch GRAN-hete model."""

    def __init__(
        self,
        vocab_size: int,
        max_arity: int,
        num_layers: int = 12,
        num_heads: int = 4,
        hidden_dim: int = 256,
        ffn_mult: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads

        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_dropout = nn.Dropout(dropout)

        # Shared edge key/value embeddings across all layers and heads (5 types: 0..4)
        self.edge_key_embedding = nn.Embedding(5, self.head_dim, padding_idx=0)
        self.edge_value_embedding = nn.Embedding(5, self.head_dim, padding_idx=0)
        self.register_buffer("edge_labels", build_gran_hete_edge_labels(max_arity), persistent=False)

        ffn_dim = hidden_dim * ffn_mult
        self.layers = nn.ModuleList(
            [GRANTransformerLayer(hidden_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )

        # Tied output projection head
        self.output_linear = nn.Linear(hidden_dim, hidden_dim)
        self.output_act = nn.GELU()
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))

        self._init_params()

    def _init_params(self) -> None:
        for name, param in self.named_parameters():
            if "norm" in name:
                continue
            if "bias" in name:
                nn.init.zeros_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=0.02)
        # Strictly zero padding_idx=0 (no edge) for edge_key and edge_value
        with torch.no_grad():
            self.edge_key_embedding.weight[0].zero_()
            self.edge_value_embedding.weight[0].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        mask_position: torch.Tensor,
        mask_output: torch.Tensor,
    ) -> torch.Tensor:
        x = self.token_embedding(input_ids)
        x = self.input_dropout(self.input_norm(x))

        seq_len = input_ids.shape[1]
        edge_lbl = self.edge_labels[:seq_len, :seq_len]
        edge_key = self.edge_key_embedding(edge_lbl)      # (L, L, head_dim)
        edge_value = self.edge_value_embedding(edge_lbl)  # (L, L, head_dim)

        for layer in self.layers:
            x = layer(x, input_mask, edge_key, edge_value)

        h = x[torch.arange(x.shape[0], device=x.device), mask_position]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = h.float()
            h = self.output_norm(self.output_act(self.output_linear(h)))
            logits = torch.mm(h, self.token_embedding.weight.float().t()) + self.output_bias.float()
            logits = logits.masked_fill(~mask_output, -100000.0)
        return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-PyTorch GRAN-hete on WD50K(100)")
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/dm-nary-kg-data/wd50k_100")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--max_arity", type=int, default=24)
    parser.add_argument("--max_seq_len", type=int, default=47)

    # GRAN-hete architecture
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--ffn_mult", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Optimization
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_proportion", type=float, default=0.1)
    parser.add_argument("--entity_soft", type=float, default=0.2)
    parser.add_argument("--relation_soft", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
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
    print(f"[GRAN-hete] Resolved data_dir: {data_dir}")
    print(f"[GRAN-hete] Using device: {device}")

    vocabulary = Vocabulary(os.path.join(data_dir, "vocab.txt"))
    print(
        f"[GRAN-hete] Vocab loaded: size={vocabulary.vocab_size}, "
        f"relations={vocabulary.num_relations}, entities={vocabulary.num_entities}"
    )

    train_examples, _ = read_examples(os.path.join(data_dir, "train.json"), args.max_arity)
    valid_examples, _ = read_examples(os.path.join(data_dir, "valid.json"), args.max_arity)
    test_examples, _ = read_examples(os.path.join(data_dir, "test.json"), args.max_arity)

    if args.smoke_test:
        print("[GRAN-hete] SMOKE TEST MODE: 2 epochs on 64 train / 32 valid / 32 test facts")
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
        f"[GRAN-hete] Facts: train={len(train_examples)} ({len(train_dataset)} queries), "
        f"valid={len(valid_examples)} ({len(valid_dataset)} queries), "
        f"test={len(test_examples)} ({len(test_dataset)} queries)"
    )

    eval_ctx = EvalContext(
        all_json_path=os.path.join(data_dir, "all.json"),
        vocabulary=vocabulary,
        max_arity=args.max_arity,
        max_seq_length=args.max_seq_len,
    )
    print(
        f"[GRAN-hete] EvalContext ready: S/O entities={eval_ctx.num_so_entities}, "
        f"non-S/O entities masked under ENT_POS_FILTERED={eval_ctx.num_non_so_entities}"
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = GRANHeteModel(
        vocab_size=vocabulary.vocab_size,
        max_arity=args.max_arity,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        hidden_dim=args.hidden_dim,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[GRAN-hete] Trainable parameters: {num_params:,}")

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

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"[GRAN-hete] AMP FP16 enabled: {use_amp}")
    ent_mask, rel_mask = build_vocab_masks(vocabulary, device)
    ckpt_path = os.path.join(args.output_dir, "best_gran_wd50k100.pt")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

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

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids, input_mask, mask_position, mask_output)
            loss = compute_label_smoothed_loss(
                logits=logits.float(),
                mask_label=mask_label,
                mask_output=mask_output,
                query_type=query_type,
                num_entities=vocabulary.num_entities,
                num_relations=vocabulary.num_relations,
                entity_soft=args.entity_soft,
                relation_soft=args.relation_soft,
            )
            scaler.scale(loss).backward()
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            step_count += 1
            if step_count < total_steps and scaler.get_scale() >= prev_scale:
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
                f"[GRAN-hete] Epoch {epoch:03d}/{args.epochs:03d} | "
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

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    )
    sec_per_epoch = total_train_sec / max(1, args.epochs)

    # Load best checkpoint and run full 4-protocol evaluation on test.json
    print(f"\n[GRAN-hete] Loading best checkpoint (epoch {best_valid_epoch}, valid ht MRR={best_valid_mrr:.4f})...")
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_t0 = time.perf_counter()
    test_results = evaluate_all_protocols(model, test_loader, test_dataset.features, eval_ctx, device)
    test_dt = time.perf_counter() - test_t0
    print(format_eval_summary(test_results, title=f"GRAN-hete Test Results (eval {test_dt:.1f}s)"))

    output_payload: Dict = {
        "model": "GRAN-hete",
        "dataset": "wd50k_100",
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

    out_json_path = os.path.join(args.output_dir, "gran_wd50k100_results.json")
    with open(out_json_path, "w", encoding="utf-8") as fw:
        json.dump(output_payload, fw, indent=2)
    print(f"[GRAN-hete] Saved full results JSON to {out_json_path}")


if __name__ == "__main__":
    main()
