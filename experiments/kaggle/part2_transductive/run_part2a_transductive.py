#!/usr/bin/env python3
"""Part 2A: Transductive Local vs Global deep analysis on WD50K(100).

Pure-PyTorch script (zero DGL, zero torch_geometric, zero torch_scatter, NumPy 2.x safe).
Executes four stages:
  Step 1: Train UniHR-LocalOnly (use_global=False) on WD50K(100) train.json, validate
          every 10 epochs on valid.json, save best_unihr_local_wd50k100.pt, and run
          full 4-protocol + per-arity (3, 4, >=5) evaluation on test.json.
  Step 2: Locate and load pretrained Table 1 checkpoints (best_unihr_wd50k100.pt and
          best_gran_wd50k100.pt) with strict=True state_dict verification and clean
          test.json sanity evaluation (reproducing UniHR-Full ~0.6336, GRAN-hete ~0.6402).
  Step 3: Qualifier Perturbation & Counterfactual Stress Tests (inference-only on all
          10,594 S/O test queries) across UniHR-Full, UniHR-LocalOnly, and GRAN-hete:
            - orig:          Unmodified test_examples
            - drop_1_qual:   Remove 1 random (attr, val) qualifier pair per fact
            - drop_all_qual: Remove all qualifier pairs (arity=2)
            - swap_1_qual:   Type-consistent counterfactual value swap from all.json
          Reports orig_strict_filtered, orig_strict_ent_pos, relaxed_full, and
          relaxed_ent_pos S/O metrics, Top-1 prediction flip rates (overall and on
          originally-correct H@1 queries), and per-original-arity (3, 4, >=5) slices.
  Step 4: Save complete structured JSON to --output_dir/part2a_transductive_lg_results.json.
"""

import argparse
import collections
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset

# Ensure sibling Table 1 modules are importable from any working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_wd50k100 import (  # noqa: E402
    EvalContext,
    NaryDataset,
    NaryExample,
    NaryFeature,
    Vocabulary,
    _arity_bucket,
    _summarize_ranks,
    build_vocab_masks,
    compute_label_smoothed_loss,
    encode_example_tokens,
    evaluate_all_protocols,
    format_eval_summary,
    make_output_mask,
    read_examples,
    resolve_data_dir,
    set_seed,
)
from run_gran_wd50k100 import GRANHeteModel  # noqa: E402
from run_unihr_wd50k100 import UniHRModel, build_unihr_graph  # noqa: E402


EXPECTED_TABLE1_MRR = {
    "UniHR-Full": 0.6336,
    "GRAN-hete": 0.6402,
}


def resolve_checkpoint(
    explicit_path: Optional[str],
    filename: str,
    search_roots: Sequence[str],
) -> Optional[str]:
    """Locate a checkpoint file from an explicit path or recursive search under search_roots."""
    if explicit_path:
        if os.path.isfile(explicit_path):
            return os.path.abspath(explicit_path)
        if os.path.isdir(explicit_path):
            for dirpath, _dirnames, filenames in os.walk(explicit_path):
                if filename in filenames:
                    return os.path.abspath(os.path.join(dirpath, filename))
        return None

    matches: List[str] = []
    seen_roots = set()
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        abs_root = os.path.abspath(root)
        if abs_root in seen_roots:
            continue
        seen_roots.add(abs_root)
        for dirpath, _dirnames, filenames in os.walk(abs_root):
            if filename in filenames:
                matches.append(os.path.abspath(os.path.join(dirpath, filename)))

    if not matches:
        return None
    matches.sort(key=lambda p: (len(p), p))
    return matches[0]


def count_trainable_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def train_unihr_local_only(
    args: argparse.Namespace,
    vocabulary: Vocabulary,
    train_examples: Sequence[NaryExample],
    valid_examples: Sequence[NaryExample],
    test_examples: Sequence[NaryExample],
    eval_ctx: EvalContext,
    device: torch.device,
) -> Tuple[UniHRModel, Dict, DataLoader, NaryDataset]:
    """Step 1: Train UniHR-LocalOnly (use_global=False) and evaluate on test.json."""
    tag = "UniHR-LocalOnly"
    set_seed(args.seed)

    train_dataset = NaryDataset(vocabulary, train_examples, args.max_arity, args.max_seq_len)
    valid_dataset = NaryDataset(vocabulary, valid_examples, args.max_arity, args.max_seq_len)
    test_dataset = NaryDataset(vocabulary, test_examples, args.max_arity, args.max_seq_len)

    print(
        f"[{tag}] Facts: train={len(train_examples)} ({len(train_dataset)} queries), "
        f"valid={len(valid_examples)} ({len(valid_dataset)} queries), "
        f"test={len(test_examples)} ({len(test_dataset)} queries)"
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

    model = UniHRModel(
        graph_data=None,
        ent_num=vocabulary.num_entities,
        rel_num=vocabulary.num_relations,
        vocab_size=vocabulary.vocab_size,
        hidden_dim=args.hidden_dim,
        global_layers=2,
        global_heads=4,
        global_dropout=0.1,
        global_activation="elu",
        local_layers=args.local_layers,
        local_heads=args.local_heads,
        local_dropout=args.local_dropout,
        decoder_activation=args.decoder_activation,
        use_global=False,
        ffn_mult=args.ffn_mult,
    ).to(device)

    num_params = count_trainable_params(model)
    print(f"[{tag}] Trainable parameters: {num_params:,}")

    ckpt_path = os.path.join(args.output_dir, "best_unihr_local_wd50k100.pt")

    if args.local_ckpt and os.path.isfile(args.local_ckpt):
        print(f"[{tag}] Loading pre-trained local checkpoint from {args.local_ckpt} (skipping training)")
        ckpt = torch.load(args.local_ckpt, map_location="cpu", weights_only=False)
        incompat = model.load_state_dict(ckpt["model_state_dict"], strict=True)
        assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0, (
            f"State dict mismatch for {tag}: {incompat}"
        )
        model.to(device)
        best_valid_epoch = int(ckpt.get("epoch", -1))
        best_valid_mrr = float(ckpt.get("best_valid_mrr", -1.0))
        sec_per_epoch = 0.0
        total_train_sec = 0.0
        peak_vram_gb = 0.0
        valid_history: List[Dict] = []
        ckpt_path = os.path.abspath(args.local_ckpt)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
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
                val_res = evaluate_all_protocols(
                    model, valid_loader, valid_dataset.features, eval_ctx, device
                )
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
                            "args": {
                                "use_global": False,
                                "hidden_dim": args.hidden_dim,
                                "local_layers": args.local_layers,
                                "local_heads": args.local_heads,
                                "local_dropout": args.local_dropout,
                                "decoder_activation": args.decoder_activation,
                                "ffn_mult": args.ffn_mult,
                                "max_arity": args.max_arity,
                                "max_seq_len": args.max_seq_len,
                                "batch_size": args.batch_size,
                                "lr": args.lr,
                                "weight_decay": args.weight_decay,
                                "entity_soft": args.entity_soft,
                                "relation_soft": args.relation_soft,
                                "epochs": args.epochs,
                                "seed": args.seed,
                            },
                        },
                        ckpt_path,
                    )
                    print(
                        f"  -> Saved new best checkpoint to {ckpt_path} "
                        f"(valid ht MRR={best_valid_mrr:.4f})"
                    )

        peak_vram_gb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
            if device.type == "cuda"
            else 0.0
        )
        sec_per_epoch = total_train_sec / max(1, args.epochs)

        print(
            f"\n[{tag}] Loading best checkpoint (epoch {best_valid_epoch}, "
            f"valid ht MRR={best_valid_mrr:.4f})..."
        )
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        incompat = model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
        assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0, (
            f"State dict mismatch reloading {tag}: {incompat}"
        )
        model.to(device)

    test_t0 = time.perf_counter()
    test_results = evaluate_all_protocols(
        model, test_loader, test_dataset.features, eval_ctx, device
    )
    test_dt = time.perf_counter() - test_t0
    print(format_eval_summary(test_results, title=f"{tag} Test Results (eval {test_dt:.1f}s)"))

    step1_payload = {
        "model": tag,
        "dataset": "wd50k_100",
        "use_global": False,
        "ckpt_path": os.path.abspath(ckpt_path),
        "num_params": int(num_params),
        "sec_per_epoch": round(float(sec_per_epoch), 3),
        "total_train_sec": round(float(total_train_sec), 2),
        "test_eval_sec": round(float(test_dt), 2),
        "peak_vram_gb": round(float(peak_vram_gb), 3),
        "best_valid_epoch": int(best_valid_epoch),
        "best_valid_mrr": float(best_valid_mrr),
        "valid_history": valid_history,
        "test_metrics": test_results,
    }

    # Save standalone Step 1 JSON immediately for durability
    local_json_path = os.path.join(args.output_dir, "unihr_local_wd50k100_results.json")
    with open(local_json_path, "w", encoding="utf-8") as fw:
        json.dump(step1_payload, fw, indent=2)
    print(f"[{tag}] Saved standalone Step 1 JSON to {local_json_path}")

    return model, step1_payload, test_loader, test_dataset


def load_pretrained_unihr_full(
    ckpt_path: str,
    vocabulary: Vocabulary,
    full_train_examples: Sequence[NaryExample],
    device: torch.device,
) -> Tuple[UniHRModel, Dict]:
    """Rebuild exact train-only graph and load best_unihr_wd50k100.pt with strict=True."""
    print(f"\n[UniHR-Full] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})

    hidden_dim = int(ckpt_args.get("hidden_dim", 200))
    global_layers = int(ckpt_args.get("global_layers", 2))
    global_heads = int(ckpt_args.get("global_heads", 4))
    global_dropout = float(ckpt_args.get("global_dropout", 0.1))
    global_activation = str(ckpt_args.get("global_activation", "elu"))
    local_layers = int(ckpt_args.get("local_layers", 2))
    local_heads = int(ckpt_args.get("local_heads", 4))
    local_dropout = float(ckpt_args.get("local_dropout", 0.1))
    decoder_activation = str(ckpt_args.get("decoder_activation", "gelu"))
    ffn_mult = int(ckpt_args.get("ffn_mult", 2))
    hyperedge_dropout = float(ckpt_args.get("hyperedge_dropout", 0.1))

    g_t0 = time.perf_counter()
    graph_data = build_unihr_graph(vocabulary, full_train_examples, hyperedge_dropout)
    g_dt = time.perf_counter() - g_t0
    print(
        f"[UniHR-Full] Rebuilt exact train-only graph in {g_dt:.2f}s "
        f"(train_facts={len(full_train_examples):,}, hyperedge_dropout={hyperedge_dropout}): "
        f"nodes={graph_data['num_nodes']:,}, selected_hyperedges={graph_data['selected']:,}, "
        f"gat_edges={graph_data['gat_src'].numel():,}, comp_edges={graph_data['comp_src'].numel():,}"
    )

    model = UniHRModel(
        graph_data=graph_data,
        ent_num=vocabulary.num_entities,
        rel_num=vocabulary.num_relations,
        vocab_size=vocabulary.vocab_size,
        hidden_dim=hidden_dim,
        global_layers=global_layers,
        global_heads=global_heads,
        global_dropout=global_dropout,
        global_activation=global_activation,
        local_layers=local_layers,
        local_heads=local_heads,
        local_dropout=local_dropout,
        decoder_activation=decoder_activation,
        use_global=True,
        ffn_mult=ffn_mult,
    )

    incompat = model.load_state_dict(ckpt["model_state_dict"], strict=True)
    assert len(incompat.missing_keys) == 0, f"UniHR-Full missing keys: {incompat.missing_keys}"
    assert len(incompat.unexpected_keys) == 0, (
        f"UniHR-Full unexpected keys: {incompat.unexpected_keys}"
    )
    print("[UniHR-Full] strict=True load_state_dict verified: 0 missing, 0 unexpected keys.")

    model = model.to(device)
    model.eval()

    meta = {
        "loaded": True,
        "ckpt_path": os.path.abspath(ckpt_path),
        "ckpt_epoch": int(ckpt.get("epoch", -1)),
        "ckpt_best_valid_mrr": float(ckpt.get("best_valid_mrr", -1.0)),
        "num_params": count_trainable_params(model),
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
        "graph_meta": {
            "train_facts": int(len(full_train_examples)),
            "hyperedge_dropout": float(hyperedge_dropout),
            "num_nodes": int(graph_data["num_nodes"]),
            "selected_hyperedges": int(graph_data["selected"]),
            "gat_edges": int(graph_data["gat_src"].numel()),
            "comp_edges": int(graph_data["comp_src"].numel()),
        },
        "arch": {
            "hidden_dim": hidden_dim,
            "global_layers": global_layers,
            "global_heads": global_heads,
            "global_dropout": global_dropout,
            "global_activation": global_activation,
            "local_layers": local_layers,
            "local_heads": local_heads,
            "local_dropout": local_dropout,
            "decoder_activation": decoder_activation,
            "ffn_mult": ffn_mult,
        },
    }
    return model, meta


def load_pretrained_gran_hete(
    ckpt_path: str,
    vocabulary: Vocabulary,
    max_arity: int,
    device: torch.device,
) -> Tuple[GRANHeteModel, Dict]:
    """Load best_gran_wd50k100.pt with strict=True verification."""
    print(f"\n[GRAN-hete] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})

    num_layers = int(ckpt_args.get("num_layers", 12))
    num_heads = int(ckpt_args.get("num_heads", 4))
    hidden_dim = int(ckpt_args.get("hidden_dim", 256))
    ffn_mult = int(ckpt_args.get("ffn_mult", 4))
    dropout = float(ckpt_args.get("dropout", 0.1))
    ckpt_max_arity = int(ckpt_args.get("max_arity", max_arity))

    model = GRANHeteModel(
        vocab_size=vocabulary.vocab_size,
        max_arity=ckpt_max_arity,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        ffn_mult=ffn_mult,
        dropout=dropout,
    )

    incompat = model.load_state_dict(ckpt["model_state_dict"], strict=True)
    assert len(incompat.missing_keys) == 0, f"GRAN-hete missing keys: {incompat.missing_keys}"
    assert len(incompat.unexpected_keys) == 0, (
        f"GRAN-hete unexpected keys: {incompat.unexpected_keys}"
    )
    print("[GRAN-hete] strict=True load_state_dict verified: 0 missing, 0 unexpected keys.")

    model = model.to(device)
    model.eval()

    meta = {
        "loaded": True,
        "ckpt_path": os.path.abspath(ckpt_path),
        "ckpt_epoch": int(ckpt.get("epoch", -1)),
        "ckpt_best_valid_mrr": float(ckpt.get("best_valid_mrr", -1.0)),
        "num_params": count_trainable_params(model),
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
        "arch": {
            "num_layers": num_layers,
            "num_heads": num_heads,
            "hidden_dim": hidden_dim,
            "ffn_mult": ffn_mult,
            "dropout": dropout,
            "max_arity": ckpt_max_arity,
        },
    }
    return model, meta


def _pairs_to_ordered_aux(
    pairs: Sequence[Tuple[str, str]],
) -> Optional["collections.OrderedDict[str, List[str]]"]:
    """Rebuild canonical sorted OrderedDict auxiliary_info from (attr, val) pairs."""
    if not pairs:
        return None
    grouped: Dict[str, List[str]] = collections.defaultdict(list)
    for attr, val in pairs:
        grouped[attr].append(val)
    aux: "collections.OrderedDict[str, List[str]]" = collections.OrderedDict()
    for attr in sorted(grouped.keys()):
        aux[attr] = sorted(grouped[attr])
    return aux


def build_attr_to_vals(all_json_path: str) -> Tuple[Dict[str, List[str]], int]:
    """Map each qualifier attribute key in all.json to its sorted unique entity values."""
    all_examples, _ = read_examples(all_json_path, max_arity=None)
    attr_sets: Dict[str, set] = collections.defaultdict(set)
    for ex in all_examples:
        if ex.auxiliary_info:
            for attr, vals in ex.auxiliary_info.items():
                attr_sets[attr].update(vals)
    attr_to_vals = {attr: sorted(vals) for attr, vals in sorted(attr_sets.items())}
    num_singletons = sum(1 for vals in attr_to_vals.values() if len(vals) <= 1)
    return attr_to_vals, num_singletons


def build_perturbed_test_sets(
    test_examples: Sequence[NaryExample],
    attr_to_vals: Dict[str, List[str]],
    vocabulary: Vocabulary,
    seed: int = 42,
) -> Tuple[Dict[str, List[NaryExample]], Dict]:
    """Construct deterministic orig / drop_1_qual / drop_all_qual / swap_1_qual test sets."""
    ent_start = 2 + vocabulary.num_relations
    all_entity_tokens = sorted(
        vocabulary.inv_vocab[i] for i in range(ent_start, vocabulary.vocab_size)
    )

    orig_examples = list(test_examples)

    # (b) drop_1_qual: remove 1 random (attr, val) pair per example
    rng_drop1 = random.Random(seed)
    drop_1_examples: List[NaryExample] = []
    for ex in orig_examples:
        pairs = (
            [(a, v) for a, vs in ex.auxiliary_info.items() for v in vs]
            if ex.auxiliary_info
            else []
        )
        if pairs:
            drop_idx = rng_drop1.randrange(len(pairs))
            new_pairs = pairs[:drop_idx] + pairs[drop_idx + 1 :]
        else:
            new_pairs = []
        new_aux = _pairs_to_ordered_aux(new_pairs)
        drop_1_examples.append(
            NaryExample(
                arity=2 + len(new_pairs),
                head=ex.head,
                relation=ex.relation,
                tail=ex.tail,
                auxiliary_info=new_aux,
            )
        )

    # (c) drop_all_qual: remove ALL qualifier pairs (binary triple, arity=2)
    drop_all_examples: List[NaryExample] = [
        NaryExample(
            arity=2,
            head=ex.head,
            relation=ex.relation,
            tail=ex.tail,
            auxiliary_info=None,
        )
        for ex in orig_examples
    ]

    # (d) swap_1_qual: type-consistent counterfactual swap of 1 random (attr, val) pair
    rng_swap1 = random.Random(seed)
    swap_1_examples: List[NaryExample] = []
    singleton_fallbacks = 0
    for ex in orig_examples:
        pairs = (
            [(a, v) for a, vs in ex.auxiliary_info.items() for v in vs]
            if ex.auxiliary_info
            else []
        )
        if pairs:
            swap_idx = rng_swap1.randrange(len(pairs))
            attr, orig_val = pairs[swap_idx]
            type_candidates = [v for v in attr_to_vals.get(attr, []) if v != orig_val]
            if type_candidates:
                existing_same_attr = (
                    set(ex.auxiliary_info.get(attr, [])) if ex.auxiliary_info else set()
                )
                non_dup = [v for v in type_candidates if v not in existing_same_attr]
                pool = non_dup if non_dup else type_candidates
                new_val = rng_swap1.choice(pool)
            else:
                singleton_fallbacks += 1
                while True:
                    cand = rng_swap1.choice(all_entity_tokens)
                    if cand != orig_val:
                        new_val = cand
                        break
            new_pairs = pairs[:swap_idx] + [(attr, new_val)] + pairs[swap_idx + 1 :]
            assert new_val != orig_val
        else:
            new_pairs = []
        new_aux = _pairs_to_ordered_aux(new_pairs)
        swap_1_examples.append(
            NaryExample(
                arity=2 + len(new_pairs),
                head=ex.head,
                relation=ex.relation,
                tail=ex.tail,
                auxiliary_info=new_aux,
            )
        )

    def _arity_dist(ex_list: Sequence[NaryExample]) -> Dict[str, int]:
        cnt = collections.Counter(ex.arity for ex in ex_list)
        return {str(k): int(cnt[k]) for k in sorted(cnt.keys())}

    perturbed = {
        "orig": orig_examples,
        "drop_1_qual": drop_1_examples,
        "drop_all_qual": drop_all_examples,
        "swap_1_qual": swap_1_examples,
    }
    meta = {
        "seed": int(seed),
        "num_examples": int(len(orig_examples)),
        "num_so_queries": int(2 * len(orig_examples)),
        "swap_1_qual_singleton_fallbacks": int(singleton_fallbacks),
        "arity_distributions": {
            cond: _arity_dist(exs) for cond, exs in perturbed.items()
        },
    }
    return perturbed, meta


class SOQueryDataset(Dataset):
    """Aligned S/O-only (pos in {0, 2}) dataset preserving 1-to-1 query indexing across conditions."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        examples: Sequence[NaryExample],
        max_arity: int = 24,
        max_seq_length: int = 47,
    ) -> None:
        self.vocabulary = vocabulary
        self.max_arity = max_arity
        self.max_seq_length = max_seq_length

        mask_token_id = vocabulary.vocab["[MASK]"]
        features: List[NaryFeature] = []
        feature_id = 0

        for example_id, example in enumerate(examples):
            orig_ids, orig_mask = encode_example_tokens(
                example, vocabulary, max_arity=max_arity, max_seq_length=max_seq_length
            )
            orig_h, orig_r, orig_t = orig_ids[0], orig_ids[1], orig_ids[2]
            for mask_pos in (0, 2):
                mask_label = orig_ids[mask_pos]
                masked_ids = orig_ids[:]
                masked_ids[mask_pos] = mask_token_id
                strict_key = tuple(orig_ids[x] for x in range(max_seq_length) if x != mask_pos)
                features.append(
                    NaryFeature(
                        feature_id=feature_id,
                        example_id=example_id,
                        input_ids=masked_ids,
                        input_mask=orig_mask,
                        mask_position=mask_pos,
                        mask_label=mask_label,
                        mask_type=1,
                        arity=example.arity,
                        orig_head_id=orig_h,
                        orig_rel_id=orig_r,
                        orig_tail_id=orig_t,
                        strict_key=strict_key,
                    )
                )
                feature_id += 1

        self.features = features
        self.input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
        self.token_mask = torch.tensor([f.input_mask for f in features], dtype=torch.bool)
        self.mask_position = torch.tensor([f.mask_position for f in features], dtype=torch.long)
        self.mask_label = torch.tensor([f.mask_label for f in features], dtype=torch.long)
        self.query_type = torch.tensor([f.mask_type for f in features], dtype=torch.int8)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return (
            self.input_ids[index],
            self.token_mask[index],
            self.mask_position[index],
            self.mask_label[index],
            self.query_type[index],
        )


@torch.no_grad()
def evaluate_so_condition(
    model: torch.nn.Module,
    cond_loader: DataLoader,
    orig_features: Sequence[NaryFeature],
    eval_ctx: EvalContext,
    device: torch.device,
) -> Dict[str, List[int]]:
    """Run S/O-only inference for one perturbation condition against aligned orig_features.

    Returns per-query lists (length = len(orig_features)):
      - ranks_osf:  ranks under orig_strict_filtered (identical rm_ids pool as orig)
      - ranks_osep: ranks under orig_strict_filtered + ENT_POS_FILTERED
      - ranks_rf:   ranks under relaxed_full (triple-only filter)
      - ranks_rep:  ranks under relaxed_ent_pos (triple-only + ENT_POS_FILTERED)
      - top1_osf:   argmax entity vocab ID under orig_strict_filtered
    """
    model.eval()
    ent_mask, rel_mask = build_vocab_masks(eval_ctx.vocabulary, device)
    non_so_mask = eval_ctx.non_so_entity_mask.to(device)
    neg_inf = float(-np.inf)

    ranks_osf_all: List[int] = []
    ranks_osep_all: List[int] = []
    ranks_rf_all: List[int] = []
    ranks_rep_all: List[int] = []
    top1_osf_all: List[int] = []

    global_idx = 0
    for batch in cond_loader:
        input_ids, token_mask, mask_position, mask_label, query_type = batch
        input_ids = input_ids.to(device, non_blocking=True)
        token_mask = token_mask.to(device, non_blocking=True)
        mask_position = mask_position.to(device, non_blocking=True)
        mask_label = mask_label.to(device, non_blocking=True)
        query_type = query_type.to(device, non_blocking=True)

        mask_output = make_output_mask(query_type, ent_mask, rel_mask)
        input_mask = token_mask.unsqueeze(2) & token_mask.unsqueeze(1)

        logits = model(input_ids, input_mask, mask_position, mask_output)
        if torch.isnan(logits).any():
            raise ValueError("NaN detected in stress-test evaluation logits!")

        bsz = logits.shape[0]
        b_range = torch.arange(bsz, device=device)
        base_scores = logits.float().masked_fill(~mask_output, neg_inf)
        target_scores = base_scores[b_range, mask_label]
        if torch.isnan(target_scores).any() or torch.isinf(target_scores).any():
            raise ValueError("Invalid (NaN/Inf) target score detected during stress-test eval!")

        batch_orig_feats = orig_features[global_idx : global_idx + bsz]

        # ---- (1) orig_strict_filtered: filter EXACT same rm_ids from original orig query ----
        osf_rows: List[int] = []
        osf_cols: List[int] = []
        rel_rows: List[int] = []
        rel_cols: List[int] = []

        for i, orig_feat in enumerate(batch_orig_feats):
            pos = orig_feat.mask_position
            target = orig_feat.mask_label

            gt_pos_map = eval_ctx.gt_strict.get(pos)
            if gt_pos_map is not None:
                rm_ids = gt_pos_map.get(orig_feat.strict_key)
                if rm_ids:
                    for x in rm_ids:
                        if x != target:
                            osf_rows.append(i)
                            osf_cols.append(x)

            if pos == 0:
                rm_rel = eval_ctx.gt_relaxed_head.get(
                    (orig_feat.orig_rel_id, orig_feat.orig_tail_id)
                )
            else:
                rm_rel = eval_ctx.gt_relaxed_tail.get(
                    (orig_feat.orig_head_id, orig_feat.orig_rel_id)
                )
            if rm_rel:
                for x in rm_rel:
                    if x != target:
                        rel_rows.append(i)
                        rel_cols.append(x)

        osf_scores = base_scores.clone()
        if osf_rows:
            r_t = torch.tensor(osf_rows, dtype=torch.long, device=device)
            c_t = torch.tensor(osf_cols, dtype=torch.long, device=device)
            osf_scores[r_t, c_t] = neg_inf

        ranks_osf = (osf_scores >= target_scores.unsqueeze(1)).sum(dim=1)
        if (ranks_osf < 1).any():
            raise AssertionError("Rank < 1 detected in orig_strict_filtered evaluation!")
        top1_osf = osf_scores.argmax(dim=1)

        # ---- (2) orig_strict_ent_pos ----
        osep_scores = osf_scores.clone()
        osep_scores[:, non_so_mask] = neg_inf
        osep_scores[b_range, mask_label] = target_scores
        ranks_osep = (osep_scores >= target_scores.unsqueeze(1)).sum(dim=1)
        if (ranks_osep < 1).any():
            raise AssertionError("Rank < 1 detected in orig_strict_ent_pos evaluation!")

        # ---- (3) relaxed_full ----
        rf_scores = base_scores.clone()
        if rel_rows:
            rr_t = torch.tensor(rel_rows, dtype=torch.long, device=device)
            rc_t = torch.tensor(rel_cols, dtype=torch.long, device=device)
            rf_scores[rr_t, rc_t] = neg_inf
        ranks_rf = (rf_scores >= target_scores.unsqueeze(1)).sum(dim=1)
        if (ranks_rf < 1).any():
            raise AssertionError("Rank < 1 detected in relaxed_full evaluation!")

        # ---- (4) relaxed_ent_pos ----
        rep_scores = rf_scores
        rep_scores[:, non_so_mask] = neg_inf
        rep_scores[b_range, mask_label] = target_scores
        ranks_rep = (rep_scores >= target_scores.unsqueeze(1)).sum(dim=1)
        if (ranks_rep < 1).any():
            raise AssertionError("Rank < 1 detected in relaxed_ent_pos evaluation!")

        ranks_osf_all.extend(ranks_osf.cpu().tolist())
        ranks_osep_all.extend(ranks_osep.cpu().tolist())
        ranks_rf_all.extend(ranks_rf.cpu().tolist())
        ranks_rep_all.extend(ranks_rep.cpu().tolist())
        top1_osf_all.extend(top1_osf.cpu().tolist())

        global_idx += bsz

    assert global_idx == len(orig_features), (
        f"Evaluated {global_idx} queries != expected {len(orig_features)}"
    )
    return {
        "ranks_osf": ranks_osf_all,
        "ranks_osep": ranks_osep_all,
        "ranks_rf": ranks_rf_all,
        "ranks_rep": ranks_rep_all,
        "top1_osf": top1_osf_all,
    }


def _summarize_protocol_bundle(raw: Dict[str, List[int]], indices: Sequence[int]) -> Dict[str, Dict]:
    return {
        "orig_strict_filtered": _summarize_ranks([raw["ranks_osf"][i] for i in indices]),
        "orig_strict_ent_pos": _summarize_ranks([raw["ranks_osep"][i] for i in indices]),
        "relaxed_full": _summarize_ranks([raw["ranks_rf"][i] for i in indices]),
        "relaxed_ent_pos": _summarize_ranks([raw["ranks_rep"][i] for i in indices]),
    }


def _compute_flip_metrics(
    orig_raw: Dict[str, List[int]],
    pert_raw: Dict[str, List[int]],
    indices: Sequence[int],
) -> Dict:
    total = len(indices)
    if total == 0:
        return {
            "total_count": 0,
            "flipped_count": 0,
            "top1_flip_rate": None,
            "top1_flip_rate_pct": None,
            "orig_correct_count": 0,
            "flipped_orig_correct_count": 0,
            "top1_flip_rate_on_orig_correct": None,
            "top1_flip_rate_on_orig_correct_pct": None,
            "h1_loss_on_orig_correct_pct": None,
        }

    orig_top1 = orig_raw["top1_osf"]
    pert_top1 = pert_raw["top1_osf"]
    orig_ranks = orig_raw["ranks_osf"]
    pert_ranks = pert_raw["ranks_osf"]

    flipped = sum(1 for i in indices if pert_top1[i] != orig_top1[i])
    orig_correct_indices = [i for i in indices if orig_ranks[i] == 1]
    orig_correct_cnt = len(orig_correct_indices)

    if orig_correct_cnt > 0:
        flipped_correct = sum(
            1 for i in orig_correct_indices if pert_top1[i] != orig_top1[i]
        )
        h1_lost = sum(1 for i in orig_correct_indices if pert_ranks[i] > 1)
        flip_correct_rate = flipped_correct / orig_correct_cnt
        h1_loss_pct = 100.0 * (h1_lost / orig_correct_cnt)
    else:
        flipped_correct = 0
        flip_correct_rate = None
        h1_loss_pct = None

    flip_rate = flipped / total
    return {
        "total_count": int(total),
        "flipped_count": int(flipped),
        "top1_flip_rate": float(flip_rate),
        "top1_flip_rate_pct": float(100.0 * flip_rate),
        "orig_correct_count": int(orig_correct_cnt),
        "flipped_orig_correct_count": int(flipped_correct),
        "top1_flip_rate_on_orig_correct": (
            float(flip_correct_rate) if flip_correct_rate is not None else None
        ),
        "top1_flip_rate_on_orig_correct_pct": (
            float(100.0 * flip_correct_rate) if flip_correct_rate is not None else None
        ),
        "h1_loss_on_orig_correct_pct": (
            float(h1_loss_pct) if h1_loss_pct is not None else None
        ),
    }


def _compute_delta_vs_orig(orig_bundle: Dict[str, Dict], pert_bundle: Dict[str, Dict]) -> Dict:
    deltas: Dict[str, Dict] = {}
    for proto in ("orig_strict_filtered", "orig_strict_ent_pos", "relaxed_full", "relaxed_ent_pos"):
        o = orig_bundle[proto]
        p = pert_bundle[proto]
        if o["count"] == 0 or p["count"] == 0:
            deltas[proto] = {"mrr": None, "hits1": None, "hits10": None}
        else:
            deltas[proto] = {
                "mrr": float(p["mrr"] - o["mrr"]),
                "hits1": float(p["hits1"] - o["hits1"]),
                "hits10": float(p["hits10"] - o["hits10"]),
            }
    return deltas


def run_stress_tests(
    models_dict: Dict[str, Tuple[torch.nn.Module, Optional[float]]],
    perturbed_sets: Dict[str, List[NaryExample]],
    vocabulary: Vocabulary,
    eval_ctx: EvalContext,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict:
    """Run Step 3 qualifier perturbation & counterfactual stress tests for all models."""
    conditions = ("orig", "drop_1_qual", "drop_all_qual", "swap_1_qual")
    pin_mem = device.type == "cuda"

    so_datasets: Dict[str, SOQueryDataset] = {}
    so_loaders: Dict[str, DataLoader] = {}
    for cond in conditions:
        ds = SOQueryDataset(
            vocabulary=vocabulary,
            examples=perturbed_sets[cond],
            max_arity=args.max_arity,
            max_seq_length=args.max_seq_len,
        )
        so_datasets[cond] = ds
        so_loaders[cond] = DataLoader(
            ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )

    orig_features = so_datasets["orig"].features
    n_queries = len(orig_features)
    all_indices = list(range(n_queries))

    arity_buckets = ("arity_3", "arity_4", "arity_5plus")
    arity_index_map: Dict[str, List[int]] = {ak: [] for ak in arity_buckets}
    for idx, feat in enumerate(orig_features):
        ab = _arity_bucket(feat.arity)
        if ab is not None:
            arity_index_map[ab].append(idx)

    model_results: Dict[str, Dict] = {}
    summary_rows: List[Dict] = []

    for model_name, (model, ref_strict_full_ht_mrr) in models_dict.items():
        print(f"\n================ Stress Tests: {model_name} ================")
        model.to(device)
        model.eval()

        raw_by_cond: Dict[str, Dict[str, List[int]]] = {}
        cond_eval_sec: Dict[str, float] = {}
        for cond in conditions:
            t0 = time.perf_counter()
            raw_by_cond[cond] = evaluate_so_condition(
                model=model,
                cond_loader=so_loaders[cond],
                orig_features=orig_features,
                eval_ctx=eval_ctx,
                device=device,
            )
            dt = time.perf_counter() - t0
            cond_eval_sec[cond] = round(dt, 2)

        # Free GPU memory before next model
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        orig_raw = raw_by_cond["orig"]
        orig_overall = _summarize_protocol_bundle(orig_raw, all_indices)
        orig_per_arity = {
            ak: _summarize_protocol_bundle(orig_raw, arity_index_map[ak])
            for ak in arity_buckets
        }

        mrr_diff = None
        if ref_strict_full_ht_mrr is not None and orig_overall["orig_strict_filtered"]["mrr"] is not None:
            mrr_diff = abs(float(orig_overall["orig_strict_filtered"]["mrr"]) - float(ref_strict_full_ht_mrr))
            print(
                f"[{model_name}] Alignment check (orig_strict_filtered vs full eval strict_full ht MRR): "
                f"abs_diff={mrr_diff:.6e}"
            )
            if mrr_diff > 1e-4:
                raise AssertionError(
                    f"Alignment mismatch for {model_name}: {orig_overall['orig_strict_filtered']['mrr']:.6f} "
                    f"vs {ref_strict_full_ht_mrr:.6f}"
                )

        per_cond_out: Dict[str, Dict] = {}
        for cond in conditions:
            overall = (
                orig_overall
                if cond == "orig"
                else _summarize_protocol_bundle(raw_by_cond[cond], all_indices)
            )
            per_arity_out: Dict[str, Dict] = {}
            for ak in arity_buckets:
                idxs = arity_index_map[ak]
                ab_bundle = (
                    orig_per_arity[ak]
                    if cond == "orig"
                    else _summarize_protocol_bundle(raw_by_cond[cond], idxs)
                )
                entry = dict(ab_bundle)
                if cond != "orig":
                    entry["delta_vs_orig"] = _compute_delta_vs_orig(orig_per_arity[ak], ab_bundle)
                    entry["flip_metrics"] = _compute_flip_metrics(orig_raw, raw_by_cond[cond], idxs)
                per_arity_out[ak] = entry

            cond_entry: Dict = {
                "eval_sec": cond_eval_sec[cond],
                "overall": overall,
                "per_orig_arity": per_arity_out,
            }
            if cond == "orig":
                cond_entry["sanity_abs_diff_vs_clean_eval"] = mrr_diff
            else:
                cond_entry["delta_vs_orig"] = _compute_delta_vs_orig(orig_overall, overall)
                cond_entry["flip_metrics"] = _compute_flip_metrics(
                    orig_raw, raw_by_cond[cond], all_indices
                )

            per_cond_out[cond] = cond_entry

            # Flat summary row
            osf = overall["orig_strict_filtered"]
            rf = overall["relaxed_full"]
            rep = overall["relaxed_ent_pos"]
            fl = cond_entry.get("flip_metrics")
            summary_rows.append(
                {
                    "model": model_name,
                    "condition": cond,
                    "n_queries": osf["count"],
                    "orig_strict_mrr": osf["mrr"],
                    "orig_strict_h1": osf["hits1"],
                    "orig_strict_h10": osf["hits10"],
                    "relaxed_full_mrr": rf["mrr"],
                    "relaxed_full_h1": rf["hits1"],
                    "relaxed_full_h10": rf["hits10"],
                    "relaxed_ent_pos_mrr": rep["mrr"],
                    "relaxed_ent_pos_h1": rep["hits1"],
                    "relaxed_ent_pos_h10": rep["hits10"],
                    "top1_flip_rate_pct": fl["top1_flip_rate_pct"] if fl else 0.0,
                    "top1_flip_rate_on_orig_correct_pct": (
                        fl["top1_flip_rate_on_orig_correct_pct"] if fl else 0.0
                    ),
                }
            )

        model_results[model_name] = per_cond_out

    return {
        "conditions": list(conditions),
        "num_so_queries": int(n_queries),
        "orig_arity_query_counts": {ak: int(len(arity_index_map[ak])) for ak in arity_buckets},
        "models": model_results,
        "summary_table": summary_rows,
    }


def print_stress_test_tables(stress_results: Dict) -> None:
    """Pretty-print overall and per-original-arity stress-test comparison tables."""
    def f4(x: Optional[float]) -> str:
        return "   N/A" if x is None else f"{x:.4f}"

    def fp(x: Optional[float]) -> str:
        return "   N/A" if x is None else f"{x:6.2f}%"

    print("\n" + "=" * 124)
    print("PART 2A STRESS-TEST SUMMARY (S/O Queries, orig_strict_filtered / relaxed_full / relaxed_ent_pos)")
    print("=" * 124)
    header = (
        f"{'Model':<16} {'Condition':<14} | "
        f"{'OSF MRR':>7} {'OSF H@1':>7} {'OSF H10':>7} | "
        f"{'RF MRR':>7} {'RF H@1':>7} {'RF H10':>7} | "
        f"{'REP MRR':>7} | {'Flip%':>7} {'Flip@C%':>8}"
    )
    print(header)
    print("-" * 124)
    for row in stress_results["summary_table"]:
        print(
            f"{row['model']:<16} {row['condition']:<14} | "
            f"{f4(row['orig_strict_mrr']):>7} {f4(row['orig_strict_h1']):>7} {f4(row['orig_strict_h10']):>7} | "
            f"{f4(row['relaxed_full_mrr']):>7} {f4(row['relaxed_full_h1']):>7} {f4(row['relaxed_full_h10']):>7} | "
            f"{f4(row['relaxed_ent_pos_mrr']):>7} | "
            f"{fp(row['top1_flip_rate_pct']):>7} {fp(row['top1_flip_rate_on_orig_correct_pct']):>8}"
        )

    for cond in ("drop_all_qual", "swap_1_qual"):
        print("\n" + "-" * 114)
        print(f"PER-ORIGINAL-ARITY SLICE: {cond}")
        print("-" * 114)
        print(
            f"{'Model':<16} {'Arity':<12} {'N':>6} | "
            f"{'OSF MRR':>7} {'dMRR':>8} {'OSF H@1':>7} | "
            f"{'RF MRR':>7} {'REP MRR':>7} | {'Flip%':>7} {'Flip@C%':>8}"
        )
        for model_name, mdata in stress_results["models"].items():
            for ak in ("arity_3", "arity_4", "arity_5plus"):
                sl = mdata[cond]["per_orig_arity"][ak]
                osf = sl["orig_strict_filtered"]
                rf = sl["relaxed_full"]
                rep = sl["relaxed_ent_pos"]
                dmrr = sl["delta_vs_orig"]["orig_strict_filtered"]["mrr"]
                fl = sl["flip_metrics"]
                dmrr_str = "     N/A" if dmrr is None else f"{dmrr:+.4f}"
                print(
                    f"{model_name:<16} {ak:<12} {osf['count']:>6} | "
                    f"{f4(osf['mrr']):>7} {dmrr_str:>8} {f4(osf['hits1']):>7} | "
                    f"{f4(rf['mrr']):>7} {f4(rep['mrr']):>7} | "
                    f"{fp(fl['top1_flip_rate_pct']):>7} {fp(fl['top1_flip_rate_on_orig_correct_pct']):>8}"
                )
    print("=" * 124)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Part 2A: Transductive Local vs Global deep analysis on WD50K(100)"
    )
    parser.add_argument(
        "--data_dir", type=str, default="/kaggle/input/dm-nary-kg-data/wd50k_100"
    )
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--max_arity", type=int, default=24)
    parser.add_argument("--max_seq_len", type=int, default=47)

    # Pretrained checkpoint paths (optional; defaults to recursive search under /kaggle/input)
    parser.add_argument("--unihr_ckpt", type=str, default=None)
    parser.add_argument("--gran_ckpt", type=str, default=None)
    parser.add_argument(
        "--local_ckpt",
        type=str,
        default=None,
        help="Optional existing best_unihr_local_wd50k100.pt to skip Step 1 retraining",
    )
    parser.add_argument("--ckpt_search_root", type=str, default="/kaggle/input")

    # Step 1: UniHR-LocalOnly (use_global=False) hyperparameters
    parser.add_argument("--hidden_dim", type=int, default=200)
    parser.add_argument("--local_layers", type=int, default=2)
    parser.add_argument("--local_heads", type=int, default=4)
    parser.add_argument("--local_dropout", type=float, default=0.1)
    parser.add_argument("--decoder_activation", type=str, default="gelu")
    parser.add_argument("--ffn_mult", type=int, default=2)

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
        "--smoke_test",
        action="store_true",
        help="2 epochs on 64 train / 32 valid / 32 test facts; skips missing external checkpoints cleanly",
    )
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
    print(f"[Part2A] Resolved data_dir: {data_dir}")
    print(f"[Part2A] Output dir: {os.path.abspath(args.output_dir)}")
    print(f"[Part2A] Device: {device} | smoke_test={args.smoke_test}")

    vocabulary = Vocabulary(os.path.join(data_dir, "vocab.txt"))
    print(
        f"[Part2A] Vocab loaded: size={vocabulary.vocab_size}, "
        f"relations={vocabulary.num_relations}, entities={vocabulary.num_entities}"
    )

    full_train_examples, _ = read_examples(os.path.join(data_dir, "train.json"), args.max_arity)
    valid_examples, _ = read_examples(os.path.join(data_dir, "valid.json"), args.max_arity)
    test_examples, _ = read_examples(os.path.join(data_dir, "test.json"), args.max_arity)

    train_examples = full_train_examples
    if args.smoke_test:
        print("[Part2A] SMOKE TEST MODE: 2 epochs on 64 train / 32 valid / 32 test facts")
        train_examples = full_train_examples[:64]
        valid_examples = valid_examples[:32]
        test_examples = test_examples[:32]
        args.epochs = 2
        args.eval_every = 1
        args.batch_size = min(args.batch_size, 64)
        args.eval_batch_size = min(args.eval_batch_size, 64)
        args.num_workers = 0

    all_json_path = os.path.join(data_dir, "all.json")
    eval_ctx = EvalContext(
        all_json_path=all_json_path,
        vocabulary=vocabulary,
        max_arity=args.max_arity,
        max_seq_length=args.max_seq_len,
    )
    print(
        f"[Part2A] EvalContext ready: S/O entities={eval_ctx.num_so_entities}, "
        f"non-S/O entities masked under ENT_POS_FILTERED={eval_ctx.num_non_so_entities}"
    )

    # =========================================================================
    # STEP 1: Train UniHR-LocalOnly (use_global=False)
    # =========================================================================
    print("\n==================== STEP 1: Train UniHR-LocalOnly ====================")
    local_model, step1_payload, test_loader, test_dataset = train_unihr_local_only(
        args=args,
        vocabulary=vocabulary,
        train_examples=train_examples,
        valid_examples=valid_examples,
        test_examples=test_examples,
        eval_ctx=eval_ctx,
        device=device,
    )
    local_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # STEP 2: Load pretrained Table 1 checkpoints & run clean test sanity checks
    # =========================================================================
    print("\n==================== STEP 2: Load Pretrained Checkpoints ====================")
    search_roots = [args.ckpt_search_root, "/kaggle/input", args.output_dir]
    unihr_ckpt_path = resolve_checkpoint(args.unihr_ckpt, "best_unihr_wd50k100.pt", search_roots)
    gran_ckpt_path = resolve_checkpoint(args.gran_ckpt, "best_gran_wd50k100.pt", search_roots)

    step2_payload: Dict[str, Dict] = {}
    stress_models: Dict[str, Tuple[torch.nn.Module, Optional[float]]] = {}

    # 2a. UniHR-Full
    if unihr_ckpt_path is None:
        if args.smoke_test:
            print(
                "[Part2A][WARN] best_unihr_wd50k100.pt not found — skipping UniHR-Full in --smoke_test mode."
            )
            step2_payload["UniHR-Full"] = {"loaded": False, "ckpt_path": None}
        else:
            raise FileNotFoundError(
                f"Could not locate best_unihr_wd50k100.pt (explicit={args.unihr_ckpt!r}, "
                f"search_roots={search_roots})."
            )
    else:
        unihr_full_model, unihr_meta = load_pretrained_unihr_full(
            ckpt_path=unihr_ckpt_path,
            vocabulary=vocabulary,
            full_train_examples=full_train_examples,
            device=device,
        )
        t0 = time.perf_counter()
        unihr_test_res = evaluate_all_protocols(
            unihr_full_model, test_loader, test_dataset.features, eval_ctx, device
        )
        eval_dt = time.perf_counter() - t0
        print(
            format_eval_summary(
                unihr_test_res, title=f"UniHR-Full Sanity Check (eval {eval_dt:.1f}s)"
            )
        )
        obs_mrr = float(unihr_test_res["strict_full"]["ht"]["mrr"])
        exp_mrr = EXPECTED_TABLE1_MRR["UniHR-Full"]
        unihr_meta["eval_sec"] = round(eval_dt, 2)
        unihr_meta["expected_strict_full_ht_mrr"] = exp_mrr
        unihr_meta["sanity_abs_diff_vs_expected"] = round(abs(obs_mrr - exp_mrr), 6)
        unihr_meta["test_metrics"] = unihr_test_res
        step2_payload["UniHR-Full"] = unihr_meta
        print(
            f"[UniHR-Full] Clean test strict_full S/O MRR = {obs_mrr:.4f} "
            f"(expected ~{exp_mrr:.4f}, |diff|={abs(obs_mrr - exp_mrr):.4f})"
        )
        unihr_full_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        stress_models["UniHR-Full"] = (unihr_full_model, obs_mrr)

    # Always include UniHR-LocalOnly right after UniHR-Full in stress_models order
    local_clean_mrr = float(step1_payload["test_metrics"]["strict_full"]["ht"]["mrr"])
    stress_models["UniHR-LocalOnly"] = (local_model, local_clean_mrr)

    # 2b. GRAN-hete
    if gran_ckpt_path is None:
        if args.smoke_test:
            print(
                "[Part2A][WARN] best_gran_wd50k100.pt not found — skipping GRAN-hete in --smoke_test mode."
            )
            step2_payload["GRAN-hete"] = {"loaded": False, "ckpt_path": None}
        else:
            raise FileNotFoundError(
                f"Could not locate best_gran_wd50k100.pt (explicit={args.gran_ckpt!r}, "
                f"search_roots={search_roots})."
            )
    else:
        gran_model, gran_meta = load_pretrained_gran_hete(
            ckpt_path=gran_ckpt_path,
            vocabulary=vocabulary,
            max_arity=args.max_arity,
            device=device,
        )
        t0 = time.perf_counter()
        gran_test_res = evaluate_all_protocols(
            gran_model, test_loader, test_dataset.features, eval_ctx, device
        )
        eval_dt = time.perf_counter() - t0
        print(
            format_eval_summary(
                gran_test_res, title=f"GRAN-hete Sanity Check (eval {eval_dt:.1f}s)"
            )
        )
        obs_mrr = float(gran_test_res["strict_full"]["ht"]["mrr"])
        exp_mrr = EXPECTED_TABLE1_MRR["GRAN-hete"]
        gran_meta["eval_sec"] = round(eval_dt, 2)
        gran_meta["expected_strict_full_ht_mrr"] = exp_mrr
        gran_meta["sanity_abs_diff_vs_expected"] = round(abs(obs_mrr - exp_mrr), 6)
        gran_meta["test_metrics"] = gran_test_res
        step2_payload["GRAN-hete"] = gran_meta
        print(
            f"[GRAN-hete] Clean test strict_full S/O MRR = {obs_mrr:.4f} "
            f"(expected ~{exp_mrr:.4f}, |diff|={abs(obs_mrr - exp_mrr):.4f})"
        )
        gran_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        stress_models["GRAN-hete"] = (gran_model, obs_mrr)

    # =========================================================================
    # STEP 3: Qualifier Perturbation & Counterfactual Stress Tests
    # =========================================================================
    print("\n==================== STEP 3: Qualifier Stress Tests ====================")
    attr_to_vals, num_singleton_attrs = build_attr_to_vals(all_json_path)
    print(
        f"[Part2A] Built attr_to_vals from all.json: {len(attr_to_vals)} unique qualifier attrs "
        f"({num_singleton_attrs} singletons -> random-entity fallback)"
    )

    perturbed_sets, pert_meta = build_perturbed_test_sets(
        test_examples=test_examples,
        attr_to_vals=attr_to_vals,
        vocabulary=vocabulary,
        seed=args.seed,
    )
    pert_meta["num_unique_qualifier_attrs_all_json"] = int(len(attr_to_vals))
    pert_meta["num_singleton_attrs_all_json"] = int(num_singleton_attrs)
    print(
        f"[Part2A] Built perturbed test sets (seed={args.seed}, n_facts={len(test_examples)}, "
        f"n_so_queries={2 * len(test_examples)}, "
        f"swap_1_qual singleton fallbacks={pert_meta['swap_1_qual_singleton_fallbacks']})"
    )

    stress_results = run_stress_tests(
        models_dict=stress_models,
        perturbed_sets=perturbed_sets,
        vocabulary=vocabulary,
        eval_ctx=eval_ctx,
        args=args,
        device=device,
    )
    stress_results["perturbation_meta"] = pert_meta
    print_stress_test_tables(stress_results)

    # =========================================================================
    # STEP 4: Save Complete Structured JSON
    # =========================================================================
    test_arity_fact_counts = {
        "arity_3": sum(1 for ex in test_examples if ex.arity == 3),
        "arity_4": sum(1 for ex in test_examples if ex.arity == 4),
        "arity_5plus": sum(1 for ex in test_examples if ex.arity >= 5),
    }

    final_payload = {
        "experiment": "part2a_transductive_local_vs_global",
        "dataset": "wd50k_100",
        "smoke_test": bool(args.smoke_test),
        "config": vars(args),
        "dataset_stats": {
            "vocab_size": int(vocabulary.vocab_size),
            "num_relations": int(vocabulary.num_relations),
            "num_entities": int(vocabulary.num_entities),
            "num_full_train_facts": int(len(full_train_examples)),
            "num_train_facts_used_step1": int(len(train_examples)),
            "num_valid_facts": int(len(valid_examples)),
            "num_test_facts": int(len(test_examples)),
            "num_test_so_queries": int(2 * len(test_examples)),
            "num_so_entities": int(eval_ctx.num_so_entities),
            "num_non_so_entities_masked": int(eval_ctx.num_non_so_entities),
            "test_arity_fact_counts": test_arity_fact_counts,
        },
        "step1_unihr_local_only": step1_payload,
        "step2_pretrained_sanity": step2_payload,
        "step3_stress_tests": stress_results,
    }

    out_json_path = os.path.join(args.output_dir, "part2a_transductive_lg_results.json")
    with open(out_json_path, "w", encoding="utf-8") as fw:
        json.dump(final_payload, fw, indent=2)
    print(f"\n[Part2A] Saved complete structured results JSON to {os.path.abspath(out_json_path)}")


if __name__ == "__main__":
    main()
