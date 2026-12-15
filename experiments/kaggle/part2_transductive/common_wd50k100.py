#!/usr/bin/env python3
"""Shared data loading, dataset utilities, and 4-protocol evaluation for WD50K(100).

Implements unified, vectorized, NumPy 2.x compatible (`np.inf`) evaluation across:
  (a) strict_full:     Strict context-aware filter (full fact key in all.json), full entity pool
  (b) strict_ent_pos:  Strict context-aware filter + StarE ENT_POS_FILTERED (S/O-only entity pool)
  (c) relaxed_full:    Relaxed triple-only filter (h,r,?) / (?,r,o) in all.json, full entity pool
  (d) relaxed_ent_pos: Relaxed triple-only filter + StarE ENT_POS_FILTERED

Also computes per-arity (arity == 3, arity == 4, arity >= 5) breakdowns for S/O (`ht`)
and All-entity (`entity`) under `strict_full` and `strict_ent_pos`.
"""

import collections
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

REQUIRED_DATA_FILES = ("train.json", "valid.json", "test.json", "all.json", "vocab.txt")


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("yes", "true", "t", "y", "1"):
        return True
    if s in ("no", "false", "f", "n", "0"):
        return False
    raise ValueError(f"Invalid boolean value: {v!r}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _has_all_required_files(path: str) -> bool:
    return os.path.isdir(path) and all(
        os.path.isfile(os.path.join(path, fname)) for fname in REQUIRED_DATA_FILES
    )


def resolve_data_dir(data_dir: str = "/kaggle/input/dm-nary-kg-data/wd50k_100") -> str:
    """Locate the directory containing train/valid/test/all.json and vocab.txt.

    Checks `data_dir` directly first, then searches recursively inside `data_dir`,
    its parent `/kaggle/input/dm-nary-kg-data`, and `/kaggle/input` if Kaggle extracted
    into a nested directory.
    """
    candidates_to_check = [data_dir]
    if _has_all_required_files(data_dir):
        return os.path.abspath(data_dir)

    search_roots = []
    if os.path.isdir(data_dir):
        search_roots.append(data_dir)
    parent = os.path.dirname(os.path.normpath(data_dir))
    if parent and os.path.isdir(parent) and parent not in search_roots:
        search_roots.append(parent)
    for fallback in ("/kaggle/input/dm-nary-kg-data", "/kaggle/input"):
        if os.path.isdir(fallback) and fallback not in search_roots:
            search_roots.append(fallback)

    matches: List[str] = []
    for root in search_roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            fset = set(filenames)
            if all(req in fset for req in REQUIRED_DATA_FILES):
                matches.append(os.path.abspath(dirpath))

    if matches:
        # Prefer directories explicitly containing wd50k_100 in their path
        matches.sort(key=lambda p: (0 if "wd50k_100" in p.lower() else 1, len(p)))
        return matches[0]

    raise FileNotFoundError(
        f"Could not find all required files {REQUIRED_DATA_FILES} in {candidates_to_check} "
        f"or recursively under {search_roots}."
    )


class Vocabulary:
    """UniHR/HAHE-compatible vocabulary with automatic relation/entity count detection.

    Layout in vocab.txt:
      0: [PAD]
      1: [MASK]
      2 .. 2 + num_relations - 1: relations (P...)
      2 + num_relations .. vocab_size - 1: entities (Q...)
    """

    def __init__(
        self,
        vocab_file: str,
        num_relations: Optional[int] = None,
        num_entities: Optional[int] = None,
    ) -> None:
        self.vocab = self._load_vocab(vocab_file)
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        tokens_by_id = [self.inv_vocab[i] for i in range(len(self.vocab))]

        assert tokens_by_id[0] == "[PAD]", f"Expected [PAD] at index 0, got {tokens_by_id[0]}"
        assert tokens_by_id[1] == "[MASK]", f"Expected [MASK] at index 1, got {tokens_by_id[1]}"

        if num_relations is None or num_entities is None:
            # Infer contiguous relation (P...) / entity (Q...) boundary from vocab.txt
            rel_count = 0
            for tok in tokens_by_id[2:]:
                if tok.startswith("P"):
                    rel_count += 1
                else:
                    break
            ent_count = len(tokens_by_id) - 2 - rel_count
            if rel_count == 0 or ent_count == 0:
                raise ValueError(
                    f"Could not auto-detect relation/entity split in {vocab_file}. "
                    "Pass num_relations and num_entities explicitly."
                )
            num_relations = rel_count
            num_entities = ent_count

        self.num_relations = int(num_relations)
        self.num_entities = int(num_entities)
        self.vocab_size = len(self.vocab)
        assert self.vocab_size == self.num_relations + self.num_entities + 2, (
            f"Vocab size mismatch: {self.vocab_size} != {self.num_relations} + {self.num_entities} + 2"
        )

    @staticmethod
    def _load_vocab(vocab_file: str) -> "collections.OrderedDict[str, int]":
        vocab: "collections.OrderedDict[str, int]" = collections.OrderedDict()
        with open(vocab_file, "r", encoding="utf-8") as fin:
            for num, line in enumerate(fin):
                line = line.strip()
                if not line:
                    continue
                items = line.split("\t")
                if len(items) > 2:
                    break
                token = items[0].strip()
                index = int(items[1]) if len(items) == 2 else num
                vocab[token] = index
        return vocab

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> List[int]:
        return [self.vocab[t] for t in tokens]

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        return [self.inv_vocab[i] for i in ids]

    def __len__(self) -> int:
        return self.vocab_size


class NaryExample:
    """Single n-ary relational fact."""

    __slots__ = ("arity", "head", "relation", "tail", "auxiliary_info")

    def __init__(
        self,
        arity: int,
        head: str,
        relation: str,
        tail: str,
        auxiliary_info: Optional["collections.OrderedDict[str, List[str]]"] = None,
    ) -> None:
        self.arity = arity
        self.head = head
        self.relation = relation
        self.tail = tail
        self.auxiliary_info = auxiliary_info


class NaryFeature:
    """Single masked prediction query derived from an NaryExample."""

    __slots__ = (
        "feature_id",
        "example_id",
        "input_ids",
        "input_mask",
        "mask_position",
        "mask_label",
        "mask_type",
        "arity",
        "orig_head_id",
        "orig_rel_id",
        "orig_tail_id",
        "strict_key",
    )

    def __init__(
        self,
        feature_id: int,
        example_id: int,
        input_ids: List[int],
        input_mask: List[int],
        mask_position: int,
        mask_label: int,
        mask_type: int,
        arity: int,
        orig_head_id: int,
        orig_rel_id: int,
        orig_tail_id: int,
        strict_key: Tuple[int, ...],
    ) -> None:
        self.feature_id = feature_id
        self.example_id = example_id
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.mask_position = mask_position
        self.mask_label = mask_label
        self.mask_type = mask_type
        self.arity = arity
        self.orig_head_id = orig_head_id
        self.orig_rel_id = orig_rel_id
        self.orig_tail_id = orig_tail_id
        self.strict_key = strict_key


def read_examples(input_file: str, max_arity: Optional[int] = 24) -> Tuple[List[NaryExample], int]:
    """Read a JSON-lines n-ary dataset file into NaryExample objects.

    If `max_arity` is None, reads all facts regardless of arity.
    """
    examples: List[NaryExample] = []
    total_instances = 0
    with open(input_file, "r", encoding="utf-8") as fr:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            arity = int(obj["N"])
            relation = obj["relation"]
            head = obj["subject"]
            tail = obj["object"]

            auxiliary_info = None
            if arity > 2:
                auxiliary_info = collections.OrderedDict()
                for attribute in sorted(obj.keys()):
                    if attribute in ("N", "relation", "subject", "object"):
                        continue
                    auxiliary_info[attribute] = sorted(obj[attribute])

            if max_arity is None or arity <= max_arity:
                examples.append(
                    NaryExample(
                        arity=arity,
                        head=head,
                        relation=relation,
                        tail=tail,
                        auxiliary_info=auxiliary_info,
                    )
                )
                total_instances += 2 * (arity - 2) + 3
    return examples, total_instances


def encode_example_tokens(
    example: NaryExample, vocabulary: Vocabulary, max_arity: int, max_seq_length: int
) -> Tuple[List[int], List[int]]:
    """Encode an NaryExample into padded `[s, r, o, a1, v1, ...]` token IDs and mask."""
    max_aux = max_arity - 2
    assert max_seq_length == 2 * max_aux + 3, (
        f"max_seq_length ({max_seq_length}) must equal 2*(max_arity-2)+3 ({2 * max_aux + 3})"
    )

    tokens = [example.head, example.relation, example.tail]
    mask = [1, 1, 1]

    if example.auxiliary_info is not None:
        for attribute, values in example.auxiliary_info.items():
            for val in values:
                tokens.append(attribute)
                tokens.append(val)
                mask.append(1)
                mask.append(1)

    pad_needed = max_seq_length - len(tokens)
    if pad_needed < 0:
        raise ValueError(
            f"Example arity={example.arity} produced {len(tokens)} tokens > max_seq_length={max_seq_length}"
        )
    if pad_needed > 0:
        tokens.extend(["[PAD]"] * pad_needed)
        mask.extend([0] * pad_needed)

    input_ids = vocabulary.convert_tokens_to_ids(tokens)
    return input_ids, mask


def convert_examples_to_features(
    examples: Sequence[NaryExample],
    vocabulary: Vocabulary,
    max_arity: int = 24,
    max_seq_length: int = 47,
) -> List[NaryFeature]:
    """Expand each NaryExample into `2*(arity-2)+3` masked prediction queries."""
    mask_token_id = vocabulary.vocab["[MASK]"]
    pad_token_id = vocabulary.vocab["[PAD]"]
    features: List[NaryFeature] = []
    feature_id = 0

    for example_id, example in enumerate(examples):
        orig_ids, orig_mask = encode_example_tokens(
            example, vocabulary, max_arity=max_arity, max_seq_length=max_seq_length
        )
        orig_h, orig_r, orig_t = orig_ids[0], orig_ids[1], orig_ids[2]

        for mask_pos in range(max_seq_length):
            if orig_ids[mask_pos] == pad_token_id:
                continue
            mask_label = orig_ids[mask_pos]
            # Even positions (0=s, 2=o, 4=v1, ...) are entities (+1); odd positions (1=r, 3=a1, ...) are relations (-1)
            mask_type = 1 if (mask_pos % 2 == 0) else -1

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
                    mask_type=mask_type,
                    arity=example.arity,
                    orig_head_id=orig_h,
                    orig_rel_id=orig_r,
                    orig_tail_id=orig_t,
                    strict_key=strict_key,
                )
            )
            feature_id += 1

    return features


class NaryDataset(Dataset):
    """Compact tensor-backed Dataset for fast DataLoader iteration with minimal PCIe overhead."""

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
        self.features = convert_examples_to_features(
            examples=examples,
            vocabulary=vocabulary,
            max_arity=max_arity,
            max_seq_length=max_seq_length,
        )
        self.input_ids = torch.tensor([f.input_ids for f in self.features], dtype=torch.long)
        self.token_mask = torch.tensor([f.input_mask for f in self.features], dtype=torch.bool)
        self.mask_position = torch.tensor([f.mask_position for f in self.features], dtype=torch.long)
        self.mask_label = torch.tensor([f.mask_label for f in self.features], dtype=torch.long)
        self.query_type = torch.tensor([f.mask_type for f in self.features], dtype=torch.int8)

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


def build_vocab_masks(vocabulary: Vocabulary, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return boolean candidate masks (ent_mask, rel_mask) of shape (vocab_size,) on `device`."""
    vocab_size = vocabulary.vocab_size
    rel_start = 2
    rel_end = 2 + vocabulary.num_relations
    ent_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    ent_mask[rel_end:] = True
    rel_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    rel_mask[rel_start:rel_end] = True
    return ent_mask, rel_mask


def make_output_mask(
    query_type: torch.Tensor, ent_mask: torch.Tensor, rel_mask: torch.Tensor
) -> torch.Tensor:
    """Build per-sample (B, vocab_size) candidate mask on GPU from query_type (+1 ent / -1 rel)."""
    return torch.where(query_type.unsqueeze(1) == 1, ent_mask.unsqueeze(0), rel_mask.unsqueeze(0))


def compute_label_smoothed_loss(
    logits: torch.Tensor,
    mask_label: torch.Tensor,
    mask_output: torch.Tensor,
    query_type: torch.Tensor,
    num_entities: int,
    num_relations: int,
    entity_soft: float = 0.2,
    relation_soft: float = 0.1,
) -> torch.Tensor:
    """Exact GRAN/HAHE/UniHR separate entity & relation label-smoothed cross-entropy loss."""
    entities = query_type == 1
    relations = query_type == -1
    losses = []

    if entities.any():
        ent_logits = logits[entities]
        ent_mask = mask_output[entities]
        ent_targets = mask_label[entities]
        label_entity = ent_mask.to(ent_logits.dtype) * (entity_soft / (num_entities - 1))
        label_entity[torch.arange(ent_logits.shape[0], device=ent_logits.device), ent_targets] = (
            1.0 - entity_soft
        )
        losses.append(torch.nn.functional.cross_entropy(ent_logits, label_entity, reduction="none"))

    if relations.any():
        rel_logits = logits[relations]
        rel_mask = mask_output[relations]
        rel_targets = mask_label[relations]
        label_relation = rel_mask.to(rel_logits.dtype) * (relation_soft / (num_relations - 1))
        label_relation[torch.arange(rel_logits.shape[0], device=rel_logits.device), rel_targets] = (
            1.0 - relation_soft
        )
        losses.append(torch.nn.functional.cross_entropy(rel_logits, label_relation, reduction="none"))

    return torch.cat(losses, dim=0).mean()


class EvalContext:
    """Precomputed ground-truth filter structures built once from all.json."""

    def __init__(
        self,
        all_json_path: str,
        vocabulary: Vocabulary,
        max_arity: int = 24,
        max_seq_length: int = 47,
    ) -> None:
        self.vocabulary = vocabulary
        self.max_arity = max_arity
        self.max_seq_length = max_seq_length

        # Strict context-aware filter: gt_strict[pos][context_tuple] -> set of true token IDs
        self.gt_strict: Dict[int, Dict[Tuple[int, ...], List[int]]] = collections.defaultdict(
            lambda: collections.defaultdict(set)
        )
        # Relaxed triple-only filter for S/O:
        #   pos == 0 (head): keyed by (r_id, o_id) -> set of true head_ids
        #   pos == 2 (tail): keyed by (h_id, r_id) -> set of true tail_ids
        self.gt_relaxed_head: Dict[Tuple[int, int], set] = collections.defaultdict(set)
        self.gt_relaxed_tail: Dict[Tuple[int, int], set] = collections.defaultdict(set)

        # Entities that appear in subject or object position anywhere in all.json (StarE ENT_POS_FILTERED)
        self.so_entity_ids: set = set()

        # Read ALL facts (including arity > max_arity) for relaxed filter & ENT_POS_FILTERED
        all_examples, _ = read_examples(all_json_path, max_arity=None)
        pad_id = vocabulary.vocab["[PAD]"]

        for example in all_examples:
            h_id = vocabulary.vocab[example.head]
            r_id = vocabulary.vocab[example.relation]
            t_id = vocabulary.vocab[example.tail]

            self.so_entity_ids.add(h_id)
            self.so_entity_ids.add(t_id)
            self.gt_relaxed_head[(r_id, t_id)].add(h_id)
            self.gt_relaxed_tail[(h_id, r_id)].add(t_id)

            if example.arity <= max_arity:
                input_ids, _ = encode_example_tokens(
                    example, vocabulary, max_arity=max_arity, max_seq_length=max_seq_length
                )
                for pos in range(max_seq_length):
                    if input_ids[pos] == pad_id:
                        continue
                    key = tuple(input_ids[x] for x in range(max_seq_length) if x != pos)
                    self.gt_strict[pos][key].add(input_ids[pos])

        # Freeze sets to lists for fast indexing
        self.gt_strict = {
            pos: {k: list(v) for k, v in pos_map.items()} for pos, pos_map in self.gt_strict.items()
        }
        self.gt_relaxed_head = {k: list(v) for k, v in self.gt_relaxed_head.items()}
        self.gt_relaxed_tail = {k: list(v) for k, v in self.gt_relaxed_tail.items()}

        # Boolean mask of entities NEVER appearing as subject or object in all.json
        non_so_mask = torch.zeros(vocabulary.vocab_size, dtype=torch.bool)
        ent_start = 2 + vocabulary.num_relations
        for eid in range(ent_start, vocabulary.vocab_size):
            if eid not in self.so_entity_ids:
                non_so_mask[eid] = True
        self.non_so_entity_mask = non_so_mask
        self.num_so_entities = len(self.so_entity_ids)
        self.num_non_so_entities = int(non_so_mask.sum().item())


def _summarize_ranks(ranks_list: Sequence[int]) -> Dict[str, Optional[float]]:
    if len(ranks_list) == 0:
        return {
            "count": 0,
            "mr": None,
            "mrr": None,
            "hits1": None,
            "hits3": None,
            "hits5": None,
            "hits10": None,
        }
    arr = np.asarray(ranks_list, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mr": float(np.mean(arr)),
        "mrr": float(np.mean(1.0 / arr)),
        "hits1": float(np.mean(arr <= 1.0)),
        "hits3": float(np.mean(arr <= 3.0)),
        "hits5": float(np.mean(arr <= 5.0)),
        "hits10": float(np.mean(arr <= 10.0)),
    }


def _arity_bucket(arity: int) -> Optional[str]:
    if arity == 3:
        return "arity_3"
    if arity == 4:
        return "arity_4"
    if arity >= 5:
        return "arity_5plus"
    return None


@torch.no_grad()
def evaluate_all_protocols(
    model: torch.nn.Module,
    eval_loader: torch.utils.data.DataLoader,
    all_features: Sequence[NaryFeature],
    eval_ctx: EvalContext,
    device: torch.device,
) -> Dict:
    """Evaluate a model under all 4 filtering protocols + per-arity breakdown in one pass.

    Deterministic ranking matching UniHR/HAHE: `rank = (scores >= scores[target]).sum()`.
    Uses `-np.inf` / `float('-inf')` (NumPy 2.x safe) and asserts no NaNs.
    """
    model.eval()
    ent_mask, rel_mask = build_vocab_masks(eval_ctx.vocabulary, device)
    non_so_mask = eval_ctx.non_so_entity_mask.to(device)
    neg_inf = float(-np.inf)

    # Collectors
    strict_full_ranks = {
        "ht": [],
        "entity": [],
        "relation": [],
        "r": [],
        "n-v": [],
        "n-a": [],
        "head": [],
        "tail": [],
    }
    strict_ent_pos_ranks = {
        "ht": [],
        "head": [],
        "tail": [],
    }
    relaxed_full_ranks = {
        "ht": [],
        "head": [],
        "tail": [],
    }
    relaxed_ent_pos_ranks = {
        "ht": [],
        "head": [],
        "tail": [],
    }

    arity_keys = ("arity_3", "arity_4", "arity_5plus")
    per_arity_strict_full = {k: {"ht": [], "entity": []} for k in arity_keys}
    per_arity_strict_ent_pos = {k: {"ht": [], "entity": []} for k in arity_keys}

    global_idx = 0
    for batch in eval_loader:
        input_ids, token_mask, mask_position, mask_label, query_type = batch
        input_ids = input_ids.to(device, non_blocking=True)
        token_mask = token_mask.to(device, non_blocking=True)
        mask_position = mask_position.to(device, non_blocking=True)
        mask_label = mask_label.to(device, non_blocking=True)
        query_type = query_type.to(device, non_blocking=True)

        mask_output = make_output_mask(query_type, ent_mask, rel_mask)
        input_mask = token_mask.unsqueeze(2) & token_mask.unsqueeze(1)

        logits = model(input_ids, input_mask, mask_position, mask_output)
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            # Allow -inf only on masked-out positions if model already masked with -inf; disallow NaNs anywhere
            if torch.isnan(logits).any():
                raise ValueError("NaN detected in evaluation logits!")

        bsz = logits.shape[0]
        b_range = torch.arange(bsz, device=device)

        # Ensure invalid candidate positions are strictly -inf (cannot tie with low target scores)
        base_scores = logits.float().masked_fill(~mask_output, neg_inf)
        target_scores = base_scores[b_range, mask_label]
        if torch.isnan(target_scores).any() or torch.isinf(target_scores).any():
            raise ValueError("Invalid (NaN/Inf) target score detected during evaluation!")

        batch_features = all_features[global_idx : global_idx + bsz]

        # ---- (a) strict_full ----
        strict_rows: List[int] = []
        strict_cols: List[int] = []
        ht_local_indices: List[int] = []

        for i, feat in enumerate(batch_features):
            pos = feat.mask_position
            target = feat.mask_label
            gt_pos_map = eval_ctx.gt_strict.get(pos)
            if gt_pos_map is not None:
                rm_ids = gt_pos_map.get(feat.strict_key)
                if rm_ids:
                    for x in rm_ids:
                        if x != target:
                            strict_rows.append(i)
                            strict_cols.append(x)
            if pos == 0 or pos == 2:
                ht_local_indices.append(i)

        strict_scores = base_scores.clone()
        if strict_rows:
            r_t = torch.tensor(strict_rows, dtype=torch.long, device=device)
            c_t = torch.tensor(strict_cols, dtype=torch.long, device=device)
            strict_scores[r_t, c_t] = neg_inf

        ranks_sf = (strict_scores >= target_scores.unsqueeze(1)).sum(dim=1)
        if (ranks_sf < 1).any():
            raise AssertionError("Rank < 1 detected in strict_full evaluation!")
        ranks_sf_list = ranks_sf.cpu().tolist()

        # ---- (b) strict_ent_pos, (c) relaxed_full, (d) relaxed_ent_pos on S/O (pos in {0, 2}) ----
        ranks_sep_map: Dict[int, int] = {}
        ranks_rf_map: Dict[int, int] = {}
        ranks_rep_map: Dict[int, int] = {}

        if ht_local_indices:
            ht_idx_t = torch.tensor(ht_local_indices, dtype=torch.long, device=device)
            ht_targets = mask_label[ht_idx_t]
            ht_target_scores = target_scores[ht_idx_t]
            ht_ar = torch.arange(len(ht_local_indices), device=device)

            # (b) strict_ent_pos: mask out entities that never appear in S/O across all.json
            sep_scores = strict_scores[ht_idx_t].clone()
            sep_scores[:, non_so_mask] = neg_inf
            sep_scores[ht_ar, ht_targets] = ht_target_scores  # guarantee target is never masked
            ranks_sep = (sep_scores >= ht_target_scores.unsqueeze(1)).sum(dim=1)
            if (ranks_sep < 1).any():
                raise AssertionError("Rank < 1 detected in strict_ent_pos evaluation!")
            ranks_sep_list = ranks_sep.cpu().tolist()

            # (c) relaxed_full: triple-only filter on base_scores
            rel_rows: List[int] = []
            rel_cols: List[int] = []
            for local_j, batch_i in enumerate(ht_local_indices):
                feat = batch_features[batch_i]
                target = feat.mask_label
                if feat.mask_position == 0:
                    rm_ids = eval_ctx.gt_relaxed_head.get((feat.orig_rel_id, feat.orig_tail_id))
                else:
                    rm_ids = eval_ctx.gt_relaxed_tail.get((feat.orig_head_id, feat.orig_rel_id))
                if rm_ids:
                    for x in rm_ids:
                        if x != target:
                            rel_rows.append(local_j)
                            rel_cols.append(x)

            rf_scores = base_scores[ht_idx_t].clone()
            if rel_rows:
                rr_t = torch.tensor(rel_rows, dtype=torch.long, device=device)
                rc_t = torch.tensor(rel_cols, dtype=torch.long, device=device)
                rf_scores[rr_t, rc_t] = neg_inf
            ranks_rf = (rf_scores >= ht_target_scores.unsqueeze(1)).sum(dim=1)
            if (ranks_rf < 1).any():
                raise AssertionError("Rank < 1 detected in relaxed_full evaluation!")
            ranks_rf_list = ranks_rf.cpu().tolist()

            # (d) relaxed_ent_pos: relaxed filter + ENT_POS_FILTERED
            rep_scores = rf_scores
            rep_scores[:, non_so_mask] = neg_inf
            rep_scores[ht_ar, ht_targets] = ht_target_scores
            ranks_rep = (rep_scores >= ht_target_scores.unsqueeze(1)).sum(dim=1)
            if (ranks_rep < 1).any():
                raise AssertionError("Rank < 1 detected in relaxed_ent_pos evaluation!")
            ranks_rep_list = ranks_rep.cpu().tolist()

            for local_j, batch_i in enumerate(ht_local_indices):
                ranks_sep_map[batch_i] = ranks_sep_list[local_j]
                ranks_rf_map[batch_i] = ranks_rf_list[local_j]
                ranks_rep_map[batch_i] = ranks_rep_list[local_j]

        # ---- Accumulate metrics ----
        for i, feat in enumerate(batch_features):
            pos = feat.mask_position
            mtype = feat.mask_type
            r_sf = ranks_sf_list[i]
            abucket = _arity_bucket(feat.arity)

            if mtype == 1:
                strict_full_ranks["entity"].append(r_sf)
                if abucket is not None:
                    per_arity_strict_full[abucket]["entity"].append(r_sf)
            else:
                strict_full_ranks["relation"].append(r_sf)

            if pos == 0:
                strict_full_ranks["ht"].append(r_sf)
                strict_full_ranks["head"].append(r_sf)

                r_sep = ranks_sep_map[i]
                r_rf = ranks_rf_map[i]
                r_rep = ranks_rep_map[i]

                strict_ent_pos_ranks["ht"].append(r_sep)
                strict_ent_pos_ranks["head"].append(r_sep)
                relaxed_full_ranks["ht"].append(r_rf)
                relaxed_full_ranks["head"].append(r_rf)
                relaxed_ent_pos_ranks["ht"].append(r_rep)
                relaxed_ent_pos_ranks["head"].append(r_rep)

                if abucket is not None:
                    per_arity_strict_full[abucket]["ht"].append(r_sf)
                    per_arity_strict_ent_pos[abucket]["ht"].append(r_sep)
                    per_arity_strict_ent_pos[abucket]["entity"].append(r_sep)
            elif pos == 2:
                strict_full_ranks["ht"].append(r_sf)
                strict_full_ranks["tail"].append(r_sf)

                r_sep = ranks_sep_map[i]
                r_rf = ranks_rf_map[i]
                r_rep = ranks_rep_map[i]

                strict_ent_pos_ranks["ht"].append(r_sep)
                strict_ent_pos_ranks["tail"].append(r_sep)
                relaxed_full_ranks["ht"].append(r_rf)
                relaxed_full_ranks["tail"].append(r_rf)
                relaxed_ent_pos_ranks["ht"].append(r_rep)
                relaxed_ent_pos_ranks["tail"].append(r_rep)

                if abucket is not None:
                    per_arity_strict_full[abucket]["ht"].append(r_sf)
                    per_arity_strict_ent_pos[abucket]["ht"].append(r_sep)
                    per_arity_strict_ent_pos[abucket]["entity"].append(r_sep)
            elif pos == 1:
                strict_full_ranks["r"].append(r_sf)
            elif pos > 2 and mtype == 1:
                strict_full_ranks["n-v"].append(r_sf)
                if abucket is not None:
                    # Qualifier values use the full entity pool (ENT_POS_FILTERED applies only to S/O)
                    per_arity_strict_ent_pos[abucket]["entity"].append(r_sf)
            elif pos > 2 and mtype == -1:
                strict_full_ranks["n-a"].append(r_sf)
            else:
                raise ValueError(f"Unexpected position={pos}, mask_type={mtype}")

        global_idx += bsz

    return {
        "strict_full": {k: _summarize_ranks(v) for k, v in strict_full_ranks.items()},
        "strict_ent_pos": {k: _summarize_ranks(v) for k, v in strict_ent_pos_ranks.items()},
        "relaxed_full": {k: _summarize_ranks(v) for k, v in relaxed_full_ranks.items()},
        "relaxed_ent_pos": {k: _summarize_ranks(v) for k, v in relaxed_ent_pos_ranks.items()},
        "per_arity": {
            "strict_full": {
                ak: {mk: _summarize_ranks(mv) for mk, mv in adict.items()}
                for ak, adict in per_arity_strict_full.items()
            },
            "strict_ent_pos": {
                ak: {mk: _summarize_ranks(mv) for mk, mv in adict.items()}
                for ak, adict in per_arity_strict_ent_pos.items()
            },
        },
        "eval_meta": {
            "num_queries": int(len(all_features)),
            "num_so_entities": int(eval_ctx.num_so_entities),
            "num_non_so_entities_masked": int(eval_ctx.num_non_so_entities),
        },
    }


def format_eval_summary(results: Dict, title: str = "Evaluation") -> str:
    """Pretty-print key 4-protocol metrics to stdout/logs."""
    def fmt(d: Dict) -> str:
        if d["count"] == 0:
            return "count=0"
        return (
            f"MRR={d['mrr']:.4f}  H@1={d['hits1']:.4f}  H@3={d['hits3']:.4f}  "
            f"H@5={d['hits5']:.4f}  H@10={d['hits10']:.4f}  MR={d['mr']:.1f}  (n={d['count']})"
        )

    lines = [f"======== {title} ========"]
    sf = results["strict_full"]
    lines.append(f"[strict_full]     ht (S/O)   : {fmt(sf['ht'])}")
    lines.append(f"[strict_full]     entity(All): {fmt(sf['entity'])}")
    lines.append(f"[strict_full]     r (Primary): {fmt(sf['r'])}")
    lines.append(f"[strict_full]     relation   : {fmt(sf['relation'])}")
    lines.append(f"[strict_full]     n-v (Q-val): {fmt(sf['n-v'])}")
    lines.append(f"[strict_full]     n-a (Q-key): {fmt(sf['n-a'])}")
    lines.append(f"[strict_ent_pos]  ht (StarE) : {fmt(results['strict_ent_pos']['ht'])}")
    lines.append(f"[relaxed_full]    ht (S/O)   : {fmt(results['relaxed_full']['ht'])}")
    lines.append(f"[relaxed_ent_pos] ht (S/O)   : {fmt(results['relaxed_ent_pos']['ht'])}")
    lines.append("--- Per-Arity (strict_full) ---")
    for ak in ("arity_3", "arity_4", "arity_5plus"):
        pa = results["per_arity"]["strict_full"][ak]
        lines.append(f"  {ak:11s} ht: {fmt(pa['ht'])}")
        lines.append(f"  {ak:11s} en: {fmt(pa['entity'])}")
    lines.append("--- Per-Arity (strict_ent_pos) ---")
    for ak in ("arity_3", "arity_4", "arity_5plus"):
        pa = results["per_arity"]["strict_ent_pos"][ak]
        lines.append(f"  {ak:11s} ht: {fmt(pa['ht'])}")
    return "\n".join(lines)
