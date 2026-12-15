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
from torch.utils.data import Dataset, SequentialSampler, default_collate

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


def collate_queries(samples):
    """Keep only columns through the longest fact in the batch."""
    batch = default_collate(samples)
    seq_len = int(batch[1].sum(dim=1).max())
    batch[0] = batch[0][:, :seq_len].contiguous()
    batch[1] = batch[1][:, :seq_len].contiguous()
    return batch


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
    """Rank each query once with UniHR's pessimistic tie rule across all four filters.

    StarE's S/O candidate rule is also used in the per-arity All-entity view.
    Qualifier-value queries in that view keep the full entity pool.
    """
    if not isinstance(eval_loader.sampler, SequentialSampler) or eval_loader.drop_last:
        raise ValueError("Evaluation requires sequential batches with no dropped queries.")

    model.eval()
    prepare_predictor = getattr(model, "evaluation_predictor", None)
    predict = prepare_predictor() if prepare_predictor is not None else model
    ent_mask, rel_mask = build_vocab_masks(eval_ctx.vocabulary, device)
    so_mask = ~eval_ctx.non_so_entity_mask.to(device)

    strict_full_ranks = {key: [] for key in ("ht", "entity", "relation", "r", "n-v", "n-a", "head", "tail")}
    strict_ent_pos_ranks = {key: [] for key in ("ht", "head", "tail")}
    relaxed_full_ranks = {key: [] for key in ("ht", "head", "tail")}
    relaxed_ent_pos_ranks = {key: [] for key in ("ht", "head", "tail")}
    arity_keys = ("arity_3", "arity_4", "arity_5plus")
    per_arity_strict_full = {key: {"ht": [], "entity": []} for key in arity_keys}
    per_arity_strict_ent_pos = {key: {"ht": [], "entity": []} for key in arity_keys}

    global_idx = 0
    for batch in eval_loader:
        input_ids, token_mask, mask_position, mask_label, query_type = (
            tensor.to(device, non_blocking=True) for tensor in batch
        )
        bsz = input_ids.shape[0]
        batch_features = all_features[global_idx : global_idx + bsz]
        if len(batch_features) != bsz:
            raise ValueError("Evaluation features must match the DataLoader queries.")
        global_idx += bsz

        strict_rows, strict_cols = [], []
        relaxed_rows, relaxed_cols = [], []
        ht_indices = []
        for row, feat in enumerate(batch_features):
            pos, target = feat.mask_position, feat.mask_label
            for candidate in eval_ctx.gt_strict.get(pos, {}).get(feat.strict_key, ()):
                if candidate != target:
                    strict_rows.append(row)
                    strict_cols.append(candidate)

            if pos in (0, 2):
                ht_row = len(ht_indices)
                ht_indices.append(row)
                if pos == 0:
                    alternatives = eval_ctx.gt_relaxed_head.get((feat.orig_rel_id, feat.orig_tail_id), ())
                else:
                    alternatives = eval_ctx.gt_relaxed_tail.get((feat.orig_head_id, feat.orig_rel_id), ())
                for candidate in alternatives:
                    if candidate != target:
                        relaxed_rows.append(ht_row)
                        relaxed_cols.append(candidate)

        mask_output = make_output_mask(query_type, ent_mask, rel_mask)
        input_mask = token_mask.unsqueeze(2) & token_mask.unsqueeze(1)
        logits = predict(input_ids, input_mask, mask_position, mask_output)
        targets = mask_label.unsqueeze(1)
        target_scores = logits.gather(1, targets)
        has_nan = torch.isnan(logits).any()
        invalid_target = (~(target_scores.abs() < np.inf) | ~mask_output.gather(1, targets)).any()

        # Mask the comparison directly. This is equivalent to setting excluded
        # scores to -np.inf for a finite target, and avoids cloning float logits.
        outranks = (logits >= target_scores) & mask_output
        ht_index = torch.tensor(ht_indices, dtype=torch.long, device=device)
        relaxed = outranks.index_select(0, ht_index)
        if strict_rows:
            rows = torch.tensor(strict_rows, dtype=torch.long, device=device)
            cols = torch.tensor(strict_cols, dtype=torch.long, device=device)
            outranks[rows, cols] = False
        if relaxed_rows:
            rows = torch.tensor(relaxed_rows, dtype=torch.long, device=device)
            cols = torch.tensor(relaxed_cols, dtype=torch.long, device=device)
            relaxed[rows, cols] = False

        strict_ht = outranks.index_select(0, ht_index)
        ranks = torch.cat((
            outranks.sum(dim=1, dtype=torch.int32),
            (strict_ht & so_mask).sum(dim=1, dtype=torch.int32),
            relaxed.sum(dim=1, dtype=torch.int32),
            (relaxed & so_mask).sum(dim=1, dtype=torch.int32),
            has_nan.reshape(1).to(torch.int32),
            invalid_target.reshape(1).to(torch.int32),
        )).cpu().numpy()
        if ranks[-2]:
            raise ValueError("NaN detected in evaluation logits.")
        if ranks[-1] or np.any(ranks[:-2] < 1):
            raise ValueError("Evaluation target has an invalid score or falls outside its candidate pool.")

        ranks_sf = ranks[:bsz]
        ranks_sep, ranks_rf, ranks_rep = np.split(ranks[bsz:-2], 3)
        ht_row = 0
        for feat, rank in zip(batch_features, ranks_sf):
            pos = feat.mask_position
            bucket = _arity_bucket(feat.arity)
            if feat.mask_type == 1:
                strict_full_ranks["entity"].append(rank)
                if bucket:
                    per_arity_strict_full[bucket]["entity"].append(rank)
            else:
                strict_full_ranks["relation"].append(rank)

            if pos in (0, 2):
                side = "head" if pos == 0 else "tail"
                rank_sep = ranks_sep[ht_row]
                for collector, result in (
                    (strict_full_ranks, rank),
                    (strict_ent_pos_ranks, rank_sep),
                    (relaxed_full_ranks, ranks_rf[ht_row]),
                    (relaxed_ent_pos_ranks, ranks_rep[ht_row]),
                ):
                    collector["ht"].append(result)
                    collector[side].append(result)
                if bucket:
                    per_arity_strict_full[bucket]["ht"].append(rank)
                    per_arity_strict_ent_pos[bucket]["ht"].append(rank_sep)
                    per_arity_strict_ent_pos[bucket]["entity"].append(rank_sep)
                ht_row += 1
            elif pos == 1:
                strict_full_ranks["r"].append(rank)
            elif feat.mask_type == 1:
                strict_full_ranks["n-v"].append(rank)
                if bucket:
                    per_arity_strict_ent_pos[bucket]["entity"].append(rank)
            else:
                strict_full_ranks["n-a"].append(rank)

    if global_idx != len(all_features):
        raise ValueError("Evaluation features must match the DataLoader queries.")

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
            "num_queries": global_idx,
            "tie_policy": "pessimistic",
            "ent_pos_applies_to": "subject_and_object_queries",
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
        lines.append(f"  {ak:11s} en: {fmt(pa['entity'])}")
    return "\n".join(lines)
