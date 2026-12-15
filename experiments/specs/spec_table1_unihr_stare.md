# Technical Specification: UniHR & StarE on WD50K(100) and Inductive Extensions

> **Repos cloned:**
> - StarE: `/mnt/lamviec/PROJECTS/Data Mining/experiments/repos/StarE`
> - UniHR: `/mnt/lamviec/PROJECTS/Data Mining/experiments/repos/UniHR`

---

## 1. StarE: `WD50K(100)` Data & Evaluation Logic

### 1.1 Dataset Location & Format
`WD50K(100)` (`wd50k_100`) is **already included inside the StarE repo** (no Zenodo download needed):
- Path: `experiments/repos/StarE/data/clean/wd50k_100/statements/` (and `triples/` without qualifiers).
- Files: `train.txt` (22,738 lines), `valid.txt` (3,279 lines), `test.txt` (5,297 lines), total **31,314** statements.
- Format: comma-separated Wikidata IDs per line:
  `s,r,o,qr_1,qv_1,qr_2,qv_2,...`
  Example: `Q95068,P1411,Q103618,P805,Q917174,P1686,Q1627707`
- Exact statistics computed on `wd50k_100/statements/{train,valid,test}.txt`:
  - Unique entities: **18,791** (`StarE/data/clean/README.md` lists 18,792 including `__na__` at index 0)
  - Unique relations: **278** (`README.md` lists 279 including `__na__` at index 0)
  - UniHR vocab size (`ents + rels + 2` for `[PAD]`, `[MASK]`): **19,071**
  - Max tokens per line: **133** (`max_arity = 67`); **max test arity = 23** (0 test facts > 32; 15 test facts > 10).

### 1.2 StarE Evaluation Filtering (`loops/evaluation.py`)
In `EvaluationBenchGNNMultiClass` (`StarE/loops/evaluation.py:57-96, 156-175`):
- **Index (`build_index`):** merges `train + valid + test` (`data['index']` + `data['eval']`).
  - When `SAMPLER_W_QUALIFIERS=True` (default in `run.py:67`): indexes `self.index[(s, r, *quals)].append(o)` -> **Strict (context-aware) filtering** (only filters `o'` sharing the exact same `(s, r, *quals)`).
  - When `SAMPLER_W_QUALIFIERS=False`: indexes `self.index[(s, r)].append(o)` -> **Relaxed filtering** (triple-only).
- **Entity position filter (`ENT_POS_FILTERED=True` in `run.py:37`):** masks out `excluding_entities` (entities that never appear in `s`/`o` positions across `train+valid+test`, i.e., qualifier-only entities) via `irrelevant[:, ignored_entities] = 1`.
- **Metrics:** evaluates `left_eval` (direct, object prediction) and `right_eval` (reciprocal, subject prediction), then averages `left` and `right` (`_mean_metrics_`). Reports `MR`, `MRR`, `Hits@1/3/5/10`.

---

## 2. UniHR: Codebase, Dependencies & Data Format

### 2.1 Key Files (`experiments/repos/UniHR/src/`)
- `reader.py` (265 lines): `Vocabulary`, `NaryExample`, `NaryFeature`, `read_examples`, `convert_examples_to_features`, `MultiDataset`, `prepare_batch_data`.
- `graph.py` (130 lines): `build_graph` constructs two DGL graphs (`graph_gat` and `graph`) with hyperedge nodes (`num_entities + num_relations + hyperedge_idx`), forward + inverse edges, and degree normalization (`edge_norm`).
- `transformer.py` (415 lines): `CompGCNCov` (DGL message passing), `Global` (HiRL: `GATv2Conv` + `CompGCNCov` over `num_layers`), `Transformer` (local intra-fact Transformer decoder + tied output projection `torch.mm(x, embedding.transpose(0, 1)) + output_bias`).
- `evaluation.py` (307 lines): `generate_ground_truth`, `batch_evaluation`, `compute_metrics`.
- `run.py` (331 lines): CLI parsing, training loop (`AdamW` + `OneCycleLR`, label-smoothed cross-entropy), periodic `predict()` every 5 epochs, checkpointing every 50 epochs.

### 2.2 Actual Dependencies (Important Discrepancy)
- `README.md` lists `PyTorch 1.10.0` + `torch-geometric`, **but `src/` does NOT import `torch_geometric`**.
- `env.sh` & actual imports in `src/*.py` require:
  `torch`, `dgl` (specifically `dgl.graph`, `dgl.function`, `dgl.nn.GATv2Conv`), `numpy`, `tqdm`.
- **Kaggle T4/P100 (16GB VRAM) compatibility:** Install `dgl` matching Kaggle's CUDA/PyTorch version (e.g. `pip install dgl -f https://data.dgl.ai/wheels/torch-2.x/cu121/repo.html` or CPU/CUDA wheel matching `torch.__version__`), and pass `--device "0"` (default `"0123"` indexes 4 GPUs at `run.py:123-125`).

### 2.3 UniHR `WD50K` JSON & `vocab.txt` Format (`data/wd50k/`)
- JSON lines (`train.json`, `valid.json`, `test.json`, `train+valid.json`, `all.json`):
  ```json
  {"N": 4, "relation": "P2293", "subject": "Q12174", "object": "Q18052481", "P459": ["Q1098876", "Q23190853"]}
  ```
  - Repeated qualifier relations in StarE CSV (e.g. `P459,Q1098876,P459,Q23190853`) are grouped as a list under key `"P459"`.
  - `N` = arity = `2 + sum(len(v) for v in qualifiers.values())`.
- `vocab.txt` (1 token per line, 0-indexed):
  - Line 0: `[PAD]`
  - Line 1: `[MASK]`
  - Lines `2 .. 2 + num_relations - 1`: sorted relation IDs (`P...`)
  - Lines `2 + num_relations .. vocab_size - 1`: sorted entity IDs (`Q...`)
  - Enforced by `reader.py:14`: `assert len(vocab) == num_relations + num_entities + 2`.

---

## 3. Running UniHR on `WD50K(100)` (Kaggle 16GB VRAM)

### 3.1 Exact Hyperparameters & Memory Footprint
- **Graph size for `wd50k_100`** (`train+valid` = 26,017 facts, 18,791 ents, 278 rels):
  - `Global` graph nodes = `26,017 + 18,791 + 278 = 45,086` (vs ~238k on full `wd50k`), ~200k-300k edges.
- **Gotcha — `max_arity` & `max_seq_len`:**
  - UniHR's `wd50k` README command uses `--max_arity 10 --max_seq_len 19`, which **silently drops** (`reader.py:124`) 62 facts in `wd50k_100` (including **15 test facts**).
  - Using `--max_arity 24 --max_seq_len 47` (or default `32`/`63`) keeps **100% of test facts** (max test arity is 23; only 1 train/valid fact of arity 67 is dropped).
- **Gotcha — VRAM on 16GB T4/P100:**
  - `Global.forward()` runs `GATv2Conv` + `CompGCNCov` over the full graph **every training step** (`transformer.py:400`), and `Transformer` outputs `(batch_size, vocab_size)` logits (`vocab_size=19,071`).
  - Use `--batch_size 1024` (or `512` if OOM) instead of `2048`, and `--num_workers 2` (Kaggle has 2-4 CPU cores).
- **Recommended CLI for `WD50K(100)`:**
  ```bash
  python -u ./src/run.py \
    --dataset "wd50k_100" --device "0" \
    --vocab_size 19071 --vocab_file "./data/wd50k_100/vocab.txt" \
    --train_file "./data/wd50k_100/train+valid.json" \
    --test_file "./data/wd50k_100/test.json" \
    --ground_truth_file "./data/wd50k_100/all.json" \
    --num_workers 2 --num_relations 278 \
    --max_seq_len 47 --max_arity 24 \
    --hidden_dim 200 --global_layers 2 --global_dropout 0.1 --global_activation "elu" --global_heads 4 \
    --local_layers 2 --local_dropout 0.1 --local_heads 4 --decoder_activation "gelu" \
    --batch_size 1024 --lr 5e-4 --weight_decay 0.01 \
    --entity_soft 0.2 --relation_soft 0.1 --hyperedge_dropout 0.1 \
    --epoch 300 --warmup_proportion 0.1
  ```
  *(Note: `README.md` has typo `--weight_deca 0.01`; use `--weight_decay 0.01`. Also `run.py` defaults `--local_layers 12 --hidden_dim 256`, whereas `README.md` for `wd50k` uses `--local_layers 2 --hidden_dim 200` — the latter is much faster and safer for 16GB VRAM.)*

---

## 4. Evaluation Adaptation: Strict vs. Relaxed S/O & All

- **Current UniHR (`evaluation.py:35-41, 66-69`):**
  - `generate_ground_truth` keys on ALL `max_seq_length - 1` other tokens:
    `key = " ".join([str(input_ids[x]) for x in range(max_seq_length) if x != pos])`
  - This is **Strict Context-Aware Filtering**.
  - `compute_metrics` already separates:
    - `ht` (`pos in [0, 2]`): **S/O prediction**
    - `entity` (`pos in [0, 2]` + `n-v` at `pos > 2, mask_type == 1`): **All entity prediction**
- **Adding Relaxed S/O Filtering in `evaluation.py`:**
  - Build a second index `gt_relaxed` in `generate_ground_truth`:
    - For `pos == 0` (head): `gt_relaxed[0][(input_ids[1], input_ids[2])].append(input_ids[0])`
    - For `pos == 2` (tail): `gt_relaxed[2][(input_ids[0], input_ids[1])].append(input_ids[2])`
  - In `batch_evaluation`, clone `result` (before `-np.Inf` masking) to compute both:
    1. **Strict** (existing `gt_dict[pos][key]`) -> `strict_ht`, `strict_entity`
    2. **Relaxed** (for `pos in [0, 2]`, mask `gt_relaxed[pos][(r, o)]` or `gt_relaxed[pos][(s, r)]`; for `pos > 2`, either keep strict or omit from `relaxed_ht`) -> `relaxed_ht` (S/O) and `relaxed_entity` (All).
  - Note: in `reader.py:252-257`, `mask_output` masks out `[PAD]`, `[MASK]`, and relations when `query_type == 1`, so all entities (including qualifier-only entities) remain candidates unless explicitly masked (unlike StarE's `ENT_POS_FILTERED=True`). Document whether `ENT_POS_FILTERED` is matched or not when comparing numbers.

---

## 5. Adapting UniHR for Inductive Setting (`JF-Ext`, `WIKI-Ext`, `WD-Ext`)

In `transformer.py`:
- `Global.__init__` (`lines 157-166`) creates `self.ent_embedding` `(ent_num, dim)` and `self.rel_embedding` `(rel_num*2+6, dim)`.
- `Global.forward()` (`lines 178-205`) runs `layers0` (`GATv2Conv`) + `layers1` (`CompGCNCov`) on the training graph and returns `embedding` of shape `(vocab_size, dim)`:
  `[special_embedding (2), rel_embedding[:rel_num], ent_embedding[:ent_num]]`.
- `Transformer.forward()` (`lines 399-415`) uses that single `embedding` matrix for **both** input lookup (`F.embedding(input_ids, embedding)`) and output logits (`torch.mm(x, embedding.transpose(0, 1)) + self.output_bias`).

**Clean adaptation hooks for unseen entities/roles:**
1. **External initialization / extension:** Add optional tensors `ext_ent_emb` `(num_unseen_ent, ext_dim)` and `ext_rel_emb` `(num_unseen_rel, ext_dim)` (plus linear projection `nn.Linear(ext_dim, dim)` if `ext_dim != dim`).
2. **Two inductive modes in `Global.forward()`:**
   - **With inductive observed graph:** Extend `graph_gat` / `graph` at test time with observed inductive facts, set `ent_embedding = cat([self.ent_embedding, proj(ext_ent_emb)], dim=0)` (and similarly for `rel_embedding`), and run `layers0`/`layers1` MP before slicing `[:total_rel]` and `[:total_ent]`.
   - **Zero-shot / no inductive MP:** Concatenate `proj(ext_ent_emb)` / `proj(ext_rel_emb)` directly onto the output of `Global.forward()` so `embedding[unseen_id]` is populated for both Transformer input and `torch.mm(x, embedding.T)`.
3. **Output bias & `mask_output`:** Extend `output_bias` with zeros for unseen vocab IDs (or disable `output_bias` for unseen IDs) and update `Vocabulary` + `vocab_size` at test time so `mask_output` allows unseen candidate entities.
