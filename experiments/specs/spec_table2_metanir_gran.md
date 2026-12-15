# Technical Specification: MetaNIR Inductive Evaluation & PyTorch GRAN on WD50K(100)

## 1. Cloned Repositories & File Inventory

- **MetaNIR**: `experiments/repos/MetaNIR`
  - `Code/main.py`: CLI entry point, hyperparameter defaults, subgraph DB generation trigger, and trainer dispatch (`MNKGE` -> `trainer.train()`, `maker` -> `trainer.binary_baseline_train()`, others -> `trainer.baseline_train()`).
  - `Code/model.py`: Feature Representation Module (`Model.init_rel`, `Model.init_ent`) + `ExtGNN` wrapper.
  - `Code/ext_gnn.py`, `Code/egraph.py`, `Code/rgraph.py`: Representation Update Module (`ExtGNN`, `EntgraphCompConv`, `RelgraphConv`) using `dgl` and `torch_scatter`.
  - `Code/subgraph.py`: Meta-learning subgraph sampler (`gen_subgraph_datasets`, LMDB storage) and **Role Graph Export** (`get_rel_metagraph`, lines 204-322).
  - `Code/data.py`: Dataset loaders (`ValidData`, `TestData`, `TrainDataset`, `TrainSubgraphDataset`, `TestDataset`, `MaskTrainDatasetMarginLoss`, `BaselineTestDataset`, `BaselineBinaryTestDataset`).
  - `Code/trainer.py`: `Trainer` base class (`MNKGE` training/eval loop, `get_rank`, `get_transformer_scorer`, `baseline_train`).
  - `Code/meta_trainer.py`: `MetaTrainer(Trainer)` implementing `MNKGE` meta-learning and baseline scorers (`i_gran`, `i_stare`, `i_hahe`, `i_hytransformer`, `i_hinge`, `i_hyconve`, `i_shrinke`, `i_neuinfer`, `maker`).
  - `Code/stare.py`: `StarEConv` (`torch_geometric.nn.MessagePassing` + `torch_scatter`).
  - `Code/utils.py`: Logging, pickle serialization, `truncated_normal_`, `givens_rotations`.
- **HAHE**: `experiments/repos/HAHE` (cloned because `MetaNIR`'s `i_gran` is tightly coupled to `MetaTrainer` inductive code and cannot run standalone on transductive `WD50K(100)`).
  - `data/wd50k_100/{train.json, valid.json, test.json, all.json, vocab.txt}` (plus `jf17k`, `wikipeople`, `wd50k`, `wd50k_33`, `wd50k_66`).
  - `src/{run.py, reader.py, transformer.py, evaluation.py, graph.py}`.

---

## 2. MetaNIR Datasets & Exact Data Format

### 2.1 Availability
- `JF-Ext` (`--dataset IJF17K`), `WIKI-Ext` (`--dataset IWikiPeople`), and `WD-Ext` (`--dataset IWD50K`) are **not** included in the git repo.
- `README.md` provides the Google Drive folder: `https://drive.google.com/drive/folders/1dtHN-FMH1VYWUyEQGv7u7_PAp5AmL7gN?usp=drive_link`.
- Expected local path in `main.py:97`: `./data/<dataset>/test_data_0.pkl` (controlled by `--dataset` and `--data_num`, default `_0`).

### 2.2 Pickle Schema (`test_data_0.pkl`)
Verified from `Code/data.py` (`Data`, `ValidData`, `TestData`, `BaselineTestDataset`):
- `data['ent2id']`: `dict[str, int]` (entity vocabulary).
- `data['rel2id']`: `dict[str, int]` (role/relation vocabulary).
- `data['train_ents']`: collection of seen entity IDs.
- `data['train_rels']`: collection of seen role IDs.
- `data['train']['triples']`: `list[list[int]]` — training facts.
- `data['valid']` & `data['test']`: each is a `dict` with keys:
  - `'support'`: `list[list[int]]` (support graph facts for inductive inference).
  - `'query'`: `list[list[int]]` (all query facts).
  - `'query_uent'`: `list[list[int]]` (unseen-entity queries).
  - `'query_urel'`: `list[list[int]]` (unseen-role queries).
  - `'query_uboth'`: `list[list[int]]` (unseen-entity & unseen-role queries).
- **Fact Encoding**: Each fact is a flat list of alternating `[role_0, ent_0, role_1, ent_1, role_2, ent_2, ...]` (truncated to max length 16 in `TestDataset`, i.e., max 8 role-entity pairs). Even indices are role IDs; odd indices are entity IDs.
  - **Important**: `BaselineTestDataset` and `MaskTrainDatasetMarginLoss` slice `fact[1:16]`, dropping `fact[0]` (the subject's role) so that baselines see `(h, r, t, q_r1, q_v1, ...)` where even indices are entities and odd indices are relations. `TestDataset` (used by `MNKGE`) keeps `fact[:16]`.

---

## 3. Dependencies & PyTorch 2.x / Kaggle T4/P100 Compatibility

### 3.1 Pinned Legacy Requirements (`MetaNIR/README.md`)
- `Python 3.9.4`, `PyTorch 1.9.1`, `NumPy 1.19.2`, `torch-scatter 2.0.8`, plus `dgl`, `lmdb`, `tensorboard`, `tqdm` (and `torch_geometric` only for `i_hahe` / `i_stare`).

### 3.2 Concrete PyTorch 2.x / NumPy 1.24+ / Kaggle Gotchas
1. **`np.int` removed in NumPy >= 1.24**: `MetaNIR/Code/meta_trainer.py:523` uses `dtype=np.int` -> must be patched to `int` or `np.int64`.
2. **`np.Inf` removed in NumPy 2.0**: `HAHE/src/evaluation.py:69` uses `-np.Inf` -> must be patched to `-np.inf`.
3. **`torch.autograd.set_detect_anomaly(True)`**: Enabled unconditionally when `use_seed == 'True'` in `MetaNIR/Code/trainer.py:43`. On PyTorch 2.x this causes severe training slowdown; disable during normal runs.
4. **`dgl` & `torch_scatter` on Kaggle (PyTorch 2.x + CUDA 12.x)**:
   - Not preinstalled in Kaggle's default image and often hit ABI/wheel mismatches on PyTorch 2.4+.
   - In `MetaNIR`, `dgl` is only used for `dgl.graph`, `dgl.reverse`, and `g.update_all(fn.copy_e, fn.mean)` in `model.py`, `egraph.py`, `rgraph.py`, and `data.py`. This is trivial to replace with pure PyTorch `index_add_` + degree division if `dgl` wheel installation fails on Kaggle.
5. **Bug in `MetaTrainer.__init__` (`meta_trainer.py:238`)**:
   - `self.optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr)` only registers `self.model.parameters()` (`Model` in `model.py`), omitting `self.layers`, `self.output_linear`, `self.edge_*_embedding`, `self.mask_emb`, etc. which are attributes on `MetaTrainer` (not `self.model`). When integrating `UniHR` or running baselines in `MetaTrainer`, collect all trainable parameters explicitly.

---

## 4. Exact Evaluation Protocol & Key Modules in MetaNIR

### 4.1 Role Graph Export, Feature Representation, and GRAN Scorer
- **Role Graph Export**: `get_rel_metagraph(facts_list, u_redu="False")` in `Code/subgraph.py:204-322`.
  - Extracts 16 meta-relation edge types (`0..6` intra-fact role pairs `r_h/r_t/q`; `7..15` cross-fact shared-entity role pairs `h/t/e`) and builds `pattern_g` (`Data.get_pattern_g`, `data.py:48-58`).
- **Feature Representation Module (`+ init`)**: `Model.init_rel` (`model.py:52-66`) and `Model.init_ent` (`model.py:69-85`).
  - `init_rel`: aggregates `pattern_rel_feat[etypes]` (16 meta-relation embeddings) over `pattern_g` via mean pooling to initialize unseen roles; overwrites `train_rels` with learned `self.rel_feat[train_rels]`.
  - `init_ent`: projects `init_rel_feat @ self.rel2ent_feat`, aggregates over reversed entity-fact bipartite graph `g` (`dgl.reverse(g)`) via mean pooling to initialize unseen entities; overwrites `train_ents` with learned `self.ent_feat[train_ents]`.
  - Used identically for `MNKGE` and all inductive baselines (`i_stare`, `i_gran`, `i_hinge`, etc.) via `self.model = Model(args)` in `MetaTrainer.__init__`.
- **GRAN Scorer (`i_gran`)**: `TransformerLayer_gran` / `MultiHeadAttention_four` in `Code/meta_trainer.py:2467-2524`, called from `transformer_scorer` (`meta_trainer.py:2326-2337`).
  - Uses 5 edge types (`0..4` from `edge_labels` at `meta_trainer.py:213-222`) and 2-term edge-aware attention: `einsum("bqhd,bkhd->bhqk", query, key) + einsum("bqhd,bqkd->bhqk", query, edge_key)`.

### 4.2 Inductive Evaluation Protocol (Table 2)
- **50 Negative Candidates**: `--num_sample_cand 50` (default in `main.py:25`).
  - In both `trainer.py:751-752` (`MNKGE`) and `meta_trainer.py:841-842` (baselines):
    ```python
    eval_candidates = random.sample(total_negatives, self.args.num_sample_cand)
    eval_candidates[0] = truth[_]
    ```
  - **Detail**: Overwriting index `0` means the ranked candidate list has **50 candidates total** (1 ground truth + 49 sampled negatives).
- **Filtering Logic**: `ques2ans` (`data.py:61-71`) maps each masked fact tuple to all true answers across `sup_facts + que_facts` (`ValidData`/`TestData`) or `valid + test` (`BaselineTestDataset`). `total_negatives` excludes all indices where `label[_][i] == 1`.
- **Entity vs Role Prediction**:
  - `MNKGE` (`trainer.py:448-470`): runs `TestDataset(..., pred_type='ent')` (odd positions `k % 2 == 1`) and `TestDataset(..., pred_type='rel')` (even positions `k % 2 == 0`) separately.
  - Baselines (`meta_trainer.py:576-697`): `BaselineTestDataset` iterates over all positions of `fact[1:16]`, splitting metrics into `entity` (`k % 2 == 0`), `relation` (`k % 2 == 1`), and `uent_*` / `urel_*` / `uboth_*`.
- **Seeds & Runs**:
  - `use_seed='True'` sets `torch.manual_seed(0)`, `random.seed(0)`, `np.random.seed(0)` (`trainer.py:40-42`).
  - `--eval_times 5` (default in `main.py:24`) repeats test-set evaluation 5 times (resampling the 49 negatives each pass) and averages MRR / Hits@1 / Hits@5 / Hits@10. (Note: `README.md` examples pass `--use_seed False`).

---

## 5. Integration Plan & Cleanliness Assessment

### 5.1 (a) PyTorch `GRAN` on Transductive `WD50K(100)` (Table 1)
- **Can `MetaNIR`'s `i_gran` run standalone?** **No.** It is hardwired to `MetaTrainer` + DGL `Model` + `BaselineTestDataset` (`test_data_0.pkl` inductive format, `fact[1:16]` slicing).
- **Recommended clean path**: Use `experiments/repos/HAHE`:
  1. `HAHE/data/wd50k_100/` already contains `train.json`, `valid.json`, `test.json`, `all.json`, `vocab.txt`.
  2. `HAHE/src/transformer.py` with `use_global=False` (and skipping `graph.py` / `torch_geometric` imports) runs in **pure PyTorch** (zero `dgl` / `torch_scatter` / `PyG` needed).
  3. Replace HAHE's 4-term `edge_query` attention + 14-type `edge_labels` with `GRAN`'s 2-term `edge_key`/`edge_value` attention + 5-type `edge_labels` (from `MetaNIR/Code/meta_trainer.py:213-222, 2513-2520`).
  4. Extend `HAHE/src/evaluation.py` to compute **both** `Strict` (filter by full fact `key` in `all.json`) and `Relaxed` (filter `S/O` by `(h, r, t)` ignoring qualifiers) for `S/O` and `All` (`MRR`, `H@1`, `H@10`).
  5. Patch `-np.Inf` -> `-np.inf` in `HAHE/src/evaluation.py:69`.

### 5.2 (b) Plugging `UniHR` (+ MetaNIR Feature Representation `init`) into MetaNIR Inductive Eval (Table 2)
- **Cleanliness**: **High**, provided we isolate the evaluation harness or fix `MetaTrainer`:
  - Keep `Data` / `ValidData` / `TestData` / `TestDataset` (`data.py`) and `Model.init_rel` / `Model.init_ent` (`model.py`) — optionally replacing `dgl` in `model.py` & `data.py` with pure PyTorch `index_add_` for painless Kaggle T4/P100 execution.
  - Because `UniHR` operates on `(role, entity)` pairs directly (like `MNKGE`, without dropping `fact[0]`), it plugs directly into `TestDataset` (`fact[:16]`) and `Trainer.get_rank` (`num_sample_cand=50`, `eval_times=5`, `entity` vs `relation` split).
  - Fix the `MetaTrainer` optimizer bug (`optim.Adam` must include both `Model` init parameters and `UniHR` scorer parameters) and `np.int` -> `int`.
