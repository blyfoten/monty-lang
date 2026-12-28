# Track 3: Scaling to 100k–1M Concepts

Track 3 first moved large brains into SQLite plus memory-mapped vectors. That fixed memory use but left causal
knowledge in a relational database. The database is now gone: concepts, signed synapses, and schemas are memory-mapped
arrays in one directory. **The current design is described in
[unified-native-cortical-brain.md](unified-native-cortical-brain.md).** This page keeps the original audit and the measurements.

## 1. The audit that started it (history)

It describes the code at commit `7681b60`. Most of these files have since been replaced.

### 1.1 Dense Relational Cortical Columns (`src/monty_lang/learning/relational_lm.py`)

- **Nested Python object graph with `float64` dense SDRs** (`src/monty_lang/learning/relational_lm.py:64-78`):
  `ConceptRelationalGraph` stores per-concept `dict[str, NDArray[float64]]` for `node_vecs`, `node_sdrs` (dense `float64` vectors rather than bit indices), `boundary_vecs`, `tactile_planes`, and `edge_deltas`.
- **Full-RAM `float64` BLAS cache invalidated on every write** (`src/monty_lang/learning/relational_lm.py:124-163`, `367`):
  `_get_role_blas()` materializes full `(N, subspace_dim)` and `(N, sdr_size)` `float64` matrices in RAM. `update_ltm_from_stm()` calls `self.invalidate_blas_cache()` (line 367), forcing an O(N) full rebuild after every single online write.
- **O(N) dense scan + O(N) Python loop per observation** (`src/monty_lang/learning/relational_lm.py:216-267`):
  `receive()` computes dense `node_mat @ bound_vec` and `sdr_mat @ sdr` over all `N` concepts, then runs `for idx, cid in enumerate(cids):` in pure Python across every concept. At N = 100k–1M this takes seconds per single inference step.
- **Monolithic `pickle` checkpointing** (`src/monty_lang/learning/relational_lm.py:694-718`):
  `RelationalMontyAgent.save()` / `load()` serializes the entire nested `ltm` dict tree across all LMs via `pickle.dump` / `pickle.load` directly to the destination file (non-atomic; a mid-write crash leaves a truncated, unreadable checkpoint).

### 1.2 Sparse SDR Inverted-Index Column (`src/monty_lang/learning/sparse_sdr_lm.py`)

- **All vectors, SDRs, sibling planes, and CSR arrays resident in RAM** (`src/monty_lang/learning/sparse_sdr_lm.py:77-92`):
  `_RoleStorage` keeps `vectors` (`float32`), `sdr_idx` (`uint16`), `sib_midpoints`/`sib_normals` (`float16`), `inv_offsets` (`int32`), and `inv_rows` (`int32`) purely on the heap. At 1M concepts × 3 LMs × 2 roles × `subspace_dim=128`, `vectors` alone requires **3.07 GB** and NREM sibling planes add another **3.07 GB**.
- **2,048-bit SDR saturation & O(N) `np.bincount` per query** (`src/monty_lang/learning/sparse_sdr_lm.py:98-115`, `318-347`):
  With `sdr_size=2048` and `sdr_k=24` (~1.17% density), expected posting list length is `N * 24 / 2048`: ~1,172 rows/bit at 100k (~28k hits/query) and ~11,719 rows/bit at 1M (~281k hits/query). Worse, `_query_sdr_candidates()` calls `np.bincount(all_hits, minlength=m)` (line 340) and `np.argpartition(hit_counts, -k_eff)` (line 345) — allocating and scanning an `8 * m`-byte `int64` buffer on **every query** (~4 ms at 100k, ~44 ms at 1M per LM per step).
- **O(N) array reallocation + O(N·k log(N·k)) full index rebuild on every online write** (`src/monty_lang/learning/sparse_sdr_lm.py:236-263`, `296-315`):
  `ingest_batch()` appends new concepts via `np.vstack([store.vectors, ...])` and `np.vstack([store.sdr_idx, ...])` (full copy of the entire matrix!) and sets `store.inv_dirty = True`, invalidating the entire CSR index AND wiping NREM `sib_midpoints`/`sib_normals` (lines 260-262). The very next query executes `_rebuild_inverted_index()` (lines 296-315), running `np.argsort(bits_flat, kind="mergesort")` over all `M * k` postings (24M entries at 1M concepts).
- **Monolithic `pickle` persistence + synchronous cold-start index rebuild** (`src/monty_lang/learning/sparse_sdr_lm.py:1409-1468`):
  `SparseSDRMontyAgent.save()` dumps every LM's dense arrays into one `.pkl` file (non-atomic). `load()` deserializes everything into RAM and synchronously calls `lm.ensure_indexes_built()` (line 1468), rebuilding every CSR inverted index from scratch via `argsort` before the first query can run.
- **Unbounded in-memory dicts for string mappings and tactile planes** (`src/monty_lang/learning/sparse_sdr_lm.py:131-147`):
  `id_to_name`, `name_to_id`, `_edges`, `tactile_planes`, and `boundary_vecs` are all held in Python dicts and pickled as one blob.

### 1.3 Connected Knowledge Graph (`src/monty_lang/learning/knowledge_graph_lm.py`)

- **Backed by O(N) dense `RelationalMontyAgent`** (`src/monty_lang/learning/knowledge_graph_lm.py:214-233`):
  `ConnectedMontyBrain.__init__` instantiates `RelationalMontyAgent` (dense `float64` scan) rather than a scalable indexed store, and keeps `concept_descs`, `concept_types`, `edges`, `schemas`, `quarantined_contradictions`, and `read_docs_log` in RAM dicts.
- **O(N) linear scan during entity canonicalization (O(N²) total ingest)** (`src/monty_lang/learning/knowledge_graph_lm.py:239-277`):
  `_canonicalize_entity()` iterates `for existing in self.concept_descs:` on every extracted entity, performing substring and set-equality checks against all known concepts.
- **Full graph adjacency rebuild on every query** (`src/monty_lang/learning/knowledge_graph_lm.py:738-742`, `880-885`):
  `_build_adjacency()` iterates `for edge in self.edges.values()` on every `reason_multihop()`, `predict_downstream()`, and `_extract_structural_signatures()` call; `diagnose_root_causes()` similarly rebuilds `rev_adj` and `in_deg` from scratch on every call. At 100k–1M edges, each reasoning query pays O(|E|) overhead instead of indexed O(deg) neighbor lookups.
- **O(N²) pairwise entity fusion on merge** (`src/monty_lang/learning/knowledge_graph_lm.py:536-573`):
  `_resolve_merge_fusion_map()` computes dense `in_u @ ex_u.T` and runs a nested `O(|incoming| × |existing|)` Python loop.
- **Monolithic `pickle` save/load** (`src/monty_lang/learning/knowledge_graph_lm.py:1207-1244`):
  Rewrites the entire brain and all graph dicts via `pickle.dump` on save.

### 1.4 `concept_cards`, Web Server, Chat & CLI Checkpoints

- **Giant in-memory `concept_cards` dict** (`src/monty_lang/web/server.py:257`, `456`, `868-952`):
  All concept metadata and role facts live in `self.concept_cards: dict[str, dict[str, Any]]` in RAM and are pickled inside the brain file. At 1M concepts (~1 KB Python object overhead/card), `concept_cards` alone consumes ~1 GB RAM.
- **O(N) linear Python scan for concept search & exact lookup** (`src/monty_lang/web/server.py:954-995`, `src/monty_lang/pipelines/unified_chat.py:421,505,867`):
  `PlaygroundSession.search_concepts()` sorts all `known_concepts` and concatenates fact strings across every card in Python. `UnifiedMontyChat` repeatedly builds `set(self.agent.known_concepts)` on every turn (O(N) allocation per message).
- **O(N) dense matrix-vector product + full `np.argsort` in `inspect_concept`** (`src/monty_lang/web/server.py:1015-1028`):
  Computes `store.vectors @ v_self` and full `np.argsort(sims)` over all N concepts to fetch 5 nearest neighbors.
- **Full checkpoint rewrite on online writes without atomic swap** (`src/monty_lang/web/server.py:868-952`, `src/monty_lang/cli.py:387-390`):
  `save_fork()` and CLI `chat` (`if outcome.intent == "teach": system.save(memory_file)`) rewrite the entire `.pkl` file synchronously on every taught fact.

### 1.5 Bulk Ingestion, Sleep, and Embedding Cache Bottlenecks

- **Unbounded RAM during bulk ingest** (`src/monty_lang/envs/wordnet_10k.py:371-418`, `src/monty_lang/envs/curriculum_500.py:527-576`):
  `build_real_10k_monty_brain()` collects every text into `all_texts`, builds a full in-memory `vec_map: dict[str, NDArray[float32]]`, `np.vstack`s all rows into `base_roles`, and only then ingests and pickles everything in one shot. At 1M concepts this requires multi-gigabyte peak RAM.
- **Unbounded embedding cache leak** (`src/monty_lang/llm_bridge/client.py:77,233`):
  `LLMBridge._embed_cache: dict[str, NDArray[float64]]` caches every embedded text forever in `float64` with no eviction bound. Ingesting 1M concepts × 2 roles leaks >4 GB in `_embed_cache` alone.
- **O(N²) dense similarity matrices in sleep & analogy discovery** (`src/monty_lang/learning/sleep.py:224-226`, `src/monty_lang/envs/curriculum_500.py:404`):
  `SleepConsolidator.run_nrem()` and `_discover_cross_domain_links()` allocate full `(N, N)` `float64` `sim_mat = mat @ mat.T` (80 GB at N = 100k; 8 TB at N = 1M).
- **Slow 65k-width dense allocation in `WordSDRSemanticFoldingEncoder`** (`src/monty_lang/llm_bridge/local_encoder.py:768-773,822`):
  `encode_sdr()` allocates a dense `np.zeros(sdr_size, dtype=float64)` per token and per text; scaling `sdr_size` from 2,048 to 65,536 would allocate 512 KB per call unless accumulated sparsely.

The sizes and times in this audit are estimates from reading the code, not measurements.

## 2. Measurements of the current engine

8 CPUs, 256-dimensional Word-SDR embeddings, synthetic corpus, 200 queries of each kind, every phase in a fresh process.
Raw files: `docs/benchmarks/scale_store_100k.json` and `scale_store_1m.json`.

| Measurement | 100,000 concepts | 1,000,000 concepts |
| :--- | ---: | ---: |
| **Open a brain** (fresh process) | **0.010 s** | **0.009 s** |
| Open, files evicted from the page cache | 0.010 s | 0.010 s |
| **Durable online write**, p50 / p95 | **0.41** / 0.91 ms | **0.71** / 1.68 ms |
| **SDR query**, paraphrase, p50 / p95 | **0.67** / 0.89 ms | **2.42** / 3.38 ms |
| **SDR query**, vague clue, p50 / p95 | **0.63** / 0.73 ms | **1.78** / 2.12 ms |
| Disk, `int8` | 79 MB | 789 MB |
| Write p99 / slowest of 500 | 4.1 / 32.2 ms | 7.6 / 15.4 ms |
| Writes searchable at once / present after reopen | 500 / 500 of 500 | 500 / 500 of 500 |
| Index step alone (3 probes), paraphrase p50 / p95 | 0.41 / 0.61 ms | 1.68 / 2.02 ms |
| SDR query on `float16`, paraphrase p50 / p95 | 0.81 / 0.89 ms | 2.08 / 2.67 ms |
| Five waves of `W @ s` / `W.T @ s`, p50 | 0.15 / 0.15 ms | 0.15 / 0.15 ms |
| Synapses | 40,000 | 400,000 |
| Copy-on-write fork | 2.0 ms | 2.1 ms |
| Bulk ingest, embedding included | 30 s (3,362/s, 4 workers) | 201 s (4,971/s, 6 workers) |
| Main process peak RSS while ingesting | 1,075 MB | 3,329 MB |
| Compaction of 500 writes | 0.5 s | 4.1 s |
| Disk: symbol table / synapses / prototypes + SDR index | 3 / 3 / 73 MB | 30 / 30 / 730 MB |
| Disk, `float16` | 99 MB | 984 MB |
| RSS after opening / private memory while querying | 56 / 50 MB | 56 / 53 MB |
| Chat brain open (after 2.5 s of imports) | 0.16 s | 0.18 s |
| First chat turn, which trains the intent columns / next turn | 0.65 s / 6 ms | 0.70 s / 22 ms |

A *paraphrase* is a stored description with one word removed; a *vague clue* is five words from the middle of one.
Recall compares with an exact `float32` scan.

| Search, `int8` | 100k: p50 / p95 | 100k: recall@10 | 1M: p50 / p95 | 1M: recall@10 |
| :--- | ---: | ---: | ---: | ---: |
| `sdr`, paraphrase | 0.67 / 0.89 ms | 0.807 | 2.42 / 3.38 ms | 0.792 |
| `sdr`, vague clue | 0.63 / 0.73 ms | 0.974 | 1.78 / 2.12 ms | 0.976 |
| `auto`, paraphrase | 11.98 / 16.95 ms | 0.992 | 116.10 / 292.90 ms | 0.986 |
| `auto`, vague clue | 10.40 / 14.41 ms | 0.989 | 2.88 / 3.31 ms | 0.976 |
| `exact`, paraphrase | 9.98 / 15.93 ms | 0.992 | 118.81 / 150.54 ms | 0.992 |
| `exact`, vague clue | 10.09 / 15.29 ms | 0.995 | 114.52 / 129.40 ms | 0.991 |

- With `sdr`, the described concept itself came first in 100% (100k) and 100% (1M) of the paraphrase queries. What
  `sdr` misses are other members of the exact top ten, about two in ten for paraphrases.
- `auto`, the default, scans everything when the shortlist looks weak, so it does **not** have the 5 ms bound.
- Chat uses `auto` but trusts the shortlist once the first two hits are close, and scans otherwise.
- Timings vary with other load on the machine; p95 more than p50.

Reproduce: `monty-lang scale-store --concepts 1000000 --workers 6 --work-dir SCRATCH --output result.json`.

## 3. Compared with the SQLite version

The SQLite version (commit `88e6f7a`) was measured on the same machine with 1M concepts. It used an encoder with
hand-written synonym groups, so vectors and recall are not directly comparable.

| 1,000,000 concepts | SQLite version | Now |
| :--- | ---: | ---: |
| Open | 0.029 s | 0.009 s |
| Online write, p50 / p95 | 0.65 / 2.39 ms | 0.71 / 1.68 ms |
| `sdr` query, paraphrase p50 / p95 | 5.61 / 7.66 ms | 2.42 / 3.38 ms |
| `sdr` recall@10, paraphrase / vague clue | 0.910 / 0.980 | 0.792 / 0.976 |
| Disk, `int8` | 1096 MB, descriptions included | 789 MB, without descriptions |

## 4. Limits

See the limits in the [architecture document](unified-native-cortical-brain.md#7-limits). For scale in particular: the synthetic corpus is
regular, so speed and recall on real dumps will differ; the dump readers are tested on small samples in the real
formats, not on a full dump; and the writer lock uses `flock`, which is not enforced on Windows.
