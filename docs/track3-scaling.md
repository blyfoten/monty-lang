# Track #3: Scaling the Cortical Engine to 100k–1M Concepts

## 1. Summary

Large brains now live in a **cortical store**: a directory with a SQLite database and memory-mapped
vectors, implemented in `src/monty_lang/storage/`. Section 2 is the audit that motivated it,
section 3 the design, section 4 the measurements, and section 5 the known limits.

| Bottleneck in the in-memory brain | What the store does instead |
| :--- | :--- |
| `float32`/`float64` matrices for every column and role in RAM | One quantized vector per concept and role (`int8` or `float16`), memory-mapped |
| 2,048-bit SDR index with long posting lists | 65,536-bit SDRs with a memory-mapped inverted index |
| `concept_cards` and causal edges as pickled dicts | Indexed SQLite tables, read on demand |
| Whole checkpoint rewritten for each taught fact | One small SQLite commit per write; base files are never modified |
| Index rebuilt on load | Index stored on disk and mapped |
| Ingest holds all texts and vectors in RAM | Streaming readers and one durable commit per batch |

Small `.pkl` brains keep working exactly as before. The store is used only when a store directory is
opened.

---

## 2. Detailed Codebase Audit (File & Line References)

### 2.1 Dense Relational Cortical Columns (`src/monty_lang/learning/relational_lm.py`)

- **Nested Python object graph with `float64` dense SDRs** (`src/monty_lang/learning/relational_lm.py:64-78`):
  `ConceptRelationalGraph` stores per-concept `dict[str, NDArray[float64]]` for `node_vecs`, `node_sdrs` (dense `float64` vectors rather than bit indices), `boundary_vecs`, `tactile_planes`, and `edge_deltas`.
- **Full-RAM `float64` BLAS cache invalidated on every write** (`src/monty_lang/learning/relational_lm.py:124-163`, `367`):
  `_get_role_blas()` materializes full `(N, subspace_dim)` and `(N, sdr_size)` `float64` matrices in RAM. `update_ltm_from_stm()` calls `self.invalidate_blas_cache()` (line 367), forcing an O(N) full rebuild after every single online write.
- **O(N) dense scan + O(N) Python loop per observation** (`src/monty_lang/learning/relational_lm.py:216-267`):
  `receive()` computes dense `node_mat @ bound_vec` and `sdr_mat @ sdr` over all `N` concepts, then runs `for idx, cid in enumerate(cids):` in pure Python across every concept. At N = 100k–1M this takes seconds per single inference step.
- **Monolithic `pickle` checkpointing** (`src/monty_lang/learning/relational_lm.py:694-718`):
  `RelationalMontyAgent.save()` / `load()` serializes the entire nested `ltm` dict tree across all LMs via `pickle.dump` / `pickle.load` directly to the destination file (non-atomic; a mid-write crash leaves a truncated, unreadable checkpoint).

### 2.2 Sparse SDR Inverted-Index Column (`src/monty_lang/learning/sparse_sdr_lm.py`)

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

### 2.3 Connected Knowledge Graph (`src/monty_lang/learning/knowledge_graph_lm.py`)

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

### 2.4 `concept_cards`, Web Server, Chat & CLI Checkpoints

- **Giant in-memory `concept_cards` dict** (`src/monty_lang/web/server.py:257`, `456`, `868-952`):
  All concept metadata and role facts live in `self.concept_cards: dict[str, dict[str, Any]]` in RAM and are pickled inside the brain file. At 1M concepts (~1 KB Python object overhead/card), `concept_cards` alone consumes ~1 GB RAM.
- **O(N) linear Python scan for concept search & exact lookup** (`src/monty_lang/web/server.py:954-995`, `src/monty_lang/pipelines/unified_chat.py:421,505,867`):
  `PlaygroundSession.search_concepts()` sorts all `known_concepts` and concatenates fact strings across every card in Python. `UnifiedMontyChat` repeatedly builds `set(self.agent.known_concepts)` on every turn (O(N) allocation per message).
- **O(N) dense matrix-vector product + full `np.argsort` in `inspect_concept`** (`src/monty_lang/web/server.py:1015-1028`):
  Computes `store.vectors @ v_self` and full `np.argsort(sims)` over all N concepts to fetch 5 nearest neighbors.
- **Full checkpoint rewrite on online writes without atomic swap** (`src/monty_lang/web/server.py:868-952`, `src/monty_lang/cli.py:387-390`):
  `save_fork()` and CLI `chat` (`if outcome.intent == "teach": system.save(memory_file)`) rewrite the entire `.pkl` file synchronously on every taught fact.

### 2.5 Bulk Ingestion, Sleep, and Embedding Cache Bottlenecks

- **Unbounded RAM during bulk ingest** (`src/monty_lang/envs/wordnet_10k.py:371-418`, `src/monty_lang/envs/curriculum_500.py:527-576`):
  `build_real_10k_monty_brain()` collects every text into `all_texts`, builds a full in-memory `vec_map: dict[str, NDArray[float32]]`, `np.vstack`s all rows into `base_roles`, and only then ingests and pickles everything in one shot. At 1M concepts this requires multi-gigabyte peak RAM.
- **Unbounded embedding cache leak** (`src/monty_lang/llm_bridge/client.py:77,233`):
  `LLMBridge._embed_cache: dict[str, NDArray[float64]]` caches every embedded text forever in `float64` with no eviction bound. Ingesting 1M concepts × 2 roles leaks >4 GB in `_embed_cache` alone.
- **O(N²) dense similarity matrices in sleep & analogy discovery** (`src/monty_lang/learning/sleep.py:224-226`, `src/monty_lang/envs/curriculum_500.py:404`):
  `SleepConsolidator.run_nrem()` and `_discover_cross_domain_links()` allocate full `(N, N)` `float64` `sim_mat = mat @ mat.T` (80 GB at N = 100k; 8 TB at N = 1M).
- **Slow 65k-width dense allocation in `WordSDRSemanticFoldingEncoder`** (`src/monty_lang/llm_bridge/local_encoder.py:768-773,822`):
  `encode_sdr()` allocates a dense `np.zeros(sdr_size, dtype=float64)` per token and per text; scaling `sdr_size` from 2,048 to 65,536 would allocate 512 KB per call unless accumulated sparsely.

The sizes and times in this audit are estimates from reading the code, not measurements. Section 4
has measurements, including one of the previous checkpoint format.

---

## 3. Design

### 3.1 On disk

```text
<brain>/
  cortex.sqlite            WAL-mode SQLite: the only source of truth
  LOCK                     advisory lock: one writer process
  segments/seg_<n>/        immutable base segment, rows sorted by key
    keys.i64.mmap          concept_id << 8 | role
    vectors.mmap           int8 or float16 unit vectors
    scales.f32.mmap        per-row scale
    norms.f32.mmap         original vector lengths (for dot products)
    sdr_bits.u16.mmap      64 active bits per row
    sdr_valid.u8.mmap      0 for zero vectors
    inv_offsets.i64.mmap   posting-list offsets, one per SDR bit
    inv_rows.i32.mmap      posting lists
    segment.json           shape, encoder, CRC32 of every file
```

`cortex.sqlite` holds concepts, facts, aliases, causal edges, a full-text index, schemas,
quarantined contradictions, correction planes, the encoder description, **the delta log**, and
**the name of the active segment**. An earlier draft had a separate `manifest.json` and write-ahead
file. Keeping both in SQLite means a card and its vector commit together, and there is no second
file that can disagree with the database after a crash.

### 3.2 Writes, reads, and compaction

- **Write:** one transaction stores the card and the quantized vector (in the `delta` table), then
  the vector enters an in-memory delta buffer. `synchronous=FULL` is the default, so an
  acknowledged write survives power loss, provided the disk honors flushes.
- **Read:** base segment plus delta buffer, with replaced and deleted base rows masked. Scores are the
  same before and after compaction, because the delta already holds quantized vectors.
- **Compact:** merge base and delta into a new segment while reads and writes continue, then switch
  the active segment and clear the merged delta rows in one transaction. This runs in the background
  after 20,000 pending vectors, on sleep, or through `brain-info --compact`.
- **Crash:** before the switch the old state is intact; after it the new one is. Unreferenced
  segments are removed at the next open. Tests kill the process with `SIGKILL` at each step.
- **Concurrency:** one writer process and any number of read-only handles. Within a process the store
  is thread-safe. Searches keep the files they are using mapped until they finish.

### 3.3 Search

- The SDR has 64 bands of 1,024 buckets (65,536 bits, 64 active). Each band hashes the vector with 10
  random hyperplanes. A query can also probe the neighboring buckets its projection nearly fell into.
- `sdr` mode shortlists 512 rows by shared bits and re-ranks them with the stored vectors.
- `exact` mode scans all rows.
- `auto` (the default) uses the shortlist only when its results are close enough to be trustworthy:
  cosine at least 0.88 with one probe, or 0.72 with three. Otherwise it scans. Brains below 20,000
  rows are always scanned.

### 3.4 Integration

- `ScalableMontyAgent` keeps the existing cortical columns, but only the 64 best matches for each clue
  are loaded into them. Scoring, voting, and evidence are unchanged code.
- `ScalableMontyBrain` runs the existing causal reasoning on indexed edge lookups.
- The Playground and `chat --memory-file` accept a store directory wherever they accept a `.pkl` file.
- `migrate-brain` converts sparse, dense, and knowledge-graph checkpoints. It recovers the embeddings
  from the saved columns, so nothing is embedded again, and it reports how closely the result
  reproduces the old columns.
- Opening a store with another backend, model, dimension, or encoder seed is refused.

### 3.5 Bulk ingest

`monty-lang ingest` streams Wikipedia `pages-articles` XML, Wikidata JSON dumps, JSONL, and TSV, plain
or compressed (`.gz`, `.bz2`, `.xz`), or generates concepts with `--synthetic N`. Batches commit
durably with their position, so `--resume` continues after an interruption. Causal edges come only from
explicit data: `edges` in JSONL and the cause and effect properties in Wikidata. Wikipedia text gives
descriptions and redirects, not edges.

## 4. Measurements

Measured on 8 CPUs, Python 3.15.2, NumPy 2.5.5, SQLite 3.53.1, with 256-dimensional
embeddings from the local Word-SDR encoder and the built-in synthetic corpus. Every phase ran in a
fresh process. Raw results: `docs/benchmarks/`. Reproduce with:

```bash
uv run monty-lang scale-store --concepts 100000 --work-dir /path/to/scratch --output result.json
```

| Measurement | 100,000 concepts | 1,000,000 concepts |
| :--- | ---: | ---: |
| Bulk ingest, embedding included | 25.9 s (3,864 concepts/s, 4 encoder processes) | 165.0 s (6,060 concepts/s, 6 encoder processes) |
| Final compaction within that | 0.87 s | 8.41 s |
| Cloud calls | 0 | 0 |
| Disk, int8 (of which vectors + SDR index) | 110 MB (66 MB) | 1096 MB (658 MB) |
| Disk, float16 (of which vectors + SDR index) | 128 MB (92 MB) | 1278 MB (914 MB) |
| **Store open, fresh process** | **0.029 s** | **0.029 s** |
| Store open, files evicted from the page cache | 0.029 s | 0.034 s |
| Interpreter start + engine imports (separate) | 0.086 s | 0.093 s |
| First SDR query, cached / evicted files | 2.1 / 28.0 ms | 8.1 / 76.8 ms |
| RSS before → after opening the store | 34 → 44 MB | 34 → 44 MB |
| Peak RSS while querying, int8 (private part) | 120 MB (45 MB) | 571 MB (48 MB) |
| Full chat brain open (separate imports) | 0.089 s (2.4 s) | 0.099 s (2.5 s) |
| Chat turn right after open: named concept / causal | 12 / 4 ms | 22 / 12 ms |
| Durable online write, p50 / p95 / p99 | 0.47 / 1.19 / 4.24 ms | 0.65 / 2.39 / 13.65 ms |
| Writes searchable at once / present after reopen | 500 / 500 of 500 | 500 / 500 of 500 |
| Compaction of those writes into the base | 0.64 s | 3.38 s |

RSS counts mapped file pages that happen to be cached; the kernel can drop those at any time.
"Private" memory is what the process really holds.

### Search at 100,000 concepts

200 queries of each kind. A *paraphrase* is a stored description with one word removed; a *vague clue*
is five words from the middle of one. Recall compares with an exact `float32` scan.

| Search | Vectors | Paraphrase p50 / p95 ms | Vague clue p50 / p95 ms | Recall@10, paraphrase | Recall@10, vague |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SDR candidates only, 1 probe | any | 0.41 / 0.68 | 0.26 / 0.37 | – | – |
| SDR candidates only, 3 probes | any | 0.55 / 0.74 | 0.44 / 0.62 | – | – |
| `sdr` | int8 | 1.04 / 1.28 | 0.88 / 1.10 | 0.902 | 0.967 |
| `auto` | int8 | 10.80 / 14.76 | 10.07 / 13.23 | 0.994 | 0.995 |
| `exact` | int8 | 9.41 / 12.87 | 9.36 / 12.27 | 0.996 | 0.998 |
| `sdr` | float16 | 1.04 / 1.31 | 0.93 / 1.30 | 0.903 | 0.969 |
| `auto` | float16 | 35.63 / 84.27 | 33.97 / 38.93 | 0.997 | 0.998 |
| `exact` | float16 | 34.16 / 40.98 | 34.29 / 40.60 | 1.000 | 1.000 |

- The SDR step alone takes well under a millisecond. The full `sdr` search, with re-ranking and name
  lookup, takes about one.
- `sdr` recall is lower because the tenth-best match is often a distant one, which hashing can miss.
- For these queries `auto` nearly always scans, because their tenth match is below its trust
  threshold. It is therefore about as slow as `exact`, and as accurate.
- `float16` scans are slower than `int8`, since NumPy converts them in software. `int8` is the default.

### Search at 1,000,000 concepts

| Search | Vectors | Paraphrase p50 / p95 ms | Vague clue p50 / p95 ms | Recall@10, paraphrase | Recall@10, vague |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SDR candidates only, 1 probe | any | 2.73 / 7.62 | 1.69 / 2.75 | – | – |
| SDR candidates only, 3 probes | any | 4.84 / 7.12 | 3.49 / 6.07 | – | – |
| `sdr` | int8 | 5.61 / 7.66 | 4.14 / 6.55 | 0.910 | 0.980 |
| `auto` | int8 | 9.87 / 119.80 | 5.57 / 8.90 | 0.965 | 0.980 |
| `exact` | int8 | 106.08 / 119.66 | 108.53 / 125.03 | 0.993 | 0.993 |
| `sdr` | float16 | 5.28 / 7.63 | 3.98 / 6.51 | 0.914 | 0.987 |
| `auto` | float16 | 9.66 / 364.49 | 5.93 / 9.89 | 0.970 | 0.987 |
| `exact` | float16 | 348.48 / 495.76 | 344.56 / 389.31 | 1.000 | 1.000 |

- **The SDR step is not sub-millisecond at this size.** Posting lists grow with the brain, so it takes
  2–5 ms. That is still 20 times faster than a scan.
- `auto` now mostly uses the index, because a larger brain has more close matches. Its recall is
  between that of `sdr` and `exact`. The p95 for paraphrases is a query that fell back to a scan. Use
  `mode="exact"` when completeness matters more than speed.

### Compared with the previous checkpoint format

The same 100,000 vectors in a `SparseSDRMontyAgent` pickle, without any cards or edges, took
0.77 s to load and raised RSS from 717 to 1049 MB. The file was 173 MB. Both figures
exclude imports.

## 5. Limits

- The synthetic corpus is regular. Speed and recall on real dumps will differ; the readers are tested
  on small samples in the real formats, not on a full dump.
- The local encoder is lexical. A store cannot find a synonym that the encoder does not relate.
- Full startup is dominated by importing PyTorch and `tbp.monty` (2.4 s), which the store cannot change.
- Hive-Mind merge and the curiosity forager copy whole brains in memory, so they refuse a store.
- NREM contrast planes between sibling concepts are not built for stores; sleep compacts instead.
  REM mines schemas from the 5,000 best-supported edges.
- Two different corpus items with the same name are both kept; the second gets a suffixed ID.
- Compaction rewrites the whole base segment, so its cost grows with the size of the brain.
- The writer lock uses `flock`. It is not enforced on Windows or reliable on some network filesystems.
