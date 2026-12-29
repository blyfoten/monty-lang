# The Unified Native Cortical Brain

One engine, `CorticalBrain` (`src/monty_lang/learning/cortical_brain.py`), now stands behind the
Playground, `monty-lang chat`, the curiosity explorer and forager, sleep, hive-mind merging, and the
Understanding Proof. It has no database, no regex intent router, and no hand-written synonym table.

| Before | Now |
| :--- | :--- |
| SQLite tables for concept descriptions, edges, schemas, and the delta log | One directory of memory-mapped arrays, an append-only log, and a JSON manifest |
| Three brains (`SparseSDRMontyAgent`, `ConnectedMontyBrain`, `ScalableMontyBrain`) | `CorticalBrain`; the first two names remain as aliases of it |
| Graph search over Python edge objects | Activation waves through signed CSR matrices, `W` and `W.T` |
| `schemas` dictionary | Level-2 columns with their own SDR prototypes and synapses |
| `discourse_memory.py` + `cognitive_router.py`, 3,209 lines | `cortical_intent.py`, 298 lines, and a file of training sentences |
| Built-in synonym groups in the Word-SDR encoder | Word meanings fitted on raw text only |

## 1. On disk

```text
<brain>/
  manifest.json             format, encoder, active segment, first live log (the source of truth)
  LOCK                      advisory lock: one writer process
  hot_<n>.log               append-only delta: one checksummed frame per committed change
  segments/seg_<n>/         immutable base, memory-mapped
    vectors.mmap            int8 or float16 unit prototypes, one row per (concept, role)
    keys, scales, norms     row key (concept_id << 8 | role), quantization scale, original length
    sdr_bits, sdr_valid     64 active bits out of 65,536 per row
    inv_offsets, inv_rows   inverted index: SDR bit -> rows
    labels.*                symbol table: int32 concept id <-> UTF-8 label
    aliases.*, tags.*       the same format for aliases and for relation/family/type names
    synapses_out_*          W by source:  indptr, indices, weights, polarity, relation, context
    synapses_in_*           W by target, i.e. W.T, in the same format
    hierarchy_out_*, _in_*  a second matrix pair that wires Level-2 schema columns to Level-1
    kind, family, flags     one small integer per concept (type, family, novel/level2/dead)
    trace.*                 optional verbatim text (see below)
    segment.json            shapes and CRC32 of every file
  <sidecar>/gen-<n>/        role_binding, event_frames, object_frames, action_models: immutable generations
```

- **Writes** append one frame to the hot log (synced to disk by default) and become visible in a small
  RAM overlay. Mapped files are never modified.
- **Reads** combine the mapped base with the overlay and mask replaced rows.
- **Compaction** runs during NREM sleep, or in the background after 20,000 pending rows. It writes a new segment
  and publishes it by atomically replacing `manifest.json`. A crash leaves the old state or the new one.
- **Sidecars** are saved as whole generations: written to a staging directory, synced, verified, renamed to
  `gen-<n>`, and then named by `manifest.json` in one atomic replacement. Read-only handles keep the generations
  of the manifest they opened until `refresh()`; the writer deletes a superseded generation only when no reader holds
  it. Brains with older flat sidecar directories are read in place, and move to generations at the next save or fork.
- **Events** instantiated live are in memory until `flush()`, `save_event_frames()`, or `CorticalBrain.save()`.
- **Forks** hard-link the immutable files and copy only the manifest and the log, so a fork of a
  1M-concept brain is made in milliseconds. Later changes are private to each fork.
- **Verbatim traces** are the one thing that is not cortical: descriptions, facts, and evidence sentences that
  chat can quote. Recognition and causal reasoning work without them, bulk ingest leaves them out unless
  `--keep-text` is given, and they are plain bytes addressed by concept, with no query interface. Without
  them the brain can still name, relate, and reason, but it cannot recite a definition.

## 2. Recognition

The columns hold a working set. A brain of up to 512 concepts is resident in them completely. In a larger one, each clue
first shortlists 64 concepts through the 65,536-bit index, and those are paged into the 2,048-bit voting
columns, which score, vote, and accumulate evidence as before.

The index has 64 bands of 1,024 buckets. A query reads 3 × 64 posting lists, counts shared bits per row,
keeps the best 512 rows, and re-ranks them with the stored prototypes. The count is one compiled sparse product: a
column per posting list times a vector of ones, in `uint8`. It still grows with the brain, because posting lists do.

## 3. Synapse operations

Every synapse has a target, a weight (how often it was reinforced), and a polarity. `W_pos` and `W_neg`
are the two polarity classes of one matrix. Activation travels in an excitatory and an inhibitory channel:

```text
pos' = W_pos @ pos + W_neg @ neg
neg' = W_neg @ pos + W_pos @ neg
```

Inhibiting an inhibitor therefore arrives as excitation. A column takes its sign from the first wave that
reaches it. Implementation: `storage/synapses.py`, `learning/synaptic_reasoning.py`.

| Question | Operation |
| :--- | :--- |
| What happens if A rises? | Repeated `W @ s` from A |
| Why did B fall? | Repeated `W.T @ s` from B; sources with no inputs of their own are the root levers |
| Two causes at once | Both waves reach B; `pos > 0` and `neg > 0` together mean a real conflict |
| Is "A raises B" true? | Compare the claimed sign with the forward path. If there is only a path in `W.T`, cause and effect were swapped |
| A : B :: C : ? | Match nodes of the two circuits by signatures computed from `W`: depth, sign, and signed in- and out-degree |

A claim that opposes a stored synapse is quarantined, not learned.

**Level-2 schema columns.** REM looks for causal motifs that recur in different episodes. Each becomes a
column with SDR prototypes in its own roles, plus one column per slot, wired in the hierarchy matrix:
schema → slots, slot → slot (signed), slot → fixed member, and schema → the cases it was mined from.
Level-1 searches never return them.

## 4. Intent and working memory

`cortical_intent.py` contains three small SDR columns trained when first used:

1. **Action**: diagnose, improve, verify, predict, compare, analogy, recall, clue, teach, opposite, reverse,
   solve, sleep.
2. **Word**: whether a word moves something up or down, negates, means "is a", or points back ("it",
   "both", "the other one").
3. **Role**: whether a mentioned concept is a cause, an effect, a topic, or an analogy term.

A feature is a word, its five-letter stem, or a pair of neighbors, and each switches on six hashed bits of 8,192. The
columns learn bit permanences with a softmax delta rule from `intent_examples.txt` (about 1,300 annotated
sentence patterns). Concept names are replaced by a slot before reading, so nothing depends on the domain.

The **working memory** is a decaying activation per concept in a cause and an effect channel. "It" reads out
the most active concept that fits the role that is still empty, and "both" reads out the two most active causes. No text is rewritten.

**Accuracy on unseen wording.** `tests/data/heldout_intents.txt` holds 65 paraphrases that are not used for
training. The right action is chosen for **56 of 65**, and the action with all its arguments and signs is right for **51 of 65**. Two
caveats. First, an earlier set of 63 paraphrases scored only 26 and 17; its lessons went into broader training
sentences and the present set replaced it. Second, training sentences and test sentences have the same author and
some share a pattern, so expect less from real users. Reproduce with `python tests/intent_holdout.py`.

## 5. Word meanings from raw text

`monty-lang fit-encoder CORPUS` counts which words occur near each other, weights the counts (positive
PMI), compresses them (truncated SVD), and keeps the strongest bits of each word as its folded SDR. No labels or
relations are used. The model file has a digest that becomes part of the encoder name, so brains built
with different models are never mixed.

The results here use WordNet 3.0 glosses, taken as running text: each dictionary word followed by its gloss.
WordNet's synonym sets and relations are deliberately not read, although synonyms do share a gloss, as in any dictionary.
That is 206,978 lines and 36,800 word stems, fitted in 15.7 s with 1.3 GB peak memory.

Unfitted, the encoder knows only word forms: "rotating" resembles "rotation", but "heat" does not resemble "temperature".

## 6. Results

### Understanding Proof

`monty-lang understanding-proof --backend local`, Word-SDRs fitted as above, 0 LLM calls:

| Part | Flat vector search | One column | Full Monty |
| :--- | ---: | ---: | ---: |
| 1. Schema transfer to new domains | 0.25 | 0.25 | **0.75** |
| 2. Causal counterfactuals | 0.00 | 0.00 | **1.00** |
| 3. Structural analogy | 0.00 | 0.00 | **1.00** |
| 4. Lie detection (sign flips, swapped roles) | 0.50 | 0.00 | **1.00** |
| 5. Recognition from vague clues (column ablation) | 1.00 | 1.00 | **1.00** |
| **Overall** | **0.35** | **0.25** | **0.95** |

Part 5 does not separate the systems by accuracy; there, three voting columns only raise the winning margin
(11.7 against 1.8 for one column). With the `mock` backend, whose vectors carry no meaning, the overall scores are 0.28 and 0.87.

The one miss of full Monty is a schema-transfer question about a cache *miss*: only the cache-*hit* schema was mined, so it
answers from that one. The benchmark is small, and the flat baseline cannot express some answers at all
(an analogy, a root cause with a remedy), so it scores 0 there by construction, as in the original version.

### Scale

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

## 7. Limits

- **English only, still.** The mechanism is language-neutral, but the training sentences are English.
  Direction verbs that are neither in them nor share a five-letter stem with one are not understood.
- Antonyms have similar embeddings, as in every distributional model. Signs come from the word column and the
  synapses, never from the embedding.
- **Behavior that changed in chat:** the trace reports `percept` and `recalled` instead of rewritten text; the
  optional LLM intent router is gone; a pronoun with nothing to refer to gets an honest "I don't know" and not a guess;
  a saved brain is no longer mixed with the demo graph, which is taught only to a fresh scratch brain.
- The dense `RelationalMontyAgent` still exists for the research benchmarks that compare against it, the
  interactive tutor, and the SymPy motor solver. It is not a brain that you can load or chat with, except
  through `chat --lm-backend relational`.
- Brains saved with SQLite must be re-ingested. Old `.pkl` brains convert with `migrate-brain`. The bundled
  motor policy is not carried over; it retrains on demand.
- `auto` search still scans the whole brain when the index finds no close match. That costs about
  a tenth of a second at 1M concepts. Use `mode="sdr"` for bounded latency.
- Paging 64 concepts into the columns takes 10–20 ms per clue, more than the search itself.
- Read-only handles see the brain as it was when opened, until `refresh()`.
- Tag names (relations, families) are never garbage-collected. Compaction rewrites the whole segment.
