# monty-lang

Experimental research framework exploring how Numenta / Thousand Brains Project **Monty** (`tbp.monty`) — combined with **Sparse SDR cortical columns**, **HTM Temporal Memory**, **signed causal graphs**, and **offline NREM/REM sleep** — can learn, organize, verify, and reason over language and world concepts using a pluggable LLM tutor (**Vertex AI**, **Gemini API**, or **local vLLM**).

## Key Capabilities & Architecture

- **Sparse SDR Cortical Columns (`SparseSDRMontyAgent`)** — 2,048-bit k-WTA Sparse Distributed Representations with CSR inverted indexing, scaling smoothly to **10,000+ real-world concepts** (Open English WordNet 2024 + STEM + SymPy curriculum) and stress-tested up to **50,000 concepts** on CPU (`src/monty_lang/learning/sparse_sdr_lm.py`).
- **6 Universal Cognitive Coordinates** — Domain-agnostic reference frame (`identity`, `structure`, `antecedent`, `consequence`, `context`, `contrast`) with transparent legacy compatibility (`src/monty_lang/learning/cognitive_roles.py`).
- **Signed Multi-Hop Causal Brain & Level-2 REM Schema Induction** — Verifies causal polarity (`+1/-1`), quarantines contradictions, runs 0-LLM multi-hop spreading activation, and lifts recurring cross-episode causal motifs into reusable **Level-2 Schemas** via unsupervised REM clustering (`src/monty_lang/learning/knowledge_graph_lm.py`, `src/monty_lang/learning/schema_induction.py`).
- **Autonomous Curiosity Explorer & Budgeted Continuous Forager** — Self-directed gap hunting (0 LLM to pick gaps from Monty's own 10k SDR LTM & dangling causal endpoints), sense-grounded prompting, counterfactual self-contradiction checks, dynamic convergence stopping, and analogy-sibling foraging (`src/monty_lang/pipelines/curiosity_explorer.py`, `src/monty_lang/pipelines/curiosity_forager.py`).
- **Lossless Multi-LLM Hive-Mind Fork & Swarm Merge** — Forks a Sparse SDR brain across multiple parallel instances and rotating LLMs, then merges all forks losslessly back into one unified brain with `100%` baseline retention and cross-LLM consensus/conflict tracking (`src/monty_lang/pipelines/hive_mind_merge.py`, `src/monty_lang/pipelines/curiosity_forager.py`).
- **Offline Sleep Consolidation (NREM + REM)** — Synaptic downscaling, minicolumn-bucket contrastive sibling sorting, and action-conditioned counterfactual dreaming (`src/monty_lang/learning/sleep.py`).
- **Symbolic & Mechanical Motor Solver ("Thinking by Acting")** — Goal-directed algebra & physics solving in exact SymPy with 0 LLM chat calls at test time (`src/monty_lang/pipelines/motor_math_agent.py`).
- **Level-1 Cochlear Audio HTM + Dual-Modality Voting** — Speed-invariant spoken audio + text multisensory recognition (`src/monty_lang/learning/audio_htm.py`).
- **Interactive Glass-Box Web Playground & Architecture Blueprint** — Live local web UI (`http://127.0.0.1:8765`) + standalone interactive architecture guide (`http://127.0.0.1:8765/architecture`) inspecting every cortical column, SDR vote, causal chain, schema, and curiosity transcript (`src/monty_lang/web/`).

## Quick Start

```bash
# 1. Install Python 3.15 + dependencies
uv sync --extra dev --python 3.15

# 2. Configure local environment (gitignored; auto-loaded by CLI and infra scripts)
cp .env.example .env
# Edit .env and set GOOGLE_CLOUD_PROJECT=your-gcp-project-id (or GEMINI_API_KEY / vLLM URL)

# 3. Run the full offline test suite (33 deterministic tests, 0 cloud calls)
uv run pytest -v

# 4. Verify Vertex AI connectivity (after `gcloud auth application-default login`)
uv run monty-lang check-bridge --backend vertex
```

## Running Benchmarks & Playground

All CLI commands automatically read `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION` from `.env` (or you can override with `--project` / `--location`):

```bash
# Build a 10,000-concept Real-World Sparse SDR Monty Brain (WordNet 2024 + STEM + SymPy)
uv run monty-lang build-10k-brain --count 10000 --backend vertex

# Launch the Glass-Box Web Playground (http://127.0.0.1:8765 + /architecture)
# Chat auto-loads the swarm-fused causal + REM schema brain (disable with --no-understanding)
uv run monty-lang playground --backend vertex --brain runs/brains/monty_10k_real_brain.pkl

# Run Autonomous Curious Monty Explorer on any topic (dynamic stopping + counterfactual checks)
uv run monty-lang explore --topic "turbocharged internal combustion engine" --max-turns 10 --backend vertex

# Core research benchmarks
uv run monty-lang run-all --backend vertex --output-dir runs/vertex_full
uv run monty-lang stress-test --backend vertex
uv run monty-lang hierarchy-eval --backend vertex
uv run monty-lang self-play --backend vertex
uv run monty-lang fork-study --backend vertex
uv run monty-lang sleep --backend vertex
uv run monty-lang motor-solve --backend vertex
uv run monty-lang audio-eval --backend vertex
uv run monty-lang multihop-eval --backend vertex
uv run monty-lang scale-50k --backend vertex

# Interactive CLI chat backed by Monty's persistent LTM
uv run monty-lang chat --backend vertex --lm-backend relational
```

## 100% offline local brain (no cloud, no LLM)

```bash
uv run monty-lang check-bridge --backend local
uv run monty-lang understanding-proof --backend local
uv run monty-lang playground --backend local
```

- `local` (alias `local_sdr`) embeds text in-process with the NumPy Word-SDR Semantic Folding encoder.
- `local_onnx` runs your own ONNX embedding model. It needs `onnxruntime` and `tokenizers` installed,
  plus `MONTY_LOCAL_ONNX_MODEL=/path/model.onnx` (and `MONTY_LOCAL_ONNX_TOKENIZER` if `tokenizer.json`
  isn't beside it). If anything is missing it stops with an error; set `MONTY_LOCAL_ONNX_FALLBACK=1`
  to fall back to the Word-SDR encoder with a warning instead.
- Local backends only embed. Broca voice and curiosity learning need an LLM, so they are unavailable.
- Brains saved with another backend use a different embedding space and are refused; rebuild them.

## Deploying on GCP

### Option 1 — CPU VM + Vertex AI (no GPU quota needed)
```bash
# Reads GOOGLE_CLOUD_PROJECT and GCP_ZONE from .env
./infra/provision_cpu_vertex_vm.sh
```

### Option 2 — GPU Spot VM + Local vLLM
```bash
MACHINE_TYPE=g2-standard-16 ./infra/provision_gpu_vllm_vm.sh
# On the VM:
docker compose -f infra/docker-compose.vllm.yml up -d
uv run monty-lang run-all \
  --backend openai_compat \
  --base-url http://localhost:8000/v1 \
  --chat-model Qwen/Qwen2.5-14B-Instruct-AWQ \
  --embedding-model BAAI/bge-small-en-v1.5
```
