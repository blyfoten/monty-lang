"""Benchmark of the cortical store: cold start, disk, memory, write and query latency, recall.

Every phase runs in its own fresh Python process, so memory and startup numbers are not
contaminated by earlier phases. Interpreter and import time is reported apart from store open time.
This module lives beside the engine, not in ``monty_lang.eval``, because importing that package
loads PyTorch and would hide what the engine itself costs.

Run it with ``monty-lang scale-store --concepts 100000 --work-dir <scratch dir>``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from monty_lang.storage import ConceptRecord, CorticalStore, EncoderMetadata
from monty_lang.storage.cortical_store import SearchMode

# Parent's clock when it spawned this process, so that interpreter startup is counted too.
_SPAWNED_AT = "MONTY_BENCH_SPAWNED_AT"
_READY_SECONDS = time.time() - float(os.environ.get(_SPAWNED_AT, "nan"))

_DIM = 256
_QUERIES = 200
_WRITES = 500
_TOP_K = 10
_COLD_RUNS = 5


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------
def _memory_mb() -> dict[str, float]:
    """Resident memory now and at its peak. Mapped files count only while cached in RAM."""
    fields = {"VmRSS": "rss_mb", "VmHWM": "peak_rss_mb", "RssAnon": "private_mb"}
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in fields:
                out[fields[key]] = round(int(value.split()[0]) / 1024, 1)
    except FileNotFoundError:  # not Linux
        pass
    return out


def _latency(samples: Sequence[float]) -> dict[str, float]:
    """Milliseconds."""
    values = np.asarray(samples) * 1000.0
    return {
        "p50_ms": round(float(np.percentile(values, 50)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "p99_ms": round(float(np.percentile(values, 99)), 3),
        "max_ms": round(float(values.max()), 3),
    }


def _timed[T](fn: Callable[[], T]) -> tuple[T, float]:
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def _evict_from_page_cache(root: Path) -> None:
    """Ask the kernel to forget these files, so that the next open really reads the disk."""
    for path in root.rglob("*"):
        if path.is_file():
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def _bridge() -> Any:
    """The offline encoder, using the fitted Word-SDR model if one is installed."""
    from monty_lang.llm_bridge.client import LLMBridge
    from monty_lang.llm_bridge.config import LLMBridgeConfig

    return LLMBridge(LLMBridgeConfig(backend="local", embedding_dim=_DIM))


def _queries(concepts: int) -> list[tuple[str, str, str]]:
    """``(source concept name, paraphrase, vague clue)`` for a fixed random sample."""
    from monty_lang.pipelines.bulk_ingest import synthetic_items

    rng = random.Random(7)
    wanted = set(rng.sample(range(concepts), _QUERIES))
    out = []
    for i, item in enumerate(synthetic_items(concepts)):
        if i in wanted:
            words = item.description.rstrip(".").split()
            dropped = rng.randrange(1, len(words))
            paraphrase = " ".join(words[:dropped] + words[dropped + 1 :])
            out.append((item.name, paraphrase, " ".join(words[2:7])))
    return out


# ---------------------------------------------------------------------------
# Phases (each one runs in a fresh process)
# ---------------------------------------------------------------------------
def _phase_prepare(queries_file: Path, concepts: int) -> dict[str, Any]:
    """Embed the queries ahead of time, so that query processes load only the storage engine."""
    bridge = _bridge()
    queries = _queries(concepts)
    np.savez(
        queries_file,
        names=np.array([q[0] for q in queries]),
        paraphrase=bridge.embed([q[1] for q in queries]).astype(np.float32),
        vague_clue=bridge.embed([q[2] for q in queries]).astype(np.float32),
        writes=bridge.embed([_write_text(i) for i in range(_WRITES)]).astype(np.float32),
    )
    return {}


def _write_text(i: int) -> str:
    return f"online concept {i}: a freshly taught idea about topic {i * 7919}"


def _phase_build(store_dir: Path, vectors_file: Path, concepts: int, workers: int) -> dict[str, Any]:
    """The real bulk-ingest pipeline, also keeping the float32 embeddings as ground truth."""
    from monty_lang.pipelines.bulk_ingest import ingest_items, synthetic_items

    names: list[tuple[str, str]] = []
    with vectors_file.open("wb") as raw:

        class RecordingStore(CorticalStore):
            def stage_batch(
                self, records: Sequence[ConceptRecord], vectors: npt.ArrayLike, **kwargs: Any
            ) -> None:
                names.extend((r.name, r.concept_id) for r in records)
                raw.write(np.asarray(vectors, dtype=np.float32).tobytes())
                super().stage_batch(records, vectors, **kwargs)

        bridge = _bridge()
        encoder = EncoderMetadata.from_bridge_config(bridge.config)
        with RecordingStore.create(store_dir, encoder) as store:
            report = ingest_items(store, bridge, synthetic_items(concepts), workers=workers)
            _, fork_s = _timed(lambda: store.fork(store_dir.with_name("fork")))
            shutil.rmtree(store_dir.with_name("fork"))
    vectors_file.with_suffix(".names.json").write_text(json.dumps(names))
    seconds = report.embed_and_store_seconds + report.compact_seconds
    return {
        "workers": workers,
        "embed_and_store_s": report.embed_and_store_seconds,
        "compact_s": report.compact_seconds,
        "concepts_per_s": round(concepts / seconds),
        "edges": report.edges_added,
        "cloud_calls": report.remote_calls,
        "main_process_peak_rss_mb": _memory_mb().get("peak_rss_mb"),
        "copy_on_write_fork_s": round(fork_s, 4),
        **_sizes(report.store),
    }


def _sizes(stats: dict[str, Any]) -> dict[str, float]:
    parts = {k: stats[k] for k in ("disk_mb", "symbol_table_mb", "synapses_mb", "traces_mb")}
    parts["vectors_and_index_mb"] = round(2 * parts["disk_mb"] - sum(parts.values()), 2)
    return parts


def _phase_requantize(source: Path, target: Path, vectors_file: Path) -> dict[str, Any]:
    """The same labels and embeddings as ``source``, stored as float16."""
    vectors = np.fromfile(vectors_file, dtype=np.float32).reshape(-1, _DIM)
    with CorticalStore.open(source, read_only=True) as src:
        encoder = EncoderMetadata(**{**src.encoder.to_dict(), "quantization": "float16"})
        with CorticalStore.create(target, encoder) as dst:
            batch: list[ConceptRecord] = []
            done = 0
            for record in src.iter_concepts():
                batch.append(record)
                if len(batch) == 5000 or done + len(batch) == len(vectors):
                    dst.stage_batch(batch, vectors[done : done + len(batch)])
                    done += len(batch)
                    batch = []
            dst.compact()
            stats = dst.stats()
    return _sizes(stats)


def _phase_cold_store(store_dir: Path) -> dict[str, Any]:
    """Open the store and answer one query, importing only the storage engine."""
    before = _memory_mb()
    store, open_s = _timed(lambda: CorticalStore.open(store_dir))
    after_open = _memory_mb()
    query = np.random.default_rng(1).normal(size=_DIM)
    _, first_query_s = _timed(lambda: store.search(query, top_k=_TOP_K, mode="sdr"))
    store.close()
    return {
        "interpreter_and_imports_s": round(_READY_SECONDS, 4),
        "open_s": round(open_s, 4),
        "first_sdr_query_s": round(first_query_s, 4),
        "rss_before_open_mb": before.get("rss_mb"),
        "rss_after_open_mb": after_open.get("rss_mb"),
    }


def _phase_cold_brain(store_dir: Path) -> dict[str, Any]:
    """Open a full chat-ready brain: columns, synapses, and working memory."""
    t0 = time.perf_counter()
    from monty_lang.web.server import PlaygroundSession

    import_s = _READY_SECONDS + time.perf_counter() - t0
    config = _bridge().config
    before = _memory_mb()
    session, open_s = _timed(
        lambda: PlaygroundSession(config, initial_brain=store_dir, runs_root=store_dir.parent)
    )
    after = _memory_mb()
    name = next(iter(session.brain.known_concepts)).replace("_", " ")
    turns = [_timed(lambda q=q: session.chat_turn(q))[1] for q in (  # type: ignore[misc]
        f"What is {name}?", f"What happens if {name} increases?",
    )]
    session.close()
    return {
        "interpreter_and_imports_s": round(import_s, 4),
        "open_s": round(open_s, 4),
        "exact_name_chat_turn_s": round(turns[0], 4),
        "causal_chat_turn_s": round(turns[1], 4),
        "rss_before_open_mb": before.get("rss_mb"),
        "rss_after_open_mb": after.get("rss_mb"),
        "peak_rss_mb": _memory_mb().get("peak_rss_mb"),
    }


def _phase_query(store_dir: Path, vectors_file: Path, queries_file: Path) -> dict[str, Any]:
    """Top-10 latency, and recall against an exact float32 scan of the original embeddings."""
    with np.load(queries_file) as prepared:
        names = prepared["names"].tolist()
        kinds = {kind: prepared[kind] for kind in ("paraphrase", "vague_clue")}
    out: dict[str, Any] = {}
    with CorticalStore.open(store_dir, read_only=True) as store:
        baseline = _memory_mb()
        store.search(kinds["paraphrase"][0], mode="exact")  # map every page once
        segment = store._snapshot().segment
        assert segment is not None
        for kind, vectors in kinds.items():
            units = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            for probes in (1, 3):
                out[f"sdr_candidates_{probes}_probe_{kind}"] = _latency([
                    _timed(
                        lambda u=u, p=probes: segment.sdrs.query(  # type: ignore[misc]
                            store._sdr.encode_query(u, probes=p), top_k=512
                        )
                    )[1]
                    for u in units
                ])
        hits: dict[tuple[str, str], list[list[str]]] = {}
        for mode in ("sdr", "auto", "exact"):
            for kind, vectors in kinds.items():
                results, seconds = [], []
                for vec in vectors:
                    found, elapsed = _timed(
                        lambda vec=vec, mode=mode: store.search(  # type: ignore[misc]
                            vec, top_k=_TOP_K, mode=cast(SearchMode, mode)
                        )
                    )
                    results.append([h.concept_id for h in found])
                    seconds.append(elapsed)
                hits[mode, kind] = results
                out[f"{mode}_{kind}"] = _latency(seconds)
        memory = _memory_mb()

    pairs = json.loads(vectors_file.with_suffix(".names.json").read_text())
    order, name_to_cid = [cid for _, cid in pairs], dict(pairs)

    # The ground truth needs every float32 vector in RAM, so it comes after the memory reading.
    truth = np.fromfile(vectors_file, dtype=np.float32).reshape(-1, _DIM)
    truth /= np.maximum(np.linalg.norm(truth, axis=1, keepdims=True), 1e-12)
    for kind, vectors in kinds.items():
        scores = vectors @ truth.T
        best = np.argpartition(-scores, _TOP_K, axis=1)[:, :_TOP_K]
        expected = [{order[i] for i in row} for row in best]
        for mode in ("sdr", "auto", "exact"):
            found_sets = hits[mode, kind]
            entry = out[f"{mode}_{kind}"]
            entry[f"recall_at_{_TOP_K}"] = round(
                float(np.mean([len(e & set(f)) / _TOP_K for e, f in zip(expected, found_sets, strict=True)])),
                4,
            )
            if kind == "paraphrase":
                entry["finds_source_first"] = round(
                    float(np.mean([
                        bool(f) and f[0] == name_to_cid[name]
                        for f, name in zip(found_sets, names, strict=True)
                    ])),
                    4,
                )
    out["memory"] = {
        "rss_before_queries_mb": baseline.get("rss_mb"),
        "peak_rss_mb": memory.get("peak_rss_mb"),
        "private_mb": memory.get("private_mb"),
    }
    return out


def _phase_write(store_dir: Path, queries_file: Path) -> dict[str, Any]:
    """Durable single-concept writes on top of the full base, then a compaction."""
    texts = [_write_text(i) for i in range(_WRITES)]
    with np.load(queries_file) as prepared:
        vectors = prepared["writes"]
    seconds, visible = [], 0
    with CorticalStore.open(store_dir) as store:
        for i, (text, vec) in enumerate(zip(texts, vectors, strict=True)):
            _, elapsed = _timed(
                lambda i=i, text=text, vec=vec: store.upsert(  # type: ignore[misc]
                    f"online_{i}", vectors={"define": vec}, description=text
                )
            )
            seconds.append(elapsed)
            visible += f"online_{i}" in {h.concept_id for h in store.search(vec, top_k=3)}
        report = store.compact()
        assert report is not None
        store.verify()
    # Reopen: everything must have survived.
    with CorticalStore.open(store_dir, read_only=True) as store:
        survived = sum(f"online_{i}" in store for i in range(_WRITES))
    return {
        **_latency(seconds),
        "writes": _WRITES,
        "immediately_searchable": visible,
        "present_after_reopen": survived,
        "compact_s": report.seconds,
        "peak_rss_mb": _memory_mb().get("peak_rss_mb"),
    }


def _phase_synapses(store_dir: Path) -> dict[str, Any]:
    """Signed forward (``W``) and backward (``W.T``) waves from random concepts that have edges."""
    from monty_lang.learning.cortical_brain import CorticalBrain

    with CorticalStore.open(store_dir, read_only=True) as store:
        brain = CorticalBrain(store=store)
        rng, out = np.random.default_rng(3), {}
        count = store.live_ids().size
        for name, backward in (("forward", False), ("backward", True)):
            chosen: list[str] = []
            while len(chosen) < _QUERIES:
                label = store.label_of(int(rng.integers(count)))
                if label and (store.edges_to(label) if backward else store.edges_from(label)):
                    chosen.append(label)
            waves = [
                _timed(lambda c=c, b=backward: brain.wave(c, max_hops=5, backward=b))  # type: ignore[misc]
                for c in chosen
            ]
            out[f"{name}_5_hops"] = _latency([s for _, s in waves])
            out[f"{name}_mean_reached"] = round(float(np.mean([len(w) - 1 for w, _ in waves])), 2)
        out["synapses"] = store.count("synapses")
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _run_phase(phase: str, *args: object) -> dict[str, Any]:
    command = [sys.executable, "-m", "monty_lang.storage.benchmark", phase, *map(str, args)]
    done = subprocess.run(
        command, capture_output=True, text=True, check=False,
        env={**os.environ, _SPAWNED_AT: str(time.time())},
    )
    if done.returncode != 0:
        raise RuntimeError(f"Benchmark phase '{phase}' failed:\n{done.stderr[-4000:]}")
    result: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
    return result


def _median_of(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in runs[0]:
        values = [r[key] for r in runs if r[key] is not None]
        out[key] = round(float(np.median(values)), 4) if values else None
    out["open_s_all_runs"] = [r["open_s"] for r in runs]
    return out


def run_scale_store_benchmark(
    concepts: int,
    work_dir: str | Path,
    *,
    workers: int = 4,
    log: Callable[[str], None] = lambda message: None,
) -> dict[str, Any]:
    """Build a store of generated concepts under ``work_dir``, measure it, and delete it."""
    if concepts <= _QUERIES:
        raise ValueError(f"The benchmark needs more than {_QUERIES} concepts.")
    root = Path(work_dir).resolve() / f"scale_store_{concepts}_{os.getpid()}"
    root.mkdir(parents=True)
    store, half, vectors = root / "int8", root / "float16", root / "vectors.f32"
    queries = root / "queries.npz"
    result: dict[str, Any] = {
        "concepts": concepts,
        "embedding_dim": _DIM,
        "encoder": _bridge().config.embedding_model + " (0 cloud calls)",
        "corpus": "built-in synthetic generator",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
        },
    }
    try:
        log("Building the int8 store through the bulk-ingest pipeline")
        result["bulk_ingest"] = _run_phase("build", store, vectors, concepts, workers)
        log("Building the float16 store")
        result["float16_store"] = _run_phase("requantize", store, half, vectors)

        _run_phase("prepare", queries, concepts)

        log("Measuring cold starts in fresh processes")
        result["cold_start_store"] = _median_of(
            [_run_phase("cold_store", store) for _ in range(_COLD_RUNS)]
        )
        if hasattr(os, "posix_fadvise"):
            runs = []
            for _ in range(_COLD_RUNS):
                _evict_from_page_cache(store)
                runs.append(_run_phase("cold_store", store))
            result["cold_start_store_uncached_files"] = _median_of(runs)
        result["cold_start_chat_brain"] = _median_of(
            [_run_phase("cold_brain", store) for _ in range(3)]
        )

        log("Measuring queries and recall")
        for label, path in (("int8", store), ("float16", half)):
            result[f"query_{label}"] = _run_phase("query", path, vectors, queries)
        log("Measuring synaptic waves")
        result["synapse_waves"] = _run_phase("synapses", store)
        log("Measuring durable online writes")
        result["online_write"] = _run_phase("write", store, queries)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return result


_PHASES: dict[str, Callable[..., dict[str, Any]]] = {
    "build": lambda s, v, n, w: _phase_build(Path(s), Path(v), int(n), int(w)),
    "requantize": lambda s, t, v: _phase_requantize(Path(s), Path(t), Path(v)),
    "cold_store": lambda s: _phase_cold_store(Path(s)),
    "cold_brain": lambda s: _phase_cold_brain(Path(s)),
    "prepare": lambda q, n: _phase_prepare(Path(q), int(n)),
    "query": lambda s, v, q: _phase_query(Path(s), Path(v), Path(q)),
    "write": lambda s, q: _phase_write(Path(s), Path(q)),
    "synapses": lambda s: _phase_synapses(Path(s)),
}


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run one benchmark phase (used internally).")
    parser.add_argument("phase", choices=sorted(_PHASES))
    parser.add_argument("args", nargs="*")
    options = parser.parse_args()
    print(json.dumps(_PHASES[options.phase](*options.args)))


if __name__ == "__main__":
    _main()
