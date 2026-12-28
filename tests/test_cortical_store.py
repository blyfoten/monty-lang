"""Storage engine: quantization, SDR index, delta buffer, compaction, durability, concept cards."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.storage import (
    ConceptRecord,
    CorticalStore,
    EdgeRecord,
    EncoderMetadata,
    IncompatibleVectorSpaceError,
    StorageCorruptionError,
    StorageError,
    StoreLockedError,
)
from monty_lang.storage.quantized_memmap import dequantize, normalize_rows, quantize
from monty_lang.storage.sdr_index import SDR65kEncoder

DIM = 64
Matrix = npt.NDArray[np.float32]


def _encoder(**changes: Any) -> EncoderMetadata:
    base = {"backend": "local", "embedding_model": "m", "embedding_dim": DIM, "encoder_seed": 42}
    return EncoderMetadata(**{**base, **changes})


def _vectors(n: int, *, seed: int = 0, dim: int = DIM) -> Matrix:
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


def _near(vectors: Matrix, cosine: float, *, seed: int = 1) -> Matrix:
    """Vectors at an exact cosine from the given ones."""
    unit, _ = normalize_rows(vectors)
    noise = _vectors(len(unit), seed=seed, dim=unit.shape[1])
    noise -= np.sum(noise * unit, axis=1, keepdims=True) * unit
    noise, _ = normalize_rows(noise)
    return (cosine * unit + np.sqrt(1 - cosine**2) * noise).astype(np.float32)


def _fill(store: CorticalStore, vectors: Matrix, *, prefix: str = "c", compact: bool = True) -> None:
    store.stage_batch([ConceptRecord(f"{prefix}{i}", f"about {i}") for i in range(len(vectors))], vectors)
    if compact:
        store.compact()


@pytest.fixture
def store(tmp_path: Path) -> Any:
    with CorticalStore.create(tmp_path / "s", _encoder(), compact_rows=None) as opened:
        yield opened


def _top(store: CorticalStore, vec: npt.ArrayLike, **kwargs: Any) -> str | None:
    hits = store.search(vec, top_k=1, **kwargs)
    return hits[0].concept_id if hits else None


# -- quantization ------------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "tolerance"), [("int8", 0.01), ("float16", 0.001)])
def test_quantized_cosines_match_float64(mode: Any, tolerance: float) -> None:
    raw = _vectors(500, dim=256) * 1e6  # would overflow float16 without normalization
    unit, _ = normalize_rows(raw)
    approx = dequantize(*quantize(raw, mode)[:2])
    exact = unit.astype(np.float64)
    assert np.abs(approx @ approx.T - exact @ exact.T).max() < tolerance


@pytest.mark.parametrize("mode", ["int8", "float16"])
def test_recall_against_float64_scan(tmp_path: Path, mode: Any) -> None:
    vectors = _vectors(3000)
    queries = _near(vectors[:100], 0.6)
    unit = vectors.astype(np.float64) / np.linalg.norm(vectors, axis=1, keepdims=True)
    truth = np.argsort(-(queries @ unit.T), axis=1)[:, :10]
    with CorticalStore.create(tmp_path / "s", _encoder(quantization=mode)) as store:
        _fill(store, vectors)
        recalls = [
            len({f"c{i}" for i in row} & {h.concept_id for h in store.search(q, mode="exact")}) / 10
            for q, row in zip(queries, truth, strict=True)
        ]
    assert np.mean(recalls) >= 0.97


def test_dot_metric_uses_original_magnitudes(store: CorticalStore) -> None:
    v = _vectors(1)[0]
    store.upsert("small", vectors={"define": v})
    store.upsert("large", vectors={"define": v * 10})
    for _ in range(2):  # from the delta, then from the base segment
        hits = store.search(v, metric="dot")
        assert [h.concept_id for h in hits] == ["large", "small"]
        assert hits[0].score == pytest.approx(10 * float(v @ v), rel=0.01)
        store.compact()


def test_zero_and_invalid_vectors(store: CorticalStore) -> None:
    store.upsert("zero", vectors={"define": np.zeros(DIM)})
    store.upsert("one", vectors={"define": np.ones(DIM)})
    store.compact()
    assert store.search(np.zeros(DIM)) == []
    assert _top(store, np.ones(DIM)) == "one"
    for bad in (np.full(DIM, np.nan), np.full(DIM, np.inf), np.ones(DIM + 1)):
        with pytest.raises(ValueError):
            store.upsert("bad", vectors={"define": bad})
        with pytest.raises(ValueError):
            store.search(bad)
    assert "bad" not in store


# -- 65,536-bit SDR index ----------------------------------------------------------------------


def test_sdr_codes_are_sparse_wide_and_deterministic() -> None:
    unit, _ = normalize_rows(_vectors(50))
    first, valid = SDR65kEncoder(dim=DIM).encode(unit)
    second, _ = SDR65kEncoder(dim=DIM).encode(unit)
    assert np.array_equal(first, second)
    assert valid.all()
    assert first.shape == (50, 64)
    assert first.max() > 60_000
    assert all(len(set(row)) == 64 for row in first.tolist())


def test_sdr_retrieval_accuracy(store: CorticalStore) -> None:
    vectors = _vectors(20_000)
    _fill(store, vectors)
    for cosine, wanted in ((0.95, 1.0), (0.8, 0.97)):
        queries = _near(vectors[:200], cosine)
        found = [_top(store, q, mode="sdr") for q in queries]
        assert np.mean([f == f"c{i}" for i, f in enumerate(found)]) >= wanted


def test_auto_falls_back_to_exact_for_distant_queries(
    store: CorticalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = _vectors(5000)
    _fill(store, vectors)
    monkeypatch.setattr("monty_lang.storage.cortical_store._EXACT_ROWS", 100)
    for q in _near(vectors[:50], 0.3):
        assert store.search(q) == store.search(q, mode="exact")


def test_sdr_query_ranks_by_shared_bits(store: CorticalStore) -> None:
    vectors = _vectors(2000)
    _fill(store, vectors)
    index = store._snapshot().segment.sdrs  # type: ignore[union-attr]
    unit, _ = normalize_rows(_near(vectors[:20], 0.7))
    odd_rows = lambda rows: rows % 2 == 1
    for probes in (1, 3):
        for u in unit:
            bits = store._sdr.encode_query(u, probes=probes)
            overlap = np.isin(index.bits, bits).sum(axis=1)
            for top_k in (1, 10, 5000):
                for keep in (None, odd_rows):
                    pool = overlap if keep is None else np.where(np.arange(2000) % 2 == 1, overlap, 0)
                    expected = np.lexsort((np.arange(2000), -pool))[:top_k]
                    expected = expected[pool[expected] > 0]
                    rows, counts = index.query(bits, top_k=top_k, row_filter=keep)
                    assert rows.tolist() == expected.tolist()
                    assert counts.tolist() == pool[expected].tolist()


def test_posting_lists_match_the_stored_codes(store: CorticalStore) -> None:
    _fill(store, _vectors(300))
    index = store._snapshot().segment.sdrs  # type: ignore[union-attr]
    assert index.total_postings == 300 * 64
    for bit in {int(b) for b in index.bits[:3].ravel()}:
        rows = index.posting_list(bit)
        assert rows.tolist() == np.flatnonzero((index.bits == bit).any(axis=1)).tolist()


# -- delta buffer and compaction ---------------------------------------------------------------


def test_read_your_writes_updates_and_tombstones(store: CorticalStore) -> None:
    vectors = _vectors(50)
    _fill(store, vectors)
    new = _vectors(3, seed=9)
    store.upsert("fresh", vectors={"define": new[0]}, description="a new idea")
    store.upsert("c7", vectors={"define": new[1]})
    assert store.delete("c8")
    assert not store.delete("c8")

    def check() -> None:
        assert _top(store, new[0]) == "fresh"
        assert _top(store, new[1]) == "c7"
        assert _top(store, vectors[7]) != "c7"  # the superseded base row is hidden
        assert "c8" not in {h.concept_id for h in store.search(vectors[8], top_k=60)}
        assert store.get("c8") is None
        assert len(store) == 50
        assert len(store.search(vectors[0], top_k=100)) == 50

    check()
    before = store.search(vectors[3], top_k=20)
    store.compact()
    check()
    after = store.search(vectors[3], top_k=20)
    assert [h.concept_id for h in after] == [h.concept_id for h in before]
    assert np.allclose([h.score for h in after], [h.score for h in before], atol=1e-6)
    assert store.stats()["delta_rows"] == 0
    assert store.stats()["base_rows"] == 50
    assert store.compact() is None


def test_recreated_concept_does_not_inherit_the_deleted_one(store: CorticalStore) -> None:
    a, b = _vectors(2)
    store.upsert("x", vectors={"define": a, "parts": a}, facts={"parts": "old"}, aliases=["ex"])
    store.compact()
    store.delete("x")
    store.upsert("x", vectors={"define": b})
    store.compact()
    record = store.get("x")
    assert record is not None and record.facts.get("parts") is None
    assert set(store.vectors_of(["x"])["x"]) == {"define"}
    assert store.resolve_alias("ex") is None


def test_base_files_are_never_modified_by_writes(store: CorticalStore) -> None:
    _fill(store, _vectors(100))
    segment = store._snapshot().segment
    assert segment is not None
    files = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in segment.directory.iterdir()}
    for i, v in enumerate(_vectors(20, seed=3)):
        store.upsert(f"c{i}", vectors={"define": v})
    store.delete("c50")
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in segment.directory.iterdir()} == files


def test_deleting_everything_compacts_to_an_empty_store(tmp_path: Path) -> None:
    v = _vectors(2)
    with CorticalStore.create(tmp_path / "s", _encoder()) as store:
        _fill(store, v)
        store.delete("c0")
        store.delete("c1")
        store.compact()
        assert store.search(v[0]) == []
        assert store.stats()["base_rows"] == 0
        assert list(store.iter_labels()) == []
    with CorticalStore.open(tmp_path / "s") as store:
        store.upsert("again", vectors={"define": v[0]})
        assert _top(store, v[0]) == "again"


def test_failed_transaction_leaves_no_trace(store: CorticalStore) -> None:
    vectors = _vectors(4)
    _fill(store, vectors[:2])
    store.upsert("kept", vectors={"define": vectors[2]})
    with pytest.raises(RuntimeError, match="boom"), store.transaction():
        store.upsert("lost", vectors={"define": vectors[3], "brand_new_role": vectors[3]})
        store.upsert("c0", vectors={"define": vectors[3]}, description="changed")
        store.delete("c1")
        store.delete("kept")
        raise RuntimeError("boom")
    assert "lost" not in store
    assert "brand_new_role" not in store.roles
    assert store.stats()["delta_rows"] == 1
    for cid, vec in (("c0", vectors[0]), ("c1", vectors[1]), ("kept", vectors[2])):
        assert _top(store, vec) == cid
    store.compact()
    store.verify()
    assert _top(store, vectors[2]) == "kept"


def test_multiple_roles(store: CorticalStore) -> None:
    a, b, c = _vectors(3)
    store.upsert("one", vectors={"define": a, "parts": b})
    store.upsert("two", vectors={"define": c})
    for _ in range(2):
        assert _top(store, b, role="parts") == "one"
        assert [h.concept_id for h in store.search(b, role="define", top_k=5)] != []
        assert {h.role for h in store.search(b, role="define", top_k=5)} == {"define"}
        assert len(store.search(a, top_k=5)) == 2  # one hit per concept
        assert store.search(a, role="unknown") == []
        store.compact()


def test_automatic_compaction(tmp_path: Path) -> None:
    vectors = _vectors(120)
    with CorticalStore.create(tmp_path / "s", _encoder(), compact_rows=50) as store:
        for i, v in enumerate(vectors):
            store.upsert(f"c{i}", vectors={"define": v})
        if store._compactor is not None:
            store._compactor.join()
        assert store.last_compaction_error is None
        assert store.stats()["base_rows"] >= 50
        assert all(_top(store, v) == f"c{i}" for i, v in enumerate(vectors))


def test_writes_during_compaction_are_kept(store: CorticalStore) -> None:
    vectors = _vectors(30)
    _fill(store, vectors[:20])
    store.upsert("before", vectors={"define": vectors[20]})

    def write_midway(step: str) -> None:
        if step == "segment_built":
            store.upsert("during", vectors={"define": vectors[21]})
            store.upsert("before", vectors={"define": vectors[22]})
            store.delete("c3")
            with pytest.raises(RuntimeError), store.transaction():
                store.upsert("undone", vectors={"define": vectors[23]})
                raise RuntimeError

    store._fault_hook = write_midway
    store.compact()
    store._fault_hook = lambda step: None
    for _ in range(2):
        assert _top(store, vectors[21]) == "during"
        assert _top(store, vectors[22]) == "before"
        assert _top(store, vectors[20]) != "before"
        assert "c3" not in {h.concept_id for h in store.search(vectors[3], top_k=50)}
        assert len(store.search(vectors[0], top_k=50)) == 21
        store.verify()
        store.compact()


def test_concurrent_readers_writers_and_compaction(store: CorticalStore) -> None:
    base = _vectors(400)
    _fill(store, base)
    fresh = _vectors(150, seed=5)
    errors: list[BaseException] = []
    done = threading.Event()

    def guarded(fn: Any) -> threading.Thread:
        def run() -> None:
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 - reported by the main thread
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        return thread

    def write(part: int) -> None:
        for i in range(part, len(fresh), 2):
            store.upsert(f"w{i}", vectors={"define": fresh[i]}, facts={"note": str(i)})
            assert _top(store, fresh[i]) == f"w{i}"

    def read() -> None:
        rng = np.random.default_rng(threading.get_ident() % 1000)
        while not done.is_set():
            i = int(rng.integers(len(base)))
            assert _top(store, base[i]) == f"c{i}"
            assert f"c{i}" in store.vectors_of([f"c{i}"])

    def compact() -> None:
        while not done.is_set():
            store.compact()

    background = [guarded(read), guarded(read), guarded(compact)]
    writers = [guarded(lambda: write(0)), guarded(lambda: write(1))]
    for t in writers:
        t.join()
    done.set()
    for t in background:
        t.join()
    assert errors == []
    store.compact()
    store.verify()
    assert store.stats()["base_rows"] == 550
    assert all(_top(store, v) == f"w{i}" for i, v in enumerate(fresh))


# -- durability --------------------------------------------------------------------------------

_CRASH_SCRIPT = """
import os, signal, sys
import numpy as np
from monty_lang.storage import CorticalStore
store = CorticalStore.open(sys.argv[1], compact_rows=None)
def die(step=None):
    if step in (None, sys.argv[2]):
        os.kill(os.getpid(), signal.SIGKILL)
vecs = np.load(sys.argv[3])
store.upsert("acknowledged", vectors={"define": vecs[0]}, description="durable")
store.upsert("c1", vectors={"define": vecs[1]})
store.delete("c2")
if sys.argv[2] == "in_transaction":
    with store.transaction():
        store.upsert("unfinished", vectors={"define": vecs[2]})
        die()
if sys.argv[2] == "after_write":
    die()
store._fault_hook = die
store.compact()
"""


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
@pytest.mark.parametrize(
    "step", ["after_write", "in_transaction", "segment_built", "segment_renamed", "published"]
)
def test_killed_process_loses_nothing_acknowledged(tmp_path: Path, step: str) -> None:
    path, base, new = tmp_path / "s", _vectors(40), _vectors(3, seed=8)
    with CorticalStore.create(path, _encoder()) as store:
        _fill(store, base)
    np.save(tmp_path / "v.npy", new)
    done = subprocess.run(
        [sys.executable, "-c", _CRASH_SCRIPT, str(path), step, str(tmp_path / "v.npy")],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr
    for _ in range(2):  # recovery itself must also be repeatable
        with CorticalStore.open(path) as store:
            store.verify()
            assert store.stats()["generation"] == (2 if step == "published" else 1)
            assert _top(store, new[0]) == "acknowledged"
            assert _top(store, new[1]) == "c1"
            assert store.get("c2") is None
            assert "unfinished" not in store
            assert len(store) == 40
            assert _top(store, base[30]) == "c30"
            assert len(list((path / "segments").iterdir())) == 1  # leftovers were removed


def test_failed_compaction_can_be_retried(store: CorticalStore) -> None:
    vectors = _vectors(10)
    _fill(store, vectors, compact=False)

    def fail(step: str) -> None:
        if step == "segment_renamed":
            raise OSError("disk full")

    store._fault_hook = fail
    store.compact_async().join()
    assert "disk full" in store.stats()["last_compaction_error"]
    store._fault_hook = lambda step: None
    store.compact()
    store.verify()
    assert _top(store, vectors[4]) == "c4"


def test_interrupted_bulk_load_is_compacted_on_open(tmp_path: Path) -> None:
    vectors = _vectors(100)
    with CorticalStore.create(tmp_path / "s", _encoder(), compact_rows=None) as store:
        _fill(store, vectors, compact=False)
    with CorticalStore.open(tmp_path / "s", compact_rows=10) as store:
        assert store.stats()["base_rows"] == 100
        assert _top(store, vectors[42]) == "c42"


def test_single_writer_and_live_read_only_handles(tmp_path: Path) -> None:
    path, vectors = tmp_path / "s", _vectors(20)
    with CorticalStore.create(path, _encoder()) as writer:
        _fill(writer, vectors)
        with pytest.raises(StoreLockedError):
            CorticalStore.open(path)
        with CorticalStore.open(path, read_only=True) as reader:
            with pytest.raises(StorageError):
                reader.upsert("nope", vectors={"define": vectors[0]})
            writer.upsert("later", vectors={"define": vectors[0]}, description="x")
            writer.compact()  # deletes the segment files that the reader has mapped
            assert _top(reader, vectors[5]) == "c5"
            assert "later" not in reader  # a read-only handle is a snapshot
            reader.refresh()
            assert "later" in reader
    with CorticalStore.open(path) as again:  # the lock was released
        assert len(again) == 21


def test_closed_store_refuses_use(tmp_path: Path) -> None:
    store = CorticalStore.create(tmp_path / "s", _encoder())
    store.close()
    store.close()
    with pytest.raises(StorageError):
        store.search(np.ones(DIM))


def test_corruption_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "s"
    with CorticalStore.create(path, _encoder()) as store:
        _fill(store, _vectors(50))
        segment = store._snapshot().segment
        assert segment is not None
        directory = segment.directory
    target = directory / "vectors.mmap"
    original = target.read_bytes()

    target.write_bytes(bytes([original[0] ^ 0xFF]) + original[1:])
    with CorticalStore.open(path) as store, pytest.raises(StorageCorruptionError):
        store.verify()
    target.write_bytes(original[:-10])
    with pytest.raises(StorageCorruptionError):
        CorticalStore.open(path)
    shutil.rmtree(directory)
    with pytest.raises(StorageCorruptionError):
        CorticalStore.open(path)


def test_encoder_mismatch_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "s"
    CorticalStore.create(path, _encoder()).close()
    for change in (
        {"backend": "mock"}, {"embedding_model": "other"}, {"embedding_dim": 32}, {"encoder_seed": 1},
    ):
        with pytest.raises(IncompatibleVectorSpaceError):
            CorticalStore.open(path, encoder=_encoder(**change))
    # Precision is a storage detail, not a vector space.
    CorticalStore.open(path, encoder=_encoder(quantization="float16")).close()
    with pytest.raises(FileExistsError):
        CorticalStore.create(path, _encoder())
    with pytest.raises(FileNotFoundError):
        CorticalStore.open(tmp_path / "missing")


def test_vertex_and_gemini_share_a_vector_space() -> None:
    vertex = EncoderMetadata.from_bridge_config(LLMBridgeConfig(backend="vertex", project="p"))
    vertex.require_same_space(EncoderMetadata.from_bridge_config(LLMBridgeConfig(backend="gemini")))
    with pytest.raises(IncompatibleVectorSpaceError):
        vertex.require_same_space(EncoderMetadata.from_bridge_config(LLMBridgeConfig(backend="local")))


def test_fork_shares_mapped_files_but_not_changes(store: CorticalStore, tmp_path: Path) -> None:
    vectors = _vectors(12)
    _fill(store, vectors[:10])
    store.upsert("pending", vectors={"define": vectors[10]})
    copy = store.fork(tmp_path / "copy")
    shared = [p.stat().st_nlink for p in (copy / "segments").rglob("*.mmap")]
    assert shared and min(shared) == 2  # copy-on-write: hard links, not copies
    store.upsert("later", vectors={"define": vectors[11]})
    with CorticalStore.open(copy) as other:
        other.verify()
        assert _top(other, vectors[10]) == "pending"
        assert "later" not in other
        other.delete("c0")
    assert "c0" in store
    with pytest.raises(FileExistsError):
        store.fork(copy)


# -- concept cards -----------------------------------------------------------------------------


def test_concept_cards_facts_and_partial_updates(store: CorticalStore) -> None:
    store.upsert(
        "heat_pump", description="Moves heat.", name="Heat pump", family="energy", is_novel=True,
        facts={"parts": "compressor"}, aliases=["warmth_mover"], extra={"unit": "kW"},
    )
    store.upsert("heat_pump", facts={"context": "homes"})
    record = store.get("heat_pump")
    assert record is not None
    assert record.to_memory() == {
        "unit": "kW", "family": "energy", "is_novel": True,
        "facts": {"define": "Moves heat.", "parts": "compressor", "context": "homes"},
    }
    assert store.resolve_alias("warmth_mover") == "heat_pump"
    assert store.families() == ["energy"]
    assert store.count("novel") == 1
    store.upsert("heat_pump", facts={"define": "Pumps heat."}, replace_facts=True)
    updated = store.get("heat_pump")
    assert updated is not None and (updated.description, updated.facts) == ("Pumps heat.", {})


def test_ambiguous_alias_resolves_to_nothing(store: CorticalStore) -> None:
    store.upsert("mercury_planet", aliases=["mercury"])
    store.upsert("mercury_metal", aliases=["mercury"])
    assert store.resolve_alias("mercury") is None


def test_label_lookup_by_prefix_and_substring(store: CorticalStore) -> None:
    store.upsert("violet_fern", family="plants")
    store.upsert("fern_violet", family="plants", is_novel=True)
    store.upsert("steel_bridge", family="structures")
    for _ in range(2):  # from the hot overlay, then from the mapped table
        assert store.find_labels("violet") == ["violet_fern", "fern_violet"]
        assert store.find_labels("violet", novel_only=True) == ["fern_violet"]
        assert store.find_labels("", family="Structures") == ["steel_bridge"]
        assert store.find_labels("fern_violetsteel") == []  # never across two labels
        for hostile in ('"', "AND OR", "fern*", "a:b", "(", "\x1f", ""):
            store.find_labels(hostile)
        store.compact()
    store.delete("violet_fern")
    assert store.find_labels("violet") == ["fern_violet"]


@pytest.mark.parametrize("compacted", [False, True])
def test_synapses_match_plain_matrix_algebra(store: CorticalStore, compacted: bool) -> None:
    """Sparse two-channel propagation equals dense ``W @ s`` and ``W.T @ s``."""
    rng = np.random.default_rng(3)
    n = 30
    for i in range(n):
        store.upsert(f"n{i}")
    pairs = {(int(a), int(b)) for a, b in rng.integers(n, size=(120, 2)) if a != b}
    for k, (a, b) in enumerate(sorted(pairs)):
        store.put_edge(EdgeRecord(f"n{a}", f"n{b}", "r", 1 if k % 3 else -1, support_count=1 + k % 4))
        if k == 60 and compacted:
            store.compact()  # half mapped, half hot
    a, b = sorted(pairs)[5]
    assert store.delete_edge(f"n{a}", f"n{b}")
    w_pos, w_neg = (np.asarray(m.todense()) for m in store.synapses.matrices(n))
    gain_pos, gain_neg = w_pos / (w_pos + 1), w_neg / (w_neg + 1)
    pos, neg = rng.random(n), rng.random(n)
    for backward in (False, True):
        gp, gn = (gain_pos, gain_neg) if backward else (gain_pos.T, gain_neg.T)
        nodes, got_pos, got_neg = store.synapses.propagate(np.arange(n), pos, neg, backward=backward)
        dense_pos, dense_neg = np.zeros(n), np.zeros(n)
        dense_pos[nodes], dense_neg[nodes] = got_pos, got_neg
        assert np.allclose(dense_pos, gp @ pos + gn @ neg)
        assert np.allclose(dense_neg, gn @ pos + gp @ neg)


def test_edges_reinforcement_contradiction_and_cascade(store: CorticalStore) -> None:
    for cid in ("rain", "flood", "crop"):
        store.upsert(cid)
    assert store.merge_edge(EdgeRecord("rain", "flood", "causes", 1, doc_id="d1"))
    assert store.merge_edge(EdgeRecord("rain", "flood", "causes", 1, doc_id="d2"))
    assert store.merge_edge(EdgeRecord("rain", "flood", "causes", 1, doc_id="d2"))
    assert not store.merge_edge(EdgeRecord("rain", "flood", "prevents", -1, doc_id="d3"))
    store.merge_edge(EdgeRecord("flood", "crop", "harms", -1, doc_id="d1"))
    edge = store.get_edge("rain", "flood")
    assert edge is not None and (edge.polarity, edge.support_count) == (1, 2)
    assert len(store.objects("contradiction")) == 1
    assert [e.source for e in store.edges_to("crop")] == ["flood"]
    store.delete("flood")
    assert store.count("synapses") == 0


def test_text_is_optional_in_bulk(store: CorticalStore) -> None:
    store.stage_batch(
        [ConceptRecord("a", "secret words", family="f")], _vectors(1), keep_text=False
    )
    store.compact()
    record = store.get("a")
    assert record is not None and (record.description, record.family) == ("", "f")
    assert not any(b"secret" in p.read_bytes() for p in store.path.rglob("*") if p.is_file())


def test_level2_columns_stay_out_of_level1_searches(store: CorticalStore) -> None:
    v = _vectors(2)
    store.upsert("plain", vectors={"define": v[0]})
    store.upsert("motif", vectors={"schema_topic": v[1]}, level2=True)
    for _ in range(2):
        assert _top(store, v[1]) == "plain"
        assert _top(store, v[1], role="schema_topic") == "motif"
        assert (len(store), list(store.iter_labels(level2=True))) == (1, ["motif"])
        store.compact()


def test_damaged_log_is_not_silently_truncated(tmp_path: Path) -> None:
    path = tmp_path / "s"
    with CorticalStore.create(path, _encoder()) as store:
        for i, v in enumerate(_vectors(3)):
            store.upsert(f"c{i}", vectors={"define": v})
    log = next(path.glob("hot_*.log"))
    whole = log.read_bytes()
    log.write_bytes(whole[:-5])  # a frame cut short by a crash was never acknowledged
    with CorticalStore.open(path, read_only=True) as store:
        assert list(store.iter_labels()) == ["c0", "c1"]
    log.write_bytes(whole[:60] + b"\xff" + whole[61:])  # damage inside an acknowledged frame
    with pytest.raises(StorageCorruptionError):
        CorticalStore.open(path)


# -- cold start --------------------------------------------------------------------------------


def test_cold_open_of_100k_concepts_is_fast_and_lazy(tmp_path: Path) -> None:
    n, path = 100_000, tmp_path / "s"
    vectors = _vectors(n)
    with CorticalStore.create(path, _encoder(), durability="normal") as store:
        for start in range(0, n, 20_000):
            store.stage_batch(
                [ConceptRecord(f"c{i}", f"about {i}") for i in range(start, start + 20_000)],
                vectors[start : start + 20_000],
            )
        store.compact()
    code = """
import json, sys, time
import numpy as np
from monty_lang.storage import CorticalStore
def private():
    try:
        text = open("/proc/self/status").read()
    except FileNotFoundError:
        return 0
    return int(text.split("RssAnon:")[1].split()[0]) / 1024
query, before, t0 = np.load(sys.argv[2]), private(), time.perf_counter()
store = CorticalStore.open(sys.argv[1])
opened = time.perf_counter() - t0
hit = store.search(query, top_k=1)[0].concept_id
print(json.dumps([opened, hit, private() - before, len(store)]))
"""
    np.save(tmp_path / "q.npy", vectors[77_777])
    runs = []
    for _ in range(3):
        done = subprocess.run(
            [sys.executable, "-c", code, str(path), str(tmp_path / "q.npy")],
            capture_output=True, text=True, check=True, env={**os.environ},
        )
        runs.append(json.loads(done.stdout))
    assert min(r[0] for r in runs) < 0.2
    assert all(r[1] == "c77777" and r[3] == n for r in runs)
    # The vectors and SDR index alone take over 30 MB on disk; opening must not copy them.
    assert min(r[2] for r in runs) < 20
