"""Transactional sidecar generations, snapshot isolation, event durability, and typed relation IDs."""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.event_alignment import (
    EventAlignmentConsolidator,
    SurfaceMention,
)
from monty_lang.learning.object_frame_inducer import (
    ObjectExemplar,
    ObjectFrameInducer,
    PathObservation,
)
from monty_lang.storage import (
    ActionModelStore,
    CorticalStore,
    EncoderMetadata,
    EventFrameStore,
    ObjectFrameStore,
    RolePermutationTable,
    StorageCorruptionError,
    StorageError,
)
from monty_lang.storage.sidecar import copy_flat_files
from monty_lang.storage.typed_synapses import (
    TypedEdge,
    TypedSynapseBase,
    TypedSynapseOverlay,
    TypedSynapses,
)

ENC = EncoderMetadata(
    embedding_dim=16, backend="test", embedding_model="test", sdr_bits=1024, sdr_k=16
)
SIDECARS = ("role_binding", "event_frames", "object_frames", "action_models")
HIRED, JOINED, EMPLOYED = "[0] hired [1]", "[0] joined [1]", "[0] employed [1]"


# -- small distinguishable contents ------------------------------------------------------------


def _object_frames(names: tuple[str, ...]) -> ObjectFrameStore:
    inducer = ObjectFrameInducer()
    inducer.observe_corpus(
        ObjectExemplar(f"{name}_{i}", name, (PathObservation("ROOT", f"looks_like_{name}"),), ())
        for name in names
        for i in range(3)
    )
    return inducer.consolidate()


def _mentions(*patterns: tuple[str, tuple[int, int]], n: int = 4) -> list[SurfaceMention]:
    """Co-referent mentions; each pattern gives the order in which it names (company, person)."""
    return [
        SurfaceMention(p, tuple((f"co{i}", f"emp{i}")[k] for k in order), event_group=f"g{i}")
        for i in range(n)
        for p, order in patterns
    ]


HIRING = ((HIRED, (0, 1)), (JOINED, (1, 0)))


def _event_frames(*patterns: tuple[str, tuple[int, int]]) -> EventFrameStore:
    consolidator = EventAlignmentConsolidator()
    consolidator.observe_corpus(_mentions(*patterns))
    return consolidator.consolidate()


def _content(name: str, version: int) -> Any:
    names = ("cup", "door", "lamp")[:version]
    if name == "role_binding":
        return RolePermutationTable.in_memory(sdr_bits=ENC.sdr_bits, n_roles=4, seed=version)
    if name == "event_frames":
        return _event_frames(*(*HIRING, (EMPLOYED, (0, 1)), ("[0] recruited [1]", (0, 1)))[: version + 1])
    if name == "object_frames":
        return _object_frames(names)
    return ActionModelStore.from_object_frames(_object_frames(names))


def _version(name: str, handle: Any) -> int:
    if name == "role_binding":
        return int(handle.seed)
    return int(handle.num_constructions - 1 if name == "event_frames" else handle.num_frames)


def _set(store: CorticalStore, name: str, version: int, **kwargs: Any) -> None:
    getattr(store, f"set_{name}")(_content(name, version), **kwargs)


def _generations(path: Path, name: str) -> list[str]:
    return sorted(e.name for e in (path / name).iterdir())


def _make_legacy(path: Path) -> None:
    """Turn a closed brain into the flat layout written before generations existed."""
    manifest = json.loads((path / "manifest.json").read_text())
    for name, generation in manifest.pop("sidecars").items():
        for file in (path / name / generation).iterdir():
            if file.name not in ("event_mention.bin", "mention_slot.bin"):
                shutil.copyfile(file, path / name / file.name)
        shutil.rmtree(path / name / generation)
    manifest.pop("sidecar_sources")
    (path / "manifest.json").write_text(json.dumps(manifest))


def _tree(path: Path) -> dict[str, tuple[int, bytes]]:
    return {
        str(p.relative_to(path)): (p.stat().st_mtime_ns, p.read_bytes())
        for p in path.rglob("*") if p.is_file() and p.name != "LOCK"
    }


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "brain"


@pytest.fixture
def store(path: Path) -> Any:
    with CorticalStore.create(path, ENC, durability="none") as opened:
        yield opened


# -- atomic publication ------------------------------------------------------------------------


@pytest.mark.parametrize("name", SIDECARS)
@pytest.mark.parametrize("step", ["sidecar_staged", "sidecar_renamed", "sidecar_published"])
def test_fault_during_save_leaves_one_whole_generation(path: Path, name: str, step: str) -> None:
    with CorticalStore.create(path, ENC) as store:
        _set(store, name, 1)
        before = _tree(path / name / "gen-000001")
        held = getattr(store, name)

        def fail(at: str) -> None:
            if at == step:
                raise OSError("power cut")

        store._fault_hook = fail
        with pytest.raises(OSError, match="power cut"):
            _set(store, name, 2)
        expected = 2 if step == "sidecar_published" else 1
        assert _version(name, getattr(store, name)) == expected
        assert _version(name, held) == 1
        assert _tree(path / name / "gen-000001") == before
        with CorticalStore.open(path, read_only=True) as reader:
            assert _version(name, getattr(reader, name)) == expected
    with CorticalStore.open(path) as store:
        assert _version(name, getattr(store, name)) == expected
        active = store.stats()["sidecars"][name]
        assert _generations(path, name) == [active]  # leftovers were removed
        kind = type(getattr(store, name))
        kind.open(path / name / active, verify_crc=True)
        _set(store, name, 3)
        assert _version(name, getattr(store, name)) == 3


_KILL_SCRIPT = """
import os, signal, sys
sys.path.insert(0, sys.argv[3])
from test_storage_consolidation import _set
from monty_lang.storage import CorticalStore
store = CorticalStore.open(sys.argv[1])
store._fault_hook = lambda s: os.kill(os.getpid(), signal.SIGKILL) if s == sys.argv[2] else None
_set(store, "event_frames", 2)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
@pytest.mark.parametrize("step", ["sidecar_staged", "sidecar_renamed", "sidecar_published"])
def test_killed_process_leaves_one_whole_generation(path: Path, step: str) -> None:
    with CorticalStore.create(path, ENC) as store:
        _set(store, "event_frames", 1)
    done = subprocess.run(
        [sys.executable, "-c", _KILL_SCRIPT, str(path), step, str(Path(__file__).parent)],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr
    assert len(_generations(path, "event_frames")) == 2
    for _ in range(2):
        with CorticalStore.open(path) as store:
            expected = 2 if step == "sidecar_published" else 1
            assert _version("event_frames", store.event_frames) == expected
            assert len(_generations(path, "event_frames")) == 1


def test_damaged_generation_is_not_published(store: CorticalStore, path: Path) -> None:
    _set(store, "object_frames", 1)

    class Damaged:
        def save(self, directory: Path) -> None:
            _content("object_frames", 2).save(directory)
            target = directory / "pose.bin"
            data = bytearray(target.read_bytes())
            data[-1] ^= 0xFF
            target.write_bytes(data)

    with pytest.raises(StorageCorruptionError):
        store.set_object_frames(Damaged())  # type: ignore[arg-type]
    assert store.object_frames.num_frames == 1
    assert _generations(path, "object_frames") == ["gen-000001"]


def test_missing_active_generation_is_an_error_not_an_empty_store(path: Path) -> None:
    with CorticalStore.create(path, ENC) as store:
        _set(store, "object_frames", 1)
    shutil.rmtree(path / "object_frames")
    with CorticalStore.open(path) as store, pytest.raises(StorageCorruptionError):
        _ = store.object_frames
    with pytest.raises(StorageCorruptionError):
        CorticalStore.open(path, read_only=True)


def test_compaction_and_sidecars_share_the_manifest(store: CorticalStore, path: Path) -> None:
    for name in SIDECARS:
        _set(store, name, 1)
    store.upsert("a", vectors={"define": np.ones(16)})
    store._fault_hook = lambda s: _set(store, "event_frames", 2) if s == "segment_built" else None
    store.compact()
    with CorticalStore.open(path, read_only=True) as reader:
        assert "a" in reader and reader.stats()["generation"] == 1
        assert [_version(n, getattr(reader, n)) for n in SIDECARS] == [1, 2, 1, 1]


# -- replacing handles -------------------------------------------------------------------------


@pytest.mark.parametrize("name", SIDECARS)
def test_self_assignment_and_failed_replacement(
    store: CorticalStore, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set(store, name, 2)
    setter = getattr(store, f"set_{name}")
    old = getattr(store, name)
    for persist in (True, False, True):
        setter(getattr(store, name), persist=persist)
        assert _version(name, getattr(store, name)) == 2
    table = getattr(old, old._tables[0])
    assert np.array_equal(table, getattr(getattr(store, name), old._tables[0]))  # still mapped

    current, kind = getattr(store, name), type(old)
    replacement = _content(name, 3)
    with monkeypatch.context() as patch:
        patch.setattr(kind, "save", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            setter(replacement)
    with monkeypatch.context() as patch:
        patch.setattr(kind, "open", lambda *_, **__: (_ for _ in ()).throw(OSError("no memory")))
        with pytest.raises(OSError, match="no memory"):
            setter(replacement)
    assert getattr(store, name) is current and _version(name, current) == 2


def test_closing_never_unmaps_what_a_caller_holds(path: Path) -> None:
    with CorticalStore.create(path, ENC) as store:
        _set(store, "action_models", 2)
        models = store.action_models
        table = models.models
    assert models.num_models == 2 and table["cost"].tolist() == [1.0, 1.0]
    models.close()
    assert table["cost"].tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="closed"):
        models.save(path / "never")
    with pytest.raises(StorageError, match="closed"):
        _ = store.action_models


def test_retired_event_frames_refuse_writes_that_would_be_lost(store: CorticalStore) -> None:
    _set(store, "event_frames", 1)
    old = store.event_frames
    store.save_event_frames()
    with pytest.raises(PermissionError):
        old.instantiate_event(HIRED, ("Scania", "Astrid"))
    assert store.instantiate_event(HIRED, ("Scania", "Astrid")) == 0


# -- snapshots ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SIDECARS)
def test_reader_is_pinned_until_refresh(store: CorticalStore, path: Path, name: str) -> None:
    _set(store, name, 1)
    with CorticalStore.open(path, read_only=True) as reader:
        _set(store, name, 2)
        _set(store, name, 3)
        # gen-000002 was seen by nobody; gen-000001 is still needed by the reader.
        assert _generations(path, name) == ["gen-000001", "gen-000003"]
        assert _version(name, getattr(reader, name)) == 1  # first access, after the writes
        for persist in (True, False):
            with pytest.raises(PermissionError):
                getattr(reader, f"set_{name}")(_content(name, 2), persist=persist)
        held = getattr(reader, name)
        reader.refresh()
        assert _version(name, getattr(reader, name)) == 3
        assert _version(name, held) == 1
        _set(store, name, 3)
        assert _generations(path, name) == ["gen-000003", "gen-000004"]
    _set(store, name, 3)
    assert _generations(path, name) == ["gen-000005"]


def test_reader_of_a_brain_without_sidecars_stays_empty(store: CorticalStore, path: Path) -> None:
    with CorticalStore.open(path, read_only=True) as reader:
        for name in SIDECARS:
            _set(store, name, 2)
        assert reader.event_frames.num_frames == 0
        assert reader.object_frames.num_frames == reader.action_models.num_frames == 0
        assert reader.role_binding.n_roles != 4
        reader.refresh()
        assert [_version(n, getattr(reader, n)) for n in SIDECARS[1:]] == [2, 2, 2]


def test_abandoned_reader_releases_its_generations(store: CorticalStore, path: Path) -> None:
    _set(store, "object_frames", 1)
    reader = CorticalStore.open(path, read_only=True)
    del reader
    gc.collect()
    _set(store, "object_frames", 2)
    assert _generations(path, "object_frames") == ["gen-000002"]


def test_fork_of_a_reader_copies_its_snapshot(
    store: CorticalStore, path: Path, tmp_path: Path
) -> None:
    _set(store, "object_frames", 1)
    with CorticalStore.open(path, read_only=True) as reader:
        _set(store, "object_frames", 2)
        with CorticalStore.open(reader.fork(tmp_path / "fork")) as fork:
            assert fork.object_frames.num_frames == 1


# -- legacy layout -----------------------------------------------------------------------------


def test_legacy_flat_directories_are_read_in_place_and_never_modified(
    path: Path, tmp_path: Path
) -> None:
    with CorticalStore.create(path, ENC) as store:
        for name in SIDECARS:
            _set(store, name, 2)
        store.instantiate_event(JOINED, ("Astrid", "Scania"), evidence_id="d1")
        store.flush()
    _make_legacy(path)
    before = _tree(path)
    with CorticalStore.open(path, read_only=True) as reader:
        assert [_version(n, getattr(reader, n)) for n in SIDECARS] == [2, 2, 2, 2]
        assert reader.event_frames.num_instances == 1
        fork = reader.fork(tmp_path / "fork")
    assert _tree(path) == before
    assert min(p.stat().st_nlink for p in fork.rglob("*.bin")) == 1  # flat files are not immutable
    with CorticalStore.open(fork) as forked:
        assert forked.stats()["sidecars"] == dict.fromkeys(SIDECARS, "gen-000001")
        assert [_version(n, getattr(forked, n)) for n in SIDECARS] == [2, 2, 2, 2]

    with (
        CorticalStore.open(path) as writer,
        CorticalStore.open(path, read_only=True) as reader,
    ):
        _set(writer, "object_frames", 3)
        assert writer.object_frames.num_frames == 3
        assert reader.object_frames.num_frames == 2
    after = _tree(path)
    assert {k: after[k] for k in before if k != "manifest.json"} == {
        k: v for k, v in before.items() if k != "manifest.json"
    }


def test_copying_flat_files_ignores_generations_and_leftovers(tmp_path: Path) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    (source / "gen-000001").mkdir(parents=True)
    target.mkdir()
    (source / "x.bin").write_bytes(b"x")
    (source / "y.bin.tmp").write_bytes(b"y")
    copy_flat_files(source, target)
    assert [p.name for p in target.iterdir()] == ["x.bin"]


# -- immutability and forks --------------------------------------------------------------------


def test_published_action_models_are_immutable(store: CorticalStore, path: Path) -> None:
    _set(store, "action_models", 2)
    directory = path / "action_models" / "gen-000001"
    for models in (
        store.action_models,
        ActionModelStore.open(directory, read_only=False),
        ActionModelStore.open(directory, read_only=True),
    ):
        for array in (
            models.models, models.outcomes, models.prob_matrix, models.log_prob_matrix,
            models.cond_entropy_bits, models.action_costs, models.action_reliabilities,
        ):
            assert not array.flags.writeable
        with pytest.raises(ValueError):
            models.models["cost"][0] = 99.0


def test_forks_link_generations_but_never_share_changes(
    store: CorticalStore, path: Path, tmp_path: Path
) -> None:
    for name in SIDECARS:
        _set(store, name, 1)
    before = {n: _tree(path / n) for n in SIDECARS}
    target = store.fork(tmp_path / "fork")
    for name in SIDECARS:
        files = list((target / name / "gen-000001").iterdir())
        assert files and all(os.stat(f).st_nlink == 2 for f in files)
    with CorticalStore.open(target) as fork:
        for name in SIDECARS:
            _set(fork, name, 2)
            _set(store, name, 3)
            assert _version(name, getattr(fork, name)) == 2
            assert _version(name, getattr(store, name)) == 3
    again = store.fork(tmp_path / "again")
    with CorticalStore.open(again) as fork:
        kept = {n: _tree(path / n) for n in SIDECARS}
        for name in SIDECARS:
            _set(fork, name, 1)
        assert {n: _tree(path / n) for n in SIDECARS} == kept != before


def test_fork_contains_unsaved_events_and_unpersisted_frames(
    store: CorticalStore, path: Path, tmp_path: Path
) -> None:
    _set(store, "event_frames", 1)
    _set(store, "object_frames", 1)
    store.instantiate_event(HIRED, ("Scania", "Astrid"))
    _set(store, "object_frames", 2, persist=False)
    with CorticalStore.open(store.fork(tmp_path / "fork"), read_only=True) as fork:
        assert fork.event_frames.instances_by_entity("Astrid") == [0]
        assert fork.object_frames.num_frames == 2
    with CorticalStore.open(path, read_only=True) as reader:  # persist=False was respected
        assert reader.object_frames.num_frames == 1


def test_manifest_records_what_action_models_were_compiled_from(
    store: CorticalStore, tmp_path: Path
) -> None:
    brain = CorticalBrain(store=store)
    exemplars = [ObjectExemplar(f"e{i}", "cup", (PathObservation("ROOT", "x"),), ()) for i in range(3)]
    brain.consolidate_object_frames(exemplars)
    brain.compile_action_models()
    origin = {"action_models": {"object_frames": "gen-000001"}}
    assert store.stats()["sidecar_sources"] == origin
    store.save_action_models()
    store.set_action_models(store.action_models)
    store.save_object_frames()  # the models are now older than the frames, and that is visible
    assert store.stats()["sidecar_sources"] == origin
    assert store.stats()["sidecars"]["object_frames"] == "gen-000002"
    with CorticalStore.open(store.fork(tmp_path / "fork"), read_only=True) as fork:
        assert fork.stats()["sidecar_sources"] == origin
    _set(store, "action_models", 1)
    assert store.stats()["sidecar_sources"] == {}


# -- events through save and reconsolidation ---------------------------------------------------


def test_saving_a_brain_to_its_own_path_keeps_live_events(path: Path) -> None:
    with CorticalStore.create(path, ENC) as store:
        brain = CorticalBrain(store=store)
        brain.consolidate_event_frames(_mentions(*HIRING))
        event = brain.instantiate_event(JOINED, ("Astrid", "Scania"), evidence_id="d1", time_id="t1")
        assert brain.save(path) == path
        assert not brain.event_frames.has_unsaved
        generation = store.stats()["sidecars"]["event_frames"]
        brain.save(path)
        assert store.stats()["sidecars"]["event_frames"] == generation  # nothing new to write
    with CorticalStore.open(path, read_only=True) as reader:
        record = reader.event_frames.get_instance(event)
        assert (record.evidence, record.time) == ("d1", "t1")
        assert reader.query_event_role(event, HIRED, 0).entity == "Scania"
        assert CorticalBrain(store=reader).save(path) == path


@pytest.mark.parametrize("persist", [True, False])
@pytest.mark.parametrize("saved", [True, False])
def test_reconsolidation_realigns_existing_events(
    store: CorticalStore, persist: bool, saved: bool
) -> None:
    brain = CorticalBrain(store=store)
    brain.consolidate_event_frames(_mentions(*HIRING))
    event = brain.instantiate_event(
        JOINED, ("Astrid", "Scania"), evidence_id="d1", time_id="t1", place_id="p1"
    )
    if saved:
        store.save_event_frames()
    old_roles = brain.event_frames.get_instance(event).role_entities
    # More "joined" mentions make it the root of the frame, which swaps the canonical role numbers.
    extra = [SurfaceMention(JOINED, (f"x{i}",)) for i in range(20)]
    brain.consolidate_event_frames([*_mentions(*HIRING), *extra], persist=persist)
    record = brain.event_frames.get_instance(event)
    assert record.role_entities != old_roles
    assert (record.evidence, record.time, record.place) == ("d1", "t1", "p1")
    assert brain.query_event_role(event, HIRED, 0).entity == "Scania"
    assert brain.query_event_role(event, JOINED, 0).entity == "Astrid"
    assert brain.event_frames.instances_by_entity("Scania") == [event]
    assert brain.verify_event_claim(event, HIRED, ("Astrid", "Scania")).verdict == "REVERSED_ROLES"


def test_reconsolidation_on_an_unrelated_corpus_carries_the_old_frame(path: Path) -> None:
    with CorticalStore.create(path, ENC) as store:
        brain = CorticalBrain(store=store)
        brain.consolidate_event_frames(_mentions(*HIRING))
        event = brain.instantiate_event(JOINED, ("Astrid", "Scania"), evidence_id="d1")
        other = _mentions(("[0] sold [1]", (0, 1)), ("[0] came from [1]", (1, 0)))
        for _ in range(2):  # carrying is repeatable
            brain.consolidate_event_frames(other)
            assert brain.event_frames.num_frames == 2
            assert brain.query_event_role(event, HIRED, 0).entity == "Scania"
        new = brain.instantiate_event("[0] sold [1]", ("Volvo", "car"))
        brain.save(path)
    with CorticalStore.open(path, read_only=True) as reader:
        assert reader.query_event_role(event, HIRED, 0).entity == "Scania"
        assert reader.query_event_role(new, "[0] came from [1]", 0).entity == "car"
        assert reader.event_frames.get_instance(event).evidence == "d1"


def test_source_mentions_decide_when_a_frame_splits(store: CorticalStore) -> None:
    brain = CorticalBrain(store=store)
    brain.consolidate_event_frames(_mentions(*HIRING))
    hired = brain.instantiate_event(HIRED, ("Scania", "Astrid"))
    joined = brain.instantiate_event(JOINED, ("Astrid", "Scania"))
    apart = [*_mentions((HIRED, (0, 1))), *_mentions((JOINED, (1, 0)))]
    for i, m in enumerate(apart):
        apart[i] = SurfaceMention(m.pattern, m.slot_entities, event_group=f"only{i}")
    brain.consolidate_event_frames(apart)
    assert brain.query_event_role(hired, HIRED, 0).entity == "Scania"
    assert brain.query_event_role(joined, JOINED, 0).entity == "Astrid"
    assert brain.query_event_role(joined, HIRED, 0).reason == "frame_mismatch"


def test_legacy_events_without_mentions_survive_reconsolidation(path: Path) -> None:
    with CorticalStore.create(path, ENC) as store:
        _set(store, "event_frames", 1)
        store.instantiate_event(JOINED, ("Astrid", "Scania"))
        store.flush()
    _make_legacy(path)
    with CorticalStore.open(path) as store:
        brain = CorticalBrain(store=store)
        brain.consolidate_event_frames(_mentions(*HIRING, (EMPLOYED, (0, 1))))
        assert brain.event_frames.num_frames == 1
        assert brain.query_event_role(0, EMPLOYED, 0).entity == "Scania"
        # Without the source mention a split is ambiguous, so the old frame is kept, not guessed.
        apart = [
            SurfaceMention(p, ("a", "b"), event_group=f"{p}{i}")
            for i in range(3) for p in (HIRED, JOINED)
        ]
        brain.consolidate_event_frames(apart)
        assert set(brain.event_frames.get_instance(0).role_entities.values()) == {"Astrid", "Scania"}
        assert brain.query_event_role(0, EMPLOYED, 0).entity == "Scania"


# -- typed relations ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [-1, 65_536, 1 << 40, True])
def test_invalid_relation_ids_are_rejected_on_admission(store: CorticalStore, bad: int) -> None:
    store.upsert("a")
    store.upsert("b")
    calls = (
        lambda: store.add_typed_synapses([("a", "ok", "b", 0.5, 1), ("a", bad, "b", 0.5, 1)]),
        lambda: store.add_typed_synapses([("a", bad, "unknown", 0.5, 1)]),
        lambda: store.register_typed_relation("r", rel_id=bad),
        lambda: store.step_typed("a", bad),
        lambda: store.beam_traverse_typed("a", [bad]),
        lambda: store.score_typed_candidates("a", bad, ["b"]),
    )
    for call in calls:
        with pytest.raises(ValueError, match="outside"):
            call()
    assert store.count("typed_synapses") == 0 and store.typed_relations() == {}


def test_relation_ids_stay_distinct_through_compaction(store: CorticalStore) -> None:
    for label in "abc":
        store.upsert(label)
    edges = [("a", 65_534, "b", 0.5, 1), ("a", np.int64(65_535), "c", 0.5, 1), ("a", 0, "c", 1.0, 1)]
    store.add_typed_synapses(edges)  # type: ignore[arg-type]
    for _ in range(2):
        assert [n for n, _, _ in store.step_typed("a", 65_534)] == ["b"]
        assert [n for n, _, _ in store.step_typed("a", 65_535)] == ["c"]
        store.compact()
    store.register_typed_relation("last", rel_id=65_535)
    with pytest.raises(ValueError, match="already belongs"):
        store.register_typed_relation("other", rel_id=65_535)
    assert store.register_typed_relation("next") == 0  # the highest is taken: lowest free one


@pytest.mark.parametrize("bad", [-1, 65_536])
def test_write_merged_refuses_to_clamp(tmp_path: Path, bad: int) -> None:
    overlay = TypedSynapseOverlay()
    overlay.edges[(0, bad, 1)] = TypedEdge(0.5)
    with pytest.raises(ValueError, match="outside"):
        TypedSynapses(TypedSynapseBase.empty(), overlay).write_merged(tmp_path, "typed", 2)
    assert list(tmp_path.iterdir()) == []


def _merged(directory: Path, edges: dict[tuple[int, int, int], TypedEdge]) -> TypedSynapses:
    overlay = TypedSynapseOverlay()
    overlay.edges.update(edges)
    directory.mkdir()
    n, out, into = TypedSynapses(TypedSynapseBase.empty(), overlay).write_merged(directory, "t", 4)
    return TypedSynapses(TypedSynapseBase.open(directory, "t", 4, out, into, n), TypedSynapseOverlay())


@pytest.mark.parametrize("top_k", [-3, -1, 0])
def test_nonpositive_top_k_returns_nothing(
    tmp_path: Path, store: CorticalStore, top_k: int
) -> None:
    edges = {(0, 0, 1): TypedEdge(0.9), (0, 0, 2): TypedEdge(0.8), (1, 1, 3): TypedEdge(0.7)}
    typed = _merged(tmp_path / "t", edges)
    for node, relation in ((0, 0), (1, 1)):
        assert typed.base.out.move(node, relation, top_k=top_k) == []
        assert all(a.size == 0 for a in typed.base.out.move_arrays(node, relation, top_k=top_k))
    assert typed.beam_traverse(0, [0], beam_width=top_k) == []
    for label in "abc":
        store.upsert(label)
    store.add_typed_synapses([("a", "r", "b", 0.9, 1), ("a", "r", "c", 0.8, 1)])
    assert store.step_typed("a", "r", top_k=top_k) == []  # the hot overlay path


def test_edge_flags_survive_compaction(tmp_path: Path) -> None:
    edges = {
        (0, 0, 1): TypedEdge(0.9, 1, 1), (0, 0, 2): TypedEdge(0.8, 1, 2), (0, 1, 3): TypedEdge(0.7, 1, 4)
    }
    typed = _merged(tmp_path / "mixed", edges)
    (tmp_path / "again").mkdir()
    n, out, into = typed.write_merged(tmp_path / "again", "t", 4)
    base = TypedSynapseBase.open(tmp_path / "again", "t", 4, out, into, n)
    for view in (typed.base, base):
        for (s, r, d), edge in edges.items():
            forward, inverse = view.out.get(s, r, d), view.into.get(d, r, s)
            assert forward is not None and inverse is not None
            assert forward.flags == inverse.flags == edge.flags
        assert [n.flags for n in view.out.move(0, 0)] == [1, 2]
        assert [row[-1] for row in view.out.iter_all()] == [1, 2, 4]
    uniform = _merged(tmp_path / "uniform", {k: TypedEdge(0.5, 1, 3) for k in edges})
    assert uniform.base.out.edge_flags is None  # the common case needs no extra file
