"""Unit and integration tests for Stage 2 Typed Relational Graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from monty_lang.eval.stage2_proof import run_stage2_proof
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.llm_bridge import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.typed_relation_miner import (
    consolidate_typed_relations,
    extract_infobox_relations,
    extract_surface_constructions,
)
from monty_lang.storage import ConceptRecord, CorticalStore, EncoderMetadata


def _make_encoder() -> EncoderMetadata:
    return EncoderMetadata.from_bridge_config(
        LLMBridgeConfig(offline_mode=True, embedding_dim=32)
    )


def _seed_concepts(store: CorticalStore, names: list[str]) -> None:
    rng = np.random.default_rng(7)
    recs = [ConceptRecord(name, f"desc of {name}", name=name) for name in names]
    vecs = rng.normal(size=(len(names), 32)).astype(np.float32)
    store.stage_batch(recs, vecs)


def test_typed_synapses_overlay_compact_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "stage2_store"
    with CorticalStore.create(path, _make_encoder()) as store:
        _seed_concepts(store, ["cup", "handle", "rim", "ceramic", "coffee", "kitchen"])
        r_part = store.register_typed_relation("part_of", source="infobox", support=10)
        r_mat = store.register_typed_relation("material", source="infobox", support=10)
        r_cont = store.register_typed_relation("contains", source="infobox", support=10)
        r_loc = store.register_typed_relation("located_in", source="infobox", support=10)

        written = store.add_typed_synapses([
            ("cup", r_part, "handle", 0.96, 5),
            ("cup", r_part, "rim", 0.91, 3),
            ("cup", r_mat, "ceramic", 0.94, 4),
            ("cup", r_cont, "coffee", 0.92, 4),
            ("cup", r_loc, "kitchen", 0.88, 2),
        ])
        assert written == 5
        assert store.count("typed_synapses") == 5

        # Hot overlay reads before compaction
        assert [x[0] for x in store.step_typed("cup", "part_of")] == ["handle", "rim"]
        assert [x[0] for x in store.step_typed("cup", "material")] == ["ceramic"]
        assert [x[0] for x in store.step_typed("handle", "part_of", direction="in")] == ["cup"]

        # Compact to immutable mmap segment
        rep = store.compact()
        assert rep is not None
        store.verify()

    # Cold read-only reopen from mmap files
    with CorticalStore.open(path, read_only=True) as ro:
        st = ro.stats()
        assert st["typed_synapses"] == 5
        assert st["typed_relations"] == 4
        assert [x[0] for x in ro.step_typed("cup", "part_of")] == ["handle", "rim"]
        assert [x[0] for x in ro.step_typed("cup", "material")] == ["ceramic"]
        assert [x[0] for x in ro.step_typed("cup", "contains")] == ["coffee"]
        assert [x[0] for x in ro.step_typed("ceramic", "material", direction="in")] == ["cup"]
        assert dict(ro.typed_relations_of("cup")) == {
            "part_of": 2,
            "material": 1,
            "contains": 1,
            "located_in": 1,
        }
        # 2-hop inverse + forward beam traversal: handle <--part_of-- cup --located_in--> kitchen
        beam = ro.beam_traverse_typed(
            "handle", ["part_of", "located_in"], directions=["in", "out"], beam_width=8
        )
        assert beam and beam[0][0] == "kitchen"
        assert beam[0][2] == ["handle", "cup", "kitchen"]

        # Relation-conditioned candidate scoring on identical candidate pool
        pool = ["handle", "ceramic", "coffee"]
        assert ro.score_typed_candidates("cup", "part_of", pool)[0][0] == "handle"
        assert ro.score_typed_candidates("cup", "material", pool)[0][0] == "ceramic"
        assert ro.score_typed_candidates("cup", "contains", pool)[0][0] == "coffee"


def test_cortical_brain_typed_methods(tmp_path: Path) -> None:
    cfg = LLMBridgeConfig(offline_mode=True, embedding_dim=32)
    bridge = LLMBridge(cfg)
    path = tmp_path / "brain_stage2"
    with CorticalStore.create(path, EncoderMetadata.from_bridge_config(cfg)) as store:
        _seed_concepts(store, ["paris", "france", "europe"])
        store.add_typed_synapses([
            ("paris", "country", "france", 0.95, 4),
            ("france", "continent", "europe", 0.92, 3),
        ])
        store.compact()
        brain = CorticalBrain(bridge=bridge, store=store)
        assert brain.query_typed("paris", "country")[0][0] == "france"
        beam = brain.traverse_typed("paris", ["country", "continent"])
        assert beam and beam[0][0] == "europe"
        scored = brain.score_typed_candidates("paris", "country", ["france", "europe"])
        assert scored[0][0] == "france"


def test_infobox_and_construction_extraction() -> None:
    wikitext = """
{{Infobox scientist
| name = Marie Curie
| image = Marie_Curie.jpg
| caption = Photo of Marie Curie
| birth_place = {{nowrap|[[Warsaw]]}}, [[Poland]]
| fields = {{ubl|[[Physics]]|[[Chemistry]]}}
| awards1 = [[Nobel Prize in Physics]]
| website = https://example.org
}}
'''Marie Curie''' was born in [[Warsaw]] and worked in [[Paris]].
[[Warsaw]] is the birthplace of [[Marie Curie]].
"""
    ib = extract_infobox_relations(wikitext)
    ib_set = set(ib)
    assert ("birth_place", "Warsaw") in ib_set
    assert ("birth_place", "Poland") in ib_set
    assert ("fields", "Physics") in ib_set
    assert ("fields", "Chemistry") in ib_set
    assert ("awards", "Nobel Prize in Physics") in ib_set
    # Noise keys filtered out
    assert all(k not in ("image", "caption", "website", "name") for k, _ in ib)

    constrs = extract_surface_constructions(wikitext, "Marie Curie")
    c_set = set(constrs)
    assert ("Marie Curie", "was born in", "Warsaw") in c_set
    assert ("Warsaw", "and worked in", "Paris") in c_set
    assert ("Warsaw", "is the birthplace of", "Marie Curie") in c_set


def test_endpoint_pair_clustering_forward_inverse_and_conflict(tmp_path: Path) -> None:
    path = tmp_path / "cluster_store"
    spool = tmp_path / "obs.tsv"
    people = [f"person_{i}" for i in range(12)]
    birth_cities = [f"bcity_{i}" for i in range(12)]
    death_cities = [f"dcity_{i}" for i in range(12)]
    books = [f"book_{i}" for i in range(12)]

    with CorticalStore.create(path, _make_encoder()) as store:
        _seed_concepts(store, people + birth_cities + death_cities + books)
        lines: list[str] = []
        # Infobox birth_place seed for persons 0..9
        for i in range(10):
            lines.append(f"infobox\tperson_{i}\tbirth_place\tbcity_{i}\n")
        # Forward construction "was born in" matches persons 0..9 and generalizes to 10, 11
        for i in range(12):
            lines.append(f"constr\tperson_{i}\twas born in\tbcity_{i}\n")
        # Inverse construction "is the birthplace of" has reversed endpoints!
        for i in range(8):
            lines.append(f"constr\tbcity_{i}\tis the birthplace of\tperson_{i}\n")
        # Conflicting construction "died in" assigns DIFFERENT cities to same people
        # (plus only 1 overlap on person_0 so it must NOT merge into birth_place)
        lines.append("constr\tperson_0\tdied in\tbcity_0\n")
        for i in range(1, 12):
            lines.append(f"constr\tperson_{i}\tdied in\tdcity_{i}\n")
        # Unmatched purely textual construction -> induced relation
        for i in range(10):
            lines.append(f"constr\tperson_{i}\twrote the novel\tbook_{i}\n")
            lines.append(f"constr\tbook_{i}\twas written by\tperson_{i}\n")
        spool.write_text("".join(lines), encoding="utf-8")

        rep = consolidate_typed_relations(
            store,
            spool,
            min_infobox_support=5,
            min_construction_support=5,
            min_induced_support=8,
            min_shared_pairs=3,
        )
        store.compact()

        assert rep.infobox_relations == 1
        assert rep.constructions_aligned_fwd >= 1
        assert rep.constructions_aligned_inv >= 1
        assert rep.induced_relations >= 1

        # Forward construction generalized birth_place to person_11 (no infobox!)
        assert [x[0] for x in store.step_typed("person_11", "birth_place")] == ["bcity_11"]
        # Inverse construction was recorded on birth_place
        bp_id = store.typed_relation_id("birth_place")
        assert bp_id is not None
        bp_meta = store.typed_relations()[bp_id]
        assert "was born in" in bp_meta["constructions"]
        assert "is the birthplace of" in bp_meta["inverse_constructions"]
        # Conflicting "died in" did NOT merge into birth_place
        assert "died in" not in bp_meta["constructions"]
        assert all(x[0] != "dcity_5" for x in store.step_typed("person_5", "birth_place"))


def test_stage2_proof_passes_on_balanced_contrast_world(tmp_path: Path) -> None:
    """Verify Stage 2 proof passes (>=85%, >=20pt over Stage 1, shuffled ~33%)."""
    path = tmp_path / "proof_world"
    objs = [f"vessel_{i}" for i in range(30)]
    parts = ["handle", "rim", "spout", "lid", "base"]
    mats = ["ceramic", "glass", "steel", "wood", "clay"]
    contents = ["coffee", "tea", "water", "milk", "juice"]

    with CorticalStore.create(path, _make_encoder()) as store:
        _seed_concepts(store, objs + parts + mats + contents)
        w_edges: list[tuple[str, str, float, str]] = []
        t_edges: list[tuple[str, str, str, float, int]] = []
        for i, obj in enumerate(objs):
            p = parts[i % len(parts)]
            m = mats[(i * 2) % len(mats)]
            c = contents[(i * 3) % len(contents)]
            # Identical untyped W weights across all 3 neighbors so Stage 1 collapses them
            w_edges.extend([
                (obj, p, 1.0, "wikilink"),
                (obj, m, 1.0, "wikilink"),
                (obj, c, 1.0, "wikilink"),
            ])
            t_edges.extend([
                (obj, "part_of", p, 0.95, 3),
                (obj, "material", m, 0.95, 3),
                (obj, "contains", c, 0.95, 3),
            ])
        store.add_synapses(w_edges)
        store.add_typed_synapses(t_edges)
        store.compact()

    report = run_stage2_proof(path, max_triplets=30, seed=42, min_target_rel_indeg=2)
    assert report.passed
    assert report.direct_contrast.stage2_accuracy >= 0.95
    assert report.direct_contrast.stage1_untyped_accuracy <= 0.40
    assert report.direct_contrast.relation_shuffled_accuracy <= 0.45
    assert report.heldout_contrast.stage2_accuracy >= 0.95
    assert report.heldout_contrast.gain_over_stage1 >= 0.50
    assert report.heldout_contrast.relation_shuffled_accuracy <= 0.45
