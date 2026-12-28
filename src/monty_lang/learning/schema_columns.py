"""Level-2 schemas stored as cortical columns, in the same SDR + synapse format as concepts.

A schema mined during REM sleep becomes one Level-2 column, one column per slot, and one per
supporting instance. They are bound by the ``hierarchy`` matrix, whose synapse weight is the
position in the sequence and whose polarity is the sign of the causal step that follows:

    schema -> slot 1..n        slot i -> slot i+1        slot i -> anchor concept
    schema -> instance 1..m    instance -> its concepts, in order

The schema column's SDR prototypes (roles ``schema_components`` and ``schema_topic``) let a new
topic find it with an ordinary similarity search.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from monty_lang.learning.schema_induction import Level2Schema, SchemaInstance
from monty_lang.storage import CorticalStore
from monty_lang.storage.cortical_store import LEVEL2_ROLES

_MARK = "§"  # starts every Level-2 label, so no concept slug can collide with one


def write_schemas(store: CorticalStore, schemas: dict[str, Level2Schema]) -> None:
    """Replace every Level-2 column of the brain."""
    with store.transaction():
        for label in list(store.level2_labels(_MARK)):
            store.delete(label)
        for schema in schemas.values():
            _write(store, schema)


def _write(store: CorticalStore, schema: Level2Schema) -> None:
    top = _MARK + schema.schema_id
    protos = (schema.prototype_vec, schema.topic_prototype_vec)
    store.upsert(
        top, vectors={r: v for r, v in zip(LEVEL2_ROLES, protos, strict=True) if v is not None and np.any(v)},
        concept_type="schema", level2=True, extra={
            "name": schema.name, "confidence": schema.confidence, "topics": schema.episode_topics,
            "abstraction_level": schema.abstraction_level,
        },
    )
    signs = [*schema.edge_polarities, 1]
    slots = [f"{top}/slot{i}" for i in range(len(schema.slot_types))]
    for i, (slot, kind) in enumerate(zip(slots, schema.slot_types, strict=True)):
        store.upsert(slot, concept_type=kind, level2=True)
        store.bind(top, slot, relation="slot", order=i + 1)
        if i in schema.invariant_anchors and schema.invariant_anchors[i] in store:
            store.bind(slot, schema.invariant_anchors[i], relation="anchor")
    for i, relation in enumerate(schema.edge_relations):
        store.bind(slots[i], slots[i + 1], relation=f"next:{relation}", polarity=signs[i])
    for j, instance in enumerate(schema.instances):
        if any(node not in store for node in instance.nodes):
            continue
        label = f"{top}/case{j}"
        store.upsert(label, concept_type="instance", level2=True, extra={
            "doc_ids": instance.doc_ids, "episode_scopes": instance.episode_scopes,
        })
        store.bind(top, label, relation="instance", order=j + 1)
        steps = zip(instance.nodes, [*instance.relations, ""], [*instance.polarities, 1], strict=True)
        for i, (node, relation, sign) in enumerate(steps):
            store.bind(label, node, relation=f"step:{relation}", order=i + 1, polarity=sign)


def _bound(store: CorticalStore, label: str) -> list[tuple[str, str, int]]:
    """``(lower label, relation, polarity)`` of one Level-2 column, in sequence order."""
    node = store.id_of(label)
    found = store.hierarchy.neighbors(node) if node is not None else []
    return [
        (store.label_of(other) or "", store.tag_text(syn.relation), syn.polarity)
        for other, syn in sorted(found, key=lambda f: f[1].weight)
    ]


def read_schemas(store: CorticalStore) -> dict[str, Level2Schema]:
    """Decode every schema column from the hierarchy matrix."""
    tops = [c for c in store.level2_labels(_MARK) if "/" not in c]
    vectors = store.vectors_of(tops)
    found = {}
    for top in tops:
        record = store.get(top)
        assert record is not None
        slots = [low for low, relation, _ in _bound(store, top) if relation == "slot"]
        cases = [low for low, relation, _ in _bound(store, top) if relation == "instance"]
        anchors: dict[int, str] = {}
        relations, signs, kinds = [], [], []
        for i, slot in enumerate(slots):
            node = store.get(slot)
            kinds.append(node.concept_type if node else "")
            for low, relation, sign in _bound(store, slot):
                if relation == "anchor":
                    anchors[i] = low
                else:
                    relations.append(relation.removeprefix("next:"))
                    signs.append(sign)
        instances = []
        for case in cases:
            steps, details = _bound(store, case), store.get(case)
            if len(steps) == len(slots) and details is not None:  # else a member was deleted
                instances.append(SchemaInstance(
                    [low for low, _, _ in steps], [r.removeprefix("step:") for _, r, _ in steps[:-1]],
                    [s for *_, s in steps[:-1]], **details.extra,
                ))
        protos: list[Any] = [vectors[top].get(role) for role in LEVEL2_ROLES]
        found[top.removeprefix(_MARK)] = Level2Schema(
            schema_id=top.removeprefix(_MARK), name=record.extra["name"], slot_types=kinds,
            invariant_anchors=anchors, edge_polarities=signs, edge_relations=relations,
            instances=instances, confidence=record.extra["confidence"],
            prototype_vec=None if protos[0] is None else protos[0].tolist(),
            topic_prototype_vec=None if protos[1] is None else protos[1].tolist(),
            episode_topics=record.extra["topics"], abstraction_level=record.extra["abstraction_level"],
        )
    return found


def schema_similarity(store: CorticalStore, query: Any) -> dict[str, dict[str, float]]:
    """``{schema: {role: cosine}}`` from an SDR search over the Level-2 prototypes."""
    out: dict[str, dict[str, float]] = {}
    for role in LEVEL2_ROLES:
        for hit in store.search(query, top_k=64, role=role):
            out.setdefault(hit.concept_id.removeprefix(_MARK), {})[role] = hit.score
    return out
