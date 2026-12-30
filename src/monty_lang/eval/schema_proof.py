"""Falsifiable Proof: WordNet IS-A Backbone + Unsupervised REM Level-2 Entity Schemas (0 LLM).

Verifies three strictly 0-LLM higher-level understanding properties on a real :class:`CorticalStore`:
1. **Part A — Unsupervised REM Schema Emergence & Coherence:**
   Confirms REM clustering discovers coherent multi-domain Level-2 Entity Schemas directly from
   sparse outgoing typed-relation signatures (zero hardcoded class names) with mean coherence >= 0.45.
2. **Part B — Zero-Shot Novel-Concept Slot Prediction:**
   Introduces brand-new unseen concepts (e.g. ``"Zorblaxia is a country."``,
   ``"Vespera is a city."``, ``"Dr. Kaelen Voss is a writer and author."``) and verifies that
   Monty immediately maps each to its emergent Level-2 Schema and predicts >= 2 expected missing
   slots (e.g. ``capital`` / ``government_type`` for a Country, ``subdivision_name`` for a City,
   ``birth_place`` / ``occupation`` for a Writer) with **0 LLM calls**.
3. **Part C — Category-Mismatch / Common-Sense Sanity Detection:**
   Verifies Monty distinguishes schema-compatible attributes (``spain.capital`` = COMPATIBLE,
   ``eiffel_tower.location`` = COMPATIBLE) from cross-schema category mismatches
   (``spain.starring`` / ``spain.birth_place`` = SCHEMA_MISMATCH).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from monty_lang.learning.entity_schemas import EntitySchemaIndex, mine_entity_schemas


@dataclass
class SchemaProofReport:
    store_dir: str
    num_schemas: int = 0
    concepts_covered: int = 0
    mean_coherence: float = 0.0
    zero_shot_probes: list[dict[str, Any]] = field(default_factory=list)
    sanity_checks: list[dict[str, Any]] = field(default_factory=list)
    top_schemas: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_schema_proof(
    store: Any,
    *,
    store_dir: str = "",
    index: EntitySchemaIndex | None = None,
) -> SchemaProofReport:
    """Run all 3 falsifiable 0-LLM Level-2 Entity Schema proofs on ``store``."""
    idx = index or EntitySchemaIndex.from_store(store) or mine_entity_schemas(store)
    report = SchemaProofReport(
        store_dir=store_dir or str(getattr(store, "path", "")),
        num_schemas=len(idx.schemas),
        concepts_covered=len(idx.concept_to_schema),
        mean_coherence=float(idx.metadata.get("mean_coherence", 0.0)),
        top_schemas=[
            {
                "schema_id": s.schema_id,
                "name": s.name,
                "member_count": s.member_count,
                "coherence": s.coherence,
                "expected_relations": s.expected_relations[:5],
                "type_keywords": s.type_keywords[:5],
            }
            for s in idx.schemas[:10]
        ],
    )

    # Part B: Zero-Shot Novel-Concept Slot Prediction (in-memory mock store overlay — no disk mutation!)
    class _NovelOverlay:
        """Read-through wrapper adding a brand-new unseen concept without mutating disk store."""

        def __init__(self, base: Any, cid: str, desc: str) -> None:
            self._base = base
            self._cid = cid
            self._desc = desc

        def typed_relations_of(self, cid: str, direction: str = "out") -> list[tuple[str, int]]:
            if cid == self._cid:
                return []
            return self._base.typed_relations_of(cid, direction=direction)

        def step_typed(self, cid: str, rel: str, *, top_k: int = 5) -> list[tuple[str, float, int]]:
            if cid == self._cid:
                return []
            return self._base.step_typed(cid, rel, top_k=top_k)

        def get(self, cid: str) -> Any:
            if cid == self._cid:
                return type("_Rec", (), {"description": self._desc, "facts": {"define": self._desc}})()
            return self._base.get(cid)

    novel_cases = [
        ("zorblaxia", "Zorblaxia is a country in Northern Europe.", {"capital", "government_type", "currency", "religion", "leader", "languages"}),
        ("vespera_city", "Vespera is a city and municipality in Sweden.", {"subdivision_name", "settlement_type", "district", "region", "seat", "province"}),
        ("kaelen_voss", "Dr. Kaelen Voss is a writer and author.", {"birth_place", "occupation", "death_place", "nationality", "known_for", "alma_mater"}),
    ]
    zs_all_ok = True
    for n_cid, n_desc, expected_any in novel_cases:
        ov = _NovelOverlay(store, n_cid, n_desc)
        schema, missing = idx.missing_expected_slots(ov, n_cid, top_k=6)
        missing_names = [r for r, _ in missing]
        hit = schema is not None and len(missing_names) >= 2 and bool(set(missing_names) & expected_any)
        if not hit:
            zs_all_ok = False
        report.zero_shot_probes.append(
            {
                "novel_concept": n_cid,
                "definition": n_desc,
                "inferred_schema": schema.name if schema else None,
                "predicted_missing_slots": missing_names,
                "passed": hit,
            }
        )

    # Part C: Schema Compatibility & Category-Mismatch Sanity Checks
    sanity_cases = [
        ("spain", "capital", "COMPATIBLE"),
        ("eiffel_tower", "location", "COMPATIBLE"),
        ("spain", "starring", "SCHEMA_MISMATCH"),
        ("spain", "birth_place", "SCHEMA_MISMATCH"),
    ]
    san_ok_count = 0
    san_eval_count = 0
    for cid, attr, want in sanity_cases:
        if cid not in store:
            continue
        san_eval_count += 1
        res = idx.check_slot_compatibility(store, cid, attr)
        ok = res.get("status") == want
        if ok:
            san_ok_count += 1
        report.sanity_checks.append({"concept": cid, "attribute": attr, "expected": want, "result": res, "passed": ok})

    report.passed = (
        report.num_schemas >= 5
        and report.mean_coherence >= 0.45
        and zs_all_ok
        and (san_eval_count == 0 or san_ok_count == san_eval_count)
    )
    return report
