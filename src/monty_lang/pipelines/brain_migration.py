"""Convert legacy ``.pkl`` brains into a brain directory.

Legacy columns do not keep the original embeddings, only a rotated projection of them per column.
Those projections are orthonormal, so the embedding can be solved for from the columns together.
No text is re-embedded, which means migrating a cloud-built brain makes no cloud calls.
"""

from __future__ import annotations

import os
import pickle
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.learning.cortical_brain import canonical_role
from monty_lang.learning.relational_lm import RelationalGraphLM, RelationalMontyAgent
from monty_lang.learning.schema_columns import write_schemas
from monty_lang.learning.sparse_sdr_lm import (
    ColumnStack,
    SparseSDRRelationalLM,
    _RoleStorage,
)
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.storage import CorticalStore, EdgeRecord, EncoderMetadata
from monty_lang.storage.metadata import QuantizationMode

Column = RelationalGraphLM | SparseSDRRelationalLM
Matrix = npt.NDArray[np.float64]

_BIAS_WEIGHT = 0.65  # NREM downscaling strength used by both legacy column types


@dataclass
class MigrationReport:
    """What was carried over, and how exactly."""

    concepts: int = 0
    vectors: int = 0
    edges: int = 0
    schemas: int = 0
    # Lowest cosine between a legacy column vector and the same vector rebuilt from the store.
    min_column_fidelity: float = 1.0
    mean_column_fidelity: float = 1.0
    not_migrated: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unit_rows(mat: Matrix) -> Matrix:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms > 1e-12, norms, 1.0)


def _bind(lm: Column, role: str, embeddings: Matrix) -> Matrix:
    """The column's own encoding of raw embeddings."""
    bound = _unit_rows(_unit_rows(embeddings @ lm._proj) @ lm._get_role_mat(role).T)
    bias = lm.role_mean_bias.get(role)
    return bound if bias is None else _unit_rows(bound - _BIAS_WEIGHT * bias)


def _unbind(lm: Column, role: str, bound: Matrix) -> Matrix:
    """Invert the role rotation and the NREM bias, giving unit vectors in the column subspace."""
    bias = lm.role_mean_bias.get(role)
    if bias is not None:
        # bound = unit(x - c) with |x| = 1, so x = t * bound + c for the positive root t.
        c = _BIAS_WEIGHT * np.asarray(bias, dtype=np.float64)
        dots = bound @ c
        t = -dots + np.sqrt(np.maximum(dots**2 + 1.0 - c @ c, 0.0))
        bound = t[:, None] * bound + c
    return _unit_rows(bound @ lm._get_role_mat(role))


def recover_embeddings(lms: Sequence[Column], role: str, bound: Sequence[Matrix]) -> Matrix:
    """Unit embeddings that reproduce every column's stored vectors.

    Each column normalized its projection, losing one scale factor per row. The factors are the
    combination of column vectors that some embedding can explain, i.e. the smallest eigenvector
    of their residual Gram matrix.
    """
    parts = [_unbind(lm, role, b) for lm, b in zip(lms, bound, strict=True)]
    basis = np.concatenate([np.asarray(lm._proj, dtype=np.float64) for lm in lms], axis=1)
    pinv = np.linalg.pinv(basis.T)
    n, count = parts[0].shape[0], len(parts)
    scales = np.ones((n, count))
    if count > 1 and basis.shape[1] > basis.shape[0]:
        residual = np.eye(basis.shape[1]) - basis.T @ pinv
        d = parts[0].shape[1]
        gram = np.empty((n, count, count))
        for i in range(count):
            for j in range(count):
                block = residual[i * d : (i + 1) * d, j * d : (j + 1) * d]
                gram[:, i, j] = np.einsum("nd,nd->n", parts[i] @ block, parts[j])
        solved = np.linalg.eigh(gram)[1][:, :, 0]
        solved *= np.where(solved.sum(axis=1, keepdims=True) < 0.0, -1.0, 1.0)
        # Averaged prototypes may have no exact solution; then equal scales are the safe choice.
        usable = solved.min(axis=1) > 0.1 * solved.max(axis=1)
        scales[usable] = solved[usable]
    stacked = np.concatenate([p * scales[:, [i]] for i, p in enumerate(parts)], axis=1)
    return _unit_rows(stacked @ pinv.T)


def _role_vectors(lms: Sequence[Column]) -> dict[str, tuple[list[str], list[Matrix]]]:
    """``{role: (concept names, one matrix per column)}`` for either legacy column type."""
    out: dict[str, tuple[list[str], list[Matrix]]] = {}
    first = lms[0]
    if isinstance(first, SparseSDRRelationalLM):
        for role, rows in first._roles.items():
            names = [first.id_to_name[c] for c in rows.row_to_cid]
            mats = []
            for lm in lms:
                assert isinstance(lm, SparseSDRRelationalLM)
                store = lm._roles[role]
                order = [store.cid_to_row[lm.name_to_id[n]] for n in names]
                mats.append(store.vectors[order].astype(np.float64))
            out[role] = (names, mats)
        return out
    roles = dict.fromkeys(r for g in first.ltm.values() for r in g.node_vecs)
    for role in roles:
        names = [c for c, g in first.ltm.items() if role in g.node_vecs]
        out[role] = (
            names,
            [np.stack([lm.ltm[c].node_vecs[role] for c in names]) for lm in lms],  # type: ignore[union-attr]
        )
    return out


def _tactile_rows(
    lms: Sequence[Column], slots: list[str]
) -> dict[str, list[npt.NDArray[np.float32]]]:
    """Correction planes and walls per concept, in the row format of ``CorticalBrain``.

    They are re-rotated from legacy role names to canonical ones, which are added to ``slots``.
    """
    out: dict[str, list[npt.NDArray[np.float32]]] = {}
    for index, lm in enumerate(lms):
        if isinstance(lm, SparseSDRRelationalLM):
            planes = {lm.id_to_name[c]: m for c, m in lm.tactile_planes.items()}
            walls = {lm.id_to_name[c]: m for c, m in lm.boundary_vecs.items()}
        else:
            planes = {c: g.tactile_planes for c, g in lm.ltm.items()}
            walls = {c: g.boundary_vecs for c, g in lm.ltm.items()}
        for kind, memory in ((1, planes), (0, walls)):
            for cid, by_role in memory.items():
                for role, entries in by_role.items():
                    slot = canonical_role(role)
                    if slot not in slots:
                        slots.append(slot)
                    turn = _rotation(lm, role, slot)
                    for entry in entries:
                        pair = entry if kind else (entry, np.zeros_like(entry))
                        head = [index, slots.index(slot), kind]
                        row = np.concatenate([head, *(v @ turn for v in pair)])
                        out.setdefault(cid, []).append(row.astype("<f4"))
    return out


def _rotation(lm: Column, old: str, new: str) -> Matrix:
    if old == new:
        return np.eye(lm.subspace_dim)
    return np.asarray(lm._get_role_mat(old) @ lm._get_role_mat(new).T, dtype=np.float64)


def _fill_columns(columns: ColumnStack, blobs: list[dict[str, Any]]) -> None:
    """Restore the arrays that the previous in-memory SDR brain pickled per column."""
    for lm, blob in zip(columns.lms, blobs, strict=True):
        lm.id_to_name = list(blob["id_to_name"])
        lm.name_to_id = {name: i for i, name in enumerate(lm.id_to_name)}
        lm.role_mean_bias = dict(blob["role_mean_bias"])
        lm.tactile_planes = dict(blob.get("tactile_planes") or {})
        lm.boundary_vecs = dict(blob.get("boundary_vecs") or {})
        for role, saved in blob["roles"].items():
            order = list(saved["row_to_cid"])
            lm._roles[role] = _RoleStorage(
                cid_to_row={cid: i for i, cid in enumerate(order)},
                row_to_cid=order,
                vectors=saved["vectors"],
                sdr_idx=saved["sdr_idx"],
                sib_counts=saved.get("sib_counts"),
            )


def _load_legacy(
    path: Path, encoder: EncoderMetadata | None
) -> tuple[dict[str, Any], EncoderMetadata, RelationalMontyAgent | ColumnStack]:
    with path.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict) or not (payload.get("lms") or payload.get("ltms")):
        raise ValueError(f"'{path}' is not a supported Monty brain checkpoint.")
    meta = payload.get("meta") or {}
    saved_dim = meta.get("embedding_dim") or meta.get("input_dim")
    if encoder is None:
        if not (meta.get("backend") and meta.get("embedding_model") and saved_dim):
            raise ValueError(
                f"'{path}' does not record which encoder built it. Name the encoder explicitly "
                "(--backend, --embedding-model, --embedding-dim)."
            )
        encoder = EncoderMetadata(
            backend=str(meta["backend"]),
            embedding_model=str(meta["embedding_model"]),
            embedding_dim=int(saved_dim),
        )
    for name, saved, given in (
        ("backend", meta.get("backend"), encoder.backend),
        ("embedding model", meta.get("embedding_model"), encoder.embedding_model),
        ("embedding dimension", saved_dim, encoder.embedding_dim),
    ):
        if saved and saved != given:
            raise ValueError(f"'{path}' was built with {name} {saved!r}, not {given!r}.")

    # Only the column geometry is needed, so a mock bridge of the right width is enough.
    geometry = LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=encoder.embedding_dim))
    agent: RelationalMontyAgent | ColumnStack
    if payload.get("lms"):
        columns = {
            k: int(meta[k]) for k in ("num_lms", "subspace_dim", "sdr_size", "sdr_k", "seed")
        }
        agent = ColumnStack(geometry, **columns)
        _fill_columns(agent, payload["lms"])
    else:
        vectors = (v for g in payload["ltms"][0].values() for v in g.node_vecs.values())
        width = next((int(v.shape[0]) for v in vectors), 48)
        agent = RelationalMontyAgent(
            geometry,
            num_lms=len(payload["ltms"]),
            subspace_dim=int(meta.get("subspace_dim", width)),
            seed=int(meta.get("seed", 42)),
        )
        agent.load(path)
    return payload, encoder, agent


def migrate_checkpoint(
    source: str | Path,
    destination: str | Path,
    *,
    encoder: EncoderMetadata | None = None,
    quantization: QuantizationMode = "int8",
) -> MigrationReport:
    """Convert a legacy checkpoint. The destination appears only once it is complete.

    ``encoder`` is required for old checkpoints that do not say which encoder built them. As with
    every legacy load, only migrate pickle files that you trust.
    """
    src, dest = Path(source), Path(destination)
    if dest.exists():
        raise FileExistsError(f"'{dest}' already exists.")
    payload, encoder, agent = _load_legacy(src, encoder)
    encoder = EncoderMetadata(**{**encoder.to_dict(), "quantization": quantization})
    partial = dest.with_name(dest.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        with CorticalStore.create(partial, encoder) as store:
            report = _copy_brain(payload, agent, store)
            store.compact()
            store.verify()
        os.rename(partial, dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return report


def _copy_brain(
    payload: dict[str, Any],
    agent: RelationalMontyAgent | ColumnStack,
    store: CorticalStore,
) -> MigrationReport:
    report = MigrationReport()
    lms: Sequence[Column] = agent.lms
    # Old bundles kept family and wording per concept in one dict whose key ends in "cards".
    cards: dict[str, Any] = next((v for k, v in payload.items() if k.endswith("cards") and v), {})
    descs: dict[str, str] = dict(payload.get("concept_descs") or {})
    types: dict[str, str] = dict(payload.get("concept_types") or {})
    names = list(dict.fromkeys([*agent.known_concepts, *cards, *descs]))
    for start in range(0, len(names), 1000):
        with store.transaction():
            for cid in names[start : start + 1000]:
                card = cards.get(cid, {})
                facts = {k: str(v) for k, v in (card.get("facts") or {}).items()}
                store.upsert(
                    cid,
                    description=facts.pop("define", None) or descs.get(cid, ""),
                    family=str(card.get("family", "custom")),
                    is_novel=bool(card.get("is_novel", False)),
                    concept_type=types.get(cid, ""),
                    facts=facts,
                    extra={
                        k: v for k, v in card.items() if k not in ("family", "is_novel", "facts")
                    },
                )
    report.concepts = len(names)

    fidelity: list[npt.NDArray[np.float64]] = []
    seen: dict[str, set[str]] = {}
    biases: list[dict[str, npt.NDArray[np.float32]]] = [{} for _ in lms]
    for role, (members, bound) in _role_vectors(lms).items():
        slot = canonical_role(role)
        embeddings = recover_embeddings(lms, role, bound)
        fidelity += [
            np.einsum("nd,nd->n", _unit_rows(b), _bind(lm, role, embeddings))
            for lm, b in zip(lms, bound, strict=True)
        ]
        # A concept may hold both a legacy role and its modern alias; keep the first one.
        taken = seen.setdefault(slot, set())
        keep = [i for i, name in enumerate(members) if name not in taken]
        if len(keep) < len(members):
            report.not_migrated.append(
                f"{len(members) - len(keep)} '{role}' vectors already stored as '{slot}'"
            )
        for start in range(0, len(keep), 5000):
            part = keep[start : start + 5000]
            store.stage_vectors([members[i] for i in part], embeddings[part], role=slot)
        taken.update(members)
        report.vectors += len(keep)
        for index, lm in enumerate(lms):
            bias = lm.role_mean_bias.get(role)
            if bias is not None and slot not in biases[index]:
                biases[index][slot] = (bias @ _rotation(lm, role, slot)).astype(np.float32)
    if fidelity:
        values = np.concatenate(fidelity)
        report.min_column_fidelity = round(float(values.min()), 6)
        report.mean_column_fidelity = round(float(values.mean()), 6)

    meta = payload.get("meta") or {}
    first = lms[0]
    sparse = isinstance(first, SparseSDRRelationalLM)
    slots: list[str] = []
    with store.transaction():
        store.set_meta("columns", {
            "num_lms": len(lms), "subspace_dim": first.subspace_dim,
            "sdr_size": first.sdr_size if sparse else 2048,
            "sdr_k": first.sdr_k if sparse else 24,
            "seed": int(meta.get("seed", 42)),
        })
        for role in biases[0]:
            store.set_array(f"bias:{role}", np.stack([b[role] for b in biases]))
        for cid, rows in _tactile_rows(lms, slots).items():
            store.set_tactile(cid, np.stack(rows).tobytes())
        store.set_meta("tactile_roles", slots)
        for edge in dict(payload.get("edges") or {}).values():
            store.put_edge(
                EdgeRecord(
                    edge.source, edge.target, edge.relation, edge.polarity, edge.evidence_text,
                    edge.doc_id, edge.support_count,
                    list(getattr(edge, "episodes", None) or []),
                    list(getattr(edge, "source_models", None) or []),
                )
            )
        schemas = dict(payload.get("schemas") or {})
        if schemas:
            write_schemas(store, schemas)
            report.schemas = len(schemas)
        for i, event in enumerate(payload.get("quarantined_contradictions") or []):
            store.put_object("contradiction", f"migrated:{i}", asdict(event))
        if payload.get("dream_links"):
            store.set_meta("dream_links", list(payload["dream_links"]))
    report.edges = store.count("synapses")
    if payload.get("motor_solver"):
        report.not_migrated.append("bundled motor solver (the Playground retrains it on demand)")
    has_planes = (
        any(st.sib_counts is not None for st in lms[0]._roles.values())
        if isinstance(lms[0], SparseSDRRelationalLM)
        else bool(lms[0].sibling_planes)
    )
    if has_planes:
        report.not_migrated.append("NREM sibling planes (rebuilt whenever look-alike concepts are loaded together)")
    return report
