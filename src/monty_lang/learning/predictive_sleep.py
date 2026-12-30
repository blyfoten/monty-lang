"""Unlock 3: Self-Supervised Predictive Sleep ("Tactile Walls" for Knowledge, 0 LLM).

During offline sleep on a :class:`CorticalStore`, Monty masks out known typed facts
``(src, rel, ?)`` on a training cohort of entities, attempts to predict the missing
target purely from the entity's remaining typed context + Level-2/Level-3 Entity
Schemas, and applies **error-driven tactile-wall plasticity** whenever its prediction
misses:

  - **Hebbian excitation:** ``W[context_feat, (rel, gold_dst)] += lr``
  - **Contrastive tactile wall:** ``W[context_feat, (rel, wrong_dst)] -= lr``

Evaluates **Before Sleep vs. After Predictive Sleep** on a **strictly held-out entity
split** (entities never seen during sleep) to provide a falsifiable proof of genuine
predictive generalization (Top-1 accuracy, Top-3 accuracy, and MRR) with **0 LLM calls**.
Persists the learned sparse predictive weights natively in ``CorticalStore`` meta
(``predictive_sleep_v1``).
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from monty_lang.learning.entity_schemas import EntitySchemaIndex

PREDICTIVE_SLEEP_META_KEY = "predictive_sleep_v1"

# Relations that represent coherent categorical / geographical / conceptual targets
# (automatically filtered dynamically from store; never hardcoded entity values).
_SKIP_REL_PREFIXES = ("induced:",)
_SKIP_RELS = frozenset({"is_a", "wikilink", "category", "see_also", "redirect", "medaltemplates"})


@dataclass
class PredictiveSleepMetrics:
    evaluated_facts: int = 0
    top1_acc: float = 0.0
    top3_acc: float = 0.0
    mrr: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PredictiveSleepReport:
    store_dir: str = ""
    relations_selected: list[str] = field(default_factory=list)
    train_facts: int = 0
    heldout_test_facts: int = 0
    epochs: int = 0
    tactile_walls_hit: int = 0
    synaptic_weights_learned: int = 0
    before_sleep: PredictiveSleepMetrics = field(default_factory=PredictiveSleepMetrics)
    after_sleep: PredictiveSleepMetrics = field(default_factory=PredictiveSleepMetrics)
    top1_gain_pts: float = 0.0
    mrr_gain: float = 0.0
    sample_predictions: list[dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PredictiveSleepModel:
    """Sparse error-driven cross-relation & schema-conditioned predictive weights (0 LLM)."""

    def __init__(
        self,
        *,
        rel_priors: dict[str, dict[str, float]] | None = None,
        feat_weights: dict[str, dict[str, float]] | None = None,
        rel_candidates: dict[str, list[str]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        # rel -> {dst_label: normalized_prior}
        self.rel_priors: dict[str, dict[str, float]] = dict(rel_priors or {})
        # "feat_key" -> {"rel::dst_label": weight}
        self.feat_weights: dict[str, dict[str, float]] = defaultdict(dict)
        for fk, targets in (feat_weights or {}).items():
            self.feat_weights[fk] = dict(targets)
        # rel -> top candidate dst labels
        self.rel_candidates: dict[str, list[str]] = dict(rel_candidates or {})
        self.metadata: dict[str, Any] = dict(metadata or {})

    def predict(
        self,
        rel: str,
        context_features: list[str],
        *,
        top_k: int = 5,
        use_learned_weights: bool = True,
    ) -> list[tuple[str, float]]:
        """Score candidate targets for masked ``(src, rel, ?)`` strictly from context & priors."""
        cands = self.rel_candidates.get(rel)
        if not cands:
            return []
        priors = self.rel_priors.get(rel, {})
        scores: dict[str, float] = {c: priors.get(c, 0.0) for c in cands}

        if use_learned_weights and context_features:
            prefix = f"{rel}::"
            plen = len(prefix)
            for fk in context_features:
                wmap = self.feat_weights.get(fk)
                if not wmap:
                    continue
                for k, w in wmap.items():
                    if k.startswith(prefix):
                        dst = k[plen:]
                        if dst in scores:
                            scores[dst] += w

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]

    def predict_for_concept(
        self,
        store: Any,
        cid: str,
        rel: str,
        *,
        schema_index: EntitySchemaIndex | None = None,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Predict missing attribute ``(cid, rel, ?)`` for any concept in ``store`` (0 LLM)."""
        feats = _extract_entity_context_features(store, cid, exclude_rel=rel, schema_index=schema_index)
        return self.predict(rel, feats, top_k=top_k, use_learned_weights=True)

    def prune_weights(self, *, min_abs_weight: float = 0.05, max_entries: int = 40_000) -> int:
        """Keep the strongest predictive & contrastive tactile-wall synapses compact."""
        flat: list[tuple[float, str, str, float]] = []
        for fk, tmap in self.feat_weights.items():
            for tk, w in tmap.items():
                if abs(w) >= min_abs_weight:
                    flat.append((abs(w), fk, tk, round(float(w), 4)))
        flat.sort(key=lambda x: -x[0])
        kept = flat[:max_entries]
        new_fw: dict[str, dict[str, float]] = defaultdict(dict)
        for _, fk, tk, w in kept:
            new_fw[fk][tk] = w
        self.feat_weights = new_fw
        return len(kept)

    def save_to_store(self, store: Any) -> None:
        if getattr(store, "read_only", False):
            return
        payload = {
            "rel_priors": self.rel_priors,
            "rel_candidates": self.rel_candidates,
            "feat_weights": dict(self.feat_weights),
            "metadata": self.metadata,
        }
        store.set_meta(PREDICTIVE_SLEEP_META_KEY, json.dumps(payload))

    @classmethod
    def from_store(cls, store: Any) -> PredictiveSleepModel | None:
        raw = store.get_meta(PREDICTIVE_SLEEP_META_KEY)
        if not raw:
            return None
        try:
            d = json.loads(raw) if isinstance(raw, str) else raw
            return cls(
                rel_priors=d.get("rel_priors") or {},
                feat_weights=d.get("feat_weights") or {},
                rel_candidates=d.get("rel_candidates") or {},
                metadata=d.get("metadata") or {},
            )
        except (ValueError, TypeError):
            return None


def _extract_entity_context_features(
    store: Any,
    cid: str,
    *,
    exclude_rel: str,
    schema_index: EntitySchemaIndex | None = None,
) -> list[str]:
    """Extract an entity's non-leaking context features (other typed facts + L2/L3 schemas)."""
    feats: list[str] = []
    if schema_index is not None:
        sid = schema_index.concept_to_schema.get(cid)
        if sid:
            feats.append(f"l2:{sid}")
            sup = schema_index.super_schema_of(sid)
            if sup is not None:
                feats.append(f"l3:{sup.super_id}")
    for rel_lbl, _cnt in store.typed_relations_of(cid, direction="out")[:12]:
        if rel_lbl == exclude_rel or rel_lbl.startswith(_SKIP_REL_PREFIXES):
            continue
        for dst, _, _ in store.step_typed(cid, rel_lbl, top_k=3):
            feats.append(f"{rel_lbl}={dst}")
    return feats


def run_predictive_sleep(
    store: Any,
    *,
    max_relations: int = 8,
    max_facts_per_rel: int = 500,
    max_cands_per_rel: int = 24,
    epochs: int = 3,
    lr: float = 0.25,
    test_fraction: float = 0.20,
    seed: int = 42,
    save_to_store: bool = True,
) -> tuple[PredictiveSleepModel, PredictiveSleepReport]:
    """Run Self-Supervised Predictive Sleep on ``store`` and prove held-out generalization (0 LLM).

    1. Scans ``store.typed_synapses`` in vectorized NumPy to find predictable typed relations
       whose entities also have rich neighboring typed facts (context).
    2. Splits entities deterministically 80% train / 20% strictly held-out test (zero entity leakage).
    3. Measures **Before Sleep** baseline Top-1 / Top-3 / MRR on held-out masked facts.
    4. Runs ``epochs`` of error-driven tactile-wall plasticity on the train split only.
    5. Measures **After Sleep** Top-1 / Top-3 / MRR on the exact same held-out entities.
    """
    t0 = time.perf_counter()
    rep = PredictiveSleepReport(
        store_dir=str(getattr(store, "path", "")),
        epochs=epochs,
    )

    schema_index = EntitySchemaIndex.from_store(store)
    raw_rels = store.typed_relations()
    id_to_rel: dict[int, str] = {}
    if isinstance(raw_rels, dict):
        for rid, r in raw_rels.items():
            lbl = r["label"] if isinstance(r, dict) else r.label
            id_to_rel[int(rid)] = str(lbl)
    else:
        for r in raw_rels:
            lbl = r["label"] if isinstance(r, dict) else r.label
            rid = r["id"] if isinstance(r, dict) else r.id
            id_to_rel[int(rid)] = str(lbl)

    ts = store.typed_synapses
    b_src, b_rel, b_dst, _, _, _ = ts.base.out.to_arrays()
    overlay_edges = getattr(ts.overlay, "edges", {})

    # Build fast in-memory outgoing adjacency per node for non-induced typed relations
    node_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    rel_dst_counts: dict[int, Counter[int]] = defaultdict(Counter)

    valid_rids = {
        rid
        for rid, lbl in id_to_rel.items()
        if lbl not in _SKIP_RELS and not lbl.startswith(_SKIP_REL_PREFIXES)
    }

    if b_rel.size > 0:
        mask = np.isin(b_rel, list(valid_rids))
        for s_i, r_i, d_i in zip(
            b_src[mask].tolist(), b_rel[mask].tolist(), b_dst[mask].tolist(), strict=True
        ):
            node_edges[s_i].append((r_i, d_i))
            rel_dst_counts[r_i][d_i] += 1

    for (s_i, r_i, d_i), edge_val in overlay_edges.items():
        if edge_val is not None and r_i in valid_rids:
            node_edges[int(s_i)].append((int(r_i), int(d_i)))
            rel_dst_counts[int(r_i)][int(d_i)] += 1

    # Select relations that have concentrated, non-trivial target vocabularies (>= 3 classes,
    # top-K targets cover >= 25% of facts, and entities have >= 2 other typed facts!)
    rel_scores: list[tuple[int, int, set[int]]] = []
    for rid, dst_cnt in rel_dst_counts.items():
        if len(dst_cnt) < 3:
            continue
        top_cands = [d for d, _ in dst_cnt.most_common(max_cands_per_rel)]
        top_set = set(top_cands)
        top_mass = sum(dst_cnt[d] for d in top_cands)
        total_mass = sum(dst_cnt.values())
        if total_mass < 12 or (top_mass / max(1, total_mass)) < 0.25:
            continue
        # Reject degenerate single-class relations (where top-1 alone is > 88%)
        if dst_cnt.most_common(1)[0][1] / max(1, total_mass) > 0.88:
            continue
        rel_scores.append((top_mass, rid, top_set))

    rel_scores.sort(key=lambda x: -x[0])
    chosen_rels = rel_scores[:max_relations]
    rep.relations_selected = [id_to_rel[rid] for _, rid, _ in chosen_rels]

    if not chosen_rels:
        model = PredictiveSleepModel()
        rep.elapsed_seconds = round(time.perf_counter() - t0, 3)
        return model, rep

    # Build masked-fact dataset: (src_id, rel_lbl, gold_dst_lbl, context_features)
    # Partition deterministically by src_id hash so NO test entity is ever seen in training!
    rng = np.random.default_rng(seed)
    train_examples: list[tuple[str, str, str, list[str]]] = []
    test_examples: list[tuple[str, str, str, list[str]]] = []
    rel_priors: dict[str, dict[str, float]] = {}
    rel_candidates: dict[str, list[str]] = {}

    for _mass, rid, top_set in chosen_rels:
        rel_lbl = id_to_rel[rid]
        dst_cnt = rel_dst_counts[rid]
        cand_ids = [d for d, _ in dst_cnt.most_common(max_cands_per_rel)]
        cand_labels = [store.label_of(d) or str(d) for d in cand_ids]
        rel_candidates[rel_lbl] = cand_labels

        # Collect nodes that have this relation in top_set AND >= 1 other typed relation
        rel_nodes: list[tuple[int, int]] = []
        for nid, edges in node_edges.items():
            if len(edges) < 2:
                continue
            target_d: int | None = None
            has_other = False
            for er, ed in edges:
                if er == rid and ed in top_set and target_d is None:
                    target_d = ed
                elif er != rid:
                    has_other = True
            if target_d is not None and has_other:
                rel_nodes.append((nid, target_d))

        if len(rel_nodes) < 10:
            continue
        if len(rel_nodes) > max_facts_per_rel:
            idx_sel = rng.choice(len(rel_nodes), size=max_facts_per_rel, replace=False)
            rel_nodes = [rel_nodes[int(i)] for i in idx_sel]

        train_dst_cnt: Counter[str] = Counter()
        for nid, target_d in rel_nodes:
            src_lbl = store.label_of(nid) or str(nid)
            dst_lbl = store.label_of(target_d) or str(target_d)
            feats: list[str] = []
            if schema_index is not None:
                sid = schema_index.concept_to_schema.get(src_lbl)
                if sid:
                    feats.append(f"l2:{sid}")
                    sup = schema_index.super_schema_of(sid)
                    if sup is not None:
                        feats.append(f"l3:{sup.super_id}")
            for er, ed in node_edges[nid][:12]:
                if er != rid:
                    er_lbl = id_to_rel.get(er, str(er))
                    ed_lbl = store.label_of(ed) or str(ed)
                    feats.append(f"{er_lbl}={ed_lbl}")

            # Deterministic 80/20 entity split by node ID
            is_test = ((nid * 2654435761) % 100) < round(test_fraction * 100)
            if is_test:
                test_examples.append((src_lbl, rel_lbl, dst_lbl, feats))
            else:
                train_examples.append((src_lbl, rel_lbl, dst_lbl, feats))
                train_dst_cnt[dst_lbl] += 1

        tot_tr = max(1, sum(train_dst_cnt.values()))
        # Weak scaled prior so learned cross-relation synapses clearly dominate when evidence exists
        rel_priors[rel_lbl] = {
            c: round(0.15 * (train_dst_cnt[c] / tot_tr), 4) for c in cand_labels
        }

    rep.train_facts = len(train_examples)
    rep.heldout_test_facts = len(test_examples)
    model = PredictiveSleepModel(
        rel_priors=rel_priors,
        rel_candidates=rel_candidates,
    )

    def _eval(use_weights: bool) -> PredictiveSleepMetrics:
        if not test_examples:
            return PredictiveSleepMetrics()
        t1 = t3 = 0
        rr_sum = 0.0
        for _src, rel_lbl, gold, feats in test_examples:
            preds = [p for p, _ in model.predict(rel_lbl, feats, top_k=10, use_learned_weights=use_weights)]
            if preds and preds[0] == gold:
                t1 += 1
            if gold in preds[:3]:
                t3 += 1
            if gold in preds:
                rr_sum += 1.0 / (preds.index(gold) + 1)
        n = len(test_examples)
        return PredictiveSleepMetrics(
            evaluated_facts=n,
            top1_acc=round(t1 / n, 4),
            top3_acc=round(t3 / n, 4),
            mrr=round(rr_sum / n, 4),
        )

    # 1. Measure BEFORE sleep (global relation priors only, 0 tactile-wall plasticity)
    rep.before_sleep = _eval(use_weights=False)

    # 2. Offline Self-Supervised Predictive Sleep (tactile-wall updates on train split ONLY!)
    walls_hit = 0
    order = np.arange(len(train_examples))
    for _ep in range(max(1, int(epochs))):
        rng.shuffle(order)
        for idx_i in order.tolist():
            _src, rel_lbl, gold, feats = train_examples[idx_i]
            preds = model.predict(rel_lbl, feats, top_k=1, use_learned_weights=True)
            top_pred = preds[0][0] if preds else ""
            if top_pred != gold:
                walls_hit += 1
                gold_key = f"{rel_lbl}::{gold}"
                bad_key = f"{rel_lbl}::{top_pred}" if top_pred else ""
                for fk in feats:
                    wmap = model.feat_weights[fk]
                    wmap[gold_key] = wmap.get(gold_key, 0.0) + lr
                    if bad_key:
                        wmap[bad_key] = wmap.get(bad_key, 0.0) - lr

    rep.tactile_walls_hit = walls_hit
    rep.synaptic_weights_learned = model.prune_weights()

    # 3. Measure AFTER sleep on strictly held-out unseen entities!
    rep.after_sleep = _eval(use_weights=True)
    rep.top1_gain_pts = round((rep.after_sleep.top1_acc - rep.before_sleep.top1_acc) * 100.0, 2)
    rep.mrr_gain = round(rep.after_sleep.mrr - rep.before_sleep.mrr, 4)

    # Record a few concrete held-out Before vs. After examples for glass-box inspection
    for src, rel_lbl, gold, feats in test_examples:
        if len(rep.sample_predictions) >= 8:
            break
        pre = model.predict(rel_lbl, feats, top_k=1, use_learned_weights=False)
        post = model.predict(rel_lbl, feats, top_k=1, use_learned_weights=True)
        pre_p = pre[0][0] if pre else ""
        post_p = post[0][0] if post else ""
        if post_p == gold and pre_p != gold:
            rep.sample_predictions.append(
                {
                    "entity": src,
                    "masked_relation": rel_lbl,
                    "gold": gold,
                    "before_sleep": pre_p,
                    "after_sleep": post_p,
                    "context_used": feats[:4],
                }
            )

    model.metadata = {
        "relations": rep.relations_selected,
        "train_facts": rep.train_facts,
        "heldout_test_facts": rep.heldout_test_facts,
        "before_top1": rep.before_sleep.top1_acc,
        "after_top1": rep.after_sleep.top1_acc,
        "top1_gain_pts": rep.top1_gain_pts,
        "weights_kept": rep.synaptic_weights_learned,
    }
    if save_to_store:
        model.save_to_store(store)

    rep.elapsed_seconds = round(time.perf_counter() - t0, 3)
    rep.passed = (
        rep.heldout_test_facts >= 10
        and rep.after_sleep.top1_acc > rep.before_sleep.top1_acc
        and rep.top1_gain_pts >= 5.0
        and rep.after_sleep.mrr > rep.before_sleep.mrr
    )
    return model, rep
