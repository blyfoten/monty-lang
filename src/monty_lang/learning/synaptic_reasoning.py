"""Causal reasoning as spreading activation on the synaptic matrices ``W`` and ``W.T``.

Everything here is one operation: a two-channel wave of excitation and inhibition that travels
along ``W`` (prediction) or ``W.T`` (top-down apical activation, diagnosis). A column that has fired
is refractory, so each column keeps the depth, sign, and strength of its first activation, and the
synapse that drove it. Paths are read back from those driving synapses.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import numpy as np

from monty_lang.storage import CorticalStore

# Only the most active columns of a wave front keep spreading, so hubs cannot flood the brain.
_MAX_FRONT = 4096
_MAX_ALIGNED = 256


class Arrival(NamedTuple):
    """First activation of one column."""

    depth: int
    pos: float
    neg: float
    driver: int  # the column whose synapse drove it; -1 at the origin

    @property
    def polarity(self) -> int:
        return 1 if self.pos >= self.neg else -1

    @property
    def conflicting(self) -> bool:
        """Excited and inhibited by equally short paths at the same moment."""
        return self.pos > 0 and self.neg > 0


@dataclass
class MultiHopReasoningResult:
    """A proof chain read back from one activation wave (0 LLM calls)."""

    found: bool
    start_concept: str | None
    target_concept: str | None
    start_grounding_margin: float
    target_grounding_margin: float
    hops: int = 0
    net_polarity: int = 0  # +1 = increases, -1 = decreases, 0 = not found
    net_direction: str = "unknown"
    bridge_concepts: list[str] = None  # type: ignore[assignment]
    edge_chain: list[dict[str, Any]] = None  # type: ignore[assignment]
    conflicting: bool = False
    llm_chat_calls: int = 0

    def __post_init__(self) -> None:
        self.bridge_concepts = self.bridge_concepts or []
        self.edge_chain = self.edge_chain or []

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def direction_word(polarity: int) -> str:
    return "increases" if polarity > 0 else "decreases" if polarity < 0 else "unknown"


_NON_CAUSAL_SYNAPSE_RELATIONS: frozenset[str] = frozenset(
    {"wikilink", "category", "see_also", "redirect", "is_a", "related"}
)


class SynapticReasoning:
    """Reasoning skills of a brain. Needs ``store`` and ``ground_concept`` from the host class."""

    store: CorticalStore

    def ground_concept(self, clue_text: str) -> tuple[str | None, float]:
        raise NotImplementedError

    # -- waves ---------------------------------------------------------------------------------

    def _non_causal_relation_ids(self) -> frozenset[int]:
        ids: set[int] = set()
        for rel in _NON_CAUSAL_SYNAPSE_RELATIONS:
            rid = self.store.tag_id(rel)
            if rid is not None:
                ids.add(rid)
        return frozenset(ids)

    def wave(
        self,
        origin: str,
        *,
        max_hops: int,
        backward: bool = False,
        until: str | None = None,
        causal_only: bool = True,
    ) -> dict[int, Arrival]:
        """Spread one unit of excitation from ``origin``; first arrivals in order of activation."""
        store = self.store
        start = store.id_of(origin)
        if start is None:
            return {}
        goal = store.id_of(until) if until is not None else None
        excl = self._non_causal_relation_ids() if causal_only else None
        seen = {start: Arrival(0, 1.0, 0.0, -1)}
        front = (np.array([start], dtype=np.int64), np.ones(1), np.zeros(1))
        for depth in range(1, max_hops + 1):
            reached, pos, neg, via = store.synapses.step(
                *front, backward=backward, exclude_relations=excl
            )
            fresh = np.array([i for i, c in enumerate(reached.tolist()) if c not in seen], dtype=np.int64)
            if fresh.size == 0:
                break
            strength = pos[fresh] + neg[fresh]
            fresh = fresh[np.argsort(-strength, kind="stable")[:_MAX_FRONT]]
            drivers = front[0][via[fresh]]
            for i, driver in zip(fresh.tolist(), drivers.tolist(), strict=True):
                seen[int(reached[i])] = Arrival(depth, float(pos[i]), float(neg[i]), driver)
            front = (reached[fresh], pos[fresh], neg[fresh])
            if goal in seen:
                break
        return seen

    def _trace(self, seen: dict[int, Arrival], node: int) -> list[str]:
        """Labels from the origin of a wave to ``node``."""
        path = []
        while node >= 0:
            path.append(self.store.label_of(node) or "")
            node = seen[node].driver
        return path[::-1]

    def _chain(self, path: list[str]) -> list[dict[str, Any]]:
        chain = []
        for hop, (source, target) in enumerate(itertools.pairwise(path), start=1):
            edge = self.store.get_edge(source, target)
            assert edge is not None
            chain.append({
                "hop": hop, "source": source, "relation": edge.relation, "polarity": edge.polarity,
                "target": target, "doc_id": edge.doc_id, "evidence_text": edge.evidence_text,
            })
        return chain

    # -- prediction: W @ s ---------------------------------------------------------------------

    def reason_multihop(
        self, *, start_clue: str, target_clue: str, max_hops: int = 6
    ) -> MultiHopReasoningResult:
        """Does activating the start reach the target, and with which sign?"""
        start, start_margin = self.ground_concept(start_clue)
        target, target_margin = self.ground_concept(target_clue)
        result = MultiHopReasoningResult(False, start, target, start_margin, target_margin)
        if not start or not target or start == target:
            return result
        seen = self.wave(start, max_hops=max_hops, until=target)
        node = self.store.id_of(target)
        if node is None or node not in seen:
            return result
        arrival, path = seen[node], self._trace(seen, node)
        result.found = True
        result.hops, result.net_polarity = arrival.depth, arrival.polarity
        result.net_direction = direction_word(arrival.polarity)
        result.bridge_concepts, result.edge_chain = path[1:-1], self._chain(path)
        result.conflicting = arrival.conflicting
        return result

    def predict_downstream(self, start_clue: str, *, max_hops: int = 5) -> dict[str, Any]:
        """Everything the start would push up or down, nearest and strongest first."""
        start, margin = self.ground_concept(start_clue)
        if not start:
            return {"start_concept": None, "effects": []}
        seen = self.wave(start, max_hops=max_hops)
        effects = []
        for node, arrival in seen.items():
            if arrival.depth:
                label = self.store.label_of(node) or ""
                effects.append({
                    "concept": label, "description": self._description(label), "hops": arrival.depth,
                    "net_polarity": arrival.polarity, "net_direction": direction_word(arrival.polarity),
                    "conflicting": arrival.conflicting, "path": self._trace(seen, node),
                })
        return {
            "start_concept": start, "start_description": self._description(start),
            "start_grounding_margin": margin, "effects": effects,
        }

    def _description(self, label: str) -> str:
        record = self.store.get(label)
        return record.description if record else ""

    # -- diagnosis: W.T @ s --------------------------------------------------------------------

    def diagnose_root_causes(
        self, target_clue: str, *, observed_direction: int = -1, max_hops: int = 5
    ) -> dict[str, Any]:
        """Send the symptom back through ``W.T`` to the columns that could have caused it."""
        target, margin = self.ground_concept(target_clue)
        if not target:
            return {"target_concept": None, "causes": [], "root_levers": [], "llm_chat_calls": 0}
        observed = -1 if observed_direction < 0 else 1
        seen = self.wave(target, max_hops=max_hops, backward=True)
        nodes = np.array(list(seen), dtype=np.int64)
        driven = set(self.store.synapses.gather(nodes, backward=True)[0].tolist())
        causes = []
        for position, (node, arrival) in enumerate(seen.items()):
            if arrival.depth == 0:
                continue
            fault = observed * arrival.polarity
            causes.append({
                "cause_concept": self.store.label_of(node), "hops": arrival.depth,
                "is_root": position not in driven, "path_polarity": arrival.polarity,
                "fault_direction": "decreased" if fault < 0 else "increased", "fault_polarity": fault,
                "remediation_direction": "increase" if fault < 0 else "decrease",
                "remediation_polarity": -fault, "path": self._trace(seen, node)[::-1],
            })
        causes.sort(key=lambda c: (not c["is_root"], -c["hops"]))
        return {
            "target_concept": target, "target_grounding_margin": margin,
            "observed_direction": "decreased" if observed < 0 else "increased", "causes": causes,
            "root_levers": [c for c in causes if c["is_root"]], "llm_chat_calls": 0,
        }

    # -- competing causes: W_pos @ s against W_neg @ s -----------------------------------------

    def evaluate_competing_causes(
        self, interventions: list[tuple[str, int]], target_clue: str, *, max_hops: int = 5
    ) -> dict[str, Any]:
        """Push several causes at once and compare excitation with inhibition at the target."""
        target, _ = self.ground_concept(target_clue)
        goal = self.store.id_of(target) if target else None
        excitation = inhibition = 0.0
        contributions = []
        for clue, push in interventions:
            cause, _ = self.ground_concept(clue)
            if cause is None or goal is None or cause == target:
                continue
            arrival = self.wave(cause, max_hops=max_hops, until=target).get(goal)
            if arrival is None:
                continue
            up, down = (arrival.pos, arrival.neg) if push >= 0 else (arrival.neg, arrival.pos)
            excitation, inhibition = excitation + up, inhibition + down
            effect = 1 if up >= down else -1
            contributions.append({
                "cause": cause, "push": "increase" if push >= 0 else "decrease", "hops": arrival.depth,
                "effect_on_target": direction_word(effect), "effect_polarity": effect,
            })
        verdict = (
            "AMBIGUOUS_COMPETING_CAUSES" if excitation > 0 and inhibition > 0
            else "INCREASES" if excitation > 0 else "DECREASES" if inhibition > 0 else "UNKNOWN"
        )
        return {
            "target_concept": target, "verdict": verdict,
            "excitation": round(excitation, 4), "inhibition": round(inhibition, 4),
            "positive_drivers": sum(c["effect_polarity"] > 0 for c in contributions),
            "negative_drivers": sum(c["effect_polarity"] < 0 for c in contributions),
            "contributions": contributions, "llm_chat_calls": 0,
        }

    def common_effect(self, causes: list[str], *, max_hops: int = 5) -> str | None:
        """The nearest column that waves from all ``causes`` reach."""
        waves = [self.wave(c, max_hops=max_hops) for c in causes]
        shared = set.intersection(*(set(w) for w in waves)) if waves else set()
        shared -= {i for i, w in ((self.store.id_of(c), None) for c in causes) if i is not None}
        if not shared:
            return None
        best = min(shared, key=lambda n: (max(w[n].depth for w in waves), sum(w[n].depth for w in waves), n))
        return self.store.label_of(best)

    # -- claims: W^k against (W.T)^k -----------------------------------------------------------

    def verify_causal_claim(
        self, source_clue: str, claimed_polarity: int, target_clue: str, *, max_hops: int = 4
    ) -> dict[str, Any]:
        """Check a claimed sign along ``W^k``; if nothing arrives, look along ``(W.T)^k``."""
        claimed = -1 if claimed_polarity < 0 else 1
        forward = self.reason_multihop(
            start_clue=source_clue, target_clue=target_clue, max_hops=max_hops
        )
        source, target = forward.start_concept, forward.target_concept
        base = {"source": source, "target": target, "claimed_polarity": claimed, "llm_chat_calls": 0}
        if forward.found:
            agrees = forward.net_polarity == claimed
            return {
                **base, "verdict": "SUPPORTED" if agrees else "CONTRADICTED_SIGN_FLIP",
                "hops": forward.hops, "expected_polarity": forward.net_polarity,
                "edge_chain": forward.edge_chain,
            }
        if source and target and source != target:
            seen = self.wave(source, max_hops=max_hops, backward=True, until=target)
            node = self.store.id_of(target)
            if node is not None and node in seen:
                return {
                    **base, "verdict": "CONTRADICTED_ROLE_REVERSAL", "hops": seen[node].depth,
                    "actual_direction": f"{target} -> {source}",
                    "edge_chain": self._chain(self._trace(seen, node)[::-1]),
                }
        return {**base, "verdict": "UNKNOWN", "hops": 0}

    # -- analogy: topological signatures of W --------------------------------------------------

    def structural_signatures(self, root: str, *, max_hops: int = 4) -> dict[str, np.ndarray]:
        """Describe every column reached from ``root`` by its place in ``W`` alone, without words."""
        seen = self.wave(root, max_hops=max_hops)
        chosen = list(seen)[:_MAX_ALIGNED]
        nodes = np.array(chosen, dtype=np.int64)
        depth = np.array([seen[n].depth for n in chosen], dtype=np.float64)
        sign = np.array([seen[n].polarity for n in chosen], dtype=np.float64)
        inner = np.flatnonzero(depth < max_hops)  # synapses beyond the horizon are not seen
        owners, others, polarity, _ = self.store.synapses.gather(nodes[inner])
        owners = inner[owners]
        position = {n: i for i, n in enumerate(chosen)}
        targets = np.array([position.get(o, -1) for o in others.tolist()], dtype=np.int64)
        up, inside = polarity > 0, targets >= 0

        def degree(index: np.ndarray, keep: np.ndarray) -> np.ndarray:
            return np.bincount(index[keep], minlength=nodes.size).astype(np.float64)

        out_pos, out_neg = degree(owners, up), degree(owners, ~up)
        rows = np.stack([
            2.5 * depth / max(depth.max(initial=0.0), 1.0), 2.0 * (depth == 0),
            2.0 * (out_pos + out_neg == 0), 1.5 * sign,
            degree(targets, inside & up), 1.4 * degree(targets, inside & ~up),
            out_pos, 1.4 * out_neg,
        ], axis=1)
        return {self.store.label_of(n) or "": row for n, row in zip(chosen, rows, strict=True)}

    def align_structural_analogy(
        self, source_root_clue: str, target_root_clue: str, *, max_hops: int = 4
    ) -> dict[str, Any]:
        """Match the columns of two circuits one to one, closest signatures first."""
        roots = [self.ground_concept(c)[0] for c in (source_root_clue, target_root_clue)]
        failed = {"aligned": False, "mapping": [], "llm_chat_calls": 0}
        if not roots[0] or not roots[1]:
            return failed
        left, right = (self.structural_signatures(r, max_hops=max_hops) for r in roots if r)
        if len(left) < 2 or len(right) < 2:
            return failed
        a, b = np.stack(list(left.values())), np.stack(list(right.values()))
        similarity = 1.0 / (1.0 + np.linalg.norm(a[:, None] - b[None], axis=2))
        names = list(left), list(right)
        used: tuple[set[int], set[int]] = (set(), set())
        mapping = []
        for flat in np.argsort(-similarity, axis=None, kind="stable").tolist():
            i, j = divmod(flat, b.shape[0])
            if i in used[0] or j in used[1]:
                continue
            used[0].add(i)
            used[1].add(j)
            mapping.append({
                "source_node": names[0][i], "target_node": names[1][j],
                "structural_similarity": round(float(similarity[i, j]), 4),
            })
        mean = sum(m["structural_similarity"] for m in mapping) / len(mapping)
        return {
            "aligned": True, "source_root": roots[0], "target_root": roots[1],
            "mean_structural_similarity": round(mean, 4), "mapping": mapping, "llm_chat_calls": 0,
        }

    def solve_structural_analogy(
        self, source_root_clue: str, source_query_clue: str, target_root_clue: str, *, max_hops: int = 4
    ) -> dict[str, Any]:
        """``source_root : source_query :: target_root : ?``"""
        alignment = self.align_structural_analogy(source_root_clue, target_root_clue, max_hops=max_hops)
        query, _ = self.ground_concept(source_query_clue)
        for row in alignment["mapping"]:
            if row["source_node"] == query:
                return {
                    "found": True, "query_node": query, "answer": row["target_node"],
                    "structural_similarity": row["structural_similarity"], "alignment": alignment,
                    "llm_chat_calls": 0,
                }
        return {"found": False, "answer": None, "alignment": alignment, "llm_chat_calls": 0}
