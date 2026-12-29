"""Turn a percept into an answer by spreading activation over the brain's synapses (0 LLM calls).

Each skill reads the slots the Cortical Intent Column filled, runs one operation on ``W`` / ``W.T``,
phrases the result, and leaves the concepts it used active in the working memory.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_intent import Percept, Slot, WorkingMemory
from monty_lang.learning.synaptic_reasoning import direction_word

_MAX_HOPS = 5
_MAX_CLAIM_HOPS = 4
_NON_CAUSAL_RELATIONS = frozenset({"wikilink", "category"})


def _has_causal_edge(brain: CorticalBrain, cid: str, direction: str = "any") -> bool:
    """True only when ``cid`` participates in genuine signed causal synapses (never wikilinks)."""
    if direction in ("in", "any") and any(
        e.relation not in _NON_CAUSAL_RELATIONS for e in brain.edges_to(cid)
    ):
        return True
    return direction in ("out", "any") and any(
        e.relation not in _NON_CAUSAL_RELATIONS for e in brain.edges_from(cid)
    )


def _path_is_causal(brain: CorticalBrain, path: list[str]) -> bool:
    """True when every hop along ``path`` is a genuine causal edge (not a Wikipedia hyperlink)."""
    if len(path) < 2:
        return False
    for src, dst in itertools.pairwise(path):
        edge = brain.store.get_edge(src, dst)
        if edge is None or edge.relation in _NON_CAUSAL_RELATIONS:
            return False
    return True


@dataclass
class Answer:
    """One finished piece of reasoning, before Broca phrases it."""

    organ: str
    reply: str
    note: str
    trace: dict[str, Any] = field(default_factory=dict)


Skill = Callable[[CorticalBrain, Percept, WorkingMemory], Answer | None]


def _word(polarity: int) -> str:
    return "increases (+1)" if polarity > 0 else "decreases (-1)"


def _path(chain: list[dict[str, Any]]) -> str:
    return " -> ".join(
        f"{e['source']} ({e['relation']}, {e['polarity']:+d}) {e['target']}" for e in chain
    )


def _diagnose(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    assert percept.effect is not None
    target = str(percept.effect.concept)
    if not _has_causal_edge(brain, target, "any"):
        return None
    observed = percept.polarity or stm.push.get(target) or -1
    percept.polarity = observed
    found = brain.diagnose_root_causes(target, observed_direction=observed, max_hops=_MAX_HOPS)
    roots = [r for r in found["root_levers"] if _path_is_causal(brain, r.get("path", []))]
    causes = [c for c in found["causes"] if _path_is_causal(brain, c.get("path", []))]
    if not causes and found["causes"] and not _has_causal_edge(brain, target, "out"):
        return None
    found = {**found, "root_levers": roots, "causes": causes}
    label = "decreased (-1)" if observed < 0 else "increased (+1)"
    if not causes:
        reply = (
            f"Root-cause check (0 LLM): '{target}' is in my causal graph, "
            "but it has no upstream causes recorded — it is itself a root lever."
        )
    elif len(roots) == 1:
        r = roots[0]
        reply = (
            f"Root-cause diagnosis (0 LLM): '{target}' {label} traces back "
            f"{r['hops']} hop(s) to root lever '{r['cause_concept']}' "
            f"(likely fault: {r['cause_concept']} {r['fault_direction']}). "
            f"Fix: {r['remediation_direction'].upper()} '{r['cause_concept']}' "
            f"({r['remediation_polarity']:+d}). Path: {' -> '.join(r['path'])}."
        )
    else:
        shown = roots or causes[:2]  # a feedback loop has causes, but no root
        levers = "; ".join(
            f"'{r['cause_concept']}' (fault: {r['fault_direction']}, "
            f"fix: {r['remediation_direction'].upper()} {r['remediation_polarity']:+d}, "
            f"path: {' -> '.join(r['path'])})"
            for r in shown[:4]
        )
        reply = (
            f"Root-cause diagnosis (0 LLM): '{target}' {label} has "
            f"{len(shown)} upstream root lever(s): {levers}."
        )
    stm.excite(target, effect=1.0, push=observed)
    for r in roots:
        stm.excite(r["cause_concept"], cause=0.5)
    stm.focus = roots[0]["cause_concept"] if roots else target
    note = f"Backward diagnosis ({len(roots)} root lever(s), 0 LLM)"
    return Answer("root_cause_diagnosis", reply, note, found)


def _improve(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    """Wanting less of something is having observed too much of it."""
    percept.action, percept.polarity = "diagnose", -percept.polarity
    return _diagnose(brain, percept, stm)


def _compare(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    pushes = [(str(s.concept), s.push) for s in percept.causes]
    names = [cause for cause, _ in pushes]
    if len(set(names)) < 2:
        return None
    if not any(_has_causal_edge(brain, c, "out") for c in names):
        return None
    for cause, push in pushes:
        stm.excite(cause, cause=1.0, push=push)
    stm.focus = None
    inferred = percept.effect is None
    target = percept.effect.concept if percept.effect else brain.common_effect(names)
    if target is None:
        listed = ", ".join(f"'{c}'" for c in names)
        reply = (
            f"Competing-cause check (0 LLM): I know {listed}, "
            "but they share no common downstream target in my causal graph memory yet."
        )
        trace = {"verdict": "UNKNOWN", "target_concept": None, "contributions": [], "llm_chat_calls": 0}
        return Answer("competing_causes", reply, "UNKNOWN (0 LLM)", trace)

    found = brain.evaluate_competing_causes(pushes, target, max_hops=_MAX_HOPS)
    verdict = found["verdict"]
    drivers = "; ".join(
        f"'{c['cause']}' ({c['push']}) -> {c['effect_on_target']} '{target}' "
        f"({c['effect_polarity']:+d}, {c['hops']} hop)"
        for c in found["contributions"]
    )
    place = f"'{target}'" + (" (inferred common downstream target)" if inferred else "")
    if verdict == "AMBIGUOUS_COMPETING_CAUSES":
        reply = (
            f"Competing-cause verdict: {verdict} on {place} (0 LLM). Opposing drivers conflict, "
            f"so I refuse to guess net direction without magnitudes: {drivers}."
        )
    elif verdict == "UNKNOWN":
        reply = (
            f"Competing-cause verdict: UNKNOWN on {place} (0 LLM) — "
            "no verified causal paths connect those causes to the target."
        )
    else:
        reply = (
            f"Competing-cause verdict: '{target}' {verdict} (0 LLM; aligned drivers on {place}): "
            f"{drivers}."
        )
    stm.excite(target, effect=0.9)
    return Answer("competing_causes", reply, f"{verdict} (0 LLM)", {**found, "target_inferred": inferred})


def _analogy(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    a, b, c = (str(s.concept) for s in percept.analogy)
    if not any(_has_causal_edge(brain, cid, "any") for cid in (a, b, c)):
        return None
    found = brain.solve_structural_analogy(a, b, c, max_hops=_MAX_CLAIM_HOPS)
    answer = found["answer"]
    if answer:
        reply = (
            f"Structural analogy (0 LLM, topology similarity={found['structural_similarity']:.2f}): "
            f"'{a}' : '{b}' :: '{c}' : '{answer}' (aligned purely from signed causal graph topology)."
        )
        stm.excite(answer, effect=1.0)
    else:
        reply = (
            f"Structural analogy (0 LLM): I found '{a}', '{b}', and '{c}' in memory, "
            "but could not align a matching structural role between those causal subgraphs."
        )
    stm.excite(c, cause=0.6)
    stm.focus = answer or c
    note = f"Topology alignment -> {answer or 'no match'} (0 LLM)"
    return Answer("structural_analogy", reply, note, {**found, "a": a, "b": b, "c": c})


def _verify(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    assert percept.effect is not None
    source, target = str(percept.causes[0].concept), str(percept.effect.concept)
    if not (_has_causal_edge(brain, source, "any") or _has_causal_edge(brain, target, "any")):
        return None
    claimed = percept.polarity or 1
    found = brain.verify_causal_claim(source, claimed, target, max_hops=_MAX_CLAIM_HOPS)
    chain = found.get("edge_chain") or []
    if chain and any(e.get("relation") in _NON_CAUSAL_RELATIONS for e in chain):
        return None
    verdict, hops, path = found["verdict"], found["hops"], _path(chain)
    head = f"Claim verification: {verdict} (0 LLM, {hops} hop(s)). "
    if verdict == "SUPPORTED":
        reply = f"{head}Verified: '{source}' {_word(claimed)} '{target}'. Path: {path}."
    elif verdict == "CONTRADICTED_SIGN_FLIP":
        reply = (
            f"{head}The claim says '{source}' {_word(claimed)} '{target}', but verified memory shows "
            f"'{source}' actually {_word(found['expected_polarity'])} '{target}'. Path: {path}."
        )
    elif verdict == "CONTRADICTED_ROLE_REVERSAL":
        reply = (
            f"{head}Cause and effect are reversed: actual causal direction is "
            f"{found['actual_direction']} (not {source} -> {target}). Path: {path}."
        )
    else:
        reply = (
            f"Claim verification: UNKNOWN (0 LLM). Both '{source}' and '{target}' are in memory, "
            "but no verified directed causal path connects them."
        )
    stm.excite(source, cause=0.8, push=percept.causes[0].push)
    stm.excite(target, effect=1.0)
    stm.focus = target
    return Answer("claim_verification", reply, f"{verdict} (0 LLM)", found)


def _predict(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    if len(percept.causes) > 1:
        return _compare(brain, percept, stm)
    cause, push = str(percept.causes[0].concept), percept.causes[0].push
    if not _has_causal_edge(brain, cause, "out"):
        return None
    if percept.effect is None:
        return _spread(brain, cause, push, stm)
    target = str(percept.effect.concept)
    proof = brain.reason_multihop(start_clue=cause, target_clue=target)
    if proof.found and any(e.get("relation") in _NON_CAUSAL_RELATIONS for e in proof.edge_chain):
        return None
    stm.excite(cause, cause=0.8, push=push)
    stm.excite(target, effect=1.0)
    stm.focus = target
    if not proof.found:
        reply = (
            f"Multi-hop prediction: UNKNOWN (0 LLM). Both '{cause}' and '{target}' are in memory, "
            "but no verified directed causal path connects them."
        )
        return Answer("multihop_reason", reply, "No causal path (0 LLM)", proof.to_dict())
    proof.net_polarity *= push
    proof.net_direction = direction_word(proof.net_polarity)
    mixed = " Equally short paths disagree about the sign." if proof.conflicting else ""
    reply = (
        f"Monty {proof.hops}-hop proof (0 LLM thinking): {target} "
        f"{proof.net_direction.upper()} ({proof.net_polarity:+d}). Path: {_path(proof.edge_chain)}.{mixed}"
    )
    note = f"{proof.hops}-hop signed proof ({proof.net_direction})"
    return Answer("multihop_reason", reply, note, {**proof.to_dict(), "start_polarity": push})


def _spread(brain: CorticalBrain, cause: str, push: int, stm: WorkingMemory) -> Answer | None:
    if not _has_causal_edge(brain, cause, "out"):
        return None
    found = brain.predict_downstream(cause, max_hops=4)
    effects = [e for e in found["effects"] if _path_is_causal(brain, e.get("path", []))]
    if not effects:
        return None
    found = {**found, "effects": effects}
    for e in effects:
        e["net_polarity"] *= push
        e["net_direction"] = direction_word(e["net_polarity"])
    lines = "; ".join(
        f"Hop {e['hops']}: {e['concept']} {e['net_direction']} ({e['net_polarity']:+d})"
        for e in effects[:5]
    )
    reply = (
        f"Monty spreading activation from {cause} ({'↓' if push < 0 else '↑'}, 0 LLM thinking): {lines}."
    )
    stm.excite(cause, cause=1.0, push=push)
    stm.focus = cause
    note = f"Spreading activation ({len(effects)} downstream nodes)"
    return Answer("multihop_reason", reply, note, {**found, "start_polarity": push})


_SKILLS: dict[str, Skill] = {
    "diagnose": _diagnose, "improve": _improve, "compare": _compare, "analogy": _analogy,
    "verify": _verify, "predict": _predict,
}


def _arguments(percept: Percept) -> list[Slot]:
    """The slots this action reasons about, or nothing if the request is incomplete."""
    effect = [percept.effect] if percept.effect else []
    match percept.action:
        case "diagnose" | "improve":
            return effect
        case "analogy":
            return percept.analogy if len(percept.analogy) == 3 else []
        case "compare" | "predict":
            return [*percept.causes, *effect] if percept.causes else []
        case "verify":
            return [*percept.causes[:1], *effect] if percept.causes and effect and percept.polarity else []
    return []


def reason(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Answer | None:
    """Answer a causal request, or return ``None`` if nothing in it is known to the brain."""
    slots = _arguments(percept)
    for slot in slots:
        if slot.concept is None:
            slot.concept = brain.recognize(slot.phrase)
    if not any(slot.concept for slot in slots) and percept.action not in ("analogy", "compare"):
        return None
    if not slots:
        return None
    missing = [slot.phrase for slot in slots if slot.concept is None]
    if missing:
        listed = ", ".join(f"'{m}'" for m in missing)
        reply = f"I don't have {listed} in my memory yet, so I can't reason about it without guessing."
        trace = {"status": "not_in_memory", "ungrounded": missing, "llm_chat_calls": 0}
        return Answer("honest_unknown", reply, "Honest Out-of-Memory Gate (No Hallucination)", trace)
    return _SKILLS[percept.action](brain, percept, stm)


def _rival(brain: CorticalBrain, cid: str) -> str | None:
    """A cause that pushes one of ``cid``'s effects the other way."""
    for ours in brain.edges_from(cid):
        for theirs in brain.edges_to(ours.target):
            if theirs.polarity != ours.polarity and theirs.source != cid:
                return theirs.source
    return None


def follow_up(brain: CorticalBrain, percept: Percept, stm: WorkingMemory) -> Percept:
    """What "the opposite" or "the reverse" asks for, given the last request."""
    last = stm.last
    if percept.action == "opposite":
        named = [s.concept for s in (*percept.causes, percept.effect, percept.topic) if s and s.concept]
        if named and not (last and last.effect and last.effect.concept in named):
            causes = [Slot(c, c, -(stm.push.get(c) or 1)) for c in dict.fromkeys(named)]
            return Percept("predict", percept.confidence, causes)
        rival = _rival(brain, stm.focus) if last and last.action == "recall" and stm.focus else None
        if rival is not None:
            return Percept("recall", percept.confidence, topic=Slot(rival, rival, recalled="opposite"))
    return stm.turned(percept) or replace(percept, action="recall")
