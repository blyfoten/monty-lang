"""Score the intent column on held-out paraphrases: ``python tests/intent_holdout.py``."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_intent import Percept, WorkingMemory, intent_column

HELDOUT = Path(__file__).parent / "data" / "heldout_intents.txt"


def _arguments_match(percept: Percept, causes: str, target: str, polarity: str) -> bool:
    names = [c.strip().rstrip("+-") for c in causes.split(",") if c.strip()]
    pushes = [{"+": 1, "-": -1}.get(c.strip()[-1]) for c in causes.split(",") if c.strip()]
    slot = percept.topic if percept.action == "recall" else percept.effect
    return (
        [s.concept for s in percept.causes] == names or not names
    ) and (
        not target or (slot is not None and slot.concept == target)
    ) and (
        percept.action != "predict"
        or all(p is None or p == s.push for p, s in zip(pushes, percept.causes, strict=False))
    ) and (
        not polarity or percept.polarity == int(polarity)
    )


def score(brain: CorticalBrain) -> tuple[dict[str, list[int]], list[str]]:
    """``{action: [right action, right action and arguments, total]}`` and the misses."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    misses = []
    for line in HELDOUT.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        action, text, causes, target, polarity = (
            [p.strip() for p in line.split("|")] + ["", "", ""]
        )[:5]
        percept = intent_column().read(text, brain.mentions, WorkingMemory())
        right = percept.action == action
        full = right and _arguments_match(percept, causes, target, polarity)
        totals[action][0] += right
        totals[action][1] += full
        totals[action][2] += 1
        if not full:
            heard = [(s.concept or s.phrase, s.push) for s in percept.causes]
            slot = percept.effect or percept.topic
            misses.append(
                f"{action} -> {percept.action} ({percept.confidence}): {text} "
                f"{heard} {slot and (slot.concept or slot.phrase)} {percept.polarity:+d}"
            )
    return dict(totals), misses


if __name__ == "__main__":
    from monty_lang.eval.understanding_proof import _seed_understanding_kg
    from monty_lang.llm_bridge import LLMBridge, LLMBridgeConfig

    brain = CorticalBrain(LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=64)))
    _seed_understanding_kg(brain)
    totals, misses = score(brain)
    print("\n".join(misses))
    for action, (right, full, count) in totals.items():
        print(f"{action:9} action {right}/{count}  with arguments {full}/{count}")
    sums = [sum(t[i] for t in totals.values()) for i in range(3)]
    print(f"TOTAL     action {sums[0]}/{sums[2]}  with arguments {sums[1]}/{sums[2]}")
