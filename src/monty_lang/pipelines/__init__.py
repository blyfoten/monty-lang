"""End-to-end Monty pipelines (PEP 562 lazy exports to keep runtime import graphs minimal)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BrocaWernickeReport": ("monty_lang.pipelines.broca_wernicke", "BrocaWernickeReport"),
    "BrocaWernickeSystem": ("monty_lang.pipelines.broca_wernicke", "BrocaWernickeSystem"),
    "FacetClaim": ("monty_lang.pipelines.broca_wernicke", "FacetClaim"),
    "TurnOutcome": ("monty_lang.pipelines.broca_wernicke", "TurnOutcome"),
    "WernickeParse": ("monty_lang.pipelines.broca_wernicke", "WernickeParse"),
    "run_broca_wernicke_benchmark": ("monty_lang.pipelines.broca_wernicke", "run_broca_wernicke_benchmark"),
    "HTMMontyReport": ("monty_lang.pipelines.htm_monty", "HTMMontyReport"),
    "run_htm_monty_hybrid_benchmark": ("monty_lang.pipelines.htm_monty", "run_htm_monty_hybrid_benchmark"),
    "ConversationalAction": ("monty_lang.pipelines.interactive_tutor", "ConversationalAction"),
    "InteractiveTutorLoop": ("monty_lang.pipelines.interactive_tutor", "InteractiveTutorLoop"),
    "SelfPlayReport": ("monty_lang.pipelines.interactive_tutor", "SelfPlayReport"),
    "SelfPlayTurnLog": ("monty_lang.pipelines.interactive_tutor", "SelfPlayTurnLog"),
    "TactileFeedback": ("monty_lang.pipelines.interactive_tutor", "TactileFeedback"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
