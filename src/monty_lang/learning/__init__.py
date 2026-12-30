"""Monty learning modules (PEP 562 lazy exports so optional/legacy eval modules never bloat runtime)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "HierarchicalMontyStack": ("monty_lang.learning.hierarchical_lm", "HierarchicalMontyStack"),
    "HierarchicalStepTrace": ("monty_lang.learning.hierarchical_lm", "HierarchicalStepTrace"),
    "HTMStepResult": ("monty_lang.learning.htm_sequence", "HTMStepResult"),
    "HTMTemporalMemory": ("monty_lang.learning.htm_sequence", "HTMTemporalMemory"),
    "HypothesisSnapshot": ("monty_lang.learning.language_agent", "HypothesisSnapshot"),
    "MontyLanguageAgent": ("monty_lang.learning.language_agent", "MontyLanguageAgent"),
    "ConceptRelationalGraph": ("monty_lang.learning.relational_lm", "ConceptRelationalGraph"),
    "RelationalGraphLM": ("monty_lang.learning.relational_lm", "RelationalGraphLM"),
    "RelationalMontyAgent": ("monty_lang.learning.relational_lm", "RelationalMontyAgent"),
    "RelationalObservation": ("monty_lang.learning.relational_lm", "RelationalObservation"),
    "DreamLink": ("monty_lang.learning.sleep", "DreamLink"),
    "ExamSnapshot": ("monty_lang.learning.sleep", "ExamSnapshot"),
    "SleepConsolidator": ("monty_lang.learning.sleep", "SleepConsolidator"),
    "SleepExperimentReport": ("monty_lang.learning.sleep", "SleepExperimentReport"),
    "SleepStageMetrics": ("monty_lang.learning.sleep", "SleepStageMetrics"),
    "run_sleep_experiment": ("monty_lang.learning.sleep", "run_sleep_experiment"),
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
