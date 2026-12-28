"""Plain records exchanged with the cortical store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EdgeRecord:
    """One signed causal synapse, decoded from the matrices into labels."""

    source: str
    target: str
    relation: str
    polarity: int
    evidence_text: str = ""
    doc_id: str = ""
    support_count: int = 1
    episodes: list[str] = field(default_factory=list)
    source_models: list[str] = field(default_factory=list)


@dataclass
class ConceptRecord:
    """One concept. ``description`` and ``facts`` are optional verbatim traces for speech."""

    concept_id: str
    description: str = ""
    name: str = ""
    family: str = "custom"
    concept_type: str = ""
    is_novel: bool = False
    facts: dict[str, str] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    source_key: str | None = None

    def to_memory(self) -> dict[str, Any]:
        """The plain-dict view used by the chat, the Playground, and the forager."""
        facts = {"define": self.description, **self.facts} if self.description else dict(self.facts)
        return {**self.extra, "family": self.family, "is_novel": self.is_novel, "facts": facts}
