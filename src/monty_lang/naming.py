"""One spelling for concept identifiers."""

from __future__ import annotations

import re


def slugify(name: str) -> str:
    """``"Kestrel Vane!"`` -> ``"kestrel_vane"``, at most 40 characters."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug[:40] if slug else "concept"
