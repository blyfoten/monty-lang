"""Stream raw text for unsupervised Word-SDR fitting (``monty-lang fit-encoder``)."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from monty_lang.llm_bridge.local_encoder import WordSDRSemanticFoldingEncoder

_WORDNET_FILES = ("data.noun", "data.verb", "data.adj", "data.adv")


def _wordnet_glosses(lines: Iterable[str]) -> Iterator[str]:
    """``word gloss`` for each entry word, like the lines of a printed dictionary.

    Words of one entry are never listed together, and WordNet's relations (hypernyms, antonyms,
    causes) are ignored, so only running text is learned from.
    """
    for line in lines:
        head, bar, gloss = line.partition(" | ")
        if not bar or line.startswith(" "):
            continue
        fields = head.split()
        for i in range(int(fields[3], 16)):
            yield f"{fields[4 + 2 * i].partition('(')[0]} {gloss.strip()}"


def iter_texts(path: str | Path) -> Iterator[str]:
    """Texts of a corpus: a WordNet ``dict`` directory or zip, plain text, or any ingest format."""
    source = Path(path)
    if source.is_dir():
        for name in _WORDNET_FILES:
            with (source / name).open(encoding="utf-8") as f:
                yield from _wordnet_glosses(f)
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for member in sorted(archive.namelist()):
                if member.rpartition("/")[2] in _WORDNET_FILES:
                    with archive.open(member) as raw:
                        yield from _wordnet_glosses(io.TextIOWrapper(raw, encoding="utf-8"))
    elif source.suffix == ".txt":
        with source.open(encoding="utf-8") as f:
            yield from f
    else:
        from monty_lang.pipelines.bulk_ingest import (
            READERS,
            IngestReport,
            detect_format,
            open_corpus,
        )

        with open_corpus(source) as stream:
            for item in READERS[detect_format(source)](stream, IngestReport(), language="en"):
                yield f"{item.name} {item.description}"


def fit_encoder(corpus: str | Path, output: str | Path) -> tuple[WordSDRSemanticFoldingEncoder, str]:
    """Fit a Word-SDR encoder on ``corpus`` and save it; returns the encoder and its digest."""
    encoder = WordSDRSemanticFoldingEncoder()
    encoder.fit(iter_texts(corpus))
    return encoder, encoder.save(output)
