#!/usr/bin/env python3
"""Build a fresh brain with the evidence layer from a Wikipedia dump, fully offline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from monty_lang.llm_bridge import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.bulk_ingest import IngestReport, ingest_corpus
from monty_lang.storage import CorticalStore, EncoderMetadata


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=Path(
        "/workspace/monty-corpora/simplewiki/simplewiki-latest-pages-articles.xml.bz2"
    ))
    parser.add_argument("--out", type=Path, default=Path("/workspace/monty-brains/simplewiki-evidence"))
    parser.add_argument("--encoder", type=Path, default=Path(
        "/workspace/monty-brains/encoders/simplewiki-word-sdr.npz"
    ), help="fitted Word-SDR model")
    parser.add_argument("--batch-size", type=positive_int, default=2000)
    parser.add_argument("--workers", type=positive_int, default=1, help="encoder processes")
    parser.add_argument("--limit", type=positive_int, help="stop after this many corpus items")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing brain at --out")
    args = parser.parse_args(argv)
    for path in (args.dump, args.encoder):
        if not path.is_file():
            parser.error(f"no such file: '{path}'")
    if args.out.exists() and not (args.out.is_dir() and not any(args.out.iterdir())):
        if not args.overwrite:
            parser.error(f"'{args.out}' already exists; pass --overwrite to replace it")
        if args.out.is_symlink() or not CorticalStore.is_store(args.out):
            parser.error(f"'{args.out}' is not a brain directory; refusing to replace it")
    return args


def _progress(report: IngestReport) -> None:
    print(f"{report.items_read:,} items, {report.concepts_written:,} concepts", file=sys.stderr)


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Build next to ``--out`` and move the result there, so a failure never costs an old brain."""
    config = LLMBridgeConfig(backend="local", word_sdr_model=str(args.encoder))
    out = args.out.absolute()
    staging = out.with_name(f".{out.name}.building-{os.getpid()}")
    started = time.perf_counter()
    try:
        with CorticalStore.create(staging, EncoderMetadata.from_bridge_config(config)) as store:
            report = ingest_corpus(
                store, LLMBridge(config), args.dump, fmt="wikipedia", limit=args.limit,
                batch_size=args.batch_size, workers=args.workers, on_batch=_progress,
            )
        if out.exists():
            shutil.rmtree(out)
        staging.rename(out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    elapsed = time.perf_counter() - started

    def disk_bytes(root: Path) -> int:
        return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())

    with CorticalStore.open(out, read_only=True) as store:
        evidence = store.evidence_store.stats()
        return {
            "store": str(out),
            "elapsed_seconds": round(elapsed, 1),
            "remote_calls": report.remote_calls,
            "disk_bytes": disk_bytes(out),
            "evidence_disk_bytes": disk_bytes(out / "evidence"),
            "concepts": len(store),
            "untyped_synapses": store.count("synapses"),
            "typed_synapses": store.count("typed_synapses"),
            "typed_relations": len(store.typed_relations()),
            "evidence_facts": evidence["facts"],
            "evidence_mentions": evidence["mentions"],
            "low_confidence_facts": evidence["low_confidence"],
            "mean_confidence": round(evidence["mean_confidence"], 4),
            "confidence_histogram": evidence["confidence_histogram"],
            "ingest": {k: v for k, v in report.to_dict().items() if k != "store"},
        }


def summary_text(summary: dict[str, Any]) -> str:
    total, evidence = (summary[k] / 1e6 for k in ("disk_bytes", "evidence_disk_bytes"))
    lines = [
        f"Built {summary['store']} in {summary['elapsed_seconds']:,} s",
        f"  {'disk':<21}{total:,.1f} MB (evidence {evidence:,.1f} MB)",
    ]
    for key in (
        "concepts", "untyped_synapses", "typed_synapses", "typed_relations",
        "evidence_facts", "evidence_mentions", "low_confidence_facts", "remote_calls",
    ):
        lines.append(f"  {key.replace('_', ' '):<21}{summary[key]:,}")
    lines.append("  automatic confidence (not human-verified precision):")
    histogram = summary["confidence_histogram"]
    for i, count in enumerate(histogram):
        share = count / max(1, sum(histogram))
        lines.append(f"    {i / 10:.1f}-{(i + 1) / 10:.1f} {count:>10,} {share:6.1%}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    summary = build(parse_args(argv))
    print(json.dumps(summary, indent=2))
    print(summary_text(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
