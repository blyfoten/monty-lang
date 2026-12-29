#!/usr/bin/env python3
"""Sample a brain's evidence for human review, and report proxies and human-labeled precision."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from monty_lang.eval.evidence_audit import (
    build_report,
    has_human_input,
    read_audit_rows,
    render_markdown,
    sample_evidence_audit,
    write_audit_csv,
    write_audit_jsonl,
    write_labeling_guide,
)
from monty_lang.storage import CorticalStore


def fact(text: str) -> tuple[str, str, str]:
    """``src:rel:dst``. Relation names may contain colons, concept IDs never do."""
    subject, _, rest = text.partition(":")
    relation, _, obj = rest.rpartition(":")
    if not (subject and relation and obj):
        raise argparse.ArgumentTypeError(f"expected <src>:<rel>:<dst>, got {text!r}")
    return subject, relation, obj


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True, help="brain directory; only read")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels", type=Path, help="labeled CSV or JSONL file to evaluate")
    parser.add_argument(
        "--evaluate-only", action="store_true", help="write only the report, not a new sample"
    )
    parser.add_argument(
        "--probe", type=fact, action="append", default=[], metavar="SRC:REL:DST",
        help="also report what is known about this fact (repeatable)",
    )
    args = parser.parse_args(argv)
    samples = {
        args.out_dir / "audit_sample.csv": write_audit_csv,
        args.out_dir / "audit_sample.jsonl": write_audit_jsonl,
    }
    try:
        if not args.evaluate_only:
            for path in samples:
                if path.exists() and has_human_input(path):
                    raise ValueError(
                        f"'{path}' holds human labels and will not be overwritten. "
                        "Use --evaluate-only or another --out-dir."
                    )
        labels = read_audit_rows(args.labels) if args.labels else None
        with CorticalStore.open(args.store, read_only=True) as store:
            report = build_report(store, labels=labels, probes=args.probe)
            rows = [] if args.evaluate_only else sample_evidence_audit(
                store, args.sample_size, args.seed
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_only:
        report["audit_sample"] = {"rows": len(rows), "seed": args.seed}
        for path, write in samples.items():
            write(rows, path)
        write_labeling_guide(args.out_dir / "LABELING_GUIDE.md")
    markdown = render_markdown(report)
    (args.out_dir / "audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "audit_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
