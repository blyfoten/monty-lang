#!/usr/bin/env python3
"""Run the Stage 2 Typed Relational Graph 0-LLM proof and live typed-query demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from monty_lang.eval.stage2_proof import run_stage2_proof
from monty_lang.storage.cortical_store import CorticalStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Typed Relations 0-LLM Proof")
    parser.add_argument(
        "--store",
        default="/workspace/monty-brains/simplewiki-stage2",
        help="Path to compacted Stage 2 CorticalStore",
    )
    parser.add_argument("--max-triplets", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    report = run_stage2_proof(args.store, max_triplets=args.max_triplets, seed=args.seed)
    print(json.dumps(report.to_dict(), indent=2))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    # Also show top learned relations and live typed movement demos
    with CorticalStore.open(args.store, read_only=True) as store:
        rels = sorted(
            store.typed_relations().values(),
            key=lambda r: -int(r.get("support", 0)),
        )
        print("\n=== TOP 20 LEARNED TYPED RELATIONS ===")
        for r in rels[:20]:
            constrs = r.get("constructions", [])[:3]
            inv_c = r.get("inverse_constructions", [])[:2]
            print(
                f"  [{r['id']:3d}] {r['label']:28s} ({r['source']:7s}, support={r['support']:6d})"
                f"  fwd={constrs}  inv={inv_c}"
            )
        print("\n=== LIVE TYPED MOVEMENT DEMOS ===")
        for probe in ("paris", "marie_curie", "albert_einstein", "france", "sweden", "london"):
            if probe in store:
                rlist = store.typed_relations_of(probe, direction="out")[:6]
                print(f"  {probe}:")
                for rlabel, _ in rlist:
                    hits = store.step_typed(probe, rlabel, top_k=4)
                    print(f"    --[{rlabel}]--> {[h[0] for h in hits]}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
