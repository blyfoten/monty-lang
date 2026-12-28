#!/usr/bin/env python3
"""Run the Stage 3 Event Frames & Role Binding 0-LLM Proof."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from monty_lang.eval.stage3_proof import run_stage3_proof


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 Event Frames & Role Binding 0-LLM Proof")
    parser.add_argument(
        "--encoder-npz",
        default="/workspace/monty-brains/encoders/simplewiki-word-sdr.npz",
        help="Path to fitted Simple Wikipedia Word-SDR .npz",
    )
    parser.add_argument(
        "--stage2-store",
        default="/workspace/monty-brains/simplewiki-stage2",
        help="Optional read-only Stage 2 CorticalStore for 65k SDR binding check",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    report = run_stage3_proof(
        encoder_npz=args.encoder_npz,
        stage2_store=args.stage2_store or None,
        seed=args.seed,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
