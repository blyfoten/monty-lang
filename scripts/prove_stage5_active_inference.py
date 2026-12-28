#!/usr/bin/env python3
"""Run the falsifiable Stage 5 0-LLM active inference & 3-column voting proof."""

from __future__ import annotations

import json
import sys

from monty_lang.eval.stage5_proof import run_stage5_proof


def main() -> int:
    report = run_stage5_proof()
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
