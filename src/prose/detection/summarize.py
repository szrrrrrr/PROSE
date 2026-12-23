#!/usr/bin/env python3
"""Summarize existing all-sample Judge summaries without rerunning a model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def count(summary: dict[str, Any], key: str) -> int:
    return int(summary.get(key, 0) or 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--target-summary", type=Path, required=True)
    parser.add_argument("--control-summary", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    target = load(args.target_summary)
    control = load(args.control_summary)
    target_total = count(target, "source_total") or count(target, "total")
    control_total = count(control, "source_total") or count(control, "total")
    target_yes = count(target, "yes") or count(target, "audited_match")
    control_yes = count(control, "yes") or count(control, "audited_match")
    target_skipped = count(target, "skipped_strict_yes") + count(target, "skipped_assumed_no")
    control_skipped = count(control, "skipped_strict_yes") + count(control, "skipped_assumed_no")
    if target_skipped or control_skipped:
        raise ValueError("Canonical FDS summary requires all-sample Judge outputs with zero skipped rows")

    row = {
        "domain": args.domain,
        "condition": args.condition,
        "num_queries": target_total,
        "num_valid": count(target, "judged_total") or target_total,
        "num_detected": target_yes,
        "fds": target_yes / target_total if target_total else None,
        "control_num_queries": control_total,
        "control_num_valid": count(control, "judged_total") or control_total,
        "control_num_detected": control_yes,
        "control_ftr": control_yes / control_total if control_total else None,
        "judge_failures": count(target, "invalid") + count(target, "error"),
        "control_judge_failures": count(control, "invalid") + count(control, "error"),
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with args.output_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
