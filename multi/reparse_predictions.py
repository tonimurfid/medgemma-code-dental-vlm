#!/usr/bin/env python3
"""Diagnostic reparse of stored generation: never modifies original predictions."""

import argparse
import json
from pathlib import Path

from evaluate_multilabel import summarize
from visit_multilabel import parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", choices=("set", "binary"), required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve() or args.out.exists():
        parser.error("Choose a new output path; source and existing outputs are protected")
    result = json.loads(args.input.read_text(encoding="utf-8"))
    original_format = result.get("answer_format", "set")
    for row in result["predictions"]:
        row["prediction"] = parse(row["raw"], args.format)
    result["metrics"] = summarize(result["predictions"])
    result["diagnostic_reparse"] = {"source": str(args.input),
                                     "original_answer_format": original_format,
                                     "parser_format": args.format,
                                     "not_a_valid_fixed_binary_training_experiment": True}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print("Diagnostic only: mismatched prompt/target run; do not report as a binary-format ablation.")


if __name__ == "__main__":
    main()
