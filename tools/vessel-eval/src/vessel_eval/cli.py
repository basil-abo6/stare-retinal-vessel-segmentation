"""Command line interface. Output is JSON and input files are read-only."""

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

from PIL import Image

from .core import evaluate, read_mask, summarize

COLS = ("id", "prediction", "reference", "fov")


def batch(path):
    cases = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(COLS):
            raise ValueError("expected CSV header id,prediction,reference,fov")
        for row in reader:
            if None in row or not all((row[k] or "").strip() for k in COLS):
                raise ValueError(f"missing or extra field on line {reader.line_num}")
            name = row["id"].strip()
            if name in cases:
                raise ValueError(f"duplicate case ID {name}")
            cases[name] = evaluate(*(read_mask(path.parent / row[k]) for k in COLS[1:]))
    return {"by_case": cases, "summary": summarize(cases.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score binary masks inside a supplied field of view."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("score", help="score one mask triplet")
    for key in COLS[1:]:
        one.add_argument(key, type=Path)
    sub.add_parser("batch", help="score a CSV manifest").add_argument(
        "manifest", type=Path
    )
    sub.add_parser("demo", help="run a tiny deterministic example")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            report = evaluate(
                [[1, 0, 1], [1, 0, 0]], [[1, 1, 0], [1, 0, 1]], [[1, 1, 1], [1, 1, 0]]
            )
        elif args.command == "batch":
            report = batch(args.manifest)
        else:
            report = evaluate(*(read_mask(getattr(args, k)) for k in COLS[1:]))
    except (
        OSError,
        EOFError,
        ValueError,
        csv.Error,
        zlib.error,
        Image.DecompressionBombError,
    ) as exc:
        print(f"vessel-eval: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0
