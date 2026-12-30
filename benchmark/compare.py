#!/usr/bin/env python3
"""Compare two sets of benchmark reports and flag the cases that got slower.

    python compare.py BASE.json HEAD.json
    python compare.py --base A1.json A2.json --head B1.json B2.json
                      [--threshold 1.25] [--min-time 0.02] [--markdown]

Each side may hold several reports of the same build (runs interleaved with the
other build's damp the drift of a shared machine); their times are pooled and
each case is judged on the shortest time of each side, the least disturbed run.
A case is slower when head / base exceeds the threshold, faster when it is below
its inverse. Cases shorter than --min-time on both sides are listed but not
judged (timer and scheduler noise), unless both sides timed them over several
executions (their "iterations"). A case that ran in base and failed in head
also fails the comparison; a changed result (the checksum of the work) is
reported, since a time is only comparable for the same work.

Exit status: 0 nothing slower, 1 a case slower or failed, 2 bad input.
Reads the "pycanha-benchmarks/1" reports of pycanha-core's benchmarks and of
pycanha's benchmarks/run.py. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "pycanha-benchmarks/1"


@dataclass
class Side:
    """One case of one build, pooled over its reports."""

    times: list[float] = field(default_factory=list)
    status: str = "missing"
    size: float | None = None
    result: float | None = None
    note: str = ""
    repeated: bool = False  # timed over several executions (the report's "iterations")

    @property
    def best(self) -> float | None:
        return min(self.times) if self.times else None


def load(paths: list[str]) -> tuple[dict[str, Side], list[dict]]:
    """Pool the cases of several reports of one build."""
    cases: dict[str, Side] = {}
    reports = []
    for path in paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if report.get("schema") != SCHEMA:
            raise ValueError(f"{path}: not a {SCHEMA} report")
        reports.append(report)
        for case in report.get("cases", []):
            side = cases.setdefault(case["name"], Side())
            status = case.get("status", "ok")
            if status == "ok":
                side.times.extend(float(t) for t in case.get("times", []))
                side.repeated = side.repeated or any(n > 1 for n in case.get("iterations", []))
                side.status = "ok"
                side.size = case.get("size")
                side.result = case.get("result")
            elif side.status != "ok":
                side.status = status
                side.note = case.get("note", "")
    return cases, reports


@dataclass
class Row:
    name: str
    base: float | None
    head: float | None
    verdict: str
    note: str = ""

    @property
    def ratio(self) -> float | None:
        if self.base and self.head is not None:
            return self.head / self.base
        return None


def results_differ(base: Side, head: Side, tolerance: float) -> bool:
    if base.result is None or head.result is None:
        return False
    scale = max(abs(base.result), abs(head.result), 1e-300)
    return abs(head.result - base.result) > tolerance * scale


def judge(name: str, base: Side, head: Side, args: argparse.Namespace) -> Row:
    if head.status != "ok":
        failed = head.status == "failed" and base.status == "ok"
        return Row(name, base.best, None, "FAILED" if failed else head.status, head.note)
    if base.status != "ok":
        return Row(
            name, None, head.best, "new" if base.status == "missing" else f"base {base.status}"
        )
    if base.size != head.size:
        return Row(name, base.best, head.best, "size differs", f"{base.size} vs {head.size}")
    row = Row(name, base.best, head.best, "same")
    if row.base is None or row.head is None:
        row.verdict = "no times"
    elif max(row.base, row.head) < args.min_time and not (base.repeated and head.repeated):
        row.verdict = "too short"
    elif row.ratio > args.threshold:
        row.verdict = "SLOWER"
    elif row.ratio < 1.0 / args.threshold:
        row.verdict = "faster"
    if results_differ(base, head, args.result_tolerance):
        row.note = f"result {base.result:.6g} -> {head.result:.6g}"
    return row


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def render(rows: list[Row], markdown: bool) -> str:
    header = ["case", "base [s]", "head [s]", "head/base", "verdict", "note"]
    body = [
        [
            r.name,
            seconds(r.base),
            seconds(r.head),
            "-" if r.ratio is None else f"{r.ratio:.2f}",
            r.verdict,
            r.note,
        ]
        for r in rows
    ]
    if markdown:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(cells) + " |" for cells in body]
        return "\n".join(lines)
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in [header, *body]
    )


def machines(reports: list[dict]) -> set[str]:
    return {json.dumps(r.get("machine", {}), sort_keys=True) for r in reports}


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pair", nargs="*", help="BASE.json HEAD.json")
    parser.add_argument("--base", nargs="+", default=[], help="reports of the reference build")
    parser.add_argument("--head", nargs="+", default=[], help="reports of the build under test")
    parser.add_argument(
        "--threshold", type=float, default=1.25, help="head/base ratio judged slower (1.25)"
    )
    parser.add_argument(
        "--min-time", type=float, default=0.02, help="cases shorter than this [s] are not judged"
    )
    parser.add_argument(
        "--result-tolerance", type=float, default=0.02, help="relative change of a result reported"
    )
    parser.add_argument(
        "--markdown", action="store_true", help="a Markdown table (for a CI summary)"
    )
    args = parser.parse_args(argv)
    if args.pair:
        if len(args.pair) != 2 or args.base or args.head:
            parser.error("give BASE.json HEAD.json, or --base ... --head ...")
        args.base, args.head = [args.pair[0]], [args.pair[1]]
    if not args.base or not args.head:
        parser.error("both a base and a head report are needed")
    if not (args.threshold > 1.0 and math.isfinite(args.threshold)):
        parser.error("--threshold must be above 1")
    return args


def main(argv: list[str]) -> int:
    args = parse(argv)
    try:
        base, base_reports = load(args.base)
        head, head_reports = load(args.head)
    except (OSError, ValueError, KeyError) as error:
        print(f"compare.py: {error}", file=sys.stderr)
        return 2
    names = list(base) + [name for name in head if name not in base]
    rows = [judge(name, base.get(name, Side()), head.get(name, Side()), args) for name in names]
    print(render(rows, args.markdown))
    if machines(base_reports) != machines(head_reports) or len(machines(base_reports)) > 1:
        print("\nnote: the reports come from more than one machine; times compare only on one.")
    bad = [r for r in rows if r.verdict in ("SLOWER", "FAILED")]
    faster = [r for r in rows if r.verdict == "faster"]
    print(f"\n{len(bad)} slower or failed, {len(faster)} faster, threshold {args.threshold:g}x")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
