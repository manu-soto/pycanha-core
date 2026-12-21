#!/usr/bin/env python3
"""Checks of compare.py on made-up reports (run by ctest as benchmarks_compare).

A comparison that could not fail would prove nothing, so the first checks are
the failing ones: a case twice as slow, and a case that failed in head.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

COMPARE = Path(__file__).resolve().parent / "compare.py"


def report(cases: list[dict], device: str = "test") -> dict:
    return {
        "schema": "pycanha-benchmarks/1",
        "suite": "test",
        "machine": {"os": "test", "cpu_threads": 1, "device": device},
        "cases": cases,
    }


def case(
    name: str,
    times: list[float],
    status: str = "ok",
    size: float = 100,
    result: float = 1.0,
    iterations: int = 1,
) -> dict:
    return {
        "name": name,
        "status": status,
        "size": size,
        "times": times,
        "iterations": [iterations] * len(times),
        "result": result,
        "note": "",
    }


def run(folder: Path, base: list[dict], head: list[dict], *extra: str) -> tuple[int, str]:
    base_path = folder / "base.json"
    head_path = folder / "head.json"
    base_path.write_text(json.dumps(report(base)), encoding="utf-8")
    head_path.write_text(json.dumps(report(head)), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(COMPARE), str(base_path), str(head_path), *extra],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, done.stdout + done.stderr


def expect(condition: bool, message: str, output: str) -> None:
    if not condition:
        print(f"FAILED: {message}\n{output}")
        sys.exit(1)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        code, out = run(
            folder, [case("network.transient", [1.0, 1.1])], [case("network.transient", [2.0, 2.2])]
        )
        expect(code == 1 and "SLOWER" in out, "a case twice as slow fails", out)

        code, out = run(folder, [case("scene.vf", [0.5])], [case("scene.vf", [], status="failed")])
        expect(code == 1 and "FAILED" in out, "a case that failed in head fails", out)

        code, out = run(
            folder, [case("network.transient", [1.0])], [case("network.transient", [1.1, 1.05])]
        )
        expect(code == 0 and "same" in out, "10 % is within the default threshold", out)

        code, out = run(
            folder,
            [case("network.transient", [1.0])],
            [case("network.transient", [1.1])],
            "--threshold",
            "1.05",
        )
        expect(code == 1, "a stricter threshold catches 10 %", out)

        code, out = run(folder, [case("network.steady", [2.0])], [case("network.steady", [0.5])])
        expect(code == 0 and "faster" in out, "a faster case passes", out)

        code, out = run(folder, [case("network.build", [0.001])], [case("network.build", [0.01])])
        expect(code == 0 and "too short" in out, "cases under --min-time are not judged", out)

        code, out = run(
            folder,
            [case("network.build", [0.001], iterations=200)],
            [case("network.build", [0.002], iterations=100)],
        )
        expect(
            code == 1 and "SLOWER" in out, "a short case timed over many executions is judged", out
        )

        code, out = run(
            folder, [case("scene.solar", [1.0])], [case("scene.solar", [], status="skipped")]
        )
        expect(
            code == 0 and "skipped" in out, "a case skipped in head (no GPU) is not a failure", out
        )

        code, out = run(
            folder, [case("scene.vf", [1.0], size=100)], [case("scene.vf", [3.0], size=200)]
        )
        expect(code == 0 and "size differs" in out, "different sizes are not compared", out)

        code, out = run(
            folder,
            [case("orbit.loads", [1.0], result=10.0)],
            [case("orbit.loads", [1.0], result=12.0)],
        )
        expect(code == 0 and "result 10 -> 12" in out, "a changed result is reported", out)

        code, out = run(folder, [case("a", [1.0])], [case("a", [1.0])], "--markdown")
        expect(code == 0 and out.startswith("| case |"), "markdown table", out)
    print("compare.py: all checks passed")


if __name__ == "__main__":
    main()
