"""Three-way differential fuzz of the frame scanner: gemmy's TypeScript and Python scanners against fastatoms.

Gemmy's tests/test_scan_differential.py compares its TypeScript and Python scanners. This file adds fastatoms as a third
oracle: tests/py/scan_oracle_cli.py, a process that speaks gemmy's scan-cli protocol. The generators, the splits and the
comparable() form are gemmy's, imported from GEMMY_ROOT/tests (not copied). Each example must give the same comparable
reply from all three. A disagreement fails with the Hypothesis-shrunk file and each reply, and a request line that
reproduces it on scan_oracle_cli.py's stdin.

Needs GEMMY_ROOT=<gemmy repo root> (its tests/ holds scan_strategies.py, scan_cli.py, scan_compare.py, and the TS
scanner in web/ with node_modules) and the fastatoms scanner binding (Scanner, sniff, frame_text). Either one missing:
the three-way test skips with the reason. The protocol test skips only when the binding is present.

Budget: GEMMY_SCAN_EXAMPLES, GEMMY_SCAN_SEED and derandomisation come from gemmy's scan_strategies, as in its own test.
"""

from __future__ import annotations

import atexit
import base64
import functools
import json
import os
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, note
from hypothesis import strategies as st

from scan_oracle_cli import scan_api_missing

ORACLE_CLI = Path(__file__).resolve().parent / "scan_oracle_cli.py"
TIMEOUT_SECONDS = 60
REPORT_CHARS = 1500  # each reply's comparable form, cut so a shrunk failure stays readable


def _gemmy_missing() -> str | None:
    """None when GEMMY_ROOT names a gemmy checkout whose tests/ can be imported; otherwise why not."""
    root = os.environ.get("GEMMY_ROOT", "").strip()
    if not root:
        return "GEMMY_ROOT is not set (the gemmy repo root; its tests/ holds scan_strategies.py)"
    tests = Path(root).expanduser() / "tests"
    if not (tests / "scan_strategies.py").is_file():
        return f"GEMMY_ROOT={root} has no tests/scan_strategies.py"
    for path in (tests, Path(root).expanduser() / "src"):  # src/ holds gemmy's Python package
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return None


class _Oracle:
    """The fastatoms oracle process: one per session, gemmy's JSONL protocol over stdin and stdout."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(ORACLE_CLI)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        atexit.register(self.close)

    def ask(self, request: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the fastatoms oracle exited: " + str(self.proc.poll()))
        reply: dict[str, Any] = json.loads(line)
        return reply

    def close(self) -> None:
        if self.proc.poll() is None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            self.proc.wait(timeout=TIMEOUT_SECONDS)


@functools.cache
def _oracle() -> _Oracle:
    return _Oracle()


def oracle_scan(data: bytes, name: str, splits: list[int] | None = None) -> dict[str, Any]:
    """The fastatoms reply for the file, in gemmy's reply shape (or {"crash": ...} when the driver failed)."""
    request: dict[str, Any] = {"bytes": base64.b64encode(data).decode("ascii"), "name": name}
    if splits:
        request["splits"] = splits
    return _oracle().ask(request)


def _comparable(
    gemmy_comparable: Callable[[dict[str, Any]], tuple[Any, ...]], reply: dict[str, Any]
) -> tuple[Any, ...]:
    if "crash" in reply:
        return ("crash", reply["crash"])
    comparable: tuple[Any, ...] = gemmy_comparable(reply)
    return comparable


def _report(data: bytes, splits: list[int], compared: dict[str, tuple[Any, ...]]) -> str:
    request = {"bytes": base64.b64encode(data).decode("ascii"), "name": "case", "splits": splits}
    lines = ["three-way disagreement (typescript, python, fastatoms); comparable() of each reply:"]
    for who, value in compared.items():
        lines.append(f"  {who}: {value!r:.{REPORT_CHARS}}")
    lines.append(f"  file bytes: {len(data)}, splits: {splits}")
    lines.append("  reproduce the fastatoms reply: echo '<request>' | python tests/py/scan_oracle_cli.py")
    lines.append(f"  request: {json.dumps(request)[: 4 * REPORT_CHARS]}")
    return "\n".join(lines)


def test_oracle_answers_every_request() -> None:
    """Without the binding the oracle still answers, with a crash reply that names what is missing."""
    missing = scan_api_missing()
    if missing is None:
        pytest.skip("the fastatoms scanner binding is present; the three-way test covers it")
    reply = oracle_scan(b"---\n", "case")
    assert "crash" in reply and "scanner binding" in reply["crash"], reply


@pytest.mark.parametrize("layout", ["lammps-dump", "extxyz", "xdatcar"])
def test_three_way_agreement(layout: str) -> None:
    gemmy_missing = _gemmy_missing()
    if gemmy_missing is not None:
        pytest.skip(gemmy_missing)
    import scan_cli  # gemmy's tests/, on sys.path from GEMMY_ROOT
    import scan_compare
    import scan_strategies

    # The scanners not being in the tree yet is the one skip gemmy keeps (its Track A and B write them).
    reason = scan_compare.scanner_missing() or scan_api_missing()
    if reason is not None:
        pytest.skip(reason)

    # gemmy's helpers are untyped (see the mypy overrides in pyproject.toml): their types are fixed here.
    budget: Callable[[Callable[..., None]], Callable[..., None]] = scan_strategies.budget

    @budget
    @given(
        case=scan_strategies.mutated_case(layout),
        seed=st.integers(0, 2**31 - 1),
        extra=st.integers(0, 4),
    )
    def agree_three_ways(case: Any, seed: int, extra: int) -> None:
        note(scan_strategies.SEED_NOTE)
        data = case.scanner_bytes()
        splits = scan_strategies.random_split_points(data, random.Random(seed), extra)
        replies = {
            "typescript": scan_cli.scan(data, "case", splits),
            "python": scan_compare.py_reply(data, "case", splits),
            "fastatoms": oracle_scan(data, "case", splits),
        }
        compared = {who: _comparable(scan_compare.comparable, reply) for who, reply in replies.items()}
        values = list(compared.values())
        if any(value != values[0] for value in values[1:]):
            report = _report(data, splits, compared)
            note(report)
            raise AssertionError(report)

    agree_three_ways()
