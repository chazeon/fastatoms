"""gemmy's scanner acceptance fixtures (the reader contract), run through fastatoms.scan.

Where the fixtures are: $FASTATOMS_SCAN_FIXTURES names the reader-contract folder itself;
without it, $FASTATOMS_GEMMY_DIR/tests/fixtures/reader-contract is used. With neither set,
or when the folder is missing, every case is skipped. The C++ runner (tests/core/
test_scan_fixtures.cpp) reads the same folder and checks the same things.

Each case is a folder with one input file, expected.json (the reader-level contract, not
read here) and scan.expect.json (the scanner level; SCAN-FORMAT.md sits beside the cases).
A folder without scan.expect.json is not a scanner case and is not counted.

scan.expect.json has one of two shapes:

    {"frames": [{"number": 1, "timestep": 0, "start": 0, "end": 152, "canonical": "ITEM: ..."}],
     "droppedTail": false}

    {"error": {"frame": 2, "text": "frame 2 is cut short, but only the last frame may be"}}

- frames: the complete frames in file order, numbered 1..n. start and end are byte offsets
  (end exclusive, a BOM counted). timestep is the dump's TIMESTEP, or null for extended XYZ and
  XDATCAR.
- canonical: the canonical frame text, as fastatoms.scan.frame_text gives it for the frame's ref.
- droppedTail: Scanner.end()["dropped_tail"] after the final push.
- error.frame: the frame the error names, or null (the FrameError's frame is None).
  error.text: equal to str(FrameError), the message without a name.

The input is the one file that is neither expected.json, scan.expect.json nor README.md. The
format is not in the fixture: it is read from the input's content by scan.sniff, as the spec's
driver does. A "none" input runs as extxyz, which has the same no-frame error. A format that is
not registered yet is skipped, with its
reason in the report.

Each case that runs is checked as one push with final set, then with random splits into two to
four pushes, byte by byte for short inputs, and with a resume from the saved cursor after a random
prefix (split invariance). Every run must give the same refs, end and error as the one push.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import struct
import zlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, cast

import pytest

from fastatoms import FrameError, scan

_NOT_INPUT = {"expected.json", "scan.expect.json", "README.md"}
_DUMP_FORMAT = "lammps-dump"
_EXTXYZ_FORMAT = "extxyz"
_XDATCAR_FORMAT = "xdatcar"
_LAYOUTS = (_DUMP_FORMAT, _EXTXYZ_FORMAT, _XDATCAR_FORMAT)

# A ref is one row of a push: number, start, end, timestep, header start, header end, first line.
Ref = tuple[int, int, int, int | None, int | None, int | None, int]


def _fixture_root() -> Path | None:
    explicit = os.environ.get("FASTATOMS_SCAN_FIXTURES")
    if explicit:
        root = Path(explicit)
    elif os.environ.get("FASTATOMS_GEMMY_DIR"):
        root = Path(os.environ["FASTATOMS_GEMMY_DIR"]) / "tests" / "fixtures" / "reader-contract"
    else:
        return None
    return root if root.is_dir() else None


_ROOT = _fixture_root()
_CASES: list[Path] = sorted(p.parent for p in _ROOT.glob("*/scan.expect.json")) if _ROOT else []
_PARAMS: list[Any] = [pytest.param(case, id=case.name) for case in _CASES] or [
    pytest.param(
        None,
        marks=pytest.mark.skip(reason="no scan fixtures: set FASTATOMS_SCAN_FIXTURES or FASTATOMS_GEMMY_DIR"),
        id="no-fixtures",
    )
]


@cache
def _registered(format: str) -> bool:
    try:
        scan.Scanner(format)
    except FrameError:
        return False
    return True


def _input_of(case: Path) -> Path | None:
    inputs = [p for p in case.iterdir() if p.is_file() and p.name not in _NOT_INPUT]
    return inputs[0] if len(inputs) == 1 else None


def _classify(case: Path) -> tuple[str | None, str | None]:
    """(format, None) for a case that can run, or (None, the reason it is skipped).

    The layout is read from the input's content by scan.sniff. A "none" input runs as extxyz:
    no layout gives it a frame, so the scanner's no-frame error is what the case expects.
    """
    path = _input_of(case)
    if path is None:
        return None, "the case folder has no single input file"
    format = scan.sniff(path.read_bytes(), True)
    if format == "none":
        format = _EXTXYZ_FORMAT
    if not _registered(format):
        return None, f"format {format!r} is not registered yet"
    return format, None


@dataclass(frozen=True)
class _Outcome:
    refs: list[Ref]
    dropped: bool | None
    error: tuple[int | None, str] | None


def _ref(row: Any) -> Ref:
    values = [float(v) for v in row]
    timestep = None if math.isnan(values[3]) else int(values[3])
    header = (None, None) if values[4] < 0 else (int(values[4]), int(values[5]))
    return (int(values[0]), int(values[1]), int(values[2]), timestep, *header, int(values[6]))


def _row_of(ref: Ref) -> list[float]:
    """The push row a ref came from (the floats frame_text takes)."""
    number, start, end, timestep, h_start, h_end, first = ref
    nan = math.nan
    return [
        float(number),
        float(start),
        float(end),
        nan if timestep is None else float(timestep),
        -1.0 if h_start is None else float(h_start),
        -1.0 if h_end is None else float(h_end),
        float(first),
    ]


def _error_of(exc: FrameError) -> _Outcome:
    frame = cast(Any, exc).frame
    # An error discards the refs of its push: the read as a whole fails.
    return _Outcome([], None, (None if frame is None else int(frame), str(exc)))


def _push_all(format: str, pushes: list[tuple[bytes, bool]]) -> _Outcome:
    scanner = scan.Scanner(format)
    refs: list[Ref] = []
    for chunk, final in pushes:
        try:
            rows = scanner.push(chunk, final)
        except FrameError as exc:
            return _error_of(exc)
        refs.extend(_ref(row) for row in rows)
    return _Outcome(refs, bool(scanner.end()["dropped_tail"]), None)


def _cursor_offset(cursor: bytes) -> int:
    (offset,) = struct.unpack_from("<Q", cursor, 24)  # the layout of io::scan::Cursor
    return int(offset)


def _resumed(format: str, data: bytes, prefix: int) -> _Outcome:
    first = scan.Scanner(format)
    refs: list[Ref] = []
    try:
        refs.extend(_ref(row) for row in first.push(data[:prefix], False))
    except FrameError as exc:
        return _error_of(exc)
    cursor = first.cursor
    second = scan.Scanner(format, cursor)
    try:
        rows = second.push(data[_cursor_offset(cursor) :], True)
    except FrameError as exc:
        return _error_of(exc)
    refs.extend(_ref(row) for row in rows)
    return _Outcome(refs, bool(second.end()["dropped_tail"]), None)


def _pieces(data: bytes, cuts: list[int]) -> list[tuple[bytes, bool]]:
    bounds = [0, *cuts, len(data)]
    last = len(bounds) - 2
    return [(data[a:b], i == last) for i, (a, b) in enumerate(itertools.pairwise(bounds))]


def _check(case: Path, format: str) -> None:
    """Asserts the case's outcome, and split invariance, for `format`."""
    expect: dict[str, Any] = json.loads((case / "scan.expect.json").read_text(encoding="utf-8"))
    path = _input_of(case)
    assert path is not None, "one input file per case"
    data = path.read_bytes()

    whole = _push_all(format, [(data, True)])
    if "error" in expect:
        assert whole.error == (expect["error"]["frame"], expect["error"]["text"]), case.name
    else:
        assert whole.error is None, (case.name, whole.error)
        frames = [(f["number"], f["start"], f["end"], f["timestep"]) for f in expect["frames"]]
        assert [ref[:4] for ref in whole.refs] == frames, case.name
        if format in _LAYOUTS:
            for ref, f in zip(whole.refs, expect["frames"], strict=True):
                text = scan.frame_text(data, _row_of(ref), format)
                assert text == f["canonical"], (case.name, f["number"])
        assert whole.dropped == expect["droppedTail"], case.name

    rng = random.Random(zlib.crc32(case.name.encode()))
    for parts in (2, 3, 4):
        if len(data) < parts:
            continue
        cuts = sorted(rng.sample(range(1, len(data)), parts - 1))
        assert _push_all(format, _pieces(data, cuts)) == whole, (case.name, cuts)
    if len(data) <= 256:
        assert _push_all(format, _pieces(data, list(range(1, len(data))))) == whole, case.name
    for prefix in sorted(rng.sample(range(len(data) + 1), min(3, len(data) + 1))):
        assert _resumed(format, data, prefix) == whole, (case.name, prefix)


@pytest.mark.parametrize("case", _PARAMS)
def test_scan_fixture(case: Path | None) -> None:
    assert case is not None  # the no-fixtures param is skipped by its marker
    format, reason = _classify(case)
    if reason is not None:
        pytest.skip(reason)
    assert format is not None
    _check(case, format)


def test_fixture_counts_are_reported() -> None:
    if not _CASES:
        pytest.skip("no scan fixtures")
    run = 0
    skipped: dict[str, int] = {}
    for case in _CASES:
        _, reason = _classify(case)
        if reason is None:
            run += 1
        else:
            skipped[reason] = skipped.get(reason, 0) + 1
    total_skipped = sum(skipped.values())
    print(f"\nscan contract: {run} run, {total_skipped} skipped, of {len(_CASES)} cases; skip reasons: {skipped}")
    assert run + total_skipped == len(_CASES)


# The runner itself, checked against the test machine (only in test builds).

_LINES_TEST = "lines-test"


def _write_case(folder: Path, data: bytes, expect: dict[str, Any]) -> Path:
    folder.mkdir()
    (folder / "structure.lines").write_bytes(data)
    (folder / "scan.expect.json").write_text(json.dumps(expect), encoding="utf-8")
    return folder


@pytest.mark.skipif(not _registered(_LINES_TEST), reason="the test machine is not built (FASTATOMS_SCAN_TEST_FORMAT)")
def test_runner_checks_frames_and_end_with_the_test_machine(tmp_path: Path) -> None:
    frame = {"number": 1, "timestep": None, "start": 0, "end": 6, "canonical": ""}
    case = _write_case(tmp_path / "ok", b"a\n---\nb\n---", {"frames": [frame], "droppedTail": True})
    _check(case, _LINES_TEST)

    wrong = dict(frame, end=7)
    bad = _write_case(tmp_path / "wrong-end", b"a\n---\nb\n---", {"frames": [wrong], "droppedTail": True})
    with pytest.raises(AssertionError):
        _check(bad, _LINES_TEST)

    error = {"error": {"frame": 1, "text": "line 2: bad line"}}
    failing = _write_case(tmp_path / "error", b"a\n!bad\n---\n", error)
    _check(failing, _LINES_TEST)
