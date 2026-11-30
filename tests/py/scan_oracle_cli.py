"""The fastatoms frame scanner as a long-lived process: the third oracle of gemmy's differential fuzzer.

Speaks gemmy's protocol (web/test/scan-cli.ts, driven by gemmy's tests/scan_cli.py). One JSON request per line on stdin:

    {"bytes": "<base64 of the file>", "name": "case", "splits": [<offset>, ...]}   ("splits" optional)

One JSON reply per line on stdout, in the shape gemmy's scan_reply uses:

    {"frames": [{"number", "timestep", "start", "end", "canonical"}, ...], "droppedTail": <bool>}
    {"error": {"frame": <int>, "text": "<str>"}}

The file is cut at the split offsets (the last piece is final), format-sniffed, then pushed piece by piece. A reply
the driver cannot build is {"crash": "<Type: message>"} (not in gemmy's protocol: the runner reports it as a
disagreement). Requests are never fatal to the process.

Binding assumptions (the fastatoms Python module at this commit has no scanner binding yet; these names are the
contract this file codes against, and scan_api_missing() says which one is absent):

    Scanner(format, cursor=None, name=None)
        push(bytes, final) -> (m, 7) float64 rows [number, start, end, timestep|NaN, hstart|-1, hend|-1, first_line]
            Consumes the complete lines of the bytes it is given, from cursor().offset on (the C++ Scanner contract:
            the unconsumed tail is fed again in front of the next push; this driver keeps that tail).
            A framing error raises an exception with .frame and .text, as gemmy's py_reply expects.
        cursor() -> an object with .offset (or a dict with "offset")
        end() -> dict with "dropped_tail" (or "droppedTail")
    sniff(bytes, final) -> the format name, or None while the bytes do not decide it (fed the accumulated prefix)
    frame_text(bytes, ref, format) -> str; ref is one row of push(); offsets are absolute, so bytes is the whole file.

Run it by hand with a request line on stdin, e.g.

    echo '{"bytes": "<base64>", "name": "case"}' | python tests/py/scan_oracle_cli.py
"""

from __future__ import annotations

import base64
import importlib
import json
import math
import sys
import traceback
from typing import Any


class ScanApiMissing(Exception):
    """The fastatoms scanner binding (Scanner, sniff, frame_text) is not importable."""


_API_MODULES = ("fastatoms.scan", "fastatoms._core", "fastatoms")
_API_NAMES = ("Scanner", "sniff", "frame_text")


def scan_api() -> Any:
    """The module that carries the scanner binding. Raises ScanApiMissing, naming what is missing."""
    problems = []
    for name in _API_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            problems.append(f"{name}: {exc}")
            continue
        absent = [attr for attr in _API_NAMES if not hasattr(module, attr)]
        if not absent:
            return module
        problems.append(f"{name} has no {', '.join(absent)}")
    raise ScanApiMissing(
        "the fastatoms scanner binding is not in the build yet (need Scanner, sniff and frame_text): "
        + "; ".join(problems)
    )


def scan_api_missing() -> str | None:
    """None when the binding can be used; otherwise the reason (the skip text for the three-way tests)."""
    try:
        scan_api()
    except ScanApiMissing as exc:
        return str(exc)
    return None


def cut_pieces(data: bytes, splits: list[int]) -> list[bytes]:
    """The pushes: the file cut at the split offsets, the last piece final (the same cut as gemmy's scan_compare)."""
    cuts = [0, *splits, len(data)]
    return [data[a:b] for a, b in zip(cuts, cuts[1:], strict=False)]


def cursor_offset(scanner: Any) -> int:
    """The scanner's offset of the first byte it has not consumed (cursor().offset)."""
    cursor = scanner.cursor() if callable(scanner.cursor) else scanner.cursor
    if isinstance(cursor, dict):
        return int(cursor["offset"])
    return int(cursor.offset)


def _dropped_tail(end: Any) -> bool:
    if isinstance(end, dict):
        for key in ("dropped_tail", "droppedTail"):
            if key in end:
                return bool(end[key])
        raise KeyError(f"end() has no dropped_tail: {sorted(end)}")
    return bool(end.dropped_tail)


def _sniff(api: Any, pieces: list[bytes]) -> str | None:
    """The format the sniffer names, fed the accumulated prefix one piece at a time; None when nothing decides it."""
    head = b""
    for index, piece in enumerate(pieces):
        head += piece
        fmt = api.sniff(head, index == len(pieces) - 1)
        if fmt is not None:
            return fmt
    return None


def fastatoms_reply(data: bytes, name: str, splits: list[int] | None = None) -> dict[str, Any]:
    """The fastatoms scanner's reply for the file, built the way gemmy's scan_compare.py py_reply builds the Python one.

    A framing error (an exception with .frame and .text) is an error reply; any other exception propagates.
    """
    api = scan_api()
    pieces = cut_pieces(data, splits or [])
    fmt = _sniff(api, pieces)
    if fmt is None:
        return {"error": {"frame": 0, "text": f"{name}: no format sniffed"}}
    scanner = api.Scanner(format=fmt, cursor=None, name=name)
    rows: list[Any] = []
    pending = b""
    try:
        for index, piece in enumerate(pieces):
            buf = pending + piece
            base = cursor_offset(scanner)
            rows.extend(scanner.push(buf, index == len(pieces) - 1))
            pending = buf[cursor_offset(scanner) - base :]
    except Exception as exc:
        if hasattr(exc, "frame") and hasattr(exc, "text"):
            return {"error": {"frame": int(exc.frame), "text": str(exc.text)}}
        raise
    frames = []
    for row in rows:
        timestep = None if math.isnan(float(row[3])) else int(row[3])
        frames.append(
            {
                "number": int(row[0]),
                "timestep": timestep,
                "start": int(row[1]),
                "end": int(row[2]),
                "canonical": api.frame_text(data, row, fmt),
            }
        )
    return {"frames": frames, "droppedTail": _dropped_tail(scanner.end())}


def handle(line: str) -> dict[str, Any]:
    """One request line in, one reply out. Errors become a crash reply rather than ending the process."""
    try:
        request = json.loads(line)
        data = base64.b64decode(request["bytes"])
        return fastatoms_reply(data, request.get("name", "case"), request.get("splits") or None)
    except Exception as exc:  # the runner must see every request answered
        traceback.print_exc(file=sys.stderr)
        return {"crash": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    for line in sys.stdin:
        if not line.strip():
            continue
        sys.stdout.write(json.dumps(handle(line), separators=(",", ":")) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
