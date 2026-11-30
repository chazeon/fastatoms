"""The fastatoms frame scanner as a long-lived process: the third oracle of gemmy's differential fuzzer.

Speaks gemmy's protocol (web/test/scan-cli.ts, driven by gemmy's tests/scan_cli.py). One JSON request per line on stdin:

    {"bytes": "<base64 of the file>", "name": "case", "splits": [<offset>, ...]}   ("splits" optional)

One JSON reply per line on stdout, in the shape gemmy's scan_reply uses:

    {"frames": [{"number", "timestep", "start", "end", "canonical"}, ...], "droppedTail": <bool>}
    {"error": {"frame": <int or null>, "text": "<str>"}}

The file is cut at the split offsets (the last piece is final), format-sniffed, then pushed piece by piece. A reply
the driver cannot build is {"crash": "<Type: message>"} (not in gemmy's protocol: the runner reports it as a
disagreement). Requests are never fatal to the process.

The binding this drives (bindings/python/src/bind_scan.cpp, reached as fastatoms.scan):

    sniff(data, final) -> "lammps-dump" | "extxyz" | "xdatcar" | "undecided" (only when not final) | "none"
        "none" is final: the input is not a multi-frame layout, and no scanner can be made for it.
    Scanner(format, cursor=None, name=None)
        format: "lammps-dump" (alias "dump"), "extxyz", "xdatcar" (alias "vasp-xdatcar").
        push(data, final) -> (m, 7) float64 rows [number, start, end, timestep|NaN, hstart|-1, hend|-1, first_line].
            The scanner keeps the bytes after its last complete line itself: the caller pushes the bytes that come
            next, and never feeds a tail again. Offsets are absolute, from the start of the input (a BOM counts).
        cursor -> bytes (a 48-byte header, then 8 bytes per machine word). Not needed by this driver: it has no resume.
        end() -> {"dropped_tail": bool, "frames": int}, valid after the final push.
        A framing error is a FrameError (a ValueError) whose .frame is the frame number, or None for no frame. Its
        message is "name: text" when a name was given; the text itself is not a separate attribute.
    frame_text(data, row, format) -> str; row is one row of push(), data is the whole input.

Run it by hand with a request line on stdin, e.g.

    echo '{"bytes": "<base64>", "name": "case"}' | python tests/py/scan_oracle_cli.py
"""

from __future__ import annotations

import base64
import json
import math
import sys
import traceback
from typing import Any


class ScanApiMissing(Exception):
    """The fastatoms scanner binding (Scanner, sniff, frame_text) is not importable."""


_API_NAMES = ("Scanner", "sniff", "frame_text")
_FORMATS = ("lammps-dump", "extxyz", "xdatcar")


def scan_api() -> Any:
    """The module that carries the scanner binding (fastatoms.scan). Raises ScanApiMissing, naming what is missing."""
    try:
        import fastatoms
    except ImportError as exc:
        raise ScanApiMissing(f"fastatoms does not import: {exc}") from exc
    module = getattr(fastatoms, "scan", None)
    if module is None:
        raise ScanApiMissing("fastatoms has no scan submodule: the scanner binding is not in this build")
    absent = [attr for attr in _API_NAMES if not hasattr(module, attr)]
    if absent:
        raise ScanApiMissing(f"fastatoms.scan has no {', '.join(absent)}: the scanner binding is incomplete")
    return module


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


def _dropped_tail(end: dict[str, Any]) -> bool:
    return bool(end["dropped_tail"])


def _sniff(api: Any, pieces: list[bytes]) -> str | None:
    """The format the sniffer names, fed the accumulated prefix one piece at a time.

    None when the sniffer says "none" (no multi-frame layout). "undecided" keeps reading; the last piece is final.
    """
    head = b""
    for index, piece in enumerate(pieces):
        head += piece
        verdict = api.sniff(head, index == len(pieces) - 1)
        if verdict in _FORMATS:
            return str(verdict)
        if verdict != "undecided":
            return None
    return None


def fastatoms_reply(data: bytes, name: str, splits: list[int] | None = None) -> dict[str, Any]:
    """The fastatoms scanner's reply for the file, built the way gemmy's scan_compare.py py_reply builds the Python one.

    Every piece is pushed once, from the start of the file: the scanner holds its own partial line. A framing error
    (a FrameError, with .frame) is an error reply; any other exception propagates to handle() as a crash.
    """
    api = scan_api()
    pieces = cut_pieces(data, splits or [])
    fmt = _sniff(api, pieces)
    if fmt is None:
        # The sniffer's "none" is the spec's "no complete frame": a framing error naming no frame.
        return {"error": {"frame": None, "text": f"{name}: no complete frame"}}
    scanner = api.Scanner(fmt, None, name)
    rows: list[Any] = []
    try:
        for index, piece in enumerate(pieces):
            rows.extend(scanner.push(piece, index == len(pieces) - 1))
    except Exception as exc:
        if not hasattr(exc, "frame"):
            raise
        frame = exc.frame
        return {"error": {"frame": None if frame is None else int(frame), "text": str(exc)}}
    frames = []
    for row in rows:
        timestep = None if math.isnan(float(row[3])) else int(row[3])
        values = [float(x) for x in row]
        frames.append(
            {
                "number": int(row[0]),
                "timestep": timestep,
                "start": int(row[1]),
                "end": int(row[2]),
                "canonical": api.frame_text(data, values, fmt),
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
