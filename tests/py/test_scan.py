"""The frame scanner: split invariance, resume from a cursor, and framing errors.

The format is the test machine "lines-test" (a frame ends at a line ``---``).
"""

from __future__ import annotations

import itertools
import random
import struct
from typing import Any, cast

import numpy as np
import pytest

import fastatoms
from fastatoms import FormatError, FrameError, scan


def _cursor_offset(cursor: bytes) -> int:
    # Little endian: version, format, state, flags (u32), then frames, offset, line (u64).
    (offset,) = struct.unpack_from("<Q", cursor, 24)
    return int(offset)


def _run(chunks: list[bytes]) -> np.ndarray:
    scanner = scan.Scanner("lines-test")
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(scanner.push(chunk, i == len(chunks) - 1))
    return np.concatenate(parts) if parts else np.empty((0, 6))


def _random_input(rng: random.Random) -> bytes:
    """Lines of a small alphabet, CR, CRLF or LF endings, sometimes a BOM and no
    final terminator. ``---`` only closes an open frame, so inputs mostly parse."""
    lines = [b"a", b"b c", b"x"]  # no empty line: a CR then an empty LF line would merge into CRLF
    ends = [b"\n", b"\r\n", b"\r"]
    text = bytearray(b"\xef\xbb\xbf" if rng.random() < 0.25 else b"")
    count = 1 + rng.randrange(14)
    is_open = False
    terminated = True
    for i in range(count):
        if is_open and rng.random() < 0.35:
            text += b"---"
            is_open = False
        else:
            text += rng.choice(lines)
            is_open = True
        terminated = False
        if i + 1 < count or rng.random() < 0.66:
            text += rng.choice(ends)
            terminated = True
    if is_open:  # close the last frame, so the whole input parses
        if not terminated:
            text += b"\n"
        text += b"---"
    return bytes(text)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def test_split_invariance_for_random_inputs_and_splits() -> None:
    rng = random.Random(1234)
    for _ in range(120):
        data = _random_input(rng)
        whole = _run([data])
        # Two to four chunks at random cuts, and byte by byte for short inputs.
        for parts in (2, 3, 4):
            cuts = sorted({rng.randrange(1, len(data)) for _ in range(parts - 1)} if len(data) > 1 else set())
            bounds = [0, *cuts, len(data)]
            chunks = [data[a:b] for a, b in itertools.pairwise(bounds)]
            assert _same(_run(chunks), whole), (data, cuts)
        if len(data) <= 40:
            assert _same(_run([data[i : i + 1] for i in range(len(data))]), whole), data


def test_resume_from_serialised_cursor_after_any_prefix() -> None:
    rng = random.Random(99)
    for _ in range(40):
        data = _random_input(rng)
        whole = _run([data])
        for prefix in range(len(data) + 1):
            first = scan.Scanner("lines-test")
            head = first.push(data[:prefix], False)
            cursor = first.cursor
            assert len(cursor) == 72
            resumed = scan.Scanner("lines-test", cursor)
            tail = resumed.push(data[_cursor_offset(cursor) :], True)
            assert _same(np.concatenate([head, tail]), whole), (data, prefix)


def test_rows_are_offsets_from_the_start_of_the_input_with_bom() -> None:
    data = b"\xef\xbb\xbfa\r\n---\nb\n---\n"
    rows = _run([data])
    assert rows.shape == (2, 6)
    assert rows[0].tolist()[:3] == [1.0, 3.0, 10.0]  # the BOM counts; CRLF ends the first line
    assert rows[1].tolist()[:3] == [2.0, 10.0, 16.0]
    assert np.isnan(rows[0, 3]) and rows[0, 4] == -1 and rows[0, 5] == -1


def test_error_names_its_frame_and_is_a_value_error() -> None:
    scanner = scan.Scanner("lines-test")
    with pytest.raises(FrameError) as info:
        scanner.push(b"a\n---\nb\n!bad\n", True)
    assert cast(Any, info.value).frame == 2  # set at runtime; the stub cannot declare it
    assert isinstance(info.value, ValueError)
    assert "bad line" in str(info.value)


def test_unfinished_frame_at_final_is_an_error_in_frame_one() -> None:
    with pytest.raises(FrameError) as info:
        scan.Scanner("lines-test").push(b"a\nb\n", True)
    assert cast(Any, info.value).frame == 1


def test_unknown_format_and_bad_cursor_are_format_errors() -> None:
    with pytest.raises(FormatError):
        scan.Scanner("no-such-format")
    with pytest.raises(FormatError):
        scan.Scanner("lines-test", b"\x02" + bytes(71))  # version 2
    with pytest.raises(FormatError):
        scan.Scanner("lines-test", b"short")


def test_top_level_exports_match_the_submodule() -> None:
    assert fastatoms.scan is scan
    assert fastatoms.FrameError is FrameError
    assert issubclass(FrameError, ValueError)
