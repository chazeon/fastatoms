"""The frame scanner: split invariance, resume from a cursor, end(), names and framing errors.

The format is the test machine "lines-test" (a frame ends at a line ``---``), which
exists only in test builds (the FASTATOMS_SCAN_TEST_FORMAT CMake option).
"""

from __future__ import annotations

import itertools
import random
import struct
from typing import Any, cast

import numpy as np
import pytest

import fastatoms
from fastatoms import FrameError, scan


def _cursor_offset(cursor: bytes) -> int:
    # Little endian: version, format, state, flags (u32), then frames, offset, line, and the scratch count (u64).
    (offset,) = struct.unpack_from("<Q", cursor, 24)
    return int(offset)


def _cursor(
    *,
    version: int = 3,
    format: int = 1,
    state: int = 0,
    flags: int = 0,
    frames: int = 0,
    offset: int = 0,
    line: int = 1,
    scratch: tuple[int, ...] = (0, 0, 0, 0),
) -> bytes:
    """A cursor with the given fields, in the io::scan::Cursor layout: 48 bytes, then 8 per scratch word."""
    head = struct.pack("<IIIIQQQQ", version, format, state, flags, frames, offset, line, len(scratch))
    return head + struct.pack(f"<{len(scratch)}Q", *scratch)


def _run(chunks: list[bytes]) -> np.ndarray:
    scanner = scan.Scanner("lines-test")
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(scanner.push(chunk, i == len(chunks) - 1))
    return np.concatenate(parts) if parts else np.empty((0, 7))


def _random_input(rng: random.Random) -> bytes:
    """Lines of a small alphabet, CR, CRLF or LF endings, sometimes a BOM and no
    final terminator. ``---`` only closes an open frame, so inputs mostly parse."""
    lines = [b"a", b"b c", b"x", b"..."]  # no empty line: a CR then an empty LF line would merge into CRLF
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
            assert len(cursor) == 48 + 8 * 4
            resumed = scan.Scanner("lines-test", cursor)
            tail = resumed.push(data[_cursor_offset(cursor) :], True)
            assert _same(np.concatenate([head, tail]), whole), (data, prefix)


def test_rows_are_offsets_from_the_start_of_the_input_with_bom() -> None:
    data = b"\xef\xbb\xbfa\r\n---\nb\n---\n"
    rows = _run([data])
    assert rows.shape == (2, 7)
    assert rows[0].tolist()[:3] == [1.0, 3.0, 10.0]  # the BOM counts; CRLF ends the first line
    assert rows[1].tolist()[:3] == [2.0, 10.0, 16.0]
    assert np.isnan(rows[0, 3]) and rows[0, 4] == -1 and rows[0, 5] == -1
    assert rows[:, 6].tolist() == [1.0, 3.0]  # first lines


def test_error_names_its_frame_and_is_a_value_error() -> None:
    scanner = scan.Scanner("lines-test")
    with pytest.raises(FrameError) as info:
        scanner.push(b"a\n---\nb\n!bad\n", True)
    assert cast(Any, info.value).frame == 2  # set at runtime; the stub cannot declare it
    assert cast(Any, info.value).line == 4  # the line that decided it, set at runtime too
    assert isinstance(info.value, ValueError)
    assert "bad line" in str(info.value)


def test_a_frame_open_at_final_is_dropped_and_end_reports_it() -> None:
    scanner = scan.Scanner("lines-test")
    rows = scanner.push(b"a\n---\nb\nc\n", True)
    assert rows.shape == (1, 7)
    assert scanner.end() == {"dropped_tail": True, "frames": 1}

    clean = scan.Scanner("lines-test")
    clean.push(b"a\n---\n", True)
    assert clean.end() == {"dropped_tail": False, "frames": 1}


def test_an_input_with_no_complete_frame_is_an_error_naming_no_frame() -> None:
    with pytest.raises(FrameError) as info:
        scan.Scanner("lines-test").push(b"a\nb\n", True)
    assert cast(Any, info.value).frame is None
    assert cast(Any, info.value).line is None
    assert "no complete frame" in str(info.value)


def test_end_before_the_final_push_is_a_frame_error() -> None:
    scanner = scan.Scanner("lines-test")
    with pytest.raises(FrameError):
        scanner.end()
    scanner.push(b"a\n---\n", False)
    with pytest.raises(FrameError):
        scanner.end()


def test_unknown_format_and_bad_cursors_are_frame_errors_naming_no_frame() -> None:
    with pytest.raises(FrameError) as unknown:
        scan.Scanner("no-such-format")
    assert cast(Any, unknown.value).frame is None
    with pytest.raises(FrameError) as newer:
        scan.Scanner("lines-test", b"\x04" + bytes(71))  # version 4
    assert cast(Any, newer.value).frame is None
    with pytest.raises(FrameError) as short:
        scan.Scanner("lines-test", b"short")
    assert cast(Any, short.value).frame is None


def test_a_forged_cursor_is_a_frame_error() -> None:
    # An open frame that starts at byte 10, past offset 0.
    with pytest.raises(FrameError):
        scan.Scanner("lines-test", _cursor(state=1, scratch=(10, 1, 0, 0)))
    # A frame count of 2^32 would wrap the frame numbers.
    with pytest.raises(FrameError):
        scan.Scanner("lines-test", _cursor(frames=2**32))
    # Lines are numbered from 1.
    with pytest.raises(FrameError):
        scan.Scanner("lines-test", _cursor(line=0))
    assert scan.Scanner("lines-test", _cursor(line=1)).cursor == _cursor(line=1)


def test_the_last_frame_number_cannot_wrap() -> None:
    scanner = scan.Scanner("lines-test", _cursor(frames=2**32 - 1))
    with pytest.raises(FrameError) as info:
        scanner.push(b"a\n---\n", True)
    assert cast(Any, info.value).frame is None
    assert "32-bit" in str(info.value)


def test_unterminated_last_line_completes_only_frame_and_cuts_a_later_one() -> None:
    # T1: "---" with no newline closes the file's only frame, and cuts a second one.
    only = scan.Scanner("lines-test")
    rows = only.push(b"a\n---", True)
    assert rows.shape == (1, 7)
    assert rows[0, 1:3].tolist() == [0.0, 5.0]  # the span ends at the text
    assert only.end() == {"dropped_tail": False, "frames": 1}

    later = scan.Scanner("lines-test")
    assert later.push(b"a\n---\nb\n---", True).shape == (1, 7)
    assert later.end() == {"dropped_tail": True, "frames": 1}

    full = scan.Scanner("lines-test")
    assert full.push(b"a\n---\nb\n---\n", True).shape == (2, 7)
    assert full.end() == {"dropped_tail": False, "frames": 2}


def test_unterminated_line_never_decides_anything() -> None:
    # "!bad" is an error with its newline; without one it is only a cut line.
    after = scan.Scanner("lines-test")
    assert after.push(b"a\n---\n!bad", True).shape == (1, 7)
    assert after.end() == {"dropped_tail": True, "frames": 1}
    with pytest.raises(FrameError) as info:
        scan.Scanner("lines-test").push(b"a\n---\n!bad\n", True)
    assert "bad line" in str(info.value)


def test_held_line_is_fed_again_from_the_cursor() -> None:
    # "..." is held until the line after it is in the window.
    data = b"a\n...\nb\n---\n"
    first = scan.Scanner("lines-test")
    assert first.push(data[:7], False).shape == (0, 7)
    assert _cursor_offset(first.cursor) == 2  # the held line's first byte
    resumed = scan.Scanner("lines-test", first.cursor)
    rows = resumed.push(data[2:], True)
    assert rows.shape == (1, 7)
    assert rows[0, 1:3].tolist() == [0.0, 12.0]
    assert rows[0, 6] == 1.0


def test_name_is_prepended_to_error_messages() -> None:
    with pytest.raises(FrameError) as info:
        scan.Scanner("no-such-format", name="traj.lammpstrj")
    assert str(info.value).startswith("traj.lammpstrj: ")
    scanner = scan.Scanner("lines-test", name="traj.xyz")
    with pytest.raises(FrameError) as info:
        scanner.push(b"!bad\n---\n", True)
    assert str(info.value) == "traj.xyz: line 1: bad line"
    assert cast(Any, info.value).frame == 1


def test_input_must_be_bytes() -> None:
    scanner = scan.Scanner("lines-test")
    with pytest.raises(ValueError, match="itemsize"):
        scanner.push(np.array([97.0, 10.0]), True)


def test_top_level_exports_match_the_submodule() -> None:
    assert fastatoms.scan is scan
    assert fastatoms.FrameError is FrameError
    assert issubclass(FrameError, ValueError)


def test_sniff_names_the_layout_from_the_first_bytes() -> None:
    assert scan.sniff(b"ITEM: TIMESTEP\n0\n", True) == "lammps-dump"
    assert scan.sniff(b"\xef\xbb\xbfITEM: TIMESTEP\n0\n", True) == "lammps-dump"
    assert scan.sniff(b"  \n\t\n", True) == "none"
    assert scan.sniff(b"", True) == "none"
    assert scan.sniff(b"1\nc\n", False) == "undecided"


_POSCAR_HEAD = (
    b"unique labels\n1.0\n  8.4 0.0 0.0\n  0.0 8.4 0.0\n  0.0 0.0 8.4\nMg1 Mg2 Mg3 Mg4 O1 O2 O3 O4\n1 1 1 1 1 1 1 1\n"
)


def test_decided_28_terminated_configuration_word_is_a_complete_line() -> None:
    # A terminated bare "Direct" as the last line is a complete line, not a cut configuration line.
    assert scan.sniff(_POSCAR_HEAD + b"Direct\n", True) != "xdatcar"
    # Unterminated, it is still a cut configuration prefix (so is "Direct conf").
    assert scan.sniff(_POSCAR_HEAD + b"Direct", True) == "xdatcar"
    assert scan.sniff(_POSCAR_HEAD + b"Direct conf", True) == "xdatcar"


def test_xdatcar_machine_reads_a_terminated_config_word_at_the_end_as_a_cut_tail() -> None:
    # The XDATCAR machine is unchanged: frame 1 is complete, frame 2 has one of its two rows
    # when a terminated "Direct" (or "Direct configuration") ends the input. Frame 1 is kept
    # and frame 2 is the dropped tail.
    frame1 = b"title\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe\n1\nDirect configuration=     1\n0.25 0.25 0.25\n"
    frame2 = b"title\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nDirect configuration=     2\n0.25 0.25 0.25\n"
    for tail in (b"Direct\n", b"Direct configuration\n"):
        scanner = scan.Scanner("xdatcar")
        rows = scanner.push(frame1 + frame2 + tail, True)
        assert len(rows) == 1
        assert scanner.end() == {"dropped_tail": True, "frames": 1}


def test_format_aliases_name_the_same_layouts() -> None:
    assert scan.Scanner("dump").cursor[4:8] == scan.Scanner("lammps-dump").cursor[4:8]
    assert scan.Scanner("vasp-xdatcar").cursor[4:8] == scan.Scanner("xdatcar").cursor[4:8]


# A small LAMMPS dump frame (4 atoms box, 1 atom) for the frame_text tests.
_DUMP_FRAME = (
    b"ITEM: TIMESTEP\n4\nITEM: NUMBER OF ATOMS\n1\n"
    b"ITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\nITEM: ATOMS id x y z\n1 0 0 0\n"
)


def test_frame_text_is_the_canonical_text_of_a_dump_frame() -> None:
    text = _DUMP_FRAME
    (row,) = scan.Scanner("lammps-dump").push(text, True)
    assert scan.frame_text(text, row, "lammps-dump") == text.decode()


def test_frame_text_refuses_a_ref_of_another_layout() -> None:
    text = _DUMP_FRAME
    (row,) = scan.Scanner("lammps-dump").push(text, True)
    with pytest.raises(FrameError):
        scan.frame_text(text, row, "extxyz")


@pytest.mark.parametrize("index", [0, 1, 2, 6])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, -0.5, 0.5, 2.0**64])
def test_frame_text_refuses_a_ref_value_that_is_not_an_integer_below_2_53(index: int, bad: float) -> None:
    text = _DUMP_FRAME
    (row,) = scan.Scanner("lammps-dump").push(text, True)
    bad_row = row.copy()
    bad_row[index] = bad
    with pytest.raises(ValueError):
        scan.frame_text(text, bad_row, "lammps-dump")


def test_frame_text_refuses_a_header_value_below_minus_one() -> None:
    text = _DUMP_FRAME
    (row,) = scan.Scanner("lammps-dump").push(text, True)
    bad_row = row.copy()
    bad_row[4] = -2.0  # -1 is the "no header" value; any other negative is refused
    with pytest.raises(ValueError):
        scan.frame_text(text, bad_row, "lammps-dump")


def test_timestep_past_2_64_is_the_double_nearest_it() -> None:
    text = (
        b"ITEM: TIMESTEP\n18446744073709551616\nITEM: NUMBER OF ATOMS\n1\n"
        b"ITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\nITEM: ATOMS id x y z\n1 0 0 0\n"
    )
    (row,) = scan.Scanner("lammps-dump").push(text, True)
    assert row[3] == 2.0**64
