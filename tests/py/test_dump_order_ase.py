"""LAMMPS dump ``order`` option against ase.io (lammps-dump-text, order=...).

ASE sorts each frame's rows by the ``id`` column when ``order`` is true, and
keeps file order when it is false; with no ``id`` column both ignore it. These
tests read the same text with fastatoms and ASE and compare row by row.

Known differences (deliberate):

* duplicate ids: fastatoms sorts with a stable sort, so rows with equal ids keep
  file order; ASE sorts with an unstable argsort, so its order of equal ids can
  differ. Duplicate ids are rare, and copying ASE's tie order is not worth it.
  See ``test_known_difference_duplicate_ids_keep_file_order``.
* a type-only dump: fastatoms keeps its dummy element X for types (the documented
  rule for dumps); ASE reads the type column as atomic numbers. The numbers differ
  on purpose. See ``test_known_difference_type_only_numbers``.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest

import fastatoms
from _util import assert_same_structure, require_format

ase_io = pytest.importorskip("ase.io")

ELEMENTS = ["Fe", "O", "H", "Cu", "Si"]
BOX = 10.0


def _dump(ids: list[int], coords: np.ndarray, *, timestep: int = 0, element: bool = True) -> str:
    """One frame. Rows are written in the order of ``ids``; ``coords`` row r belongs to row r."""
    n = len(ids)
    header = (
        f"ITEM: TIMESTEP\n{timestep}\nITEM: NUMBER OF ATOMS\n{n}\n"
        f"ITEM: BOX BOUNDS pp pp pp\n0 {BOX}\n0 {BOX}\n0 {BOX}\n"
    )
    columns = "id type element x y z" if element else "id type x y z"
    rows = []
    for r, atom_id in enumerate(ids):
        x, y, z = (f"{v:.6f}" for v in coords[r])
        kind = (atom_id - 1) % 5 + 1
        if element:
            rows.append(f"{atom_id} {kind} {ELEMENTS[kind - 1]} {x} {y} {z}")
        else:
            rows.append(f"{atom_id} {kind} {x} {y} {z}")
    return header + f"ITEM: ATOMS {columns}\n" + "\n".join(rows) + "\n"


def _no_id_dump(coords: np.ndarray) -> str:
    """A frame with type and element columns but no id column."""
    n = len(coords)
    header = f"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{n}\nITEM: BOX BOUNDS pp pp pp\n0 {BOX}\n0 {BOX}\n0 {BOX}\n"
    rows = []
    for r in range(n):
        kind = r % 5 + 1
        x, y, z = (f"{v:.6f}" for v in coords[r])
        rows.append(f"{kind} {ELEMENTS[kind - 1]} {x} {y} {z}")
    return header + "ITEM: ATOMS type element x y z\n" + "\n".join(rows) + "\n"


def _coords(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, BOX, size=(n, 3))


def _shuffled(n: int, multiplier: int, first: int = 1) -> list[int]:
    """ids first..first+n-1 in a fixed permutation (multiplier coprime with n)."""
    return [(r * multiplier) % n + first for r in range(n)]


def _ase_read(text: str, *, order: bool, index: Any = -1) -> Any:
    return ase_io.read(io.StringIO(text), format="lammps-dump-text", index=index, order=order)


def _fa_read(text: str, *, order: bool, index: Any = None) -> Any:
    return fastatoms.io.read_string(text, "lammps-dump", index=index, order=order)


def _assert_frame_matches(ours: Any, theirs: Any) -> None:
    """Atomic numbers, positions, cell and pbc, row for row."""
    assert len(ours) == len(theirs)
    assert_same_structure(ours, theirs, pos_atol=1e-9)


@pytest.mark.parametrize("order", [True, False])
def test_sorted_ids(order: bool) -> None:
    require_format("lammps-dump")
    ids = list(range(1, 61))
    text = _dump(ids, _coords(60, seed=1))
    _assert_frame_matches(_fa_read(text, order=order), _ase_read(text, order=order))


@pytest.mark.parametrize("order", [True, False])
def test_shuffled_ids(order: bool) -> None:
    require_format("lammps-dump")
    ids = _shuffled(200, 73)  # 73 is coprime with 200
    text = _dump(ids, _coords(200, seed=2))
    _assert_frame_matches(_fa_read(text, order=order), _ase_read(text, order=order))


@pytest.mark.parametrize("order", [True, False])
def test_gapped_ids_shuffled(order: bool) -> None:
    """ids 101..200 (100 atoms) in a shuffled file order (37 is coprime with 100)."""
    require_format("lammps-dump")
    ids = _shuffled(100, 37, first=101)
    text = _dump(ids, _coords(100, seed=3))
    _assert_frame_matches(_fa_read(text, order=order), _ase_read(text, order=order))


@pytest.mark.parametrize("order", [True, False])
def test_multi_frame_row_order_differs_between_frames(order: bool) -> None:
    require_format("lammps-dump")
    first_ids = _shuffled(50, 7)
    second_ids = _shuffled(50, 11)
    text = _dump(first_ids, _coords(50, seed=4), timestep=0) + _dump(second_ids, _coords(50, seed=5), timestep=10)
    ours = _fa_read(text, order=order, index=slice(None))
    theirs = _ase_read(text, order=order, index=":")
    assert len(ours) == 2
    for a, b in zip(ours, theirs, strict=True):
        _assert_frame_matches(a, b)


@pytest.mark.parametrize("order", [True, False])
@pytest.mark.parametrize("index", [0, 1, -1])
def test_multi_frame_read_at_index(order: bool, index: int) -> None:
    require_format("lammps-dump")
    first_ids = _shuffled(50, 7)
    second_ids = _shuffled(50, 11)
    text = _dump(first_ids, _coords(50, seed=4), timestep=0) + _dump(second_ids, _coords(50, seed=5), timestep=10)
    ours = _fa_read(text, order=order, index=index)
    theirs = _ase_read(text, order=order, index=index)
    _assert_frame_matches(ours, theirs)


@pytest.mark.parametrize("order", [True, False])
def test_no_id_column_order_is_ignored(order: bool) -> None:
    """Without an id column both sides keep file order, whatever order says."""
    require_format("lammps-dump")
    coords = _coords(40, seed=6)
    text = _no_id_dump(coords)
    _assert_frame_matches(_fa_read(text, order=order), _ase_read(text, order=order))
    np.testing.assert_allclose(_ase_read(text, order=order).positions, coords, atol=1e-6)


def test_order_true_and_false_differ_only_by_row_order() -> None:
    """The x coordinate of each row is its id, so the row order is visible in x."""
    require_format("lammps-dump")
    ids = _shuffled(30, 7)
    coords = np.zeros((30, 3))
    coords[:, 0] = ids
    text = _dump(ids, coords)
    sorted_x = list(range(1, 31))
    np.testing.assert_allclose(_fa_read(text, order=True).positions[:, 0], sorted_x, atol=1e-6)
    np.testing.assert_allclose(_fa_read(text, order=False).positions[:, 0], ids, atol=1e-6)
    np.testing.assert_allclose(_ase_read(text, order=True).positions[:, 0], sorted_x, atol=1e-6)
    np.testing.assert_allclose(_ase_read(text, order=False).positions[:, 0], ids, atol=1e-6)


def test_known_difference_duplicate_ids_keep_file_order() -> None:
    """Known difference (deliberate): with duplicate ids, fastatoms keeps file order within each id.

    Reason: duplicate ids are rare, and ASE's tie order comes from numpy's unstable
    argsort, which is not worth copying. Shrunk input: 17 rows, x = row index.
    This asserts only fastatoms' behaviour: rows sorted by id, and each equal-id
    group in file order. ASE's sorted id sequence is checked too, since that does
    not depend on how ties are ordered.
    """
    require_format("lammps-dump")
    ids = [1, 3, 1, 2, 1, 2, 2, 2, 3, 2, 1, 1, 2, 1, 2, 2, 3]
    coords = np.zeros((len(ids), 3))
    coords[:, 0] = np.arange(len(ids))
    text = _dump(ids, coords)

    rows = [round(float(x)) for x in _fa_read(text, order=True).positions[:, 0]]
    assert [ids[r] for r in rows] == sorted(ids)
    for atom_id in set(ids):
        group = [r for r in rows if ids[r] == atom_id]
        assert group == sorted(group)

    ase_rows = [round(float(x)) for x in _ase_read(text, order=True).positions[:, 0]]
    assert [ids[r] for r in ase_rows] == sorted(ids)


def test_known_difference_type_only_numbers() -> None:
    """Known difference (deliberate): with no element column, fastatoms keeps dummy numbers.

    ASE reads the type column as atomic numbers: [1, 2, 3] (H, He, Li) for types 1, 2, 3.
    fastatoms keeps the dummy element X (0) with label "k", as its documented rule for
    dumps. Positions and the order option still agree, which is what this test checks.
    """
    require_format("lammps-dump")
    ids = _shuffled(12, 5)
    text = _dump(ids, _coords(12, seed=8), element=False)
    for order in (True, False):
        ours = _fa_read(text, order=order)
        theirs = _ase_read(text, order=order)
        np.testing.assert_allclose(np.asarray(ours.positions), theirs.positions, atol=1e-9)
        assert list(ours.numbers) != list(theirs.numbers)
        assert list(ours.numbers) == [0] * 12
