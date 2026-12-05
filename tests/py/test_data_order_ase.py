"""LAMMPS data ``order`` option against ase.io (lammps-data, sort_by_id=...).

ASE sorts each file's atoms by the ``id`` column when ``sort_by_id`` is true, and
keeps the Atoms section's row order when it is false; fastatoms does the same
with ``order``. These tests write the same text to a file, read it with both,
and compare row by row.

One case differs from ASE and is kept visible rather than hidden:

* duplicate ids: fastatoms raises in both modes (a FormatError naming the
  second occurrence), while ASE reads the rows and keeps the duplicates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fastatoms
from _util import assert_same_structure, require_format

ase_io = pytest.importorskip("ase.io")

BOX = 12.0
# Type k has this mass; the element is inferred from it (Fe, O, H).
MASSES = {1: 55.845, 2: 15.999, 3: 1.008}


def _data_text(atom_rows: list[str], natoms: int, style: str, velocity_rows: list[str] | None = None) -> str:
    """A cubic LAMMPS data file with three atom types, the given Atoms and Velocities rows."""
    text = (
        f"LAMMPS data file\n\n{natoms} atoms\n3 atom types\n"
        f"0 {BOX} xlo xhi\n0 {BOX} ylo yhi\n0 {BOX} zlo zhi\n\n"
        "Masses\n\n" + "".join(f"{k} {m}\n" for k, m in MASSES.items()) + f"\nAtoms # {style}\n\n"
    )
    text += "\n".join(atom_rows) + "\n"
    if velocity_rows is not None:
        text += "\nVelocities\n\n" + "\n".join(velocity_rows) + "\n"
    return text


def _to_ase_velocity(values: np.ndarray) -> np.ndarray:
    """LAMMPS metal velocities -> ASE units, with ASE's own table."""
    from ase.calculators.lammps import convert

    result: np.ndarray = convert(values, "velocity", "metal", "ASE")  # type: ignore[no-untyped-call]
    return result


def _shuffled(n: int, multiplier: int, first: int = 1) -> list[int]:
    """ids first..first+n-1 in a fixed permutation (multiplier coprime with n)."""
    return [(r * multiplier) % n + first for r in range(n)]


def _fixture(
    tmp_path: Path, n: int, style: str, id_multiplier: int, velocity_multiplier: int
) -> tuple[str, dict[str, Any]]:
    """A file of n atoms: Atoms rows in one shuffled id order, Velocities in another.

    Returns the file text and the per-id values the rows were written from.
    """
    rng = np.random.default_rng(n + len(style))
    ids = _shuffled(n, id_multiplier)
    coords = {atom_id: rng.uniform(0.0, BOX, size=3) for atom_id in range(1, n + 1)}
    charges = {atom_id: ((atom_id % 5) - 2) * 0.1 for atom_id in range(1, n + 1)}
    atom_rows = []
    for atom_id in ids:
        kind = (atom_id - 1) % 3 + 1
        x, y, z = (f"{v:.6f}" for v in coords[atom_id])
        if style == "full":
            mol = atom_id % 4 + 1
            atom_rows.append(f"{atom_id} {mol} {kind} {charges[atom_id]:.3f} {x} {y} {z}")
        else:
            atom_rows.append(f"{atom_id} {kind} {x} {y} {z}")
    velocities = {atom_id: rng.uniform(-1.0, 1.0, size=3) for atom_id in range(1, n + 1)}
    velocity_rows = []
    for atom_id in _shuffled(n, velocity_multiplier):
        vx, vy, vz = (f"{v:.6f}" for v in velocities[atom_id])
        velocity_rows.append(f"{atom_id} {vx} {vy} {vz}")
    text = _data_text(atom_rows, n, style, velocity_rows)
    values = {"ids": ids, "coords": coords, "charges": charges, "velocities": velocities}
    path = tmp_path / f"data_{style}_{n}.data"
    path.write_text(text)
    return str(path), values


def _compare(path: str, *, order: bool, style: str, values: dict[str, Any]) -> None:
    """fastatoms against ASE, row for row, for one file and one order setting."""
    ours = fastatoms.read(path, format="lammps-data", order=order)
    theirs = ase_io.read(path, format="lammps-data", sort_by_id=order, atom_style=style, units="metal")

    # Numbers, positions, cell and pbc, row for row.
    assert_same_structure(ours, theirs, pos_atol=1e-6)

    # The rows are in the order the setting asks for: sorted by id, or file order.
    expected_ids = sorted(values["ids"]) if order else values["ids"]
    np.testing.assert_array_equal(np.asarray(ours.arrays["id"]), expected_ids)
    expected_xyz = np.array([values["coords"][i] for i in expected_ids])
    np.testing.assert_allclose(ours.positions, expected_xyz, atol=1e-6)

    # Velocities, in ASE units, follow their atom.
    ours_v = _to_ase_velocity(np.asarray(ours.velocities))
    np.testing.assert_allclose(ours_v, theirs.get_velocities(), atol=1e-9)
    expected_v = np.array([values["velocities"][i] for i in expected_ids])
    np.testing.assert_allclose(np.asarray(ours.velocities), expected_v, atol=1e-6)

    if style == "full":
        np.testing.assert_allclose(np.asarray(ours.charges), theirs.get_initial_charges(), atol=1e-9)
        np.testing.assert_allclose(np.asarray(ours.charges), [values["charges"][i] for i in expected_ids], atol=1e-6)


def _repro_text() -> str:
    return _data_text(["3 2 3.0 0 0", "1 1 1.0 0 0", "2 2 2.0 0 0"], 3, "atomic")


@pytest.mark.parametrize("order", [True, False])
def test_repro_rows_sorted_or_in_file_order(tmp_path: Path, order: bool) -> None:
    """The repro: rows 3, 1, 2 in the file. order=True gives x = 1, 2, 3; order=False gives 3, 1, 2."""
    require_format("lammps-data")
    path = tmp_path / "repro.data"
    path.write_text(_repro_text())
    ours = fastatoms.read(str(path), format="lammps-data", order=order)
    theirs = ase_io.read(str(path), format="lammps-data", sort_by_id=order, atom_style="atomic", units="metal")
    assert_same_structure(ours, theirs, pos_atol=1e-9)
    expected_x = [1.0, 2.0, 3.0] if order else [3.0, 1.0, 2.0]
    np.testing.assert_allclose(ours.positions[:, 0], expected_x, atol=1e-9)
    np.testing.assert_allclose(theirs.positions[:, 0], expected_x, atol=1e-9)
    expected_ids = [1, 2, 3] if order else [3, 1, 2]
    np.testing.assert_array_equal(np.asarray(ours.arrays["id"]), expected_ids)


@pytest.mark.parametrize("order", [True, False])
def test_shuffled_50_atomic_with_velocities(tmp_path: Path, order: bool) -> None:
    require_format("lammps-data")
    path, values = _fixture(tmp_path, 50, "atomic", id_multiplier=7, velocity_multiplier=11)
    _compare(path, order=order, style="atomic", values=values)


@pytest.mark.parametrize("order", [True, False])
def test_shuffled_50_full_with_velocities_and_charges(tmp_path: Path, order: bool) -> None:
    require_format("lammps-data")
    path, values = _fixture(tmp_path, 50, "full", id_multiplier=7, velocity_multiplier=13)
    _compare(path, order=order, style="full", values=values)


def test_known_difference_duplicate_ids_raise_in_fastatoms_not_ase(tmp_path: Path) -> None:
    """Known difference (deliberate): duplicate ids are an error in fastatoms, not in ASE.

    Both modes. fastatoms raises FormatError at the second occurrence of id 2 (line 19
    of this file); ASE reads all three rows. Shrunk input: rows with ids 2, 1, 2.
    The duplicate check is kept for order=False too, so the error does not depend on
    the order setting.
    """
    require_format("lammps-data")
    path = tmp_path / "dup.data"
    path.write_text(_data_text(["2 1 1.0 1.0 1.0", "1 1 2.0 2.0 2.0", "2 2 3.0 3.0 3.0"], 3, "atomic"))
    for order in (True, False):
        with pytest.raises(fastatoms.FormatError, match="line 19: duplicate atom id 2"):
            fastatoms.read(str(path), format="lammps-data", order=order)
        theirs = ase_io.read(str(path), format="lammps-data", sort_by_id=order, atom_style="atomic", units="metal")
        assert len(theirs) == 3
