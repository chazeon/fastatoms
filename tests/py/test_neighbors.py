"""Neighbour pairs against ase.neighborlist and vesin, as sets of (i, j, S, d)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

import fastatoms
from _util import (
    assert_same_pairs,
    random_positions,
    random_triclinic_cell,
    require_neighbors,
    to_ase_structure,
)

ase_nl = pytest.importorskip("ase.neighborlist")
vesin = pytest.importorskip("vesin")

pytestmark = pytest.mark.usefixtures("neighbors_available")


@pytest.fixture
def neighbors_available() -> Any:
    require_neighbors()


def check_against_references(atoms: fastatoms.Atoms, cutoff: float) -> None:
    """fastatoms must match ASE and vesin on the same structure."""
    ours = fastatoms.neighbor_list("ijSd", atoms, cutoff)
    ref = to_ase_structure(atoms)
    assert_same_pairs(ours, ase_nl.neighbor_list("ijSd", ref, cutoff))
    assert_same_pairs(ours, vesin.ase_neighbor_list("ijSd", ref, cutoff))


@pytest.mark.parametrize("seed", range(6))
def test_skewed_triclinic(seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    cell = random_triclinic_cell(rng, length=(4.0, 7.0), skew=0.9)
    atoms = fastatoms.Atoms(numbers=[6] * 40, positions=random_positions(rng, cell, 40), cell=cell, pbc=True)
    check_against_references(atoms, cutoff=3.5 + 0.2 * seed)


@pytest.mark.parametrize("seed", range(3))
def test_cutoff_larger_than_cell(seed: int) -> None:
    rng = np.random.default_rng(2000 + seed)
    # The cell is much smaller than the cutoff, so several images of each
    # neighbour appear with different shifts S.
    cell = random_triclinic_cell(rng, length=(2.0, 2.5), skew=0.5)
    atoms = fastatoms.Atoms(numbers=[1, 8, 8], positions=random_positions(rng, cell, 3), cell=cell, pbc=True)
    check_against_references(atoms, cutoff=5.5)


@pytest.mark.parametrize("pbc", [(True, False, True), (False, True, False), (True, True, False)])
def test_mixed_pbc(pbc: Any) -> None:
    rng = np.random.default_rng(3000)
    cell = random_triclinic_cell(rng, length=(4.0, 6.0), skew=0.6)
    atoms = fastatoms.Atoms(numbers=[26] * 30, positions=random_positions(rng, cell, 30), cell=cell, pbc=pbc)
    check_against_references(atoms, cutoff=4.0)


@pytest.mark.parametrize("pbc", [(True, True, False), (True, False, False)])
def test_mixed_pbc_atoms_spread_far_along_the_open_axes(pbc: Any) -> None:
    # Slab or rod with atoms in small clusters hundreds of angstrom outside the
    # cell along the open axes (a molecule that has drifted off a slab). The
    # clusters have pairs inside them and none between them.
    rng = np.random.default_rng(3100)
    cell = np.diag([8.0, 8.0, 30.0])
    bases = (-450.0, 0.0, 600.0)
    positions = np.empty((12, 3))
    for a in range(12):
        for k in range(3):
            if pbc[k]:
                positions[a, k] = rng.uniform(0.0, cell[k, k])
            else:
                positions[a, k] = bases[a % 3] + rng.uniform(0.0, 2.5)
    atoms = fastatoms.Atoms(numbers=[26] * 12, positions=positions, cell=cell, pbc=pbc)
    assert len(fastatoms.neighbor_list("ijSd", atoms, 3.0)[0]) > 0
    check_against_references(atoms, cutoff=3.0)


def _place(pbc: Any, periodic: tuple[float, float, float], open_value: float) -> list[float]:
    """Position with the periodic components of `periodic` and `open_value` on each open axis."""
    return [periodic[k] if pbc[k] else open_value for k in range(3)]


def check_open_axes_have_no_shift(atoms: fastatoms.Atoms, cutoff: float, pbc: Any) -> None:
    i, j, S, _ = fastatoms.neighbor_list("ijSd", atoms, cutoff)
    open_axes = [k for k in range(3) if not pbc[k]]
    assert np.all(S[:, open_axes] == 0)
    # The pair across the origin (or across the fake box length) is found in both directions.
    assert np.any((i == 0) & (j == 1) & np.all(S == 0, axis=1))
    assert np.any((i == 1) & (j == 0) & np.all(S == 0, axis=1))


@pytest.mark.parametrize("pbc", [(True, True, False), (True, False, False)])
def test_mixed_pbc_pair_straddling_the_origin_of_an_open_axis(pbc: Any) -> None:
    # A close pair across the origin of the open axes (open coordinates -0.5
    # and +0.5), with pairs 1000 A out on each side of it.
    cell = np.diag([10.0, 10.0, 30.0])
    positions = np.array(
        [
            _place(pbc, (2.0, 3.0, 0.0), -0.5),
            _place(pbc, (2.3, 3.4, 0.0), 0.5),
            _place(pbc, (7.0, 6.0, 0.0), 999.5),
            _place(pbc, (7.4, 6.2, 0.0), 1000.5),
            _place(pbc, (4.0, 1.0, 0.0), -1000.5),
            _place(pbc, (4.2, 1.3, 0.0), -999.5),
        ]
    )
    atoms = fastatoms.Atoms(numbers=[26] * 6, positions=positions, cell=cell, pbc=pbc)
    check_against_references(atoms, cutoff=2.0)
    check_open_axes_have_no_shift(atoms, 2.0, pbc)


@pytest.mark.parametrize("pbc", [(True, True, False), (True, False, False)])
@pytest.mark.parametrize("delta", [0.2, 0.5, 0.8])
def test_mixed_pbc_pair_straddling_the_fake_box_length(pbc: Any, delta: float) -> None:
    # vesin's box along an open axis has length L = (extent) + 2 * cutoff. L is
    # not known exactly from outside, so the pair is put at a few offsets from
    # it: L - delta and L + 1 - delta, 1 A apart. Both stay inside the extent,
    # so L is the same with or without the pair.
    cutoff = 2.0
    cell = np.diag([10.0, 10.0, 30.0])
    length = (1000.5 - 10.0) + 2.0 * cutoff
    positions = np.array(
        [
            _place(pbc, (1.0, 2.0, 0.0), 10.0),
            _place(pbc, (1.5, 2.2, 0.0), 10.5),
            _place(pbc, (5.0, 5.0, 0.0), 1000.0),
            _place(pbc, (5.5, 5.0, 0.0), 1000.5),
            _place(pbc, (3.0, 6.0, 0.0), length - delta),
            _place(pbc, (3.4, 6.1, 0.0), length + 1.0 - delta),
        ]
    )
    atoms = fastatoms.Atoms(numbers=[26] * 6, positions=positions, cell=cell, pbc=pbc)
    check_against_references(atoms, cutoff=cutoff)
    i, j, S, _ = fastatoms.neighbor_list("ijSd", atoms, cutoff)
    assert np.any((i == 4) & (j == 5) & np.all(S == 0, axis=1))
    open_axes = [k for k in range(3) if not pbc[k]]
    assert np.all(S[:, open_axes] == 0)


def test_molecule_no_pbc_zero_cell() -> None:
    rng = np.random.default_rng(4000)
    positions = rng.uniform(-3.0, 3.0, size=(20, 3))
    atoms = fastatoms.Atoms(numbers=[6, 1] * 10, positions=positions)
    assert not atoms.pbc.any()
    assert np.all(np.asarray(atoms.cell) == 0.0)
    check_against_references(atoms, cutoff=2.5)


def test_self_images_are_returned_only_with_shift() -> None:
    # One atom in a 2 A cubic cell, cutoff 2.5: the only pairs are its six
    # nearest images (i == j, S != 0). The zero-shift self pair is excluded.
    atoms = fastatoms.Atoms(numbers=[1], positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 2.0, pbc=True)
    i, j, S, d = fastatoms.neighbor_list("ijSd", atoms, 2.5)
    assert len(i) == 6
    assert np.all(i == 0) and np.all(j == 0)
    assert np.all(np.abs(S).sum(axis=1) == 1)
    np.testing.assert_allclose(d, 2.0)


def test_far_coordinate_raises_value_error_quickly() -> None:
    # An atom 1e100 A along a free axis is refused by neighbor_pairs before
    # vesin sizes anything from it (the unpatched grid needed ~1e68 bins).
    atoms = fastatoms.Atoms(
        numbers=[1, 1],
        positions=[[5.0, 5.0, 0.0], [5.0, 5.0, 1e100]],
        cell=np.eye(3) * 10.0,
        pbc=(True, True, False),
    )
    start = time.perf_counter()
    with pytest.raises(ValueError):
        fastatoms.neighbor_list("ijSd", atoms, 5.0)
    assert time.perf_counter() - start < 1.0


def test_predicted_output_over_cap_raises_value_error_quickly() -> None:
    # 20000 atoms in a 10 A cube, cutoff 5: about 2.1e8 pairs, over the 5e7 cap.
    # The check runs before any search.
    rng = np.random.default_rng(20261130)
    positions = rng.uniform(0.0, 10.0, size=(20000, 3))
    atoms = fastatoms.Atoms(
        numbers=[6] * 20000,
        positions=positions,
        cell=np.eye(3) * 10.0,
        pbc=True,
    )
    start = time.perf_counter()
    with pytest.raises(ValueError, match="pairs"):
        fastatoms.neighbor_list("ijSd", atoms, 5.0)
    assert time.perf_counter() - start < 2.0


def test_far_atoms_slab_with_one_atom_at_1e100() -> None:
    # far_atoms names the atom at z = 1e100, and neighbor_list runs on the rest.
    positions = np.array([[5.0, 5.0, 0.0], [5.0, 5.0, 2.0], [5.0, 5.0, 4.0], [5.0, 5.0, 1e100]])
    atoms = fastatoms.Atoms(
        numbers=[11, 11, 11, 11],
        positions=positions,
        cell=np.eye(3) * 10.0,
        pbc=(True, True, False),
    )
    far = fastatoms.far_atoms(atoms, 3.0)
    assert far.tolist() == [3]
    assert far.dtype == np.int32
    rest = fastatoms.Atoms(
        numbers=[11, 11, 11],
        positions=positions[:3],
        cell=np.eye(3) * 10.0,
        pbc=(True, True, False),
    )
    i, j = fastatoms.neighbor_list("ij", rest, 3.0)
    assert len(i) > 0


def test_far_atoms_batch_reports_the_per_frame_refusals() -> None:
    # Kinds 0 and 1 are listed; atom 1 is listed and far in x (2e6 cells), atom 2 has a NaN.
    kinds = np.array([0, 1, 0, 1], dtype=np.int64)
    pairs = np.array([[0, 1]], dtype=np.int64)
    cutoffs = np.array([2.0])
    positions = np.array([5, 5, 5, 2e7 + 5, 5, 5, np.nan, 5, 5, 6, 6, 6], dtype=float)
    cells = np.eye(3).ravel() * 10.0
    out = fastatoms.far_atoms_batch(kinds, (True, True, True), pairs, cutoffs, positions, cells)
    assert out["offsets"].tolist() == [0, 2]
    assert out["indices"].tolist() == [1, 2]


def test_tuple_order_follows_request() -> None:
    rng = np.random.default_rng(5000)
    cell = random_triclinic_cell(rng)
    atoms = fastatoms.Atoms(numbers=[6] * 10, positions=random_positions(rng, cell, 10), cell=cell, pbc=True)
    out = fastatoms.neighbor_list("dijS", atoms, 3.0)
    assert len(out) == 4
    i, j, S, d = fastatoms.neighbor_list("ijSd", atoms, 3.0)
    np.testing.assert_array_equal(out[0], d)
    np.testing.assert_array_equal(out[1], i)
    np.testing.assert_array_equal(out[2], j)
    np.testing.assert_array_equal(out[3], S)


def test_random_box_2000_atoms_timing() -> None:
    rng = np.random.default_rng(6000)
    n = 2000
    box = 40.0
    cell = np.eye(3) * box
    atoms = fastatoms.Atoms(numbers=[14] * n, positions=rng.uniform(0.0, box, size=(n, 3)), cell=cell, pbc=True)
    cutoff = 3.0

    start = time.perf_counter()
    ours = fastatoms.neighbor_list("ijSd", atoms, cutoff)
    t_fast = time.perf_counter() - start

    ref = to_ase_structure(atoms)
    start = time.perf_counter()
    expected = ase_nl.neighbor_list("ijSd", ref, cutoff)
    t_ase = time.perf_counter() - start

    start = time.perf_counter()
    vesin_out = vesin.ase_neighbor_list("ijSd", ref, cutoff)
    t_vesin = time.perf_counter() - start

    print(
        f"\n2000-atom box: {len(ours[0])} pairs | fastatoms {t_fast * 1e3:.1f} ms, "
        f"ase {t_ase * 1e3:.1f} ms, vesin {t_vesin * 1e3:.1f} ms"
    )
    assert_same_pairs(ours, expected)
    assert_same_pairs(ours, vesin_out)
