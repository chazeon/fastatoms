"""Batched neighbour pairs against neighbor_list, filtered to the listed kind pairs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import fastatoms
from _util import random_positions, random_triclinic_cell, require_neighbors

pytestmark = pytest.mark.usefixtures("neighbors_available")


@pytest.fixture
def neighbors_available() -> Any:
    require_neighbors()
    if not hasattr(fastatoms, "neighbor_list_batch"):
        pytest.skip("neighbor_list_batch is not in this build")


def reference_frame(
    kinds: np.ndarray,
    cell: np.ndarray,
    positions: np.ndarray,
    pairs: list[tuple[int, int, float]],
    pbc: tuple[bool, bool, bool],
) -> dict[tuple[int, ...], float]:
    """neighbor_list filtered by the batch rules: each unordered image once."""
    cutoff: dict[tuple[int, int], float] = {}
    for a, b, c in pairs:
        key = (min(a, b), max(a, b))
        cutoff[key] = max(cutoff.get(key, 0.0), c)
    cmax = max(c for _, _, c in pairs)
    atoms = fastatoms.Atoms(numbers=[1] * len(kinds), positions=positions, cell=cell, pbc=pbc)
    i, j, S, d = fastatoms.neighbor_list("ijSd", atoms, cmax)
    out: dict[tuple[int, ...], float] = {}
    for k in range(len(i)):
        ka, kb = int(kinds[i[k]]), int(kinds[j[k]])
        cut = cutoff.get((min(ka, kb), max(ka, kb)))
        if cut is None or not d[k] < cut:
            continue
        s = tuple(int(x) for x in S[k])
        positive = next((x for x in s if x != 0), 0) > 0
        keep = (i[k] < j[k] or (i[k] == j[k] and positive)) if ka == kb else ka < kb
        if keep:
            out[(int(i[k]), int(j[k]), *s)] = float(d[k])
    return out


def batch_frame(batch: dict[str, Any], f: int) -> dict[tuple[int, ...], float]:
    lo, hi = int(batch["offsets"][f]), int(batch["offsets"][f + 1])
    return {
        (int(batch["i"][k]), int(batch["j"][k]), *(int(x) for x in batch["S"][k])): float(batch["d"][k])
        for k in range(lo, hi)
    }


@pytest.mark.parametrize("pbc", [(True, True, True), (True, True, False)])
def test_batch_matches_neighbor_list(pbc: Any) -> None:
    rng = np.random.default_rng(7)
    n, frames = 80, 3
    kinds = rng.integers(0, 3, size=n)
    cell0 = random_triclinic_cell(rng, length=(5.0, 7.0), skew=0.3)
    cells = [cell0 * s for s in (1.0, 1.02, 0.97)]
    positions = [random_positions(rng, c, n) for c in cells]
    pairs = [(0, 1, 2.6), (2, 1, 2.6), (1, 1, 3.4)]
    batch = fastatoms.neighbor_list_batch(
        kinds,
        pbc,
        np.array([[a, b] for a, b, _ in pairs]),
        np.array([c for _, _, c in pairs]),
        np.concatenate(positions),
        np.concatenate([c.reshape(9) for c in cells]),
    )
    assert len(batch["offsets"]) == frames + 1
    assert batch["rebuilds"] == frames
    for f in range(frames):
        want = reference_frame(kinds, cells[f], positions[f], pairs, pbc)
        got = batch_frame(batch, f)
        assert set(got) == set(want)
        assert all(got[key] == want[key] for key in want)


def test_skin_gives_the_same_pairs() -> None:
    rng = np.random.default_rng(8)
    n, frames = 60, 6
    kinds = rng.integers(0, 2, size=n)
    cell = random_triclinic_cell(rng, length=(6.0, 8.0), skew=0.2)
    base = random_positions(rng, cell, n)
    positions = [base + 0.1 * f * rng.standard_normal((n, 3)) for f in range(frames)]
    args = (
        kinds,
        (True, True, True),
        np.array([[0, 1]]),
        np.array([2.8]),
        np.concatenate(positions),
        np.tile(cell.reshape(9), frames),
    )
    exact = fastatoms.neighbor_list_batch(*args, skin=0.0)
    skinned = fastatoms.neighbor_list_batch(*args, skin=0.7)
    assert 1 <= skinned["rebuilds"] <= frames
    for f in range(frames):
        assert batch_frame(skinned, f) == batch_frame(exact, f)


def test_bad_shapes_raise() -> None:
    kinds = np.zeros(3, dtype=np.int32)
    with pytest.raises(ValueError):
        fastatoms.neighbor_list_batch(
            kinds, (True, True, True), np.array([[0, 0]]), np.array([2.0, 3.0]), np.zeros(9), np.eye(3).reshape(9)
        )
    with pytest.raises(ValueError):
        fastatoms.neighbor_list_batch(
            kinds, (True, True, True), np.array([[0, 0]]), np.array([2.0]), np.zeros(8), np.eye(3).reshape(9)
        )


def test_kinds_must_be_whole_numbers() -> None:
    cell = np.eye(3).reshape(9)
    positions = np.zeros(9)
    pairs = np.array([[0, 1]])
    cutoffs = np.array([2.0])
    for bad in (1.5, float("nan"), float("inf"), -1.0, 2.0**31):
        with pytest.raises(ValueError, match="whole numbers"):
            fastatoms.neighbor_list_batch(np.array([0, bad, 1]), (True, True, True), pairs, cutoffs, positions, cell)
        with pytest.raises(ValueError, match="whole numbers"):
            fastatoms.neighbor_list_batch(
                np.array([0, 1, 1]), (True, True, True), np.array([[0, bad]]), cutoffs, positions, cell
            )


def test_non_finite_input_raises() -> None:
    kinds = np.array([0, 1])
    cell = np.eye(3).reshape(9)
    with pytest.raises(ValueError, match="finite"):
        fastatoms.neighbor_list_batch(
            kinds, (True, True, True), np.array([[0, 1]]), np.array([2.0]), np.array([np.nan, 0, 0, 1, 1, 1]), cell
        )
    with pytest.raises(ValueError, match="finite"):
        fastatoms.neighbor_list_batch(
            kinds, (True, True, True), np.array([[0, 1]]), np.array([2.0]), np.zeros(6), np.full(9, np.inf)
        )
