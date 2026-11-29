// SPDX-License-Identifier: MIT
// farAtoms and farAtomsBatch: the atoms the neighbour calls refuse per atom.
import { test } from "node:test";
import assert from "node:assert/strict";
import { init, hasNeighbors, neighborList, neighborListBatch, farAtoms, farAtomsBatch, Atoms } from "../dist/index.js";

await init();

const skip = hasNeighbors() ? false : "neighbour list not compiled in";

test("farAtoms: a slab plus one atom at z = 1e100 is far, and neighborList runs on the rest", { skip }, () => {
  // Three atoms of a slab (periodic in x and y), 2 A apart along z, plus one at z = 1e100.
  const positions = [5, 5, 0, 5, 5, 2, 5, 5, 4, 5, 5, 1e100];
  const cell = [10, 0, 0, 0, 10, 0, 0, 0, 10];
  const atoms = Atoms.fromArrays({
    symbols: ["Na", "Na", "Na", "Na"],
    positions,
    cell,
    pbc: [true, true, false],
  });
  assert.deepEqual(Array.from(farAtoms(atoms, 3.0)), [3]);
  const rest = Atoms.fromArrays({
    symbols: ["Na", "Na", "Na"],
    positions: positions.slice(0, 9),
    cell,
    pbc: [true, true, false],
  });
  assert.ok(neighborList("ij", rest, 3.0).i.length > 0);
});

test("farAtomsBatch: far atoms per frame, and neighborListBatch runs on the rest", { skip }, () => {
  // Kinds 0 and 1 are listed (pair 0-1). Atom 1 is listed and far in x (f = 2e6 cells),
  // atom 2 is listed and has a NaN coordinate.
  const cell = [10, 0, 0, 0, 10, 0, 0, 0, 10];
  const kinds = [0, 1, 0, 1];
  const pairs = [{ a: 0, b: 1, cutoff: 2.0 }];
  const positions = [5, 5, 5, 2e7 + 5, 5, 5, NaN, 5, 5, 6, 6, 6];
  const { offsets, indices } = farAtomsBatch({
    kinds,
    pbc: [true, true, true],
    pairs,
    positions,
    cells: cell,
  });
  assert.deepEqual(Array.from(offsets), [0, 2]);
  assert.deepEqual(Array.from(indices), [1, 2]);

  const keep = [0, 3];
  const kept = keep.flatMap((i) => positions.slice(3 * i, 3 * i + 3));
  const batch = neighborListBatch({
    kinds: keep.map((i) => kinds[i]),
    pbc: [true, true, true],
    pairs,
    positions: kept,
    cells: cell,
  });
  assert.equal(batch.offsets.length, 2);
  assert.equal(batch.i.length, 1);
});
