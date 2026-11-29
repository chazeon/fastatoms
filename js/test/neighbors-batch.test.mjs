// SPDX-License-Identifier: MIT
// neighborListBatch against neighborList, filtered to the listed kind pairs
// and cutoffs, frame by frame; then the edge cases of the batch.
import { test } from "node:test";
import assert from "node:assert/strict";
import { init, hasNeighbors, neighborList, neighborListBatch, Atoms } from "../dist/index.js";

await init();

const skip = hasNeighbors() ? false : "neighbour list not compiled in";

/** Small seeded PRNG (mulberry32), so the random structures are reproducible. */
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Lower-triangular cell with positive diagonal (skew 0 is orthorhombic). */
function randomCell(rand, size, skew) {
  const len = () => size * (0.85 + 0.3 * rand());
  const sh = () => (2 * rand() - 1) * skew;
  const a = len(),
    b = len(),
    c = len();
  return [a, 0, 0, sh() * b, b, 0, sh() * c, sh() * c, c];
}

/** Positions in and a little outside the cell, so that wrapping is exercised. */
function randomFrac(rand, n) {
  const out = [];
  for (let a = 0; a < n * 3; a++) out.push(-0.2 + 1.4 * rand());
  return out;
}

function toCart(cell, frac) {
  const out = new Float64Array(frac.length);
  for (let a = 0; a < frac.length; a += 3) {
    for (let k = 0; k < 3; k++) {
      out[a + k] = frac[a] * cell[k] + frac[a + 1] * cell[3 + k] + frac[a + 2] * cell[6 + k];
    }
  }
  return out;
}

/** Full neighbourList result filtered by the batch rules (see neighborListBatch docs). */
function reference(kinds, cell, positions, pairs, pbc) {
  const cutoff = new Map();
  let cmax = 0;
  for (const p of pairs) {
    const key = `${Math.min(p.a, p.b)},${Math.max(p.a, p.b)}`;
    cutoff.set(key, Math.max(cutoff.get(key) ?? 0, p.cutoff));
    cmax = Math.max(cmax, p.cutoff);
  }
  const atoms = Atoms.fromArrays({
    numbers: kinds.map(() => 1),
    positions,
    cell,
    pbc,
  });
  const { i, j, S, d } = neighborList("ijSd", atoms, cmax);
  atoms.dispose();
  const out = new Map();
  for (let k = 0; k < i.length; k++) {
    const ka = kinds[i[k]],
      kb = kinds[j[k]];
    const c = cutoff.get(`${Math.min(ka, kb)},${Math.max(ka, kb)}`);
    if (c === undefined || !(d[k] < c)) continue;
    const s = [S[3 * k], S[3 * k + 1], S[3 * k + 2]];
    const positive = s.find((x) => x !== 0) > 0;
    const keep = ka === kb ? i[k] < j[k] || (i[k] === j[k] && positive) : ka < kb;
    if (keep) out.set(`${i[k]},${j[k]},${s}`, d[k]);
  }
  return out;
}

function batchFrame(batch, f) {
  const out = new Map();
  for (let k = batch.offsets[f]; k < batch.offsets[f + 1]; k++) {
    out.set(`${batch.i[k]},${batch.j[k]},${batch.S[3 * k]},${batch.S[3 * k + 1]},${batch.S[3 * k + 2]}`, batch.d[k]);
  }
  return out;
}

/**
 * Random frames. Each frame rescales the cell (NPT-like, by up to `strain`) and
 * moves each atom by up to `step` in fractional units. With `crossings`, about
 * one atom in ten is moved by a lattice vector in every later frame: a wrapped
 * MD code does that when an atom crosses a periodic face.
 */
function randomBatch(seed, n, frames, size, skew, nKinds, { strain = 0.06, step = 0.3, crossings = false } = {}) {
  const rand = rng(seed);
  const kinds = Array.from({ length: n }, () => Math.floor(rand() * nKinds));
  let cell = randomCell(rand, size, skew);
  let frac = randomFrac(rand, n);
  const cells = [];
  const positions = [];
  for (let f = 0; f < frames; f++) {
    if (f > 0) {
      const s = 1 - strain + 2 * strain * rand();
      cell = cell.map((x) => x * s);
      frac = frac.map((x) => x + step * (rand() - 0.5));
    }
    const frameFrac = frac.slice();
    if (crossings && f > 0) {
      for (let a = 0; a < n; a++) {
        if (rand() > 0.1) continue;
        const k = Math.floor(rand() * 3);
        frameFrac[3 * a + k] += rand() < 0.5 ? -1 : 1;
      }
    }
    cells.push(...cell);
    positions.push(...toCart(cell, frameFrac));
  }
  return { kinds, cells, positions };
}

/** Checks that a skinned batch matches the skin-0 batch frame by frame, exactly. */
function checkSkin(seed, n, pbc, size, skew, pairs, frames, skin, options) {
  const b = randomBatch(seed, n, frames, size, skew, 3, options);
  const input = { kinds: b.kinds, pbc, pairs, positions: b.positions, cells: b.cells };
  const exact = neighborListBatch({ ...input, skin: 0 });
  const skinned = neighborListBatch({ ...input, skin });
  assert.equal(exact.rebuilds, frames);
  assert.ok(skinned.rebuilds >= 1 && skinned.rebuilds <= frames, `rebuilds ${skinned.rebuilds}`);
  for (let f = 0; f < frames; f++) {
    const want = batchFrame(exact, f);
    const got = batchFrame(skinned, f);
    assert.equal(got.size, want.size, `frame ${f}: pair count`);
    for (const [key, dist] of want) {
      assert.equal(got.get(key), dist, `frame ${f}: ${key}`);
    }
  }
  return skinned.rebuilds;
}

function checkParity(seed, n, pbc, size, skew, pairs, frames) {
  const b = randomBatch(seed, n, frames, size, skew, 3);
  const batch = neighborListBatch({ kinds: b.kinds, pbc, pairs, positions: b.positions, cells: b.cells });
  assert.equal(batch.offsets.length, frames + 1);
  let total = 0;
  for (let f = 0; f < frames; f++) {
    const cell = b.cells.slice(9 * f, 9 * f + 9);
    const pos = Array.from(b.positions.slice(3 * n * f, 3 * n * (f + 1)));
    const expect = reference(b.kinds, cell, pos, pairs, pbc);
    const got = batchFrame(batch, f);
    total += expect.size;
    assert.equal(got.size, expect.size, `frame ${f}: pair count`);
    for (const [key, dist] of expect) {
      assert.ok(got.has(key), `frame ${f}: missing ${key}`);
      assert.equal(got.get(key), dist, `frame ${f}: distance of ${key}`);
    }
  }
  assert.ok(total > 0, "the parity check compared some pairs");
}

test("batch matches neighborList on an orthorhombic cell with images", { skip }, () => {
  checkParity(
    1,
    60,
    [true, true, true],
    5.0,
    0,
    [
      { a: 0, b: 1, cutoff: 2.6 },
      { a: 1, b: 2, cutoff: 3.1 },
      { a: 2, b: 2, cutoff: 2.9 },
    ],
    3,
  );
});

test("batch matches neighborList on a triclinic cell, cutoff above half the cell", { skip }, () => {
  checkParity(
    2,
    150,
    [true, true, true],
    8.0,
    0.35,
    [
      { a: 0, b: 1, cutoff: 2.64 },
      { a: 2, b: 1, cutoff: 2.64 },
      { a: 0, b: 0, cutoff: 4.5 },
    ],
    4,
  );
});

test("batch matches neighborList with mixed periodicity", { skip }, () => {
  checkParity(
    3,
    100,
    [true, true, false],
    7.0,
    0.3,
    [
      { a: 0, b: 1, cutoff: 2.8 },
      { a: 1, b: 2, cutoff: 3.3 },
    ],
    3,
  );
  checkParity(4, 80, [false, false, false], 7.0, 0.3, [{ a: 0, b: 1, cutoff: 2.8 }], 2);
});

test("a skin gives the skin-0 pairs exactly, across rebuilds, on a random walk", { skip }, () => {
  for (const skin of [0.5, 1.0, 1.5]) {
    checkSkin(
      31,
      150,
      [true, true, true],
      8.0,
      0.3,
      [
        { a: 0, b: 1, cutoff: 2.64 },
        { a: 2, b: 1, cutoff: 2.64 },
        { a: 0, b: 0, cutoff: 4.5 },
      ],
      8,
      skin,
      { step: 0.02 },
    );
  }
});

test("a skin follows an NPT cell change with no atomic motion", { skip }, () => {
  // Atoms only follow the cell, up to 20 % a frame, so the strain alone must trigger rebuilds.
  const rebuilds = checkSkin(
    32,
    100,
    [true, true, true],
    6.0,
    0.2,
    [
      { a: 0, b: 1, cutoff: 2.6 },
      { a: 1, b: 2, cutoff: 2.9 },
    ],
    10,
    0.5,
    { strain: 0.2, step: 0 },
  );
  assert.ok(rebuilds >= 2, `rebuilds ${rebuilds}`);
});

test("a skin handles atoms crossing periodic faces and mixed periodicity", { skip }, () => {
  checkSkin(
    33,
    120,
    [true, true, true],
    6.0,
    0.2,
    [
      { a: 0, b: 1, cutoff: 2.6 },
      { a: 1, b: 2, cutoff: 2.9 },
    ],
    10,
    1.0,
    { step: 0.2, crossings: true },
  );
  checkSkin(
    34,
    100,
    [true, true, false],
    6.0,
    0.2,
    [
      { a: 0, b: 1, cutoff: 2.6 },
      { a: 0, b: 2, cutoff: 3.0 },
    ],
    8,
    0.5,
    { step: 0.2, crossings: true },
  );
});

test("a negative skin is a JS Error", { skip }, () => {
  const b = randomBatch(35, 20, 1, 6.0, 0.2, 3);
  assert.throws(
    () =>
      neighborListBatch({
        kinds: b.kinds,
        pbc: [true, true, true],
        pairs: [{ a: 0, b: 1, cutoff: 2 }],
        positions: b.positions,
        cells: b.cells,
        skin: -1,
      }),
    (e) => e instanceof Error,
  );
});

test("an empty batch gives offsets [0] and no pairs", { skip }, () => {
  const out = neighborListBatch({
    kinds: [0, 1],
    pbc: [true, true, true],
    pairs: [{ a: 0, b: 1, cutoff: 3 }],
    positions: [],
    cells: [],
  });
  assert.deepEqual(Array.from(out.offsets), [0]);
  assert.equal(out.i.length, 0);
  assert.ok(out.d instanceof Float64Array && out.S instanceof Int32Array && out.offsets instanceof Uint32Array);
});

test("a pair listed in both orders merges to the larger cutoff", { skip }, () => {
  const b = randomBatch(5, 80, 2, 6.0, 0.2, 2);
  const pbc = [true, true, true];
  const both = neighborListBatch({
    kinds: b.kinds,
    pbc,
    pairs: [
      { a: 0, b: 1, cutoff: 2.2 },
      { a: 1, b: 0, cutoff: 3.0 },
    ],
    positions: b.positions,
    cells: b.cells,
  });
  const single = neighborListBatch({
    kinds: b.kinds,
    pbc,
    pairs: [{ a: 0, b: 1, cutoff: 3.0 }],
    positions: b.positions,
    cells: b.cells,
  });
  assert.equal(both.i.length, single.i.length);
  for (let f = 0; f < 2; f++) {
    const x = batchFrame(both, f),
      y = batchFrame(single, f);
    assert.equal(x.size, y.size);
    for (const [key, dist] of y) assert.equal(x.get(key), dist);
  }
});

test("a kind with no atoms gives no pairs", { skip }, () => {
  const b = randomBatch(6, 50, 2, 6.0, 0.2, 2);
  const out = neighborListBatch({
    kinds: b.kinds,
    pbc: [true, true, true],
    pairs: [
      { a: 0, b: 7, cutoff: 4 },
      { a: 7, b: 7, cutoff: 4 },
    ],
    positions: b.positions,
    cells: b.cells,
  });
  assert.equal(out.i.length, 0);
  assert.equal(out.offsets.length, 3);
});

test("bad input throws a JS Error naming the problem", { skip }, () => {
  const kinds = [0, 1];
  const positions = new Float64Array(6);
  const cells = [4, 0, 0, 0, 4, 0, 0, 0, 4];
  assert.throws(
    () => neighborListBatch({ kinds, pbc: [true, true, true], pairs: [{ a: 0, b: 1, cutoff: -1 }], positions, cells }),
    (e) => e instanceof Error,
  );
  assert.throws(
    () =>
      neighborListBatch({
        kinds,
        pbc: [true, true, true],
        pairs: [{ a: 0, b: 1, cutoff: 2 }],
        positions: new Float64Array(5),
        cells,
      }),
    /positions must hold/,
  );
  assert.throws(
    () => neighborListBatch({ kinds, pbc: [true, true, true], pairs: [{ a: -1, b: 1, cutoff: 2 }], positions, cells }),
    /whole numbers/,
  );
});

test("kinds and pair kinds must be whole numbers in int32 range", { skip }, () => {
  const b = randomBatch(36, 6, 1, 6.0, 0.2, 2);
  const base = { pbc: [true, true, true], pairs: [{ a: 0, b: 1, cutoff: 2 }], positions: b.positions, cells: b.cells };
  for (const bad of [1.5, NaN, Infinity, -1, 2 ** 31]) {
    assert.throws(
      () => neighborListBatch({ ...base, kinds: [0, bad, 1, 0, 1, 0] }),
      /whole numbers in \[0, 2\*\*31 - 1\]/,
    );
    assert.throws(
      () => neighborListBatch({ ...base, kinds: b.kinds, pairs: [{ a: bad, b: 1, cutoff: 2 }] }),
      /whole numbers/,
    );
  }
});

test("non-finite positions, a huge cutoff and a huge coordinate are JS Errors", { skip }, () => {
  const b = randomBatch(37, 6, 1, 6.0, 0.2, 2);
  const input = {
    kinds: b.kinds,
    pbc: [true, true, true],
    pairs: [{ a: 0, b: 1, cutoff: 2 }],
    positions: b.positions,
    cells: b.cells,
  };
  const nan = Float64Array.from(b.positions);
  nan[0] = NaN;
  assert.throws(() => neighborListBatch({ ...input, positions: nan }), /must be finite/);
  const far = Float64Array.from(b.positions);
  far[1] = 1e300;
  assert.throws(() => neighborListBatch({ ...input, positions: far }), /1e6 cells/);
  // The per-frame output cap is checked before the search, so it can refuse this frame first.
  assert.throws(() => neighborListBatch({ ...input, pairs: [{ a: 0, b: 1, cutoff: 1e4 }] }), /8 cell widths|5e\+07/);
});
