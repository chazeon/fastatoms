// SPDX-License-Identifier: MIT
/**
 * fastatoms: structure IO, symmetry and neighbour lists, compiled to WebAssembly.
 *
 *   import { init, read, neighborList, io, symmetry } from "fastatoms";
 *   await init();
 *   const atoms = read(poscarText, { filename: "POSCAR" });
 *   const nl = neighborList("ijd", atoms, 3.0);
 *   const frames = io.read(trajectory, { filename: "traj.xyz", index: ":" });
 *
 * `init()` must resolve before any other call. Everything else is synchronous,
 * except `io.read` on a Blob or File, which returns a Promise.
 */

import { Atoms } from "./atoms.js";
import * as io from "./io.js";
import { init, native, requireModule } from "./module.js";
import type { EmscriptenFactory, NeighborKey } from "./raw.js";

export { init, Atoms, io };
export type { EmscriptenFactory };
export * as symmetry from "./symmetry.js";
export { FrameError, frameText, Scanner, sniff } from "./scan.js";
export type { ByteRange, FrameRef, Layout, ScanEnd, ScanOptions } from "./scan.js";
export type { ArrayInfo, ArrayKind, FromArraysOptions, Vec3 } from "./atoms.js";
export type { IndexResult, IOInput, IOOptions, TextInput, WriteOptions as IOWriteOptions } from "./io.js";

/** Options that are not forwarded to the format reader. */
export interface ReadOptions {
  /** Format name ("vasp", "xyz", "extxyz", "cif", "lammps-data", "lammps-dump"). */
  format?: string;
  /** File name, used to guess the format when `format` is omitted. */
  filename?: string;
  /** Frame to return (`read` only). Default -1: the last frame, like ASE. */
  index?: number;
  /** Format-specific options, e.g. `{ species: ["Fe", "O"] }` for VASP 4. */
  [option: string]: unknown;
}

export interface WriteOptions {
  /** Output format. Required. */
  format: string;
  /** Format-specific options, e.g. `{ labels: false }` for POSCAR. */
  [option: string]: unknown;
}

export interface NeighborOptions {
  /** Both (i, j, S) and (j, i, -S). Default true, as in ASE's full lists. */
  full?: boolean;
}

export interface NeighborArrays {
  /** Central atom index. */
  i: Int32Array;
  /** Neighbour atom index. */
  j: Int32Array;
  /** Cell offsets, 3 per pair. */
  S: Int32Array;
  /** Distances. */
  d: Float64Array;
  /** Vectors r[j] - r[i] + S @ cell, 3 per pair. */
  D: Float64Array;
}

type CharsOf<Q extends string> = Q extends `${infer C}${infer R}` ? C | CharsOf<R> : never;

/** The arrays named in a quantities string: `NeighborResult<"ijd">` has i, j and d. */
export type NeighborResult<Q extends string> = {
  [K in NeighborKey as K extends CharsOf<Q> ? K : never]: NeighborArrays[K];
};

/**
 * One kind pair of `neighborListBatch`, searched up to `cutoff` (Angstrom).
 * `a` and `b` are kinds (whole numbers in [0, 2**31 - 1]); they may be equal.
 * The pair is normalised so that `i` in the result is the atom of the smaller
 * kind: `{ a: 2, b: 1 }` gives `i` of kind 1 and `j` of kind 2.
 */
export interface KindPairCutoff {
  a: number;
  b: number;
  cutoff: number;
}

/** A whole number in [0, 2**31 - 1], as a kind must be. */
function wholeKind(value: unknown, what: string, caller = "neighborListBatch"): number {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value > 2147483647) {
    throw new Error(`${caller}: ${what} must be whole numbers in [0, 2**31 - 1], got ${String(value)}`);
  }
  return value;
}

export interface NeighborBatchInput {
  /** Kind of each atom (N values, whole numbers in [0, 2**31 - 1]), fixed across the batch. */
  kinds: ArrayLike<number>;
  /** Periodic flags along the three cell vectors. */
  pbc: ArrayLike<boolean>;
  /**
   * Kind pairs to search, each with its own cutoff. Kinds not listed are never
   * searched. The cell list keeps one bin table per listed kind, so list only
   * the kinds the pairs need.
   */
  pairs: readonly KindPairCutoff[];
  /** Cartesian positions of every frame, frame-major: F * N * 3 values. */
  positions: ArrayLike<number>;
  /** Cell of every frame, row-major, rows are lattice vectors: F * 9 values. */
  cells: ArrayLike<number>;
  /**
   * Verlet skin (Angstrom, default 0). With a skin the search runs at cutoff +
   * skin and later frames re-measure its pairs, until an atom has moved far
   * enough (or the cell has strained enough) for the list to be unsafe. The
   * pairs are the same as with skin 0.
   */
  skin?: number;
}

/**
 * The pairs of a batch. Frame f holds entries `offsets[f]` to `offsets[f + 1]`
 * (offsets has F + 1 values). Each unordered pair of atoms appears once: for a
 * kind pair (a, b) with a < b, `i` has kind a and `j` has kind b; for a == b,
 * `i <= j`, and a self image (i, i, S) is kept only when S is positive in the
 * lexicographic order. Order within a frame is unspecified.
 */
export interface NeighborBatchResult {
  offsets: Uint32Array;
  i: Int32Array;
  j: Int32Array;
  /** Cell shifts, 3 per pair. */
  S: Int32Array;
  /** Distances, the same as `neighborList` gives for the pair. */
  d: Float64Array;
  /** Full searches run: every frame with skin 0, else the first frame and each rebuild. */
  rebuilds: number;
}

/**
 * Neighbour pairs of many frames at once, for a few kind pairs with their own
 * cutoffs (the C++ `neighbor_pairs_batch`). Atoms keep their kinds across the
 * trajectory, and each frame has its own positions and cell, so the call takes
 * flat arrays and returns flat arrays: no `Atoms` per frame and one set of
 * arrays per batch. The distances and the set of pairs match `neighborList`
 * filtered to the listed kind pairs and cutoffs, frame by frame.
 *
 * @example
 *   const batch = neighborListBatch({
 *     kinds, pbc: [true, true, true],
 *     pairs: [{ a: 0, b: 1, cutoff: 2.64 }, { a: 2, b: 1, cutoff: 2.64 }],
 *     positions, cells,
 *   });
 *   const first = batch.offsets[0], last = batch.offsets[1];  // frame 0
 */
export function neighborListBatch(input: NeighborBatchInput): NeighborBatchResult {
  const module = requireModule();
  if (typeof module.neighborListBatch !== "function") {
    throw new Error("neighborListBatch is not compiled into this build (FASTATOMS_WITH_NEIGHBORS=OFF)");
  }
  const n = input.kinds.length;
  const frames = input.cells.length / 9;
  if (!Number.isInteger(frames)) {
    throw new Error("neighborListBatch: cells must hold 9 values per frame");
  }
  if (input.positions.length !== frames * n * 3) {
    throw new Error(
      `neighborListBatch: positions must hold ${frames} frames of ${n} atoms * 3 values, got ${input.positions.length}`,
    );
  }
  const kinds = Int32Array.from(Array.from(input.kinds, (k) => wholeKind(k, "kinds")));
  const pairKinds = new Int32Array(2 * input.pairs.length);
  const cutoffs = new Float64Array(input.pairs.length);
  input.pairs.forEach((pair, p) => {
    pairKinds[2 * p] = wholeKind(pair.a, "pair kinds");
    pairKinds[2 * p + 1] = wholeKind(pair.b, "pair kinds");
    cutoffs[p] = pair.cutoff;
  });
  const positions = input.positions instanceof Float64Array ? input.positions : Float64Array.from(input.positions);
  const cells = input.cells instanceof Float64Array ? input.cells : Float64Array.from(input.cells);
  const pbc = Array.from(input.pbc, (flag) => Boolean(flag));
  const skin = input.skin ?? 0;
  return native(() =>
    module.neighborListBatch?.(kinds, pbc, pairKinds, cutoffs, positions, cells, frames, skin),
  ) as NeighborBatchResult;
}

/** The input of `farAtomsBatch`: the `neighborListBatch` input without the skin. */
export type FarAtomsBatchInput = Omit<NeighborBatchInput, "skin">;

/**
 * The atoms `neighborListBatch` refuses per atom, frame by frame (the C++
 * `far_atoms_batch`). Frame f owns `indices[offsets[f]]` to
 * `indices[offsets[f + 1]]`; indices are sorted within a frame. An atom is far
 * when it has a non-finite coordinate, or when its kind is listed in `pairs` and
 * its fractional coordinate is beyond 1e6 cells. Removing those atoms from a
 * frame leaves that frame without a per-atom refusal. Whole-frame refusals (a
 * singular cell, a cutoff over 8 cell widths, predicted output over 5e7 pairs)
 * still throw from `neighborListBatch`.
 */
export interface FarAtomsBatchResult {
  offsets: Uint32Array;
  indices: Int32Array;
}

/**
 * The atoms `neighborList` refuses per atom (the C++ `far_atoms`), sorted: a
 * non-finite coordinate, a rounding error at or above 1e-3 of the cutoff, a
 * fractional coordinate beyond 1e6 cells (periodic) or 2^28 (free), or an atom
 * outside the best window of 1e6 cutoffs along a free axis. Removing them makes
 * `neighborList` accept the rest. Whole-input limits (a cutoff over 16 cell
 * heights, predicted output over 5e7 pairs, a non-finite or singular cell) still
 * throw from `neighborList`.
 *
 * @example
 *   const bad = farAtoms(atoms, 3.0);
 */
export function farAtoms(atoms: Atoms, cutoff: number): Int32Array {
  const module = requireModule();
  if (typeof module.farAtoms !== "function") {
    throw new Error("farAtoms is not compiled into this build (FASTATOMS_WITH_NEIGHBORS=OFF)");
  }
  const handle = atoms.rawHandle();
  return native(() => module.farAtoms?.(handle, cutoff)) as Int32Array;
}

/**
 * The per-frame far atoms of a batch: the C++ `far_atoms_batch`, with the same
 * input as `neighborListBatch` (the listed kinds come from `pairs`). See
 * `FarAtomsBatchResult`.
 */
export function farAtomsBatch(input: FarAtomsBatchInput): FarAtomsBatchResult {
  const module = requireModule();
  if (typeof module.farAtomsBatch !== "function") {
    throw new Error("farAtomsBatch is not compiled into this build (FASTATOMS_WITH_NEIGHBORS=OFF)");
  }
  const n = input.kinds.length;
  const frames = input.cells.length / 9;
  if (!Number.isInteger(frames)) {
    throw new Error("farAtomsBatch: cells must hold 9 values per frame");
  }
  if (input.positions.length !== frames * n * 3) {
    throw new Error(
      `farAtomsBatch: positions must hold ${frames} frames of ${n} atoms * 3 values, got ${input.positions.length}`,
    );
  }
  const kinds = Int32Array.from(Array.from(input.kinds, (k) => wholeKind(k, "kinds", "farAtomsBatch")));
  const pairKinds = new Int32Array(2 * input.pairs.length);
  const cutoffs = new Float64Array(input.pairs.length);
  input.pairs.forEach((pair, p) => {
    pairKinds[2 * p] = wholeKind(pair.a, "pair kinds", "farAtomsBatch");
    pairKinds[2 * p + 1] = wholeKind(pair.b, "pair kinds", "farAtomsBatch");
    cutoffs[p] = pair.cutoff;
  });
  const positions = input.positions instanceof Float64Array ? input.positions : Float64Array.from(input.positions);
  const cells = input.cells instanceof Float64Array ? input.cells : Float64Array.from(input.cells);
  const pbc = Array.from(input.pbc, (flag) => Boolean(flag));
  return native(() =>
    module.farAtomsBatch?.(kinds, pbc, pairKinds, cutoffs, positions, cells, frames),
  ) as FarAtomsBatchResult;
}

const KNOWN_QUANTITIES = new Set<string>(["i", "j", "S", "d", "D"]);

/** Formats compiled into the loaded module, e.g. ["vasp", "xyz", "extxyz"]. */
export function formats(): string[] {
  return requireModule().availableFormats();
}

/** Whether `format` can be written. */
export function canWrite(format: string): boolean {
  return requireModule().canWrite(format);
}

/** Whether the neighbour-list function is compiled into the module. */
export function hasNeighbors(): boolean {
  return typeof requireModule().neighborList === "function";
}

/** Options of `readAll`: `read` without the frame index. */
export interface ReadAllOptions {
  format?: string;
  filename?: string;
  [option: string]: unknown;
}

/**
 * The frame at `index` (default -1, the last frame, as in ASE). The format is
 * taken from `format`, else guessed from `filename`, else from the text.
 * Same as `io.read` for text input. `text` may also be UTF-8 bytes (a
 * Uint8Array or ArrayBuffer): they are copied once into the wasm heap and
 * parsed there, with no JS string made; a leading BOM is skipped.
 */
export function read(text: io.TextInput, options: ReadOptions = {}): Atoms {
  return io.read(text, options) as Atoms;
}

/** Every frame in `text` (a string or UTF-8 bytes), in file order. Same rules as `read`. */
export function readAll(text: io.TextInput, options: ReadAllOptions = {}): Atoms[] {
  return io.read(text, { ...options, index: ":" }) as Atoms[];
}

/** Serialise `atoms` in `options.format`. Returns the file contents. Same as `io.write`. */
export function write(atoms: Atoms, options: WriteOptions): string {
  return io.write(atoms, options);
}

/**
 * Neighbour pairs with ASE semantics (see the C++ header): sorted by (i, j, S),
 * no self pair at S = 0, periodic images included.
 *
 * `quantities` picks the arrays to return, letters from "ijSdD"; the result
 * holds only those keys.
 *
 * @example
 *   const { i, j, d } = neighborList("ijd", atoms, 3.0);
 */
export function neighborList<Q extends string>(
  quantities: Q,
  atoms: Atoms,
  cutoff: number,
  options: NeighborOptions = {},
): NeighborResult<Q> {
  const module = requireModule();
  if (typeof module.neighborList !== "function") {
    throw new Error("neighborList is not compiled into this build (FASTATOMS_WITH_NEIGHBORS=OFF)");
  }
  if (quantities.length === 0) {
    throw new Error("neighborList: give at least one quantity from i, j, S, d, D");
  }
  for (const letter of quantities) {
    if (!KNOWN_QUANTITIES.has(letter)) {
      throw new Error(`neighborList: unknown quantity '${letter}' (use letters from i, j, S, d, D)`);
    }
  }
  const handle = atoms.rawHandle();
  const full = options.full ?? true;
  return native(() => module.neighborList?.(handle, cutoff, full, quantities)) as NeighborResult<Q>;
}
