// SPDX-License-Identifier: MIT
/**
 * Shapes of the embind module built from bindings/wasm/bindings.cpp.
 * Internal: the public API lives in index.ts and atoms.ts.
 */

export type NeighborKey = "i" | "j" | "S" | "d" | "D";

export interface RawArrayInfo {
  readonly name: string;
  readonly kind: "float" | "int" | "string";
  readonly ncols: number;
}

export interface RawAtoms {
  readonly length: number;
  getNumbers(): Int32Array;
  getPositions(): Float64Array;
  setPositions(positions: ArrayLike<number>): void;
  getCell(): Float64Array;
  setCell(cell: ArrayLike<number>, scaleAtoms: boolean): void;
  getPbc(): boolean[];
  setPbc(pbc: ArrayLike<boolean>): void;
  getScaledPositions(wrap: boolean): Float64Array;
  getSymbols(): string[];
  getLabels(): string[];
  getArray(name: string): Float64Array | string[];
  arrayNames(): RawArrayInfo[];
  getInfoJSON(): string;
  repeat(nx: number, ny: number, nz: number): RawAtoms;
  subset(indices: ArrayLike<number>): RawAtoms;
  wrap(): void;
  copy(): RawAtoms;
  volume(): number;
  delete(): void;
  isDeleted(): boolean;
}

export interface RawModule {
  readAll(text: string, format: string, optionsJSON: string): RawAtoms[];
  read(text: string, format: string, optionsJSON: string): RawAtoms;
  /** `readAll` over UTF-8 bytes, copied once into the heap; no string is made. */
  readAllBytes(bytes: Uint8Array, format: string, optionsJSON: string): RawAtoms[];
  /** `read` over UTF-8 bytes, copied once into the heap; no string is made. */
  readBytes(bytes: Uint8Array, format: string, optionsJSON: string): RawAtoms;
  write(atoms: RawAtoms, format: string, optionsJSON: string): string;
  /** The format from the name and the head; `whole` is false when the head is only a prefix of the input. */
  guessFormat(filename: string, head: string, whole: boolean): string;
  availableFormats(): string[];
  canWrite(format: string): boolean;
  /** Whether `format` holds more than one frame (xyz, extxyz, cif). */
  canWriteFrames(format: string): boolean;
  /** Several frames as one text (multi-frame formats only). */
  writeAll(frames: RawAtoms[], format: string, optionsJSON: string): string;
  /** The message of the last failed native call, "" when none. Clears it. */
  takeError(): string;
  /** The frame the last scanner error names, 0 for none. Clears it; call after takeError(). */
  takeErrorFrame(): number;
  /** The 1-based line the last scanner error was decided on, 0 for none. Clears it; call after takeErrorFrame(). */
  takeErrorLine(): number;
  /** The wasm heap, for the frame scanner's input buffer (see scan.ts). */
  HEAPU8: Uint8Array;
  /** The frame scanner (io::scan). `cursor` is the bytes of a saved cursor, or null. */
  Scanner: new (
    format: string,
    cursor: Uint8Array | null,
  ) => RawScanner;
  /** The layout of the input from its first bytes. Records an error on failure. */
  sniff(bytes: Uint8Array, final: boolean): string;
  /** The canonical text of one frame: `ref` is seven numbers, as a scanner push gives them. */
  frameText(bytes: Uint8Array, ref: Float64Array, format: string): string;
  fromArrays(
    numbersOrSymbols: ArrayLike<number> | ArrayLike<string>,
    positions: ArrayLike<number>,
    cell: ArrayLike<number> | null,
    pbc: ArrayLike<boolean> | null,
  ): RawAtoms;
  /** Only present when the neighbour feature is compiled in. */
  neighborList?: (
    atoms: RawAtoms,
    cutoff: number,
    full: boolean,
    quantities: string,
  ) => Partial<Record<NeighborKey, ArrayLike<number>>>;
  /** Only present when the neighbour feature is compiled in. Typed arrays in, typed arrays out. */
  neighborListBatch?: (
    kinds: Int32Array,
    pbc: boolean[],
    pairKinds: Int32Array,
    cutoffs: Float64Array,
    positions: Float64Array,
    cells: Float64Array,
    nFrames: number,
    skin: number,
  ) => RawNeighborBatch;
  /** Only present when the neighbour feature is compiled in. Sorted indices of the far atoms. */
  farAtoms?: (atoms: RawAtoms, cutoff: number) => Int32Array;
  /** Only present when the neighbour feature is compiled in. Per-frame far atoms, typed arrays in and out. */
  farAtomsBatch?: (
    kinds: Int32Array,
    pbc: boolean[],
    pairKinds: Int32Array,
    cutoffs: Float64Array,
    positions: Float64Array,
    cells: Float64Array,
    nFrames: number,
  ) => RawFarAtomsBatch;
  /** Always bound; true only when built with FASTATOMS_WITH_SYMMETRY. */
  hasSymmetry(): boolean;
  /** Only present when the symmetry feature is compiled in. */
  getSymmetryDataset?: (
    atoms: RawAtoms,
    symprec: number,
    angleTolerance: number,
    useLabels: boolean,
  ) => RawSymmetryDataset;
  standardizeCell?: (
    atoms: RawAtoms,
    toPrimitive: boolean,
    noIdealize: boolean,
    symprec: number,
    angleTolerance: number,
    useLabels: boolean,
  ) => RawAtoms;
  findPrimitive?: (atoms: RawAtoms, symprec: number, angleTolerance: number, useLabels: boolean) => RawAtoms;
  niggliReduce?: (atoms: RawAtoms, symprec: number) => RawAtoms;
}

/**
 * The embind frame scanner. Refs come back as one Float64Array with seven numbers
 * per frame (see scan.ts). The handle is freed with delete().
 */
export interface RawScanner {
  /** Heap address of an input buffer of at least n bytes. Growing it may grow the heap. */
  inputBuffer(n: number): number;
  /** Pushes the first n bytes of the input buffer. */
  pushInput(n: number, final: boolean): Float64Array;
  /** Pushes a Uint8Array, including one that is a view on the wasm heap. */
  pushBytes(chunk: Uint8Array, final: boolean): Float64Array;
  /** The outcome of the final push. Throws (records an error) before it. */
  end(): { droppedTail: boolean; frames: number };
  /** The cursor bytes. */
  getCursor(): Uint8Array;
  delete(): void;
  isDeleted(): boolean;
}

/** Batched pairs as embind returns them: see neighbor-batch in index.ts. */
export interface RawNeighborBatch {
  offsets: Uint32Array;
  i: Int32Array;
  j: Int32Array;
  S: Int32Array;
  d: Float64Array;
  rebuilds: number;
}

/** Per-frame far atoms as embind returns them: see farAtomsBatch in index.ts. */
export interface RawFarAtomsBatch {
  offsets: Uint32Array;
  indices: Int32Array;
}

/** Raw symmetry dataset as embind returns it (camelCase fields). */
export interface RawSymmetryDataset {
  number: number;
  international: string;
  hall: string;
  hallNumber: number;
  choice: string;
  pointgroup: string;
  rotations: Int32Array;
  translations: Float64Array;
  wyckoffs: string[];
  siteSymmetrySymbols: string[];
  equivalentAtoms: Int32Array;
  crystallographicOrbits: Int32Array;
  stdLattice: Float64Array;
  stdTypes: Int32Array;
  stdPositions: Float64Array;
  transformationMatrix: Float64Array;
  originShift: Float64Array;
  primitiveLattice: Float64Array;
  mappingToPrimitive: Int32Array;
  stdMappingToPrimitive: Int32Array;
}

/** Default export of the emscripten ES6 glue (`-sMODULARIZE=1`). */
export type EmscriptenFactory = () => Promise<RawModule>;
