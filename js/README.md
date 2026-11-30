# fastatoms

Read and write atomic structures (VASP POSCAR/CONTCAR/XDATCAR, extended XYZ,
CIF, LAMMPS data and dump) and compute neighbour lists, in Node and the
browser. The C++ core is compiled to WebAssembly; this package wraps it in an
ASE-style API.

```js
import { init, read, readAll, write, neighborList, formats, Atoms } from "fastatoms";

await init();                                   // loads the wasm once

const atoms = read(poscarText, { filename: "POSCAR" });  // last frame, like ASE
atoms.length;                 // number of atoms
atoms.cell;                   // Float64Array(9), rows are lattice vectors
atoms.pbc;                    // [boolean, boolean, boolean]
atoms.getPositions();         // Float64Array(3N) copy
atoms.getScaledPositions({ wrap: true });
atoms.getChemicalSymbols();   // ["Fe", "O", ...]
atoms.getLabels();            // ["Fe1", "O", ...]  as written in the file
atoms.getArray("labels");     // any per-atom array; see below
atoms.info;                   // frame information (comment, energy, ...)
atoms.repeat([2, 2, 2]);      // supercell, labels kept in ASE order
atoms.copy(); atoms.wrap(); atoms.getVolume();

const { i, j, d } = neighborList("ijd", atoms, 3.0);   // ASE semantics
const text = write(atoms, { format: "extxyz" });
const frames = readAll(trajectoryText, { format: "extxyz" });

formats();                    // e.g. ["vasp", "xdatcar", "xyz", "extxyz"]

const nacl = Atoms.fromArrays({
  symbols: ["Na", "Cl"],
  positions: [0, 0, 0, 2.82, 2.82, 2.82],
  cell: [5.64, 0, 0, 0, 5.64, 0, 0, 0, 5.64],
  pbc: true,
});
nacl.dispose();               // optional: frees wasm memory now
```

## ASE-style `io`

`io.read` and `io.write` follow ASE's signatures. The top-level `read`,
`readAll` and `write` are kept and wrap them.

```js
import { init, io } from "fastatoms";
await init();

io.read(text, { format: "vasp" });                  // Atoms: last frame
io.read(text, { filename: "traj.xyz", index: -2 }); // Atoms: frame -2
io.read(text, { format: "extxyz", index: ":" });    // Atoms[]: all frames
io.read(text, { format: "extxyz", index: "::2" });  // Atoms[]: every 2nd
const atoms = await io.read(file);                  // File or Blob: Promise
io.write(atoms, { filename: "CONTCAR" });           // string
io.write(frames, { format: "cif" });                // list: xyz, extxyz, cif, xdatcar
```

- Input: a string, an `ArrayBuffer` or `Uint8Array` (UTF-8, BOM stripped), or a
  `Blob`/`File`. A Blob or File makes the call async and returns a Promise.
  A File supplies its name for the format guess. Bytes are not decoded: they
  are copied once into the wasm heap and parsed there, so prefer them over a
  `TextDecoder` string for large inputs (the same holds for `read`/`readAll`).
  Bytes must be valid UTF-8: invalid sequences reach the parser as they are,
  where a decoded string would have turned them into U+FFFD. The bytes may be
  a view into the module's own memory (from the exported `_malloc`, freed with
  `_free`), so a caller can fill the heap directly and skip one copy of its own.
- `index`: `undefined` or `null` is the last frame; an integer (or integer
  string) is one frame, negatives count from the end; a slice string (`":"`,
  `"::2"`, `"-3:"`, `"1:5"`) gives `Atoms[]`. The return type follows `index`.
  A slice field is empty or an optional sign followed by digits, and the step
  cannot be 0; anything else throws before a frame is read.
- Format: from `format`, else from the filename, else from the content. A
  `.gz` suffix is ignored for the guess. An unknown format throws an Error that
  names the file. The content guess reads the first 4096 characters (or bytes
  for a `Uint8Array`); when the text is longer, that head is a prefix and the
  guess says so to the core, so a header cut at the end of the head is not read
  as a complete one. Without a name, a text whose head holds too few complete
  lines to decide, or a POSCAR whose header is longer than the head, needs
  `format` or a `filename`.
- Gzip: bytes that start with `1f 8b` are inflated with `DecompressionStream`
  on the Blob/File path. Gzipped strings or buffers are an error.
- `io.write` returns text. A list is written as several frames (xyz, extxyz) or
  several CIF data blocks (cif). Formats that hold one structure reject a list;
  this is this package's rule, not ASE's. A `.gz` filename is refused, since
  the result is text.

## Symmetry (spglib)

```js
import { symmetry } from "fastatoms";

if (symmetry.hasSymmetry()) {
  const ds = symmetry.getSymmetryDataset(atoms, { symprec: 1e-3 });
  ds.number;          // 225 for fcc Cu
  ds.international;   // "Fm-3m"
  ds.wyckoffs;        // one letter per atom
  ds.rotations;       // Int32Array, 9 per operation
  const conv = symmetry.standardizeCell(atoms, { toPrimitive: false });
  const prim = symmetry.findPrimitive(atoms, { useLabels: true });
  const reduced = symmetry.niggliReduce(atoms);
}
```

Options: `symprec` (angstrom, default `1e-5`), `angleTolerance` (degrees,
default `-1`, spglib's rule), `useLabels` (type atoms by label, so `Fe1` and
`Fe2` are different sites). Without the feature (`--minimal`, `--gemmy`) every
call throws an Error saying to rebuild with `--full`.

Dataset fields: `number`, `international`, `hall`, `hallNumber`, `choice`,
`pointgroup` (symbol), `rotations`, `translations`, `wyckoffs`,
`siteSymmetrySymbols`, `equivalentAtoms`, `crystallographicOrbits`,
`stdLattice`, `stdTypes`, `stdPositions`, `transformationMatrix`,
`originShift`, `primitiveLattice`, `mappingToPrimitive`,
`stdMappingToPrimitive`. Lattices are row-major 3x3, rows as vectors.

## API

| Function | Notes |
| --- | --- |
| `init()` | Loads the module once. Every other call needs it resolved first. |
| `read(text, options?)` | One frame. `options.index` (default `-1`, the last frame). |
| `readAll(text, options?)` | Every frame, in file order. |
| `write(atoms, { format, ...options })` | Returns the file contents as a string. |
| `formats()`, `canWrite(format)` | What this build has. |
| `neighborList(quantities, atoms, cutoff, { full? })` | Letters from `ijSdD`; only those keys come back. `full` defaults to `true`. Throws for input whose search would not be bounded: non-finite or far-away coordinates, a cutoff over 16 cell heights along a periodic axis, or a predicted output above 5e7 pairs. |
| `neighborListBatch({ kinds, pbc, pairs, positions, cells, skin? })` | Pairs of many frames for chosen kind pairs with their own cutoffs. Flat typed arrays in and out: `offsets` (F + 1), `i`, `j`, `S`, `d`, and `rebuilds`. `skin` (Å, default 0) reuses the search across frames. |
| `farAtoms(atoms, cutoff)` | Sorted `Int32Array` of the atoms `neighborList` refuses per atom: a non-finite coordinate, a rounding error at or above 1e-3 of the cutoff, a fractional coordinate beyond 1e6 cells (periodic) or 2^28 (free), or an atom outside the best window of 1e6 cutoffs along a free axis. The window is chosen greedily, one free axis at a time (with one free axis it is the largest group). Removing them lets `neighborList` run on the rest; whole-input limits still throw. |
| `farAtomsBatch({ kinds, pbc, pairs, positions, cells })` | The per-atom refusals of `neighborListBatch`, frame by frame, with the same input (without `skin`). Returns `{ offsets: Uint32Array, indices: Int32Array }`; frame f owns `indices[offsets[f]]` to `indices[offsets[f + 1]]`. The listed kinds come from `pairs`. |
| `hasNeighbors()` | Whether `neighborList` is compiled in. |
| `Atoms.fromArrays({ symbols \| numbers, positions, cell?, pbc? })` | `cell` is 9 row-major numbers or three rows. `pbc` defaults to `false`, as in ASE. |
| `new Scanner(format, { name? }?, cursor?)` | Resumable frame scanner. `push(chunk, final)` returns the `FrameRef`s that chunk completes (`number`, `start`, `end`, `timestep`, `header`, `firstLine`); offsets count from the start of the input, a BOM included. A frame still open at `final` is dropped: `end()` returns `{ droppedTail, frames }` after that push. `cursor` is the state as 72 bytes: pass it to a new `Scanner` and push from `cursor`'s offset on. Every scanner error throws `FrameError`, whose `frame` names the frame (`null` for none), whose `line` is the 1-based file line that decided it (`null` when no line does) and whose message starts with `name: ` when a `name` is given. `dispose()` frees the native scanner. `"lines-test"` is a test machine, present only in test builds. |
| `io.read`, `io.write` | ASE-style, see above. |
| `symmetry.*` | spglib, see above. `symmetry.hasSymmetry()` tells whether it is built in. |

`read` picks the format from `format`, else from `filename`, else from the
text. Format-specific options go in the same object, e.g.
`read(text, { format: "vasp", species: ["Fe", "O"] })` for VASP 4 files.
Unknown options are errors.

### Atoms

- Getters return **copies**. A typed array stays valid after further calls and
  after wasm memory grows.
- `getArray(name)` returns a `Float64Array` for float arrays. Integer arrays
  (LAMMPS `type`, `id`, image flags, `tags`) are converted to `Float64Array`
  too, since embind has no `BigInt64Array` mapping. String arrays (such as
  `labels`) return `string[]`. `atoms.arrayInfo()` gives the name, kind and
  `ncols` of each array.
- `info` is a fresh parsed copy on every access. Mutating it does not change the
  atoms.
- `dispose()` frees the wasm-side memory. A `FinalizationRegistry` does the
  same if you forget, but it runs whenever the garbage collector decides, so
  call `dispose()` for large structures.
- After `dispose()`, every method throws.

### Errors

Anything the C++ core rejects becomes a JS `Error` whose `message` names the
problem (unknown format, malformed line, wrong array length, bad option, ...).

### Labels

Species labels are kept per atom: a POSCAR species line `O H1 H2` gives labels
`O`, `H1`, `H2`, and symbols `O`, `H`, `H`. `repeat` keeps labels in ASE order,
so the label of repeated atom `k` is the label of atom `k % N`.

## Bundlers

`init()` loads the glue with a dynamic import of `dist/wasm/`. A bundler that
inlines this package cannot follow that path, and a page that must be a single
script cannot use a dynamic import at all. Import the glue yourself and pass
its factory to `init`:

```js
import { init, read } from "fastatoms";
import createFastAtoms from "fastatoms/wasm/fastatoms.mjs";

await init(createFastAtoms);
const atoms = read(poscarText, { filename: "POSCAR" });
```

The glue finds `fastatoms.wasm` next to itself (through `import.meta.url`), so
the bundler must also emit that file. The single-file build
(`-DFASTATOMS_WASM_SINGLE_FILE=ON`, below) embeds it and needs nothing extra.
A later `init()` ignores its argument and reuses the loaded module.

## Build

The package ships a prebuilt module in `dist/wasm/`. To rebuild it, you need
emsdk (default `~/emsdk`, or set `EMSDK`) and the repository's sources.

```sh
npm run build:wasm            # --full (default)
npm run build:wasm:minimal    # --minimal
bash scripts/build-wasm.sh --gemmy
bash scripts/build-wasm.sh --minimal -DFASTATOMS_WASM_SINGLE_FILE=ON
```

The script configures `<repo>/build/wasm-<preset>` with
`emcmake cmake -G Ninja`, builds `fastatoms_wasm`, and copies
`fastatoms.mjs` and `fastatoms.wasm` into `dist/wasm/`, with the glue's types
`fastatoms.d.mts` from `src/wasm/`. Any `-D...` argument is
passed to CMake and wins over the preset.

| Preset | Formats | Neighbours | Symmetry | `fastatoms.wasm` | gzip -9 |
| --- | --- | --- | --- | --- | --- |
| `--full` (default) | VASP, XDATCAR, XYZ, extXYZ, CIF, LAMMPS data and dump | yes | yes (spglib) | 854,719 bytes (835 KiB) | 334,180 bytes |
| `--minimal` | VASP, XDATCAR, XYZ, extXYZ | yes | no | 337,697 bytes (330 KiB) | 159,714 bytes |
| `--gemmy` | VASP, XDATCAR, XYZ, extXYZ, CIF | yes | no | 546,333 bytes (534 KiB) | 248,827 bytes |

Sizes are for `-Oz` (`MinSizeRel`), with LTO, emmalloc and no file system, on
Emscripten 7.0.1. Before these changes the same presets measured 592,873 bytes
(full, without spglib since nothing called it), 436,686 bytes (minimal) and
266,720 bytes gzipped (full). The spglib build adds about 268 KB raw to the full
preset.

What the flags buy on the minimal preset (raw bytes, measured one at a time):
`-flto` on every object, -16 KiB; `-sMALLOC=emmalloc`, -6 KiB; `-sFILESYSTEM=0`,
no change in the wasm but -13.6 KiB of JS glue (`fastatoms.mjs` 34.5 to 20.9
KB); dropping `<iostream>` from vesin, -7 KiB (not applied, the vesin source is
fetched by CMake).

Environment variables:

- `FASTATOMS_GEMMI_SOURCE_DIR`, `FASTATOMS_VESIN_SOURCE_DIR`,
  `FASTATOMS_SPGLIB_SOURCE_DIR`: existing checkouts of gemmi, vesin and spglib. Without them CMake downloads the pinned tags.
- `EMSDK`: the emsdk directory (default `~/emsdk`).

Single-file output (`-DFASTATOMS_WASM_SINGLE_FILE=ON`) embeds the wasm in
`fastatoms.mjs`. It needs no separate `.wasm` file and suits bundler-free
use.

## Development

```sh
npm install
npm test          # builds the TypeScript, then runs node --test
npm run check     # tsc --noEmit, then biome check (lint and format)
npm run lint      # biome check only
npm run format    # biome format --write
```

`npm run check` is the style gate: the Biome config is `biome.json`, the same
as the gemmy repository. Run `npm run format` before committing.

Tests run against whatever is in `dist/wasm/`. Each feature-dependent test is
skipped when its format or neighbour list is not compiled in. Fixtures are read
from `../tests/data` and from the gemmy examples; set
`FASTATOMS_GEMMY_EXAMPLES` to point at them elsewhere. Tests that need a
missing example are skipped.
