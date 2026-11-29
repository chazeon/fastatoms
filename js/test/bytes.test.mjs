// SPDX-License-Identifier: MIT
// UTF-8 bytes in: read and readAll over a Uint8Array must give exactly what the
// same text gives as a JS string, for every fixture and the encoding edge cases.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { init, formats, read, readAll } from "../dist/index.js";
import { requireModule } from "../dist/module.js";
import { REPO_DATA } from "./helpers.mjs";

await init();

const has = (name) => formats().includes(name);
const utf8 = (text) => new TextEncoder().encode(text);

/** Everything a frame carries, as plain data. */
function snapshot(atoms) {
  const arrays = {};
  for (const name of atoms.arrays) {
    arrays[name] = Array.from(atoms.getArray(name));
  }
  return {
    numbers: Array.from(atoms.getAtomicNumbers()),
    positions: Array.from(atoms.getPositions()),
    cell: Array.from(atoms.cell),
    pbc: atoms.pbc,
    labels: atoms.getLabels(),
    arrays,
    info: atoms.info,
  };
}

/** Frames, or the error message, of one call. */
function outcome(call) {
  try {
    const frames = call();
    const list = Array.isArray(frames) ? frames : [frames];
    const out = list.map(snapshot);
    for (const frame of list) frame.dispose();
    return { frames: out };
  } catch (error) {
    return { error: String(error.message) };
  }
}

const FIXTURE_DIRS = ["cif", "lammps", "vasp", "xyz"];
const fixtures = FIXTURE_DIRS.flatMap((dir) =>
  readdirSync(join(REPO_DATA, dir)).map((name) => ({ dir, name, path: join(REPO_DATA, dir, name) })),
).filter(({ name }) => !name.endsWith(".gz") && !name.endsWith(".py"));

test("every fixture: readAll and read over bytes equal the string form", () => {
  assert.ok(fixtures.length > 20, "expected the repo fixtures");
  let compared = 0;
  for (const { name, path } of fixtures) {
    const buffer = readFileSync(path);
    const bytes = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const text = new TextDecoder().decode(bytes);
    const options = { filename: name };
    const fromText = outcome(() => readAll(text, options));
    assert.deepEqual(
      outcome(() => readAll(bytes, options)),
      fromText,
      `readAll ${name}`,
    );
    assert.deepEqual(
      outcome(() => read(bytes, options)),
      outcome(() => read(text, options)),
      `read ${name}`,
    );
    // An ArrayBuffer is the same bytes.
    const copy = bytes.slice().buffer;
    assert.deepEqual(
      outcome(() => readAll(copy, options)),
      fromText,
      `readAll ArrayBuffer ${name}`,
    );
    if (fromText.frames) compared += 1;
  }
  assert.ok(compared > 20, `only ${compared} fixtures parsed`);
});

test("a subarray view reads only its own bytes", { skip: !has("xyz") }, () => {
  const frame = "1\nplain\nH 0 0 0\n";
  const all = utf8(`${frame}2\nnext\nO 1 2 3\nH 0 0 1\n`);
  const view = all.subarray(0, utf8(frame).length);
  const frames = readAll(view, { format: "xyz" });
  assert.equal(frames.length, 1);
  assert.deepEqual(frames[0].getChemicalSymbols(), ["H"]);
});

test("a UTF-8 BOM is skipped, also for the format guess", { skip: !has("vasp") }, () => {
  const poscar = "Si\n1.0\n5 0 0\n0 5 0\n0 0 5\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n";
  const plain = outcome(() => readAll(utf8(poscar), { format: "vasp" }));
  const bom = new Uint8Array([0xef, 0xbb, 0xbf, ...utf8(poscar)]);
  assert.deepEqual(
    outcome(() => readAll(bom, { format: "vasp" })),
    plain,
  );
  assert.deepEqual(
    outcome(() => readAll(`﻿${poscar}`, { format: "vasp" })),
    plain,
  );
  // Guessed from the name: the BOM does not hide the content.
  assert.deepEqual(
    outcome(() => readAll(bom, { filename: "POSCAR" })),
    plain,
  );
});

test("CRLF line ends give the same frames from bytes and text", { skip: !has("extxyz") }, () => {
  const text = '2\r\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 pbc="T T T"\r\nO 0 0 0\r\nH 0 0 1\r\n';
  const fromText = outcome(() => readAll(text, { format: "extxyz" }));
  assert.ok(fromText.frames, fromText.error);
  assert.deepEqual(
    outcome(() => readAll(utf8(text), { format: "extxyz" })),
    fromText,
  );
});

test("non-ASCII comments and labels pass through as UTF-8", { skip: !has("extxyz") || !has("vasp") }, () => {
  const xyz =
    '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 note="Å résumé 水 🧪" pbc="T T T"\nO 0 0 0\n';
  const fromText = outcome(() => readAll(xyz, { format: "extxyz" }));
  assert.equal(fromText.frames[0].info.note, "Å résumé 水 🧪");
  assert.deepEqual(
    outcome(() => readAll(utf8(xyz), { format: "extxyz" })),
    fromText,
  );

  const poscar = "ångström 水\n1.0\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n";
  assert.deepEqual(
    outcome(() => readAll(utf8(poscar), { format: "vasp" })),
    outcome(() => readAll(poscar, { format: "vasp" })),
  );
});

test("a format guessed from the head of the bytes matches the text guess", { skip: !has("lammps-dump") }, () => {
  // Multi-byte characters before the 4096-unit head boundary.
  const pad = `# ${"水".repeat(5000)}\n`;
  const text = `${pad}1\nplain\nH 0 0 0\n`;
  assert.deepEqual(
    outcome(() => readAll(utf8(text), {})),
    outcome(() => readAll(text, {})),
  );
});

test("errors from bytes are JS Errors with the same message, and leave no pending error", {
  skip: !has("vasp"),
}, () => {
  const bad = "not a poscar\n";
  const fromText = outcome(() => readAll(bad, { format: "vasp" }));
  assert.ok(fromText.error);
  assert.deepEqual(
    outcome(() => readAll(utf8(bad), { format: "vasp" })),
    fromText,
  );
  assert.deepEqual(
    outcome(() => read(utf8(bad), { format: "vasp" })),
    outcome(() => read(bad, { format: "vasp" })),
  );
  // The next call is unaffected.
  const good = "Si\n1.0\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n";
  assert.equal(read(utf8(good), { format: "vasp" }).length, 1);
});

test("empty bytes behave like the empty string", () => {
  assert.deepEqual(
    outcome(() => readAll(new Uint8Array(0), { format: "xyz" })),
    outcome(() => readAll("", { format: "xyz" })),
  );
});

test("bytes that are a view into the wasm heap survive a memory growth", { skip: !has("xyz") }, () => {
  // A real heap block, large enough that copying it again must grow the memory,
  // which detaches every view of the old buffer (including this input).
  const mod = requireModule();
  const text = utf8("1\nfrom the heap\nH 0 0 0\n");
  const n = 24 * 1024 * 1024;
  const ptr = mod._malloc(n);
  assert.ok(ptr > 0);
  try {
    const view = new Uint8Array(mod.HEAP8.buffer, ptr, n);
    view.fill(0x0a);
    view.set(text);
    const before = mod.HEAP8.buffer.byteLength;
    const frames = readAll(view, { format: "xyz" });
    assert.ok(mod.HEAP8.buffer.byteLength > before, "the read should have grown the memory");
    assert.equal(frames.length, 1);
    assert.deepEqual(frames[0].getChemicalSymbols(), ["H"]);
    assert.equal(frames[0].info.comment, "from the heap");
    frames[0].dispose();
  } finally {
    mod._free(ptr);
  }
});
