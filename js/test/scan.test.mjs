// SPDX-License-Identifier: MIT
// The frame scanner: split invariance, resume from a cursor, framing errors and
// input that is a view on the wasm heap. The format is the test machine
// "lines-test", where a frame ends at a line `---`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameError, init, Scanner } from "../dist/index.js";
import { requireModule } from "../dist/module.js";

await init();

const encoder = new TextEncoder();
const bytes = (text) => encoder.encode(text);

/** xorshift32, so the random inputs are the same on every run. */
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 0x100000000;
  };
}

/** Lines of a small alphabet with CR, CRLF or LF endings. `---` only closes an open frame. */
function randomInput(next) {
  // No empty line: a CR, then an empty line ending in LF, would read as one CRLF.
  const lines = ["a", "b c", "x"];
  const ends = ["\n", "\r\n", "\r"];
  let text = "";
  const bom = next() < 0.25;
  const count = 1 + Math.floor(next() * 14);
  let open = false;
  let terminated = true;
  for (let i = 0; i < count; i++) {
    if (open && next() < 0.35) {
      text += "---";
      open = false;
    } else {
      text += lines[Math.floor(next() * lines.length)];
      open = true;
    }
    terminated = false;
    if (i + 1 < count || next() < 0.66) {
      text += ends[Math.floor(next() * ends.length)];
      terminated = true;
    }
  }
  if (open) {
    // Close the last frame, so the whole input parses.
    if (!terminated) {
      text += "\n";
    }
    text += "---";
  }
  const body = bytes(text);
  if (!bom) {
    return body;
  }
  return withBom(body);
}

/** The bytes with a UTF-8 BOM in front. */
function withBom(body) {
  const out = new Uint8Array(3 + body.length);
  out.set([0xef, 0xbb, 0xbf], 0);
  out.set(body, 3);
  return out;
}

/** Feeds the chunks in order, the last one final, and returns every ref. */
function run(chunks) {
  const scanner = new Scanner("lines-test");
  const refs = [];
  chunks.forEach((chunk, i) => {
    refs.push(...scanner.push(chunk, i === chunks.length - 1));
  });
  return refs;
}

/** Splits `data` at the given ascending cut points. */
function split(data, cuts) {
  const bounds = [0, ...cuts, data.length];
  const chunks = [];
  for (let i = 0; i + 1 < bounds.length; i++) {
    chunks.push(data.subarray(bounds[i], bounds[i + 1]));
  }
  return chunks;
}

/** The byte offset stored in a cursor (little endian u64 at byte 24). */
function cursorOffset(cursor) {
  return Number(new DataView(cursor.buffer, cursor.byteOffset, cursor.byteLength).getBigUint64(24, true));
}

test("refs are the same for every split into two to four chunks, and byte by byte", () => {
  const next = rng(2024);
  for (let trial = 0; trial < 80; trial++) {
    const data = randomInput(next);
    const whole = run([data]);
    for (let parts = 2; parts <= 4; parts++) {
      const cuts = new Set();
      while (cuts.size < parts - 1 && data.length > 1) {
        cuts.add(1 + Math.floor(next() * (data.length - 1)));
      }
      const sorted = [...cuts].sort((a, b) => a - b);
      assert.deepEqual(run(split(data, sorted)), whole, `trial ${trial}, cuts ${sorted}`);
    }
    if (data.length <= 40) {
      const every = [];
      for (let c = 1; c < data.length; c++) {
        every.push(c);
      }
      assert.deepEqual(run(split(data, every)), whole, `trial ${trial}, byte by byte`);
    }
  }
});

test("a scanner resumed from a cursor after any prefix gives the same refs", () => {
  const next = rng(7);
  for (let trial = 0; trial < 30; trial++) {
    const data = randomInput(next);
    const whole = run([data]);
    for (let prefix = 0; prefix <= data.length; prefix++) {
      const first = new Scanner("lines-test");
      const head = first.push(data.subarray(0, prefix), false);
      const cursor = first.cursor;
      assert.ok(cursor instanceof Uint8Array);
      assert.equal(cursor.length, 72);
      const resumed = new Scanner("lines-test", {}, cursor);
      const tail = resumed.push(data.subarray(cursorOffset(cursor)), true);
      assert.deepEqual([...head, ...tail], whole, `trial ${trial}, prefix ${prefix}`);
    }
  }
});

test("refs carry the byte range of each frame, counting a BOM, with null timestep and header", () => {
  // The BOM is 3 bytes, then "a\r\n---\n" (7 bytes) and "b\r---\r" (6 bytes).
  const refs = run([withBom(bytes("a\r\n---\nb\r---\r"))]);
  assert.deepEqual(refs, [
    { number: 1, start: 3, end: 10, timestep: null, header: null },
    { number: 2, start: 10, end: 16, timestep: null, header: null },
  ]);
});

test("a framing error throws a FrameError naming its frame, and the scanner stays closed", () => {
  const scanner = new Scanner("lines-test");
  let caught;
  try {
    scanner.push(bytes("a\n---\nb\n!bad\n---\n"), false);
  } catch (error) {
    caught = error;
  }
  assert.ok(caught instanceof FrameError);
  assert.ok(caught instanceof Error);
  assert.equal(caught.frame, 2);
  assert.match(caught.message, /bad line/);
  assert.throws(() => scanner.push(bytes("---\n"), true), FrameError);
});

test("a frame still open at the final push is an error in frame 1", () => {
  const scanner = new Scanner("lines-test");
  assert.throws(
    () => scanner.push(bytes("a\nb\n"), true),
    (error) => error instanceof FrameError && error.frame === 1,
  );
});

test("an unknown format and a cursor of the wrong version are FrameErrors", () => {
  assert.throws(
    () => new Scanner("no-such-format"),
    (error) => error instanceof FrameError && error.frame === 0,
  );
  const newer = new Uint8Array(72);
  newer[0] = 2;
  assert.throws(() => new Scanner("lines-test", {}, newer), FrameError);
  assert.throws(() => new Scanner("lines-test", {}, new Uint8Array(5)), FrameError);
});

test("input that is a view on the wasm heap is read correctly", () => {
  const mod = requireModule();
  // _malloc is exported by the build (EXPORTED_FUNCTIONS).
  const malloc = mod._malloc;
  const free = mod._free;
  const data = bytes("a\n---\nb\n---\n");
  const at = malloc(data.length);
  try {
    mod.HEAPU8.set(data, at);
    const view = mod.HEAPU8.subarray(at, at + data.length);
    const scanner = new Scanner("lines-test");
    assert.deepEqual(scanner.push(view, true), run([data]));
  } finally {
    free(at);
  }
});

test("a large push gives the same refs as the same bytes in two pushes", () => {
  // 20,000 frames in 160 KB: the input buffer grows on the way.
  const data = bytes("x y z\n---\n".repeat(20000));
  const whole = run([data]);
  assert.equal(whole.length, 20000);
  assert.deepEqual(run(split(data, [data.length >> 1])), whole);
});
