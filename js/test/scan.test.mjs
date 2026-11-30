// SPDX-License-Identifier: MIT
// The frame scanner: split invariance, resume from a cursor, framing errors,
// end(), dispose(), names, forged cursors and input that is a view on the wasm
// heap. The format is the test machine "lines-test", where a frame ends at a
// line `---`; the build must be a test build (build-wasm.sh --test).
import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameError, frameText, init, Scanner, sniff } from "../dist/index.js";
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
  const lines = ["a", "b c", "x", "..."];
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

/**
 * A cursor with the given fields, laid out as io::scan::Cursor::to_bytes: a 48-byte header (version,
 * format, state, flags as u32; frames, offset, line and the scratch count as u64), then the scratch words.
 */
function cursorWith({
  version = 3,
  format = 1,
  state = 0,
  flags = 0,
  frames = 0,
  offset = 0,
  line = 1,
  scratch = [0, 0, 0, 0],
}) {
  const out = new Uint8Array(48 + 8 * scratch.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, version, true);
  view.setUint32(4, format, true);
  view.setUint32(8, state, true);
  view.setUint32(12, flags, true);
  view.setBigUint64(16, BigInt(frames), true);
  view.setBigUint64(24, BigInt(offset), true);
  view.setBigUint64(32, BigInt(line), true);
  view.setBigUint64(40, BigInt(scratch.length), true);
  scratch.forEach((v, k) => {
    view.setBigUint64(48 + 8 * k, BigInt(v), true);
  });
  return out;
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
      // A 48-byte header and the test machine's four scratch words.
      assert.equal(cursor.length, 80);
      const resumed = new Scanner("lines-test", {}, cursor);
      const tail = resumed.push(data.subarray(cursorOffset(cursor)), true);
      assert.deepEqual([...head, ...tail], whole, `trial ${trial}, prefix ${prefix}`);
    }
  }
});

test("refs carry the byte range, the first line, and null timestep and header; a BOM counts", () => {
  // The BOM is 3 bytes, then "a\r\n---\n" (7 bytes, lines 1-2) and "b\r---\r" (6 bytes, lines 3-4).
  const refs = run([withBom(bytes("a\r\n---\nb\r---\r"))]);
  assert.deepEqual(refs, [
    { number: 1, start: 3, end: 10, timestep: null, header: null, firstLine: 1 },
    { number: 2, start: 10, end: 16, timestep: null, header: null, firstLine: 3 },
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

test("a frame still open at the final push is dropped, and end() reports it", () => {
  const scanner = new Scanner("lines-test");
  assert.equal(scanner.push(bytes("a\n---\nb\nc\n"), true).length, 1);
  assert.deepEqual(scanner.end(), { droppedTail: true, frames: 1 });

  const clean = new Scanner("lines-test");
  clean.push(bytes("a\n---\n"), true);
  assert.deepEqual(clean.end(), { droppedTail: false, frames: 1 });
});

test("an unterminated last line completes the only frame and cuts a later one (T1)", () => {
  const only = new Scanner("lines-test");
  assert.equal(only.push(bytes("a\n---"), true).length, 1);
  assert.deepEqual(only.end(), { droppedTail: false, frames: 1 });

  const later = new Scanner("lines-test");
  assert.equal(later.push(bytes("a\n---\nb\n---"), true).length, 1);
  assert.deepEqual(later.end(), { droppedTail: true, frames: 1 });
});

test("a held line is not consumed, and a resume from the cursor feeds it again", () => {
  const data = bytes("a\n...\nb\n---\n");
  const first = new Scanner("lines-test");
  assert.equal(first.push(data.subarray(0, 7), false).length, 0);
  const cursor = first.cursor;
  assert.equal(cursorOffset(cursor), 2);
  const resumed = new Scanner("lines-test", {}, cursor);
  const rows = resumed.push(data.subarray(2), true);
  assert.deepEqual(rows, [{ number: 1, start: 0, end: 12, timestep: null, header: null, firstLine: 1 }]);
});

test("an input with no complete frame at its final push is a FrameError naming no frame", () => {
  const scanner = new Scanner("lines-test");
  assert.throws(
    () => scanner.push(bytes("a\nb\n"), true),
    (error) => error instanceof FrameError && error.frame === null && /no complete frame/.test(error.message),
  );
});

test("end() before the final push is a FrameError", () => {
  const scanner = new Scanner("lines-test");
  assert.throws(() => scanner.end(), FrameError);
  scanner.push(bytes("a\n---\n"), false);
  assert.throws(() => scanner.end(), FrameError);
});

test("an unknown format and a cursor of the wrong version are FrameErrors naming no frame", () => {
  assert.throws(
    () => new Scanner("no-such-format"),
    (error) => error instanceof FrameError && error.frame === null,
  );
  const newer = new Uint8Array(72);
  newer[0] = 2;
  assert.throws(() => new Scanner("lines-test", {}, newer), FrameError);
  assert.throws(() => new Scanner("lines-test", {}, new Uint8Array(5)), FrameError);
});

test("a forged cursor is a FrameError: a start past the offset, a frame count past 32 bits", () => {
  // An open frame that starts at byte 10, past offset 0.
  const startPastOffset = cursorWith({ state: 1, line: 1, scratch: [10, 1, 0, 0] });
  assert.throws(() => new Scanner("lines-test", {}, startPastOffset), FrameError);
  // A frame count of 2^32 would wrap the frame numbers.
  const tooMany = cursorWith({ frames: 2 ** 32, line: 1 });
  assert.throws(() => new Scanner("lines-test", {}, tooMany), FrameError);
  // A line of 0: lines are numbered from 1.
  assert.throws(() => new Scanner("lines-test", {}, cursorWith({ line: 0 })), FrameError);
  // A valid one is accepted.
  assert.equal(new Scanner("lines-test", {}, cursorWith({ line: 1 })).cursor.length, 80);
});

test("the last frame number cannot wrap: one more frame is a FrameError", () => {
  const scanner = new Scanner("lines-test", {}, cursorWith({ frames: 2 ** 32 - 1, line: 1 }));
  assert.throws(
    () => scanner.push(bytes("a\n---\n"), true),
    (error) => error instanceof FrameError && error.frame === null && /32-bit/.test(error.message),
  );
});

test("a name is prepended to the messages of the scanner's errors", () => {
  assert.throws(
    () => new Scanner("no-such-format", { name: "traj.lammpstrj" }),
    (error) => error instanceof FrameError && error.message.startsWith("traj.lammpstrj: "),
  );
  const scanner = new Scanner("lines-test", { name: "traj.xyz" });
  assert.throws(
    () => scanner.push(bytes("!bad\n---\n"), true),
    (error) => error instanceof FrameError && error.frame === 1 && error.message === "traj.xyz: line 1: bad line",
  );
});

test("a FrameError names the 1-based line that decided it, and null where no line does", () => {
  // Line 4 is the bad one; it breaks frame 2, as the Python binding reports it.
  const scanner = new Scanner("lines-test");
  assert.throws(
    () => scanner.push(bytes("a\n---\nb\n!bad\n"), true),
    (error) => error instanceof FrameError && error.frame === 2 && error.line === 4,
  );

  // Lines are counted across pushes: the bad line is the 4th of the file, not of its piece.
  const split = new Scanner("lines-test");
  split.push(bytes("a\n---\nb\n"), false);
  assert.throws(
    () => split.push(bytes("!bad\n"), true),
    (error) => error instanceof FrameError && error.line === 4,
  );

  // A '---' with no lines before it is decided on line 1.
  assert.throws(
    () => new Scanner("lines-test").push(bytes("---\n"), false),
    (error) => error instanceof FrameError && error.line === 1,
  );

  // No complete frame at the final push, an unknown format, and a bad cursor decide no line.
  assert.throws(
    () => new Scanner("lines-test").push(bytes("a\nb\n"), true),
    (error) => error instanceof FrameError && error.line === null,
  );
  assert.throws(
    () => new Scanner("no-such-format"),
    (error) => error instanceof FrameError && error.line === null && error.frame === null,
  );
  assert.throws(
    () => new Scanner("lines-test", {}, new Uint8Array(5)),
    (error) => error instanceof FrameError && error.line === null,
  );
});

test("dispose() frees the scanner: a later call is a FrameError, and a second dispose is harmless", () => {
  const scanner = new Scanner("lines-test");
  scanner.push(bytes("a\n---\n"), false);
  scanner.dispose();
  scanner.dispose();
  assert.throws(() => scanner.push(bytes("a\n---\n"), true), FrameError);
  assert.throws(() => scanner.end(), FrameError);
  assert.throws(() => scanner.cursor, FrameError);
});

test("pushBytes refuses a view on the scanner's own input buffer", () => {
  const mod = requireModule();
  const raw = new mod.Scanner("lines-test", null);
  try {
    const at = raw.inputBuffer(8);
    const view = mod.HEAPU8.subarray(at, at + 4);
    raw.pushBytes(view, false);
    assert.match(mod.takeError(), /own input buffer/);
  } finally {
    raw.delete();
  }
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

test("sniff names the layout from the first bytes", () => {
  assert.equal(sniff(bytes("ITEM: TIMESTEP\n0\n"), true), "lammps-dump");
  assert.equal(sniff(bytes("  \n\t\n"), true), "none");
  assert.equal(sniff(bytes("1\nc\n"), false), "undecided");
});

test("Decided 28: a terminated configuration word as the last line is a complete line", () => {
  const head =
    "unique labels\n1.0\n  8.4 0.0 0.0\n  0.0 8.4 0.0\n  0.0 0.0 8.4\nMg1 Mg2 Mg3 Mg4 O1 O2 O3 O4\n1 1 1 1 1 1 1 1\n";
  // Terminated: not XDATCAR evidence. Unterminated, "Direct" or "Direct conf" is a cut prefix.
  assert.notEqual(sniff(bytes(`${head}Direct\n`), true), "xdatcar");
  assert.equal(sniff(bytes(`${head}Direct`), true), "xdatcar");
  assert.equal(sniff(bytes(`${head}Direct conf`), true), "xdatcar");
});

test("XDATCAR machine: a terminated configuration word at the end is a cut tail (frame 1 kept)", () => {
  // The machine is unchanged (Decided 25): frame 1 is complete, frame 2 has one of its two rows
  // when a terminated "Direct" (or "Direct configuration") ends the input.
  const frame1 = "title\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe\n1\nDirect configuration=     1\n0.25 0.25 0.25\n";
  const frame2 = "title\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nDirect configuration=     2\n0.25 0.25 0.25\n";
  for (const tail of ["Direct\n", "Direct configuration\n"]) {
    const scanner = new Scanner("xdatcar");
    const refs = scanner.push(bytes(frame1 + frame2 + tail), true);
    assert.equal(refs.length, 1);
    assert.equal(scanner.end().droppedTail, true);
    assert.equal(scanner.end().frames, 1);
  }
});

test("frameText gives the canonical text of a dump frame", () => {
  const text =
    "ITEM: TIMESTEP\n4\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\nITEM: ATOMS id x y z\n1 0 0 0\n";
  const data = bytes(text);
  const [ref] = new Scanner("lammps-dump").push(data, true);
  assert.equal(frameText(data, ref, "lammps-dump"), text);
});
