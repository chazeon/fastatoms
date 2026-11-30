// SPDX-License-Identifier: MIT
/**
 * A resumable frame scanner: push the bytes of a trajectory in chunks, get the
 * byte range of every complete frame back as it completes.
 *
 * Offsets are byte offsets from the start of the input, a leading UTF-8 BOM
 * included (the BOM is skipped, but its bytes count). The refs of any split of
 * the input equal the refs of one push of the whole input, and a cursor saved
 * with `cursor` resumes the scan: a new Scanner built from it is fed the bytes
 * from `cursor.offset` on.
 *
 * Every error is a FrameError: an unknown format, a bad cursor, `end()` before
 * the final push, and framing errors. The format `"lines-test"` is a test
 * machine, present only in test builds.
 */
import { requireModule } from "./module.js";
import type { RawScanner } from "./raw.js";

export interface ScanOptions {
  /** Prepended to the messages of this scanner's errors, as "name: message". */
  readonly name?: string;
}

/** A byte range [start, end) of the input. */
export interface ByteRange {
  readonly start: number;
  readonly end: number;
}

/**
 * One complete frame, numbered from 1 in file order. `start` is the first byte
 * of its first line and `end` the byte after the terminator of its last line.
 * `timestep` is the dump's TIMESTEP (null for formats without one), `header`
 * the governing header of an xdatcar frame (null otherwise), and `firstLine`
 * the 1-based line number of its first line.
 */
export interface FrameRef {
  readonly number: number;
  readonly start: number;
  readonly end: number;
  readonly timestep: number | null;
  readonly header: ByteRange | null;
  readonly firstLine: number;
}

/** The outcome of a finished scan, from `Scanner.end()`. */
export interface ScanEnd {
  /** The final push cut a frame that was still open, and dropped it. */
  readonly droppedTail: boolean;
  /** Complete frames emitted, numbered 1 to `frames`. */
  readonly frames: number;
}

/**
 * A scanner error. `frame` is the frame it names, or null when it names none
 * (an unknown format, a bad cursor, a misused scanner). `line` is the 1-based
 * file line the error was decided on, or null when no line decides it (no
 * complete frame, the frame-number limit, a cursor problem). `message` is the
 * scanner's text, prefixed with the scanner's `name` when it has one.
 */
export class FrameError extends Error {
  readonly frame: number | null;
  readonly line: number | null;

  constructor(message: string, frame: number | null, line: number | null = null) {
    super(message);
    this.name = "FrameError";
    this.frame = frame;
    this.line = line;
  }
}

/** Raises the message the last native call recorded, with its frame and line. */
function scanNative<T>(name: string, call: () => T, discard?: (value: T) => void): T {
  const result = call();
  const mod = requireModule();
  const message = mod.takeError();
  if (message !== "") {
    const frame = mod.takeErrorFrame();
    const line = mod.takeErrorLine();
    discard?.(result);
    throw new FrameError(
      name === "" ? message : `${name}: ${message}`,
      frame === 0 ? null : frame,
      line === 0 ? null : line,
    );
  }
  return result;
}

/** Seven numbers per frame, as the native side packs them: see bindings.cpp. */
const STRIDE = 7;

function decode(flat: Float64Array): FrameRef[] {
  const refs: FrameRef[] = [];
  for (let i = 0; i < flat.length; i += STRIDE) {
    const headerStart = flat[i + 4] as number;
    const timestep = flat[i + 3] as number;
    refs.push({
      number: flat[i] as number,
      start: flat[i + 1] as number,
      end: flat[i + 2] as number,
      timestep: Number.isNaN(timestep) ? null : timestep,
      header: headerStart < 0 ? null : { start: headerStart, end: flat[i + 5] as number },
      firstLine: flat[i + 6] as number,
    });
  }
  return refs;
}

// The native handle is freed when the Scanner is collected, as Atoms does.
const registry = new FinalizationRegistry<RawScanner>((raw) => {
  if (!raw.isDeleted()) {
    raw.delete();
  }
});

/**
 * A scanner over one input. `push` takes the next bytes of the input and returns
 * the frames they complete. An error stops the scanner: every later call throws
 * the same FrameError.
 */
export class Scanner {
  readonly #raw: RawScanner;
  readonly #name: string;
  readonly #token = {};
  #disposed = false;

  /**
   * @param format the layout: `"lammps-dump"` (or `"dump"`), `"extxyz"`, `"xdatcar"` (or
   *   `"vasp-xdatcar"`), or `"lines-test"` (the test machine, in test builds). The input must
   *   be that layout by its content (see `sniff`).
   * @param options see ScanOptions.
   * @param cursor the bytes of a cursor from `cursor`: the scan resumes there,
   *   and the next push must start at its offset.
   * @throws FrameError for an unknown format, or a cursor that is not a valid one of that format.
   */
  constructor(format: string, options: ScanOptions = {}, cursor?: Uint8Array) {
    const mod = requireModule();
    this.#name = options.name ?? "";
    this.#raw = scanNative(
      this.#name,
      () => new mod.Scanner(format, cursor ?? null),
      (raw) => raw.delete(),
    );
    registry.register(this, this.#raw, this.#token);
  }

  /**
   * Pushes the next bytes of the input. The Scanner holds the bytes after the
   * last complete line (a partial line, or a CR that may start a CRLF), so push
   * the bytes that come next, not the ones from `cursor.offset`. A Scanner
   * resumed from a cursor starts with nothing held: feed it from the cursor's
   * offset on. `final` is true on the last push: a frame still open then is
   * dropped (see `end`), and an input with no complete frame is an error.
   *
   * A chunk may be a view on the wasm heap, but not a view on the scanner's own
   * input buffer (the bytes a previous push held there): push a copy of those.
   *
   * @returns the frames this push completed, in file order.
   * @throws FrameError at the line that decides the error. The frames of this push
   *   before that line are not returned; resume from the last good cursor.
   */
  push(chunk: Uint8Array, final: boolean): FrameRef[] {
    const raw = this.#live();
    const mod = requireModule();
    let flat: Float64Array;
    if (chunk.buffer === mod.HEAPU8.buffer) {
      // A view on the wasm heap: the native side reads it by address, which
      // stays valid when the input buffer grows the heap.
      flat = scanNative(this.#name, () => raw.pushBytes(chunk, final));
    } else {
      // Copy into the reusable input buffer. Growing it can grow the heap, so
      // the heap view is fetched again after the call.
      const ptr = scanNative(this.#name, () => raw.inputBuffer(chunk.length));
      requireModule().HEAPU8.set(chunk, ptr);
      flat = scanNative(this.#name, () => raw.pushInput(chunk.length, final));
    }
    return decode(flat);
  }

  /**
   * The outcome of the final push. Throws a FrameError before the final push.
   */
  end(): ScanEnd {
    const raw = this.#live();
    return scanNative(this.#name, () => raw.end());
  }

  /** The cursor as bytes: save it, and pass it to a new Scanner to resume. */
  get cursor(): Uint8Array {
    const raw = this.#live();
    return scanNative(this.#name, () => raw.getCursor());
  }

  /** Frees the native scanner now, rather than when the garbage collector finds this one. */
  dispose(): void {
    if (this.#disposed) {
      return;
    }
    this.#disposed = true;
    registry.unregister(this.#token);
    if (!this.#raw.isDeleted()) {
      this.#raw.delete();
    }
  }

  #live(): RawScanner {
    if (this.#disposed) {
      throw new FrameError(
        this.#name === "" ? "scan: the Scanner is disposed" : `${this.#name}: the Scanner is disposed`,
        null,
      );
    }
    return this.#raw;
  }
}

/** The layouts sniffing names: LAMMPS dump, extended XYZ and XDATCAR. */
export type Layout = "lammps-dump" | "extxyz" | "xdatcar";

/**
 * The layout of the input, from its first bytes (the spec's format by content). A
 * Layout when decided; "undecided" when more bytes are needed (only without `final`);
 * "none" when the input is not a multi-frame layout. A UTF-8 BOM is skipped.
 * @throws FrameError when the native call fails.
 */
export function sniff(bytes: Uint8Array, final: boolean): Layout | "undecided" | "none" {
  const mod = requireModule();
  const layout = mod.sniff(bytes, final);
  const message = mod.takeError();
  if (message !== "") {
    throw new FrameError(message, null);
  }
  return layout as Layout | "undecided" | "none";
}

/**
 * The canonical text of one frame: each kept line as its content and one LF, the
 * XDATCAR header first. `bytes` is the whole input (the ref's offsets are file
 * offsets), `ref` a frame of a Scanner's push, and `format` its layout: "lammps-dump",
 * "extxyz" or "xdatcar".
 * @throws FrameError for a ref that is not of that layout, or that lies outside `bytes`.
 */
export function frameText(bytes: Uint8Array, ref: FrameRef, format: string): string {
  const mod = requireModule();
  const row = Float64Array.of(
    ref.number,
    ref.start,
    ref.end,
    ref.timestep ?? Number.NaN,
    ref.header?.start ?? -1,
    ref.header?.end ?? -1,
    ref.firstLine,
  );
  const text = mod.frameText(bytes, row, format);
  const message = mod.takeError();
  if (message !== "") {
    throw new FrameError(message, null);
  }
  return text;
}
