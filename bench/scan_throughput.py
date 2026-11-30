#!/usr/bin/env python3
"""Frame scanner throughput (MB/s) on synthetic trajectories, through fastatoms' Python Scanner and a C++ bench.

Data: generated once and cached under --data-dir (default: fastatoms-scratch/bench-data, never the system drive).
    lammps-dump  a LAMMPS dump, 2000 atoms per frame (--size-mb, default 1024)
    extxyz       an extended XYZ file, 2000 atoms per frame
    lines-test   the C++ test machine's format (FASTATOMS_SCAN_TEST_FORMAT): a '---' closes each frame.
                 Harness test only.
Generation streams to disk one frame at a time; the file is never held in memory. A sidecar .json records the
parameters, and a cached file is reused only when they match.

Measurement, per format:
    whole   one push of the whole file, mmap'd. The binding should take the buffer without a copy; if it does not,
            the row says so and times the copy too.
    chunk   pushes of --chunk-mb (default 4), the unconsumed tail carried into the next push, as a streaming caller does
Each mode is timed around push() and end() only. Reads and the tail copy of chunk mode are inside the chunk timing.

Usage (run under memcap.sh; the Python runs are capped at 2000 MB):
    python bench/scan_throughput.py --formats lammps-dump,extxyz            # the real run, after the machines exist
    python bench/scan_throughput.py --formats lines-test --size-mb 10       # harness test
    python bench/scan_throughput.py --formats lammps-dump --gen-only        # generate and stop
    python bench/scan_throughput.py --formats lines-test --size-mb 10 --cpp build/bench/scan_throughput
        (--cpp: the binary from cmake -DFASTATOMS_BUILD_BENCH=ON; its rows are added to the table)
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "py"))  # scan_oracle_cli: the binding lookup and the cursor offset

from scan_oracle_cli import cursor_offset  # noqa: E402

DEFAULT_DATA_DIR = Path("/Volumes/Matee/Users/chazeon/Projects/fastatoms-scratch/bench-data")
GENERATOR = 1  # bump when the generated text changes: cached files of another generator are rewritten
ATOMS_PER_FRAME = 2000
MIN_FREE_BYTES = 10 * 10**9
MIB = 1 << 20
FORMATS = {"lammps-dump": "dump", "extxyz": "extxyz", "lines-test": "txt"}  # format: file extension


# -- generation ---------------------------------------------------------------------------------------------


def _random_positions(rng: random.Random, count: int) -> list[str]:
    """A pool of coordinate triples the frames cycle through: cheap to write, and the numbers still vary."""
    return [" ".join(f"{rng.uniform(0.0, 40.0):.6f}" for _ in range(3)) for _ in range(count)]


def write_lammps_dump(fh: BinaryIO, target: int, rng: random.Random) -> int:
    pool = _random_positions(rng, 4096)
    written, frame = 0, 0
    while written < target:
        head = (
            f"ITEM: TIMESTEP\n{frame * 10}\nITEM: NUMBER OF ATOMS\n{ATOMS_PER_FRAME}\n"
            "ITEM: BOX BOUNDS pp pp pp\n0.0 40.0\n0.0 40.0\n0.0 40.0\nITEM: ATOMS id type x y z\n"
        )
        rows = "".join(f"{i + 1} {1 + i % 3} {pool[(i + 7 * frame) % len(pool)]}\n" for i in range(ATOMS_PER_FRAME))
        chunk = (head + rows).encode("ascii")
        fh.write(chunk)
        written += len(chunk)
        frame += 1
    return frame


def write_extxyz(fh: BinaryIO, target: int, rng: random.Random) -> int:
    pool = _random_positions(rng, 4096)
    species = ("Fe", "O", "Mg", "Na")
    written, frame = 0, 0
    while written < target:
        head = (
            f"{ATOMS_PER_FRAME}\n"
            f'Lattice="40.0 0.0 0.0 0.0 40.0 0.0 0.0 0.0 40.0" Properties=species:S:1:pos:R:3 pbc="T T T" '
            f"Step={frame} Energy=-{1000 + frame % 97}.{frame % 1000:03d}\n"
        )
        rows = "".join(f"{species[i % 4]} {pool[(i + 7 * frame) % len(pool)]}\n" for i in range(ATOMS_PER_FRAME))
        chunk = (head + rows).encode("ascii")
        fh.write(chunk)
        written += len(chunk)
        frame += 1
    return frame


def write_lines_test(fh: BinaryIO, target: int, rng: random.Random) -> int:
    """Test-only: 50 lines per frame, the last one '---'. Lines are random, so no line is '!'-prefixed."""
    written, frame = 0, 0
    while written < target:
        lines = [f"row {frame} {k} {rng.randrange(10**6):06d}" for k in range(49)] + ["---"]
        chunk = ("\n".join(lines) + "\n").encode("ascii")
        fh.write(chunk)
        written += len(chunk)
        frame += 1
    return frame


GENERATORS = {
    "lammps-dump": write_lammps_dump,
    "extxyz": write_extxyz,
    "lines-test": write_lines_test,
}


def _check_data_dir(data_dir: Path) -> None:
    """Refuse a data dir on the system drive, and abort under MIN_FREE_BYTES free."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if os.stat(data_dir).st_dev == os.stat("/").st_dev:
        raise SystemExit(f"refusing: {data_dir} is on the system drive")
    free = shutil.disk_usage(data_dir).free
    if free < MIN_FREE_BYTES:
        raise SystemExit(f"aborting: {free / 1e9:.1f} GB free under {data_dir}, need {MIN_FREE_BYTES / 1e9:.0f} GB")


def ensure_data(fmt: str, size_mb: int, data_dir: Path) -> Path:
    """The file for fmt at size_mb, generated if the cache does not hold it. Returns its path."""
    target = size_mb * MIB
    path = data_dir / f"{fmt}-{size_mb}mb.{FORMATS[fmt]}"
    sidecar = path.with_suffix(path.suffix + ".json")
    params = {"format": fmt, "target_bytes": target, "generator": GENERATOR, "seed": 20260830}
    if path.exists() and sidecar.exists():
        cached = json.loads(sidecar.read_text())
        if cached.get("params") == params and path.stat().st_size == cached.get("bytes"):
            print(f"data: reusing {path} ({cached['bytes'] / MIB:.1f} MiB, {cached['frames']} frames)")
            return path
    _check_data_dir(data_dir)
    partial = path.with_suffix(path.suffix + ".partial")
    rng = random.Random(params["seed"])
    started = perf_counter()
    with open(partial, "wb", buffering=8 * MIB) as fh:
        frames = GENERATORS[fmt](fh, target, rng)
        size = fh.tell()
    os.replace(partial, path)
    sidecar.write_text(json.dumps({"params": params, "bytes": size, "frames": frames}, indent=2) + "\n")
    print(f"data: wrote {path} ({size / MIB:.1f} MiB, {frames} frames) in {perf_counter() - started:.1f} s")
    return path


# -- measurement --------------------------------------------------------------------------------------------


def measure_whole(api: Any, path: Path, fmt: str) -> dict[str, Any]:
    """One push of the whole file. Falls back to a bytes copy when the binding does not take a buffer."""
    copied = False
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        view = memoryview(mm)
        try:
            scanner = api.Scanner(format=fmt, cursor=None, name=path.name)
            t0 = perf_counter()
            try:
                refs = scanner.push(view, True)
            except TypeError:  # the binding takes bytes only: a copy, timed as part of the push
                copied = True
                scanner = api.Scanner(format=fmt, cursor=None, name=path.name)
                t0 = perf_counter()
                refs = scanner.push(bytes(view), True)
            scanner.end()
            elapsed = perf_counter() - t0
        finally:
            view.release()
    finally:
        mm.close()
    return {"seconds": elapsed, "frames": len(refs), "bytes": path.stat().st_size, "copied": copied}


def measure_chunks(api: Any, path: Path, fmt: str, chunk_bytes: int) -> dict[str, Any]:
    scanner = api.Scanner(format=fmt, cursor=None, name=path.name)
    frames, pending = 0, b""
    total = 0
    with open(path, "rb") as fh:
        t0 = perf_counter()
        while True:
            piece = fh.read(chunk_bytes)
            final = not piece
            total += len(piece)
            buf = pending + piece
            base = cursor_offset(scanner)
            refs = scanner.push(buf, final)
            frames += len(refs)
            pending = buf[cursor_offset(scanner) - base :]
            if final:
                break
        scanner.end()
        elapsed = perf_counter() - t0
    return {"seconds": elapsed, "frames": frames, "bytes": total, "copied": False}


def run_cpp(binary: Path, fmt: str, path: Path, mode: str, chunk_bytes: int) -> dict[str, Any]:
    """One row from the C++ bench, which prints `seconds frames bytes` for `whole|chunk <chunk-bytes>`."""
    out = subprocess.run(
        [str(binary), fmt, str(path), mode, str(chunk_bytes)],
        capture_output=True,
        text=True,
        check=True,
        timeout=3600,
    ).stdout.split()
    seconds, frames, size = float(out[0]), int(out[1]), int(out[2])
    return {"seconds": seconds, "frames": frames, "bytes": size, "copied": False}


def table(rows: list[dict[str, Any]]) -> str:
    head = f"{'impl':<8} {'format':<12} {'mode':<18} {'MiB':>9} {'seconds':>9} {'MB/s':>10} {'frames':>8}  note"
    lines = [head, "-" * len(head)]
    for row in rows:
        if "skip" in row:
            lines.append(
                f"{row['impl']:<8} {row['format']:<12} {row['mode']:<18} "
                f"{'':>9} {'':>9} {'':>10} {'':>8}  {row['skip']}"
            )
            continue
        mib = row["bytes"] / MIB
        mbs = mib / row["seconds"] if row["seconds"] > 0 else float("inf")
        note = "bytes copy (binding takes no buffer)" if row.get("copied") else ""
        lines.append(
            f"{row['impl']:<8} {row['format']:<12} {row['mode']:<18} {mib:>9.1f} {row['seconds']:>9.3f} "
            f"{mbs:>10.1f} {row['frames']:>8}  {note}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formats", default="lammps-dump,extxyz")
    parser.add_argument("--size-mb", type=int, default=1024)
    parser.add_argument("--chunk-mb", type=float, default=4.0)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--gen-only", action="store_true")
    parser.add_argument("--no-python", action="store_true", help="skip the Python binding rows")
    parser.add_argument("--cpp", type=Path, help="the C++ bench binary (cmake -DFASTATOMS_BUILD_BENCH=ON)")
    args = parser.parse_args(argv)

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        parser.error(f"unknown format(s): {', '.join(unknown)}")
    chunk_bytes = int(args.chunk_mb * MIB)

    paths = {fmt: ensure_data(fmt, args.size_mb, args.data_dir) for fmt in formats}
    if args.gen_only:
        return 0

    rows: list[dict[str, Any]] = []
    api = None
    if not args.no_python:
        try:
            from scan_oracle_cli import ScanApiMissing, scan_api

            api = scan_api()  # ScanApiMissing when the binding is not in the build
        except ScanApiMissing as exc:
            print(f"python rows skipped: {exc}", file=sys.stderr)
            api = None
    for fmt in formats:
        path = paths[fmt]
        for mode in ("whole", f"chunk-{args.chunk_mb:g}MB"):
            if api is not None:
                if mode == "whole":
                    row = measure_whole(api, path, fmt)
                else:
                    row = measure_chunks(api, path, fmt, chunk_bytes)
                rows.append({"impl": "python", "format": fmt, "mode": mode, **row})
            else:
                rows.append({"impl": "python", "format": fmt, "mode": mode, "skip": "no fastatoms scanner binding"})
            if args.cpp is not None:
                cpp_mode = "whole" if mode == "whole" else "chunk"
                row = run_cpp(args.cpp, fmt, path, cpp_mode, chunk_bytes)
                rows.append({"impl": "c++", "format": fmt, "mode": mode, **row})
    print()
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
