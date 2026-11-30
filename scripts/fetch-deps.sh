#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Download the gemmi, vesin and spglib source trees into <deps-dir> and keep
# nothing else there, so the CI cache holds sources only.
#
#   scripts/fetch-deps.sh <deps-dir> <scratch-dir>
#
# FetchContent runs with FETCHCONTENT_BASE_DIR=<deps-dir>, from a throwaway
# configure in <scratch-dir>. Its <name>-subbuild and <name>-build directories
# record the generator of the run that made them, so they are deleted after the
# fetch. Build jobs never reuse them: they point FASTATOMS_<NAME>_SOURCE_DIR at
# the <name>-src trees instead.
set -euo pipefail

deps=${1:?usage: fetch-deps.sh <deps-dir> <scratch-dir>}
scratch=${2:?usage: fetch-deps.sh <deps-dir> <scratch-dir>}
repo="$(cd "$(dirname "$0")/.." && pwd)"
names=(gemmi vesin spglib)

have_all() {
    local n
    for n in "${names[@]}"; do
        [[ -d "$deps/$n-src" ]] || return 1
    done
}

if have_all; then
    echo "fetch-deps: source trees already present in $deps"
    exit 0
fi

rm -rf "$scratch"
mkdir -p "$deps" "$scratch"
cmake -S "$repo" -B "$scratch/configure" \
    -DFASTATOMS_BUILD_TESTS=OFF \
    -DFASTATOMS_BUILD_PYTHON=OFF \
    -DFETCHCONTENT_BASE_DIR="$deps"

# Keep only the source trees; drop the sub-build and build directories.
find "$deps" -mindepth 1 -maxdepth 1 ! -name '*-src' -exec rm -rf {} +

if ! have_all; then
    echo "fetch-deps: missing source trees in $deps" >&2
    ls -la "$deps" >&2
    exit 1
fi
echo "fetch-deps: cached sources in $deps"
ls "$deps"
