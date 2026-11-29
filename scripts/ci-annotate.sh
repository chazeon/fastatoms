#!/usr/bin/env bash
# Turn a failed CI step's log into check-run annotations.
#
# Job logs need authentication to read, but annotations are public, so a
# failing step's first compiler/linker errors and the tail of its log are
# copied into annotations here.
#
#   scripts/ci-annotate.sh <log> <title>
set -uo pipefail

log=${1:?usage: ci-annotate.sh <log> <title>}
title=${2:?usage: ci-annotate.sh <log> <title>}

if [[ ! -f "$log" ]]; then
    echo "::warning title=$title::no log was written at $log"
    exit 0
fi

# Annotation messages must escape %, CR and LF.
escape() {
    local s=${1//%/%25}
    s=${s//$'\r'/%0D}
    s=${s//$'\n'/%0A}
    printf '%s' "$s"
}

grep -nE 'error|Error|undefined reference|fatal' "$log" | head -n 30 |
while IFS= read -r line; do
    echo "::error title=$title::$(escape "$line")"
done

echo "::error title=$title (last 15 lines)::$(escape "$(tail -n 15 "$log")")"
