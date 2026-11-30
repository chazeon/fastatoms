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

# Every matched line goes into ONE annotation, because GitHub shows at most
# 10 annotations per step and a few hidden errors would hide the rest. Each
# error keeps the "In file included from" lines just before it and the
# "note:" lines just after it, for context.
extract_errors() {
    awk '
        /^In file included from / { inc = inc $0 "\n"; next }
        inc != "" && /^ +from / { inc = inc $0 "\n"; next }
        # node --test marks a failing test "not ok" and "✖" and gives "expected"/"actual" values.
        /error|Error|undefined reference|fatal|FAIL|Failed|\*\*\*Exception|not ok|✖|expected|actual/ {
            printf "%s", inc; inc = ""
            print; want = 1; next
        }
        want && (/note:/ || /^In file included from /) { print; next }
        # The source snippet under a GCC error (a numbered line with a pipe,
        # then a caret line) sits between the error and its notes, so it
        # does not end the block.
        want && /^ *[0-9]* *\|/ { print; next }
        { want = 0; inc = "" }
    ' "$log"
}

max_lines=60
total=$(extract_errors | wc -l | tr -d ' ')
if (( total > 0 )); then
    matches=$(extract_errors | head -n "$max_lines")
    if (( total > max_lines )); then
        matches+=$'\n'"... $((total - max_lines)) more matching lines in the log"
    fi
    echo "::error title=$title::$(escape "$matches")"
fi

echo "::error title=$title (last 15 lines)::$(escape "$(tail -n 15 "$log")")"
