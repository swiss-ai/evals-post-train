#!/usr/bin/env bash
# Prints the tag that names the evaluation image by what it is built from:
# inputs-<sha256 of the `sha256sum` lines of the files listed in
# containers/eval-image-inputs.txt, in the order listed>. Commits with the same
# files get the same tag.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if command -v sha256sum >/dev/null; then sha=(sha256sum); else sha=(shasum -a 256); fi
files=()
# `|| [ -n ... ]`: a last line without a newline counts too.
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in '' | '#'*) ;; *) files+=("$line") ;; esac
done < containers/eval-image-inputs.txt
# On its own line: a missing file fails the script here, not inside the pipe below.
sums="$("${sha[@]}" "${files[@]}")"
digest="$(printf '%s\n' "$sums" | "${sha[@]}")"
echo "inputs-${digest%% *}"
