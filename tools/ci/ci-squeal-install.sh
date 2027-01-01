#!/usr/bin/env bash
# Unpack the pinned Squeal CLI for CI. Headless install: install.sh exits 1
# when no harness CLI is on the PATH, so CI uses the plugin bundle from the
# pinned source archive directly (same approach as darkhorse/remnic).
# Checksum first; all artifacts live under the per-run RUNNER_TEMP dir.
set -euo pipefail

: "${SQUEAL_PIN_SHA256:?set the pin in the workflow env}"
: "${RUNNER_TEMP:?}"
: "${GITHUB_RUN_ID:?}"

work="$RUNNER_TEMP/squeal-$GITHUB_RUN_ID"
mkdir -p "$work"
# A transient 504 from github.com failed the whole Squeal share run once on
# main (2026-12-23 01:23Z, curl exit 22). Retry before giving up; the
# checksum below still guards whatever we actually downloaded.
curl -fSL --retry 4 --retry-delay 2 --retry-all-errors -o "$work/squeal.tar.gz" \
  "https://github.com/hearsay-tools/squeal/archive/refs/tags/squeal--v0.2.0-beta.265.tar.gz"
(cd "$work" && printf '%s *%s\n' "$SQUEAL_PIN_SHA256" squeal.tar.gz | sha256sum -c)
tar -xzf "$work/squeal.tar.gz" -C "$work"

squeal_dir="$work/squeal-squeal-v0.2.0-beta.265"
node "$squeal_dir/plugins/claude-code/dist/cli/squeal.mjs" --version | grep -Fx "0.2.0-beta.265"
echo "SQUEAL_DIR=$squeal_dir" >> "$GITHUB_ENV"
echo "SQUEAL_CLI=$squeal_dir/plugins/claude-code/dist/cli/squeal.mjs" >> "$GITHUB_ENV"
