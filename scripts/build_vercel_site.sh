#!/usr/bin/env bash
# Build the real-data site for Vercel as Build Output API v3 (.vercel/output/static).
#
# Not part of the weekly harness: it reads the committed data/ CSVs, writes only under
# WORK_DIR and OUT_DIR, and never commits. Steps: import snapshot -> Season Lab (CPU) ->
# release -> validate -> web build (base "/") -> seal -> validate -> copy the sealed site.
# Prints the time of each step (seconds) so the slow parts are measured, not guessed.
#
# Also writes functions/api/mcp.func: the read-only MCP endpoint (web/mcp/) at /api/mcp.
#
# Usage: scripts/build_vercel_site.sh [WORK_DIR] [OUT_DIR]
#   WORK_DIR  scratch for var/ and releases (default: $RUNNER_TEMP or /tmp)/scvia-vercel
#   OUT_DIR   Build Output API folder (default: <repo>/.vercel/output)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${1:-${RUNNER_TEMP:-/tmp}/scvia-vercel}"
OUT_DIR="${2:-$REPO_ROOT/.vercel/output}"
SIMS="${SEASONLAB_SIMS:-20000}"
UV_RUN=(uv run --locked --no-sync)

if [ -e "$WORK_DIR" ]; then
  echo "WORK_DIR $WORK_DIR exists; use a new, empty folder" >&2
  exit 2
fi
mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"
export SCVIA_DATA_ROOT="$WORK_DIR/var"
export SCVIA_OUTPUT_ROOT="$WORK_DIR/dist"
export SCVIA_PUBLIC_BASE=/
cd "$REPO_ROOT"

declare -a TIMES=()
step() {  # step NAME CMD...
  local name="$1" t0 t1
  shift
  echo "::group::$name" >&2
  t0=$(date +%s)
  "$@"
  t1=$(date +%s)
  echo "::endgroup::" >&2
  TIMES+=("$name $((t1 - t0))")
}
json_field() {  # json_field FILE KEY.PATH
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): d=d[k]
print(d)' "$1" "$2"
}

step import "${UV_RUN[@]}" scvia import-legacy --source . --json >"$WORK_DIR/import.json"

SEASON="$(ls data/matches/matches_*.csv | sed -E 's/.*matches_([0-9]{4})\.csv/\1/' | sort -n | tail -1)"
LAB_DIR="$WORK_DIR/season-lab"
step season_lab "${UV_RUN[@]}" python -m supercoach_via.seasonlab.cli run --season "$SEASON" \
  --data-root "$SCVIA_DATA_ROOT" --sims "$SIMS" --cpu --out-dir "$LAB_DIR"

step release "${UV_RUN[@]}" scvia build-release --snapshot current --editorial off \
  --content-manifest config/public_content.toml --content-root . \
  --season-lab "$LAB_DIR/season_lab_${SEASON}.json" --json >"$WORK_DIR/release.json"
RELEASE_ID="$(json_field "$WORK_DIR/release.json" outputs.release_id)"
RELEASE_DIR="$SCVIA_OUTPUT_ROOT/releases/$RELEASE_ID"
step validate "${UV_RUN[@]}" scvia validate-release --release "$RELEASE_ID" --json >/dev/null

step web_build bash -c "cd web && SCVIA_RELEASE_DIR='$RELEASE_DIR/public' SCVIA_OUT_DIR='$WORK_DIR/web-dist' npm run build"
cp -a "$WORK_DIR/web-dist" "$RELEASE_DIR/site"
step seal "${UV_RUN[@]}" scvia seal-site --release "$RELEASE_ID" --json >/dev/null
step validate_sealed "${UV_RUN[@]}" scvia validate-release --release "$RELEASE_ID" --json >/dev/null

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
step copy cp -a "$RELEASE_DIR/site" "$OUT_DIR/static"
diff -r -q "$RELEASE_DIR/site" "$OUT_DIR/static"
printf '{"version":3}\n' >"$OUT_DIR/config.json"

# MCP endpoint at /api/mcp: a Node function that reads this release's JSON from the site.
FUNC_DIR="$OUT_DIR/functions/api/mcp.func"
mkdir -p "$FUNC_DIR"
cp web/mcp/core.mjs web/mcp/http.mjs web/mcp/readers.mjs web/mcp/vercel.mjs "$FUNC_DIR/"
printf '{"release_id":"%s"}\n' "$RELEASE_ID" >"$FUNC_DIR/release.json"
printf '{"runtime":"nodejs22.x","handler":"vercel.mjs","launcherType":"Nodejs"}\n' >"$FUNC_DIR/.vc-config.json"

FILES="$(find "$OUT_DIR/static" -type f | wc -l | tr -d ' ')"
BYTES="$(du -sb "$OUT_DIR/static" | cut -f1)"
echo "release $RELEASE_ID season $SEASON: $FILES files, $BYTES bytes -> $OUT_DIR"
echo "step seconds:"
printf '  %s\n' "${TIMES[@]}"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### Vercel site build"
    echo "Release \`$RELEASE_ID\`, season $SEASON: $FILES files, $BYTES bytes."
    echo
    echo "| Step | Seconds |"
    echo "|---|---:|"
    for t in "${TIMES[@]}"; do echo "| ${t% *} | ${t##* } |"; done
  } >>"$GITHUB_STEP_SUMMARY"
fi
