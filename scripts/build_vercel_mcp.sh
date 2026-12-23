#!/usr/bin/env bash
# Build the read-only MCP endpoint (web/mcp/) for Vercel as Build Output API v3.
#
# Vercel hosts only /api/mcp. The site stays on GitHub Pages: at 91,554 files and 271 MB it
# is over the Vercel Hobby upload limits. The function reads its data from the live site, so
# a new Pages release needs no Vercel deploy. Not part of the weekly harness.
#
# Usage: scripts/build_vercel_mcp.sh [OUT_DIR]   (default: <repo>/.vercel/output; replaced)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/.vercel/output}"
FUNC_DIR="$OUT_DIR/functions/api/mcp.func"

rm -rf "$OUT_DIR"
mkdir -p "$FUNC_DIR"
cp "$REPO_ROOT"/web/mcp/{core,http,readers,vercel}.mjs "$FUNC_DIR/"
printf '{"runtime":"nodejs22.x","handler":"vercel.mjs","launcherType":"Nodejs"}\n' >"$FUNC_DIR/.vc-config.json"
printf '{"version":3}\n' >"$OUT_DIR/config.json"
echo "MCP endpoint /api/mcp -> $OUT_DIR"
