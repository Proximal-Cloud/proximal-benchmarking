#!/usr/bin/env bash
# Loopback only. Use the same UI and catalog reader as the deployed Worker.
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH_CATALOG="${BENCH_CATALOG:-${BENCH_PUBLISH_HOME:-$PWD/.bench-publish}/catalog}"
cd web
[ -x node_modules/.bin/vite ] || npm ci
npm run build
exec npm run preview -- --strictPort --port "${BENCH_PORT:-8000}"
