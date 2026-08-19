#!/usr/bin/env bash
# Launch the TuFT server with the example config in this directory.
#
# Default: CPU-only mode — no GPU needed. Sets TUFT_CPU_TEST=1 so both backends
# are CPU-compatible implementations (dummy numpy training + mock sampling).
#
#   ./examples/cpu_run/run_example.sh      # CPU-only, port 10610
#   ./examples/cpu_run/run_example.sh --port 10611   # extra flags pass through
#
# On a GPU machine, start the real backends (HF/FSDP + vLLM) with:
#
#   GPU=1 ./examples/cpu_run/run_example.sh
#
# Overridable via environment:
#   GPU       set to "1" to use real backends (default: 0 -> CPU mode)
#   TUFT_HOST host to bind (default: 127.0.0.1)
#   TUFT_PORT port to bind (default: 10610)
#   CONFIG    path to a different config file
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${CONFIG:-$SCRIPT_DIR/tuft_config.example.yaml}"
HOST="${TUFT_HOST:-127.0.0.1}"
PORT="${TUFT_PORT:-10610}"

if [[ "${GPU:-0}" == "1" ]]; then
    export TUFT_CPU_TEST=0
    MODE="real backends (GPU)"
else
    export TUFT_CPU_TEST=1
    MODE="CPU-only (dummy backends)"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "error: 'uv' not found. Install it first:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "error: config not found: $CONFIG" >&2
    exit 1
fi

echo "TuFT launching on ${HOST}:${PORT} in ${MODE} mode (config: ${CONFIG})"
exec uv run tuft launch --host "$HOST" --port "$PORT" --config "$CONFIG" "$@"