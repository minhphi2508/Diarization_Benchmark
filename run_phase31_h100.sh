#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]] && command -v python3 >/dev/null; then
    exec python3 "$root/phase31/runner.py" --help
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "Phase 3.1 requires Linux x86_64 with an allocated NVIDIA H100." >&2
    exit 2
fi
if ! command -v uv >/dev/null; then
    uv_bin="${XDG_DATA_HOME:-$HOME/.local/share}/notex-phase31/bin"
    if [[ ! -x "$uv_bin/uv" ]]; then
        command -v curl >/dev/null || { echo "Install curl or make uv available on PATH." >&2; exit 2; }
        installer="$(mktemp)"
        trap 'rm -f -- "$installer"' EXIT
        curl --proto '=https' --tlsv1.2 --retry 3 -fsSL https://astral.sh/uv/0.13.13/install.sh -o "$installer"
        UV_UNMANAGED_INSTALL="$uv_bin" sh "$installer"
        rm -f -- "$installer"
        trap - EXIT
    fi
    export PATH="$uv_bin:$PATH"
fi
cd -- "$root"
export PYTHONUNBUFFERED=1
exec uv run --no-project --managed-python --python 3.12.16 python "$root/phase31/runner.py" "$@"
