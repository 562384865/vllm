#!/usr/bin/env bash
# Convenience wrapper for CLI validation through validate/run.sh.
set -euo pipefail
DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$DIR/run.sh" cli "$@"
