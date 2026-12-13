#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/train_libero_mcc.sh" "$@"
