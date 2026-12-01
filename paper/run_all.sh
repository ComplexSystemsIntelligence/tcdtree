#!/usr/bin/env bash
# Recompute the paper on the public data with the tcdtree package (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
python run_all.py "$@"
