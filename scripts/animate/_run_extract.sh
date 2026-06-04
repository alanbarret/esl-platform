#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
python3 scripts/animate/extract_v2.py "$@"
