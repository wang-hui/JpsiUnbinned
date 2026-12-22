#!/bin/bash
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
exec python3 workflow.py "$@"
