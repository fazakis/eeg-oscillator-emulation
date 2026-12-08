#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for item in table{1..4} s1 s3 s5 s6 s6b s7; do python "exhibits/$item.py"; done
for item in figure{1..3} relative s3b_maps; do "${FIG_PYTHON:-.venv-fig/bin/python}" "exhibits/$item.py"; done
python scripts/slope-maps.py
python exhibits/check.py
