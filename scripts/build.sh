#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p generated/simulation
for lib in tracker robust; do
    g++ -O3 -march=native -fPIC -shared "simulation/$lib.cpp" -o "generated/simulation/$lib.so"
done
