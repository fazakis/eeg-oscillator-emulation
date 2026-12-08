#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
flags=(-std=c++17 -O3 -ffp-contract=off -shared -fPIC "-I${EIGEN_INCLUDE:-/usr/include/eigen3}")
g++ "${flags[@]}" octave-audit/code/kernel.cpp -o octave-audit/code/EKFOT.mex
g++ "${flags[@]}" endpoint-stability/code/trace.cpp -o endpoint-stability/code/trace.so
cp endpoint-stability/code/trace.so all-startup/code/trace.so
g++ "${flags[@]}" retest-proxies/gain.cpp -o retest-proxies/gain.so
