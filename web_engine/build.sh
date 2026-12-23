#!/bin/sh
# needs: pip install ziglang
set -e
cd "$(dirname "$0")"; OUT=${1:-../docs/engine}; mkdir -p $OUT
Z="python3 -m ziglang c++ -target wasm32-wasi -mexec-model=reactor -O3 -DNDEBUG -fno-exceptions -s"
$Z -msimd128 -ffp-contract=off engine.cpp -o $OUT/agents.wasm
$Z -fno-access-control -include no_files.hpp -I../third_party/connect4 solver_wasm.cpp ../third_party/connect4/Solver.cpp -o $OUT/solver.wasm
