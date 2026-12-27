#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O2 -std=c++17 h19_local_engine_v2.cpp -o h19_local_engine_v2
# Standard Linux uses -llapack -lblas; Cray systems may use CC (dynamic libsci_gnu_mp)
if command -v CC >/dev/null 2>&1 && CC -O3 -std=c++17 -fopenmp h19_pdip.cpp -o h19_pdip 2>/dev/null; then
  echo "Compiled h19_pdip with Cray CC"
elif g++ -O3 -std=c++17 -fopenmp h19_pdip.cpp -o h19_pdip -llapack -lblas 2>/dev/null; then
  echo "Compiled h19_pdip with -llapack -lblas"
else
  echo "NOTE: Adjust BLAS/LAPACK link flags for h19_pdip.cpp on your platform (not needed to run verify_all_h19.py!)" >&2
  exit 1
fi
