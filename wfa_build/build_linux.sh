#!/usr/bin/env bash
# Build fullReg_wfa on Linux with its own setup.py (GCC + OpenMP), after
# checking what it needs and pointing it at Eigen.
#
#   wfa_build/build_linux.sh /path/to/fullReg_wfa
#
# Run it with the python you will run wfa_invert.py with (venv or conda
# env active), on the machine type you will run on: setup.py compiles
# with -march=native.
#
# Needs: numpy, cython; GCC >= 10 (setup.py uses -std=c++20); Eigen >= 3.4
# headers (3.3 breaks with C++20: std::result_of), from the active conda
# env ($CONDA_PREFIX) or the system. setup.py itself only looks in
# /usr/include/eigen3; the Eigen found here goes in front via CFLAGS.
set -euo pipefail

FR=$(cd "${1:-${FULLREG_DIR:-$HOME/fullReg_wfa}}" && pwd)
[ -f "$FR/src/REG.pyx" ] || { echo "$FR is not a fullReg_wfa checkout"; exit 1; }
PY=$(command -v python)
echo "fullReg : $FR"
echo "python  : $PY"
"$PY" -c "import numpy, Cython; print('numpy', numpy.__version__, '| cython', Cython.__version__)" \
    || { echo "install numpy and cython into this python first"; exit 1; }

# --- compiler
GCCV=$(gcc -dumpversion | cut -d. -f1)
echo "gcc     : $(gcc -dumpversion)"
[ "$GCCV" -ge 10 ] || { echo "need gcc >= 10 for -std=c++20 (module load gcc?)"; exit 1; }

# --- Eigen >= 3.4
EIGEN=""
for d in "${CONDA_PREFIX:-/nonexistent}/include/eigen3" /usr/include/eigen3 /usr/local/include/eigen3; do
    if [ -e "$d/Eigen/Core" ]; then EIGEN=$d; break; fi
done
[ -n "$EIGEN" ] || {
    echo "Eigen not found: conda install -c conda-forge 'eigen>=3.4'  (header-only)"; exit 1; }
# version macros: Eigen/src/Core/util/Macros.h (3.x), Eigen/Version (5.x)
VF="$EIGEN/Eigen/Version"; [ -f "$VF" ] || VF="$EIGEN/Eigen/src/Core/util/Macros.h"
EV=$(awk '/define EIGEN_(WORLD|MAJOR)_VERSION/ {printf "%s.", $3}' "$VF")
echo "eigen   : ${EV%.} ($EIGEN)"
case "${EV%.}" in
    3.[0-3]) echo "Eigen ${EV%.} breaks with -std=c++20 (std::result_of); use 3.4"; exit 1;;
esac

# --- build (setup.py first deletes old WFA_fullReg.*.so and src/REG.cpp)
export CFLAGS="-I$EIGEN ${CFLAGS:-}"
cd "$FR"
"$PY" setup.py build_ext --inplace > build_linux.log 2>&1 \
    || { grep -n -m 10 -i "error" build_linux.log; echo "build failed: $FR/build_linux.log"; exit 1; }
ls WFA_fullReg*.so

# --- smoke test: import; regularised solve with 1 and N threads agrees
"$PY" - <<'EOF'
import os, numpy as np, WFA_fullReg as T
rng = np.random.default_rng(1)
nt, ny, nx = 3, 40, 50
lhs = rng.uniform(0.5, 1.5, nt * ny * nx)
rhs = lhs * (100 + 20 * rng.standard_normal(nt * ny * nx))
r = [T.spatial_constraints_spat_time(ny, nx, nt, 1e-4, 1e-4, 1e-7, lhs, rhs, n, verbose=0)
     for n in (1, os.cpu_count())]
print(f"fullReg_wfa OK: mean {r[0].mean():.2f} G (input 100), "
      f"1 vs {os.cpu_count()} threads max diff {np.abs(r[0] - r[1]).max():.1e}")
EOF
