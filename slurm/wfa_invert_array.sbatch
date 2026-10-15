#!/bin/bash
#SBATCH --partition=aiub
#SBATCH --job-name=wfa_invert
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
##SBATCH --reservation=aiub-prime
#SBATCH --output=wfa_%A_%a.out
#
# Regularised WFA of SST/CRISP Ca II 8542 cubes as a Slurm job ARRAY: one
# cube per array task, each on a whole node. fullReg_wfa solves with
# OpenMP threads (Eigen) inside one process, so one cube cannot span
# nodes; several cubes run side by side instead.
#
# Usage (from the folder where the logs should go):
#   find /path/to/SST_data -name 'nb_8542*_im.fits' | sort > cubes8542.txt
#   sbatch --array=0-$(( $(wc -l < cubes8542.txt) - 1 )) \
#       /path/to/sst-wfa/slurm/wfa_invert_array.sbatch cubes8542.txt /path/to/wfa_out [wfa_invert options]
# e.g. options: --tchunk 12 --toverlap 4   --scans 0-9   --bin 2
# Memory: ~280 bytes per pixel and scan of a solve window (printed at the
# start); a 2900x2900 cube with 50 scans needs ~120 GB in one window --
# use --tchunk if the nodes have less. Throttle with --array=0-K%N.
#
# Paths (override with environment variables when submitting, e.g.
#   sbatch --export=ALL,FULLREG_DIR=/x/fullReg_wfa ...):
#   FULLREG_DIR    fullReg_wfa checkout, built with slurm/build_fullreg.sbatch
#   SST_WFA_DIR    this repository
#   CONDA_ENV      conda environment with numpy, scipy, astropy, matplotlib
set -eo pipefail

LIST=${1:?usage: sbatch --array=0-N wfa_invert_array.sbatch cubes.txt OUT_DIR [options]}
OUT=${2:?output directory missing}
shift 2
EXTRA=("$@")

FULLREG_DIR=${FULLREG_DIR:-/unibe/scratch/zbindenj/fullReg_wfa}
SST_WFA_DIR=${SST_WFA_DIR:-/unibe/scratch/zbindenj/sst-wfa}
CONDA_ENV=${CONDA_ENV:-milne}

CUBE=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$LIST")
[[ -n "$CUBE" && -f "$CUBE" ]] || { echo "ERROR: no cube for task $SLURM_ARRAY_TASK_ID in $LIST"; exit 1; }

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $SLURM_JOB_NODELIST, start $(date)"
echo "Cube:   $CUBE"
echo "Output: $OUT"

cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

# All CPUs of the node go to the solver's OpenMP threads; numpy single-threaded.
NT=${SLURM_CPUS_ON_NODE:-$(nproc)}
export OMP_NUM_THREADS=$NT
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FULLREG_DIR
echo "Threads: $NT"
set -u

[[ -n $(ls "$FULLREG_DIR"/WFA_fullReg*.so 2>/dev/null) ]] || {
    echo "ERROR: fullReg_wfa is not built in $FULLREG_DIR (run slurm/build_fullreg.sbatch)"; exit 1; }

python -u "$SST_WFA_DIR/wfa_invert.py" "$CUBE" --out "$OUT" --per-cube-dirs \
    --nthreads "$NT" --quicklook "${EXTRA[@]}" 2>&1 | grep --line-buffered -v '^line::init'

echo "End $(date)"
