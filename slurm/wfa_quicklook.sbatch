#!/bin/bash
#SBATCH --partition=aiub
#SBATCH --job-name=wfa_quicklook
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
##SBATCH --reservation=aiub-prime
#SBATCH --output=wfa_quicklook_%j.out
#
# Quicklook overviews + movies for WFA results, on a compute node
# (2900x2900 maps with tens of scans are too heavy for a login node).
# Only cube folders whose movie is missing or older than their newest scan
# are (re)made.
#
#   sbatch /path/to/sst-wfa/slurm/wfa_quicklook.sbatch /path/to/wfa_out [/path/to/wfa_out_2 ...]
#
# Same environment variables as wfa_invert_array.sbatch (SST_WFA_DIR,
# CONDA_ENV); needs ffmpeg in the environment (conda-forge ffmpeg).
set -eo pipefail
[[ $# -ge 1 ]] || { echo "usage: sbatch wfa_quicklook.sbatch OUT_DIR [OUT_DIR ...]"; exit 1; }

SST_WFA_DIR=${SST_WFA_DIR:-/unibe/scratch/zbindenj/sst-wfa}
CONDA_ENV=${CONDA_ENV:-milne}

echo "Quicklooks on $SLURM_JOB_NODELIST, start $(date): $*"
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
set -u

python -u "$SST_WFA_DIR/wfa_quicklook.py" "$@" --movie --skip-existing
echo "End $(date)"
