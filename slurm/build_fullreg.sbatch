#!/bin/bash
#SBATCH --partition=aiub
#SBATCH --job-name=build_fullreg
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
##SBATCH --reservation=aiub-prime
#SBATCH --output=build_fullreg_%j.out
#
# Build fullReg_wfa ON A COMPUTE NODE: its setup.py compiles with
# -march=native, so a build on a different CPU type (e.g. the login node)
# can crash with "illegal instruction" on the nodes. Run once (and again if
# the nodes are of another CPU generation).
#
#   sbatch /path/to/sst-wfa/slurm/build_fullreg.sbatch
#
# Same environment variables as wfa_invert_array.sbatch. Needs Eigen >= 3.4
# in the env (conda install -c conda-forge 'eigen>=3.4') and gcc >= 10
# (otherwise add e.g. `module load GCC`).
set -eo pipefail

FULLREG_DIR=${FULLREG_DIR:-/unibe/scratch/zbindenj/fullReg_wfa}
SST_WFA_DIR=${SST_WFA_DIR:-/unibe/scratch/zbindenj/sst-wfa}
CONDA_ENV=${CONDA_ENV:-milne}

echo "Build on $SLURM_JOB_NODELIST, start $(date)"
source ~/.bashrc
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u

bash "$SST_WFA_DIR/wfa_build/build_linux.sh" "$FULLREG_DIR"
echo "End $(date)"
