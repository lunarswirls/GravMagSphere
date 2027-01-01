#!/bin/bash
#SBATCH --job-name=gms_scale_10k
#SBATCH --partition=batch
#SBATCH --constraint=zen4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=scaling_10000_%j.log

# Submit from the checkout root with sbatch -A ACCOUNT diagnostics/native_high_degree/thread_scaling.sbatch
set -eo pipefail
module load GCC/14.2.0
module load matplotlib/3.10.3
export TMPDIR=$(mktemp -d "${SNIC_TMP:-/tmp}/gms-threads-${SLURM_JOB_ID}.XXXXXX")
export FC=gfortran MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/matplotlib"
export GRAVMAG_SPECTRAL_MAX_MIB="$SLURM_MEM_PER_NODE"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
date -Is
hostname
lscpu | grep -E 'Model name|Thread.s. per core|NUMA node'
gfortran --version | head -1
dir=diagnostics/native_high_degree
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    python -u "$dir/thread_scaling.py" "$dir/output/scaling_${SLURM_JOB_ID}"
cat "$dir/output/scaling_${SLURM_JOB_ID}/medians.csv"
date -Is
