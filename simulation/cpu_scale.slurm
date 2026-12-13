#!/bin/bash
set -eo pipefail
module purge
case "$SLURM_JOB_PARTITION" in
  prod) module load amd_9655_cpu gcc/14.1.0 ;;
  gpu)  module load intel_h200_gpu spack/1.2.2 gcc/14.1.0-ovqnd6e ;;
  *) echo "Unexpected partition: $SLURM_JOB_PARTITION" >&2; exit 2 ;;
esac
PY=${MADAR_BENCH_PYTHON:-$HOME/venvs/crpropa_madar_py39/bin/python}
unset PYTHONHOME PYTHONPATH OMP_THREAD_LIMIT GOMP_CPU_AFFINITY
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=spread OMP_PLACES=cores
export CXX=g++
export OMP_DISPLAY_AFFINITY=${OMP_DISPLAY_AFFINITY:-FALSE}
module list 2>&1
exec srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
  "$PY" -B "$PWD/cpu_scale.py" --base "$1" --out "$2" run \
  --case "$SLURM_ARRAY_TASK_ID" --repeats "$3"
