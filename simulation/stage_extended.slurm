#!/bin/bash
set -euo pipefail
stage=$1
root=$2
rate_energies=${3:-}
# --chdir points to the script directory; use it instead of the login CWD.
sweep="$PWD/sweep_extended.py"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=FALSE
module purge
if [[ $stage == track ]]; then
    if [[ -n ${MADAR_GPU_MODULES:-} ]]; then
        read -r -a modules <<<"$MADAR_GPU_MODULES"
    else
        modules=(intel_h200_gpu spack/1.2.2 gcc/14.1.0-ovqnd6e python/3.14.5-nj5yabx cuda/12.4)
    fi
    for m in "${modules[@]}"; do module load "$m"; done
    venv=${MADAR_GPU_VENV:-$HOME/venvs/cupy_madar_py3145_cuda124}
    source "$venv/bin/activate"
    exec python "$sweep" --root "$root" stage track --index "$SLURM_ARRAY_TASK_ID"
fi
module load amd_9655_cpu gcc/14.1.0 crpropa/3.2.1
cp39=${MADAR_CRPROPA_PYTHONPATH:-/apps/ku/amd_9655_cpu/gcc-14_1_0/crpropa/3.2.1/lib64/python3.9/site-packages}
py=${MADAR_CPU_PYTHON:-$HOME/venvs/crpropa_madar_py39/bin/python}
exec env -u PYTHONHOME PYTHONPATH="$cp39" OMP_NUM_THREADS=1 "$py" "$sweep" --root "$root" stage "$stage" --index "${SLURM_ARRAY_TASK_ID:-0}" --energies "$rate_energies"
