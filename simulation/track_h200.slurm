#!/bin/bash
#SBATCH --job-name=mono_proton_track
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail
if (( $# < 2 )); then
  echo "Usage: sbatch [site flags] track_h200.slurm rates.json queue.npz [track options]" >&2
  exit 2
fi
submit=${SLURM_SUBMIT_DIR:-$PWD}
cd -- "$submit"
bundle=${MADAR_PROTON_DIR:-$submit}
[[ -f "$bundle/run.py" ]] || { echo "Submit from madar_proton_pilot or set MADAR_PROTON_DIR." >&2; exit 2; }
rates=$1
queue=$2
shift 2
[[ $rates = /* ]] || rates="$submit/$rates"
[[ $queue = /* ]] || queue="$submit/$queue"
[[ -r $rates ]] || { echo "Rates JSON not readable on this node: $rates" >&2; exit 2; }
[[ ! -e $queue ]] || { echo "Refusing to overwrite an existing queue: $queue" >&2; exit 2; }
for arg do
  case $arg in
    --backend|--backend=*|--threads|--threads=*|--rates|--rates=*|--output|--output=*)
      echo "Set queue/rates positionally; benchmark backend and threads are managed by this launcher." >&2
      exit 2;;
  esac
done
module purge
if [[ -v MADAR_GPU_MODULES ]]; then
  read -r -a modules <<< "$MADAR_GPU_MODULES"
else
  modules=(intel_h200_gpu spack/1.2.2 gcc/14.1.0-ovqnd6e python/3.14.5-nj5yabx cuda/12.4)
fi
for m in "${modules[@]}"; do module load "$m"; done
venv=${MADAR_GPU_VENV:-$HOME/venvs/cupy_madar_py3145_cuda124}
[[ -f "$venv/bin/activate" ]] || { echo "Set MADAR_GPU_VENV to your working CuPy venv." >&2; exit 2; }
source "$venv/bin/activate"
module list 2>&1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=FALSE
threads=${SLURM_CPUS_PER_TASK:-4}
python "$bundle/run.py" self-test --backend both --threads "$threads"
exec python "$bundle/run.py" track "$@" --backend both --threads "$threads" \
  --rates "$rates" --output "$queue"
