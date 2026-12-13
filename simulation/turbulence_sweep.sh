#!/usr/bin/env bash
# Run as: bash turbulence_sweep.sh MODE [10|rest|all]
set -euo pipefail
mode=${1:-}
which_cases=${2:-all}
case "$which_cases" in
  10) tags=(10);;
  rest) tags=(0p001 0p01 0p1 1);;
  all) tags=(0p001 0p01 0p1 1 10);;
  *) echo "Use 10, rest, or all" >&2; exit 2;;
esac
N=${N:-256}
GRID_SEED=${GRID_SEED:-43}
STEP=${STEP:-0.05}
root=out/turbulence_sweep
[[ -f run.py && -f track_h200.slurm && -f turbulence_sweep.py ]] || {
  echo "Run from madar_proton_pilot, with both sweep helpers alongside run.py." >&2; exit 2;
}
cp39=/apps/ku/amd_9655_cpu/gcc-14_1_0/crpropa/3.2.1/lib64/python3.9/site-packages
py="$HOME/venvs/crpropa_madar_py39/bin/python"
cpu_python() {
  env -u PYTHONHOME PYTHONPATH="$cp39" OMP_NUM_THREADS=1 "$py" "$@"
}
need_cpu() {
  [[ -n ${SLURM_JOB_ID:-${SLURM_JOBID:-}} ]] || {
    echo "Run this mode inside a Slurm CPU compute-node allocation." >&2; exit 2;
  }
}
case "$mode" in
  grids) need_cpu; cpu_python turbulence_sweep.py grids --n "$N" --grid-seed "$GRID_SEED" --tags "${tags[@]}";;
  submit)
    [[ -s out/rates.json ]] || { echo "Missing out/rates.json." >&2; exit 2; }
    for tag in "${tags[@]}"; do
      g="$root/grids/B${tag}_n${N}_s${GRID_SEED}.npy"
      q="$root/B${tag}_n${N}_s${GRID_SEED}_h${STEP}_queue.npz"
      [[ -s "$g" ]] || { echo "Missing $g." >&2; exit 2; }
      [[ ! -e "$q" ]] || { echo "Queue already exists: $q. No jobs submitted by this invocation." >&2; exit 2; }
    done
    for tag in "${tags[@]}"; do
      g="$root/grids/B${tag}_n${N}_s${GRID_SEED}.npy"
      q="$root/B${tag}_n${N}_s${GRID_SEED}_h${STEP}_queue.npz"
      job=$(sbatch --parsable --account="${MADAR_ACCOUNT:-kuin0124}" track_h200.slurm \
        out/rates.json "$q" --particles 10000 --shell-mpc 20 \
        --seed 42 --field "$g" --spacing-mpc 0.2 --step-mpc "$STEP")
      printf '%s nG tag -> Slurm job %s\n' "$tag" "$job"
    done
    ;;
  finish)
    need_cpu
    for tag in "${tags[@]}"; do
      stem="$root/B${tag}_n${N}_s${GRID_SEED}_h${STEP}"
      [[ -s "${stem}_queue.npz" ]] || { echo "Queue not ready: ${stem}_queue.npz" >&2; exit 2; }
      if [[ -s "${stem}_finish.json" && -s "${stem}_finish.npz" ]]; then
        echo "Reusing existing finish: $stem"; continue
      fi
      [[ ! -e "${stem}_finish.json" && ! -e "${stem}_finish.npz" ]] || {
        echo "Incomplete finish outputs for $stem; preserve and move them before retrying." >&2; exit 2;
      }
      cpu_python run.py finish --queue "${stem}_queue.npz" \
        --output "${stem}_finish.json" --events "${stem}_finish.npz"
    done
    ;;
  plot)
    env -u PYTHONHOME -u PYTHONPATH "$py" turbulence_sweep.py plot --n "$N" --grid-seed "$GRID_SEED" --step "$STEP"
    ;;
  *) echo "Usage: bash turbulence_sweep.sh grids|submit|finish|plot [10|rest|all]" >&2; exit 2;;
esac
