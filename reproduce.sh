#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-python3}

"$py" plotting/plot_madar_analytic.py --base data \
  --lengths data/interaction_lengths_CMB_Gilmore12_0-6_z_0.1-1000_EeV.csv \
  --output figures/angular
"$py" plotting/plot_cpu_scaling_2x2.py data/cpu_scaling.csv \
  --output figures/cpu_scaling
"$py" plotting/plot_madar_crossover_3energies.py --cpu-csv data/cpu_scaling.csv \
  --redshift 1 --no-title --output figures/crossover
"$py" plotting/plot_madar_benchmarks_1k_1M.py --base data \
  --cpu-csv data/cpu_scaling.csv --redshift 1 --field 0.1 --output figures/pipeline

test -s figures/pipeline/estimated_pipeline_times_1k_1M.pdf
