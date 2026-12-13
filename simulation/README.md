# Madar proton sweep: 216 cases

| Axis | Values |
|---|---|
| RMS B (nG) | 0, 0.001, 0.01, 0.1, 1, 10 |
| Injected proton energy (EeV) | 2, 20 |
| Shell redshift label | 0.001, 0.01, 0.1, 1, 2, 4 |
| Injected protons | 1,000; 10,000; 1,000,000 |

Each case has a CPU and H200 tracking pass on identical inputs in one Slurm
task. Its dependent single-core CPU task runs native CRPropa/SOPHIA
at the tracked first-interaction candidates. One CPU job generates both rate
tables. Neutrino energies are outputs; nominal bands are centered on 100 PeV
and 1 EeV, with edges center × 10^(±0.25). All neutrinos above 100 TeV are
also summarized. Empty bins have no angle, not a zero angle.

## 1. Initialize and smoke test

Upload the ZIP into your existing madar_proton_pilot directory on Madar,
then run from that directory on the login node:

    unzip -n madar_proton_matrix.zip
    python3.9 proton_matrix/sweep.py init
    python3.9 proton_matrix/sweep.py submit smoke --dry-run
    python3.9 proton_matrix/sweep.py submit smoke

The five existing out/turbulence_sweep/grids/B*_n256_s43.npy files are
required; use init --grids /absolute/path if needed. The solver is copied
into out/proton_matrix/solver; earlier scripts and outputs are untouched.
The immutable design is recorded in matrix.json and matrix.csv under
out/proton_matrix. Job IDs appear in submitted.jsonl and in the terminal.
Use the printed sacct command. The smoke checks both proton energies,
zero field and nonzero turbulence. Keep the bundle and output tree in place
while jobs are pending.

Defaults: account kuin0124, CPU partition prod, GPU partition gpu,
one NVIDIA H200, four host cores and 24 GB for tracking, one CPU core and
12 GB for finishing. One GPU task and up to four CPU finish tasks run
concurrently per array. Use submit --help to override account, partitions,
GRES, walltime or concurrency. The wrapper uses the same CRPropa Python 3.9
and H200 CuPy environments as the earlier pilot. Override as needed via
MADAR_CPU_PYTHON, MADAR_CRPROPA_PYTHONPATH, MADAR_GPU_MODULES and MADAR_GPU_VENV.

## 2. Stress test before scaling

After smoke completion:

    python3.9 proton_matrix/sweep.py collect
    python3.9 proton_matrix/sweep.py submit stress

This tests 10,000 protons at 2 EeV, 10 nG, shell label 0.1. Before using
strong-field angles, compare default 0.025 Mpc steps with half the step:

    python3.9 proton_matrix/sweep.py --root out/proton_matrix_fine init --step 0.0125
    python3.9 proton_matrix/sweep.py --root out/proton_matrix_fine submit stress
    python3.9 proton_matrix/sweep.py --root out/proton_matrix_fine collect

Compare matching rows for parent outcomes and (where populated) angular
statistics. Rare target bins may have no detections even in a valid run.
The default step is a starting point, not a full-grid convergence claim.
Once both queues exist, compare the same parent tracks directly:

    "$HOME/venvs/crpropa_madar_py39/bin/python" proton_matrix/check_step.py \
      out/proton_matrix/cases/N10000_z0p1_p2_B10/queue.npz \
      out/proton_matrix_fine/cases/N10000_z0p1_p2_B10/queue.npz

If the step sensitivity matters for your science tolerance, create a fresh
root with the finer step and use that same root for all production cases.

## 3. Run in two waves

    python3.9 proton_matrix/sweep.py submit small

This covers up to 144 cases at 1k and 10k, skipping completed smoke/stress
cases. Once complete, collect and inspect cpu_tracker_s, h200_tracker_s,
and native_finish_s. As a rough starting point, use 100 times the
particle-dependent costs of the matching 10k case for 1M planning. Check the
partition limits and run one large case before the rest:

    python3.9 proton_matrix/sweep.py collect
    python3.9 proton_matrix/sweep.py submit large --ids 152 --dry-run
    python3.9 proton_matrix/sweep.py submit large --ids 152

Row 152 is 1M, 20 EeV, shell label 0.001, B=0.01 nG. Check its timing and
memory limits. When ready:

    python3.9 proton_matrix/sweep.py submit large

A completed matching 10k baseline is required for new 1M cases by default.
Use --ids to stage a subset or retry failed tasks, and --gpu-time / --cpu-time
to request more time if allowed. Default time limits per stage are 30 min
for small cases and 2 h for large. No second submission for the same case
while the first is still in flight. Already completed cases are skipped.
For a finish failure with an existing queue, use submit small --finish-only
--ids ID (or large for a 1M case) after the first attempt has ended. A timeout
is not a physics result. Expect about 4.8 GB of queue data plus logs and
small JSON files. Full daughter-event archives are not saved.

## 4. Compare

    python3.9 proton_matrix/sweep.py collect
    "$HOME/venvs/crpropa_madar_py39/bin/python" \
        proton_matrix/plot.py out/proton_matrix/results.csv

The CSV reports status, parent outcomes, actual neutrino medians, yields,
mean angles, angular quantiles, fractions within 1°, H200 kernel and wall
times, and separate CPU finish times. The two optional plots need NumPy and
Matplotlib and show target-bin angles, yields, and tracking speedup.
Tracking speedup includes H200 allocation and transfers. The separate
tracking-plus-finish ratio adds the same CPU finish to each tracker; it
does not include scheduler wait or all setup and I/O costs. These are
single timing samples. One grid seed does not measure field-to-field variance.

## Physics scope

This is the existing fixed-z=0, first-interaction pilot, not the full
cosmological CRPropa setup from the manuscript. Shell labels set only D_c(z)
using H_0=67.3, Omega_m=0.315 and Omega_Lambda=0.685. The pilot keeps its
D_c(z+0.2) accumulated-path cap; monitor cap losses. Interactions use present-day
photon backgrounds. There is no active redshift evolution, adiabatic energy
loss, repeated hadronic cascade or nuclear decay. The 256^3 grid at 0.2 Mpc
spacing repeats every 51.2 Mpc. The largest shell is about 7,343 Mpc, so
its field is heavily repeated. Use this as a controlled transport benchmark,
not a physical prediction of the angular distribution at z=4.

## Benchmark workflow



This directory contains the OpenMP and CUDA proton trackers, the CRPropa/SOPHIA CPU finishing workflow, and the Madar sweep and correctness scripts.
