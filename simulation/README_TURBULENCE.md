# Madar: 0 to 10 nG turbulent-field plots

This add-on uses the **existing first-interaction hybrid pilot**, at 200 EeV,
10,000 injected protons, redshift zero, a 20 Mpc shell, pilot particle seed 42,
and 100 TeV neutrino cut. No edits to the solver or previous results. Do not
substitute the full native CPU result for the zero-field hybrid point: the
native workflow includes decay and continuation behavior that the hybrid
does not model. The GPU/C++ comparison is transport only. The daughter step
uses the same native CPU SOPHIA finisher for each queue.

The 256³ periodic pilot grid has 0.2 Mpc spacing, 51.2 Mpc side, the reference
Kolmogorov index 5/3 and wavelengths 0.6–3.689 Mpc. Grid seed 43 follows the
reference replicate-1 convention. Generate one 1 nG RMS realization and scale
the exact same field vectors to all nonzero strengths. The (256^3) and
(1000^3) fields are not identical, even with the same seed. The former is a
controlled first sweep, not the full production field. Grid-node RMS is the
quoted field strength; interpolation can reduce RMS along a trajectory.
See the [CRPropa grid example](https://crpropa.github.io/CRPropa3/pages/example_notebooks/trajectories/trajectories.html).

## 1. Install the helpers, checking the zero-field baseline

Put both helper files next to `run.py` and `track_h200.slurm`, in the
existing Madar `madar_proton_pilot` directory. From that directory:

```bash
ls -lh out/rates.json out/straight_queue.npz out/straight_finish.{json,npz}
```

These are the completed hybrid outputs. Leave the `native_*` files as
separate controls. The path for every new output starts with
`out/turbulence_sweep/`.

## 2. Generate the five scaled grids on a CPU compute node

Use your existing CPU allocation (one core, about 4 GiB is ample for this
pilot grid), not the login node. If no allocation remains, use the same
CPU partition that worked for your CPU finish. In the CPU shell:

```bash
module purge
module load amd_9655_cpu gcc/14.1.0 crpropa/3.2.1
df -h .
bash turbulence_sweep.sh grids
```

Allow at least 2 GiB free for the grid batch: each output is about 201 MB,
plus temporary binary storage. The helper checks the export length, its RMS,
and CRPropa versus pilot-style field interpolation at test points, including
negative coordinates. If the binding lacks `dumpGrid`, stop and paste the
error; do not silently change the field or its units.

## 3. Test 10 nG on H200, then submit the other four strengths

From the pilot directory on Madar, read the submitted job ID(s):

```bash
bash turbulence_sweep.sh submit 10
# Replace JOBID with the printed ID before running:
sacct -j JOBID -o JobID,State,Elapsed,ExitCode
```

The launcher requests 1 H200, 4 CPU cores, 24 GiB host RAM, up to 30 min.
Check `slurm-JOBID.out` if Slurm doesn't report COMPLETED/0:0. Producing
the queue requires matched per-proton outcomes and CPU/GPU trajectories
within the pilot tolerance. There is no need to rerun zero field.

Use the **same 10 nG grid** and halve the step as a numerical check
(not a fair timing comparison):

```bash
STEP=0.025 bash turbulence_sweep.sh submit 10
# Once that second job completes:
env -u PYTHONHOME -u PYTHONPATH "$HOME/venvs/crpropa_madar_py39/bin/python" \
  turbulence_sweep.py check-step
```

Check the changed outcomes and paired angle differences against the
scale you need. If they are too large, use the finer step or halve again
before interpreting the plots. To use 0.025 for all cases, prefix `STEP=0.025`
for the remaining **submit, finish and plot** commands below.

```bash
bash turbulence_sweep.sh submit rest
squeue --me
# Put the four printed IDs, comma separated, after -j:
sacct -j JOB1,JOB2,JOB3,JOB4 -o JobID,State,Elapsed,ExitCode
```

## 4. Finish the five queues on the CPU

Use one CPU core in a live Slurm allocation; reload the modules if the shell
is new. Wait for all coarse jobs to complete before this step (or choose the
finer step consistently).

```bash
module purge
module load amd_9655_cpu gcc/14.1.0 crpropa/3.2.1
bash turbulence_sweep.sh finish
```

This reads the GPU queues and runs one native SOPHIA interaction per first
hit. It does not change any queue. Finer 10 nG queue needs no CPU finish
unless included in the final set.

## 5. Make the plots on Madar

If Matplotlib is not already installed in the Python 3.9 venv, install it
once using the same venv (prefer the Madar-approved wheel cache if needed):

```bash
v="$HOME/venvs/crpropa_madar_py39"
env -u PYTHONHOME -u PYTHONPATH "$v/bin/python" -c 'import matplotlib' ||
  env -u PYTHONHOME -u PYTHONPATH "$v/bin/python" -m pip install --only-binary=:all: 'matplotlib<3.10'
bash turbulence_sweep.sh plot
ls -lh out/turbulence_sweep/plots_n256_s43_h0.05/
```

Outputs: `field_comparison.png/.pdf` (yield, arrival-angle quantiles, tracker
timings and CPU finish timing), `neutrino_spectra.png/.pdf` (common log-energy
bins and neutrinos per proton per energy decade), and `summary.csv` (all
counts and timings). The zero-field angle is physically zero; machine
roundoff is plotted as zero on the symmetric log scale. The angle is the
daughter direction relative to the local outward shell normal, not the
proton's turn angle. First-hit ray angles count one per parent; neutrino angles
count all retained daughters. B values are labels, including the exact
zero-field control.

This plots a single realization. To make a claim about turbulence rather than
one realization, repeat with multiple independent grid seeds and compare
strengths within each seed. Repeated paired timed runs are needed for a
performance claim; the timing panel is a one-job measurement per field,
excludes compilation, and is not an end-to-end speedup.
