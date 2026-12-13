# Madar proton tracking benchmark: 240 cases

This benchmark compares matched OpenMP and CUDA first-interaction proton tracking, followed by CRPropa 3.2.1/SOPHIA event generation and neutrino processing on the CPU.

| Axis | Values |
|---|---|
| Injected proton energy (EeV) | 2, 20, 200 |
| Injected protons | 1,000; 10,000; 100,000; 1,000,000 |
| RMS magnetic field (nG) | 0.001, 0.01, 0.1, 1, 10 |
| Observer-shell redshift label | 0.001, 0.01, 0.1, 1 |

The release combines 120 base cases, 20 additional 20 EeV cases at 100,000 protons, and 100 extended cases covering 2 EeV at 100,000 protons and all 200 EeV workloads. The zero-field control is separate from the 240-case production sweep.

## Reproduce the paper figures

From the **repository root**, using Python 3.13 as in the plotting environment:

```bash
python3.13 -m venv "$HOME/.venvs/madar-plots"
"$HOME/.venvs/madar-plots/bin/python" -m pip install -r environment/requirements-plot.txt
PYTHON="$HOME/.venvs/madar-plots/bin/python" bash reproduce.sh
```

The script reads the archived data in `data/` and writes PDFs and PNGs under `figures/`. No Slurm allocation, GPU, or CRPropa installation is needed to regenerate the figures. Keep the split results CSVs and `data/cpu_scaling.csv`: the current plotters read them directly. The combined 240-case table and manifest are convenient for analysis and inspection.

## Rerun the simulations on Madar

Run the commands below from **`simulation/`**. The production sweep requires five pre-generated field grids in `out/turbulence_sweep/grids/`. See [field generation and step-size validation](README_TURBULENCE.md) for setup. Use a fresh output tree; the matrix indices in this release differ from the original 216-case pilot. The Slurm wrappers assume access to the Madar CPU and H200 software environments. Set `MADAR_ACCOUNT` to an account you can submit under and review the local partition, GPU resource, and wall-time settings.

### Initialize and check the submission plan

```bash
cd simulation
python3.9 sweep.py init
python3.9 sweep_100k.py init
python3.9 sweep_extended.py init

python3.9 sweep.py submit smoke --dry-run
python3.9 sweep_100k.py submit smoke --dry-run
python3.9 sweep_extended.py submit smoke --dry-run
```

The initializers should report **120**, **20**, and **100** cases. The two supplemental sweeps reuse the base solver snapshot, so initialize the base sweep first. Dry runs print Slurm commands without submitting jobs. To run a smoke test, remove `--dry-run` from that command and wait for the tracking and finishing jobs to complete.

### Run and collect

Start with `python3.9 sweep.py submit small` for the 1,000- and 10,000-proton base cases. After they finish, run `python3.9 sweep.py collect`, then `python3.9 sweep.py submit large` for the million-proton cases. The base launcher requires matching completed 10,000-proton cases before submitting new million-proton cases.

Use `submit all` for `sweep_100k.py` and `sweep_extended.py` after checking each smoke test. Check `submit --help` for concurrency and wall-time options; some CPU finishing jobs can take hours. Use the current `matrix.csv` if selecting cases with `--ids`. Do not resubmit jobs that are still running.

After the jobs finish, collect each sweep:

```bash
python3.9 sweep.py collect
python3.9 sweep_100k.py collect
python3.9 sweep_extended.py collect
```

New results go under `simulation/out/`; these commands do not overwrite the archived paper tables under `data/`. For a separate OpenMP scaling run on the `prod` partition, use `cpu_scale.py`. The command below only prints the submission plan; review it before replacing `--dry-run` with `--submit`.

```bash
python3.9 cpu_scale.py submit smoke --partitions prod \
  --threads 1,2,4,8,16,32,64,128 --dry-run
```

### Code and validation

- `run.py`, `track_cpu.cpp`, `track_gpu.cu`, `pilot_core.h`, and `magnetic.h` implement the solver and shared tracking logic.
- `test_pilot.py` and `native_reference.py` provide correctness checks. Run `python -m unittest test_pilot` from `simulation/` in the configured simulation environment.
- The default tracking step is 0.025 Mpc. The documented step-size check covers a separate high-field case; it does not establish convergence across the full matrix.

## What the results measure

The benchmark tracks protons until the first sampled interaction, observer-shell crossing, or accumulated path cap. The shell label sets the comoving radius; the path cap uses the distance corresponding to the label plus 0.2. Interaction rates use present-day backgrounds at physical redshift zero. There is no active cosmological evolution, adiabatic energy loss, or repeated hadronic cascade. The (256^3) magnetic grid has 0.2 Mpc spacing and repeats every 51.2 Mpc.

Neutrino energies are outputs. The nominal target-bin centers are 100 PeV, 1 EeV, and 10 EeV for the three proton energies, with half-width 0.25 dex. An empty bin has no mean angle.

H200 tracking time includes allocation, transfers, and kernel execution. CPU finishing is timed separately. The estimated two-stage runtime adds the same measured CPU finishing time to each tracking path; it excludes scheduler wait, setup, compilation, and final output writes. The reported timings are single samples, and the field sweep uses one magnetic realization.
