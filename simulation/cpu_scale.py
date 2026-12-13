#!/usr/bin/env python3
"""Rerun the plotted Madar cases with the original OpenMP tracker, no GPU/finish."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
ENERGIES = (2, 20, 200)
COUNTS = (1_000, 10_000, 100_000, 1_000_000)
FIELDS = (.001, .01, .1, 1., 10.)
Z = (.001, .01, .1, 1.)
THREADS = (1, 2, 8, 16, 32, 64, 128)
PARTITIONS = ("prod", "gpu")
REQUIRED = ("run.py", "track_cpu.cpp", "pilot_core.h", "magnetic.h")


def read(p):
    return json.loads(p.read_text())


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def matrix(base):
    sources = ("proton_matrix", "proton_matrix_100k", "proton_matrix_extended")
    table = {}
    for name in sources:
        root = base / name
        m = read(root / "matrix.json")
        if m["schema"] != 1 or m["physics_redshift"] != 0:
            raise ValueError(f"Unexpected matrix format: {root}")
        for c in m["cases"]:
            e, n, b, z = (c[k] for k in ("proton_eev", "particles", "b_ng", "z_label"))
            if e not in ENERGIES or n not in COUNTS or b not in FIELDS or z not in Z:
                continue
            expected = ("proton_matrix_extended" if e == 200 or (e == 2 and n == 100_000)
                        else "proton_matrix_100k" if n == 100_000 else "proton_matrix")
            if name != expected:
                continue
            key = e, n, z, b
            if key in table:
                raise ValueError(f"Duplicate matrix case: {key}")
            field = m["fields"][f"{b:g}".replace(".", "p")]
            rates = root / "rates" / f"p{e:g}.json"
            table[key] = dict(case=c, matrix=name, root=str(root), rates=str(rates),
                              field=field, solver=m["solver_sha256"], seed=m["seed"],
                              step_mpc=m["step_mpc"], spacing_mpc=m["spacing_mpc"])
    keys = list(itertools.product(ENERGIES, COUNTS, Z, FIELDS))
    missing = [key for key in keys if key not in table]
    if missing:
        raise ValueError(f"{len(missing)} plotted cases not in manifests; first: {missing[0]}")
    rows = [dict(table[key], id=i) for i, key in enumerate(keys)]
    return rows


def output(out, partition, t, case):
    return out / partition / f"t{t}" / f"{case:03d}.json"


def values(raw, allowed, cast):
    chosen = tuple(dict.fromkeys(cast(v) for v in raw.split(",")))
    if not chosen or any(v not in allowed for v in chosen):
        raise ValueError(f"{raw!r} must select from {allowed}")
    return chosen


def submit(a, rows):
    partitions = values(a.partitions, PARTITIONS, str)
    threads = values(a.threads, THREADS + (4,), int)
    if a.case_ids and a.suite != "all":
        raise ValueError("Use --ids with the all suite")
    if a.suite == "smoke":
        # One small case per energy, not the most expensive CPU case.
        ids = [r["id"] for r in rows if (r["case"]["particles"], r["case"]["z_label"],
                                        r["case"]["b_ng"]) == (1000, .01, 1.)]
    else:
        ids = values(a.case_ids, range(len(rows)), int) if a.case_ids else range(len(rows))
    print(f"{len(ids)} cases x {len(threads)} thread counts x {len(partitions)} partitions; "
          f"{a.repeats} timed call(s) per case. Existing matching results are skipped.",
          flush=True)
    errors = []
    (a.out / "logs").mkdir(parents=True, exist_ok=True)
    for p, t in itertools.product(partitions, threads):
        todo = []
        for i in ids:
            f = output(a.out, p, t, i)
            if f.exists():
                old = read(f)
                if old["input"] != rows[i] or len(old["tracking_s"]) != a.repeats:
                    raise ValueError(f"{f}: different input or repeat count; choose another --out")
            else:
                todo.append(i)
        if not todo:
            continue
        argv = ["sbatch", "--parsable", f"--account={a.account}", f"--partition={p}",
                f"--job-name=cpu_scale_{p}_t{t}", "--nodes=1", "--ntasks=1",
                f"--cpus-per-task={t}", "--hint=nomultithread", f"--mem={a.mem}",
                f"--time={a.time}", f"--chdir={HERE}",
                f"--output={a.out}/logs/{p}_t{t}_%A_%a.log",
                f"--array={','.join(map(str,todo))}%{a.limit}"]
        if p == "gpu" and a.gpu_gres:
            argv.append(f"--gres={a.gpu_gres}")
        if not a.submit and not a.dry_run:
            argv.append("--test-only")
        argv += [str(HERE / "cpu_scale.slurm"), str(a.base), str(a.out), str(a.repeats)]
        print(shlex.join(argv), flush=True)
        if not a.dry_run:
            status = subprocess.run(argv).returncode
            if status:
                errors.append(f"{p}/{t}")
    if errors:
        raise ValueError(f"Slurm rejected: {', '.join(errors)}. Check messages above.")


def bound_cores(affinity):
    try:
        return {Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                .read_text().strip() for cpu in affinity}
    except FileNotFoundError:
        mapping = {}
        for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
            fields = dict(tuple(x.strip() for x in line.split(":", 1))
                          for line in block.splitlines() if ":" in line)
            if {"processor", "physical id", "core id"} <= fields.keys():
                mapping[int(fields["processor"])] = fields["physical id"], fields["core id"]
        if not set(affinity) <= mapping.keys():
            raise ValueError("Cannot verify physical-core affinity on this node")
        return {mapping[cpu] for cpu in affinity}


def run(a, row):
    # Import NumPy only on the compute node, using the same venv on both partitions.
    import numpy as np

    p = os.environ["SLURM_JOB_PARTITION"]
    threads = int(os.environ["SLURM_CPUS_PER_TASK"])
    if p not in PARTITIONS or threads not in THREADS + (4,):
        raise ValueError("Unexpected partition/thread allocation")
    affinity = sorted(os.sched_getaffinity(0))
    siblings = bound_cores(affinity)
    if len(siblings) != threads:
        raise ValueError(f"Expected {threads} bound physical cores, found {len(siblings)} "
                         f"(allowed logical CPUs {affinity})")
    dest = output(a.out, p, threads, row["id"])
    if dest.exists():
        prior = read(dest)
        if prior["input"] == row and len(prior["tracking_s"]) == a.repeats:
            print(f"Already recorded: {dest}", flush=True)
            return
        raise ValueError(f"Conflicting result: {dest}")
    # Guard against launching the same array twice while it is still running.
    import fcntl
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            raise ValueError(f"Output appeared concurrently: {dest}")

        c = row["case"]
        root = Path(row["root"])
        for name in REQUIRED:
            f = root / "solver" / name
            if digest(f) != row["solver"][name]:
                raise ValueError(f"Solver snapshot changed: {f}")
        field = Path(row["field"]["path"])
        if digest(field) != row["field"]["sha256"]:
            raise ValueError(f"Magnetic field grid changed: {field}")
        rates_path = Path(row["rates"])
        rates = read(rates_path)
        if (rates["energy_eev"] != c["proton_eev"] or rates["redshift"] != 0
                or rates["schema"] != 1 or rates["channels"] != ["CMB", "Gilmore12"]
                or len(rates["active_rate_per_mpc"]) != 2):
            raise ValueError(f"Wrong rates file: {rates_path}")
        spec = importlib.util.spec_from_file_location("pilot_solver", root / "solver/run.py")
        pilot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pilot)

        start = perf_counter()
        b, grid_n, field_f32_sha = pilot.get_field(str(field), c["b_ng"])
        inputs, channels = pilot.sample_inputs(c["particles"], rates["active_rate_per_mpc"],
                                               row["seed"])
        prep = perf_counter() - start
        input_sha = hashlib.sha256(memoryview(inputs).cast("B")).hexdigest()
        with tempfile.TemporaryDirectory(prefix="cpu_scale_") as tmp:
            start = perf_counter()
            cpu = pilot.CPU(tmp, threads)
            compile_s = perf_counter() - start
            times, outcomes, track_sha = [], None, None
            for r in range(a.repeats):
                tracks, timing = cpu.track(b, grid_n, row["spacing_mpc"], inputs, row["step_mpc"],
                                           pilot.KAPPA / c["proton_eev"], c["shell_mpc"],
                                           c["path_cap_mpc"])
                pilot.check_tracks(tracks, channels, c["shell_mpc"], c["path_cap_mpc"])
                outcome = [int(np.count_nonzero(tracks[:, 7] == k)) for k in range(3)]
                sha = hashlib.sha256(memoryview(tracks).cast("B")).hexdigest()
                if outcomes is not None and (outcome != outcomes or sha != track_sha):
                    raise ValueError("Identical CPU repeats produced different tracks")
                outcomes, track_sha = outcome, sha
                times.append(timing["wall_s"])
                print(f"{p} t={threads}, case {row['id']}, repeat {r+1}: {times[-1]:.6g} s",
                      flush=True)
                del tracks

        cpu_model = next((s.split(":", 1)[1].strip()
                          for s in Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")), "unknown")
        version = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
        record = dict(input=row, partition=p, threads=threads, node=socket.gethostname(),
                      cpu_model=cpu_model, affinity=affinity, cores_bound=len(siblings),
                      omp_bind=os.environ.get("OMP_PROC_BIND"), omp_places=os.environ.get("OMP_PLACES"),
                      job=os.environ.get("SLURM_JOB_ID", ""), gpus=os.environ.get("SLURM_JOB_GPUS", ""),
                      compiler=version, python=sys.version.split()[0], numpy=np.__version__,
                      tracking_s=times, prep_s=prep, compile_s=compile_s, counts=outcomes,
                      input_sha256=input_sha, cpu_tracks_sha256=track_sha,
                      field_f32_sha256=field_f32_sha, rate_file_sha256=digest(rates_path))
        with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as f:
            tmpfile = Path(f.name)
            json.dump(record, f, indent=2, allow_nan=False)
        try:
            tmpfile.replace(dest)
        finally:
            tmpfile.unlink(missing_ok=True)


def collect(a, rows):
    records = {}
    case_inputs = {}
    for p, t, row in itertools.product(PARTITIONS, sorted(THREADS + (4,)), rows):
        src = output(a.out, p, t, row["id"])
        if src.is_file():
            d = read(src)
            if d["input"] != row or d["threads"] != t or d["partition"] != p:
                raise ValueError(f"Result mismatch: {src}")
            signature = (d["input_sha256"], d["rate_file_sha256"], d["field_f32_sha256"])
            if case_inputs.setdefault(row["id"], signature) != signature:
                raise ValueError(f"Inputs differ across CPU runs for case {row['id']}")
            records[p, t, row["id"]] = d
    if not records:
        raise ValueError(f"No results in {a.out}")
    gpu = {}
    for name in {r["matrix"] for r in rows}:
        f = a.base / name / "results.csv"
        if not f.exists():
            continue
        with f.open(newline="") as stream:
            for c in csv.DictReader(stream):
                raw = c.get("h200_tracker_s")
                if c["status"] == "complete" and raw:
                    v = float(raw)
                    if math.isfinite(v) and v > 0:
                        gpu[name, c["id"]] = v
    counts = {}
    dest = a.out / "cpu_scaling.csv"
    with dest.open("w", newline="") as f:
        fields = ("case","matrix","proton_eev","particles","b_ng","z_label","partition",
                  "threads","node","cpu_model","compiler","python","numpy","job","gpus",
                  "cpu_first_s","cpu_median_s","all_times_s","prep_s","compile_s","cpu_scaling_vs_1",
                  "old_h200_s","h200_speedup_vs_cpu_first","shell","interaction","path_cap",
                  "same_outcomes_as_1","same_track_bytes_as_1","input_sha256","cpu_tracks_sha256")
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for (p,t,i), d in sorted(records.items()):
            r, n = d["input"], records.get((p,1,i))
            c = r["case"]
            g = gpu.get((r["matrix"],c["id"]))
            times = d["tracking_s"]
            med = statistics.median(times)
            meta = {k:d[k] for k in ("partition","threads","node","cpu_model","compiler","python",
                                    "numpy","job","gpus","prep_s","compile_s","input_sha256",
                                    "cpu_tracks_sha256")}
            w.writerow(dict(meta, case=i, matrix=r["matrix"],
                            **{k:c[k] for k in ("proton_eev","particles","b_ng","z_label")},
                            cpu_first_s=times[0],cpu_median_s=med,all_times_s=json.dumps(times),
                            cpu_scaling_vs_1=statistics.median(n["tracking_s"])/med if n else "",
                            old_h200_s=g or "",h200_speedup_vs_cpu_first=times[0]/g if g else "",
                            shell=d["counts"][0],interaction=d["counts"][1],path_cap=d["counts"][2],
                            same_outcomes_as_1=d["counts"]==n["counts"] if n else "",
                            same_track_bytes_as_1=d["cpu_tracks_sha256"]==n["cpu_tracks_sha256"] if n else ""))
            counts[p,t] = counts.get((p,t),0)+1
    for (p,t), n in sorted(counts.items()):
        print(f"{p:4s} t={t:2d}  {n:3d}/{len(rows)} cases")
    print(f"{len(records)} recorded CPU timings -> {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=HERE / "out")
    p.add_argument("--out", type=Path, default=HERE / "out/cpu_scaling")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("collect")
    s = sub.add_parser("submit")
    s.add_argument("suite", choices=("smoke","all"))
    s.add_argument("--ids", dest="case_ids")
    s.add_argument("--threads", default="1,2,8,16,32,64")
    s.add_argument("--partitions", default="prod,gpu")
    s.add_argument("--account", default="kuin0124")
    s.add_argument("--time", default="02:00:00")
    s.add_argument("--mem", default="8G")
    s.add_argument("--limit", type=int, default=1, help="concurrent cases per array")
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument("--gpu-gres", help="only if site requires an assigned GPU on gpu partition")
    mx = s.add_mutually_exclusive_group()
    mx.add_argument("--submit", action="store_true", help="actually submit; default is sbatch --test-only")
    mx.add_argument("--dry-run", action="store_true", help="print only; do not contact Slurm")
    r = sub.add_parser("run")
    r.add_argument("--case", type=int, required=True)
    r.add_argument("--repeats", type=int, required=True)
    a = p.parse_args()
    a.base, a.out = a.base.resolve(), a.out.resolve()
    try:
        rows = matrix(a.base)
        if a.cmd == "list":
            for row in rows:
                c = row["case"]
                print(row["id"], row["matrix"], *(c[k] for k in
                      ("proton_eev","particles","b_ng","z_label")))
        elif a.cmd == "submit":
            if a.limit < 1 or a.repeats < 1:
                raise ValueError("--limit and --repeats must be positive")
            submit(a, rows)
        elif a.cmd == "run":
            if not 0 <= a.case < len(rows) or a.repeats < 1:
                raise ValueError("Invalid case or repeat count")
            run(a, rows[a.case])
        else:
            collect(a, rows)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.exit(1, f"CPU scaling: {exc}\n")


if __name__ == "__main__":
    main()
