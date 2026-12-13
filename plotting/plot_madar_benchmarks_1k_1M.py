#!/usr/bin/env python3
"""Extra Madar figures from existing benchmark tables. No simulations are run."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ENERGIES = (2, 200)
COUNTS = (1_000, 10_000, 100_000, 1_000_000)
COUNT_LABELS = ("1k", "10k", "100k", "1M")
FIELDS = (.001, .01, .1, 1., 10.)
REDSHIFTS = (.001, .01, .1, 1.)
SHOW_CPU = (1, 32, 128)
KEYS = ("proton_eev", "particles", "b_ng", "z_label")
COLORS = {1: "#313696", 32: "#4575b4", 128: "#f46d43", "GPU": "#a50026"}
FINISH_COLUMNS = (
    "native_finish_with_geometry_s", "finish_s", "cpu_finish_s",
    "native_finish_s", "finish_time_s", "cpu_finish_wall_s",
)


def csv_rows(path, required):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        yield from reader


def key(row):
    e, n, b, z = (float(row[k]) for k in KEYS)
    if not n.is_integer():
        raise ValueError(f"Noninteger proton count: {n}")
    return (e, int(n), b, z)


def seconds(raw, zero=False):
    if raw is None or not str(raw).strip():
        return math.nan
    val = float(raw)
    return val if math.isfinite(val) and (val >= 0 if zero else val > 0) else math.nan


def load_cpu(path, z):
    cpu, gpu = defaultdict(dict), {}
    required = (*KEYS, "partition", "threads", "cpu_first_s", "cpu_median_s", "old_h200_s")
    for row in csv_rows(path, required):
        if row["partition"].strip() != "prod":
            continue
        k = key(row)
        if k[0] not in ENERGIES or k[1] not in COUNTS or k[2] not in FIELDS or k[3] != z:
            continue
        if (row.get("same_outcomes_as_1") or "").strip().lower() == "false":
            raise ValueError(f"CPU tracker outcomes differ from the 1-thread run: {k}")
        p = int(row["threads"])
        if p < 1 or p in cpu[k]:
            raise ValueError(f"Invalid or duplicate CPU result: {k}, {p} threads")
        cpu[k][p] = (seconds(row["cpu_first_s"]), seconds(row["cpu_median_s"]))
        g = seconds(row["old_h200_s"])
        if math.isfinite(g):
            if k in gpu and not math.isclose(gpu[k], g, rel_tol=1e-8):
                raise ValueError(f"Conflicting historical H200 timings for {k}")
            gpu[k] = g
    if not cpu:
        raise ValueError(f"No matching prod rows in {path} for z_s={z:g}.")
    return cpu, gpu


def source_matrix(e, n):
    return "proton_matrix_extended" if e == 200 or n == 100_000 else "proton_matrix"


def load_finish(base, override, z):
    finish = {}
    sources = [(base / n / "results.csv", n) for n in
               ("proton_matrix", "proton_matrix_extended")]
    if override:
        sources.append((override, None))
    for path, name in sources:
        if not path.is_file() and name:
            continue
        required = (*KEYS, "status") if name else (*KEYS, "finish_s")
        seen = set()
        for row in csv_rows(path, required):
            if name and row["status"].strip() != "complete":
                continue
            k = key(row)
            if k[0] not in ENERGIES or k[1] not in COUNTS or k[2] not in FIELDS or k[3] != z:
                continue
            if name and name != source_matrix(*k[:2]):
                continue
            cols = FINISH_COLUMNS if name else ("finish_s",)
            val = next((v for c in cols
                        if math.isfinite(v := seconds(row.get(c), zero=True))), math.nan)
            if k in seen:
                raise ValueError(f"{path}: duplicate finish case {k}")
            seen.add(k)
            if math.isfinite(val):
                finish[k] = val
    return finish


def save(fig, out, stem):
    for ext in ("pdf", "png"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, dpi=300)
        print(p)
    plt.close(fig)


def absolute(cpu, gpu, a):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True, constrained_layout=True)
    npoints = 0
    for ax, e in zip(axs, ENERGIES):
        for series in (*SHOW_CPU, "GPU"):
            y = []
            for n in COUNTS:
                k = (e, n, a.field, a.redshift)
                value = (gpu.get(k, math.nan) if series == "GPU"
                         else cpu.get(k, {}).get(series, (math.nan, math.nan))[0])
                y.append(value)
            npoints += sum(math.isfinite(v) for v in y)
            ax.plot(COUNT_LABELS, y, marker="s" if series == "GPU" else "o",
                    color=COLORS[series], ms=4, lw=1.3,
                    label="1 H200" if series == "GPU" else f"AMD {series} threads")
        ax.set(title=f"{e} EeV", xlabel="Injected protons", yscale="log")
        ax.grid(axis="y", which="both", alpha=.2)
    axs[0].set_ylabel("Tracking time [s]")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"$z_s$ = {a.redshift:g}, {a.field:g} nG\n"
                 "AMD: first tracker call | H200: allocation and transfers included")
    if not npoints:
        print("No measured timings for the chosen field; absolute plot is blank.")
    save(fig, a.output, "absolute_tracking_time")


def crossover(cpu, gpu, a):
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.55), sharey=True, constrained_layout=True)
    matrices, annotations = [], []
    for e in ENERGIES:
        mat = np.full((len(FIELDS), len(COUNTS)), np.nan)
        labels = {}
        for i, b in enumerate(FIELDS):
            for j, n in enumerate(COUNTS):
                k = (e, n, b, a.redshift)
                g = gpu.get(k)
                valid = [(ts[0], p) for p, ts in cpu.get(k, {}).items()
                         if math.isfinite(ts[0])]
                if g is not None and valid:
                    t, p = min(valid)
                    ratio = t / g
                    mat[i, j] = math.log2(ratio)
                    labels[i, j] = f"{p}t\n" + (f"H200 {ratio:.2g}×" if ratio > 1
                                                else f"AMD {1 / ratio:.2g}×" if ratio < 1
                                                else "Tie")
        matrices.append(mat)
        annotations.append(labels)
    finite = np.concatenate([m[np.isfinite(m)] for m in matrices])
    bound = max(1., float(np.max(np.abs(finite)))) if len(finite) else 1.
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e5e5e5")
    for e, ax, mat, labels in zip(ENERGIES, axs, matrices, annotations):
        im = ax.imshow(mat, cmap=cmap, vmin=-bound, vmax=bound, aspect="auto",
                       origin="lower", interpolation="nearest")
        for i in range(len(FIELDS)):
            for j in range(len(COUNTS)):
                v = mat[i, j]
                ax.text(j, i, labels.get((i, j), "n/a"), ha="center", va="center",
                        fontsize=6.5, color="white" if abs(v) > .65 * bound else "black")
        ax.set(title=f"{e} EeV", xlabel="Injected protons")
        ax.set_xticks(range(len(COUNTS)), COUNT_LABELS)
        ax.set_yticks(range(len(FIELDS)), [f"{b:g}" for b in FIELDS])
    axs[0].set_ylabel("RMS field [nG]")
    fig.colorbar(im, ax=list(axs), label=r"$\log_2(T_{\rm AMD,min}/T_{\rm H200})$", shrink=.86)
    fig.suptitle(f"CPU–H200 crossover at $z_s$ = {a.redshift:g}\n"
                 "Cell labels: fastest measured AMD thread count and faster tracker")
    save(fig, a.output, "cpu_h200_crossover")

def duration(t):
    if t >= 1000:
        return f"{t:.0f} s"
    if t < 1:
        value = f"{t * 1000:.2f}".rstrip("0").rstrip(".")
        return f"{value} ms"
    value = f"{t:.2f}".rstrip("0").rstrip(".")
    return f"{value} s"

def pipeline(cpu, gpu, finish, a):
    """Four specified workloads, with one stacked bar per backend."""
    examples, missing = [], []
    for e in ENERGIES:
        for n in (1_000, 1_000_000):
            k = (e, n, a.field, a.redshift)
            t = cpu.get(k, {}).get(a.pipeline_threads, (math.nan, math.nan))[0]
            g, f = gpu.get(k), finish.get(k)
            examples.append((e, n, t, g, f))
            absent = [label for label, ok in (
                (f"AMD {a.pipeline_threads}t", math.isfinite(t)),
                ("H200", g is not None), ("CPU finish", f is not None)
            ) if not ok]
            if absent:
                missing.append(f"{e} EeV, {n:,} protons: missing {', '.join(absent)}")
    if missing:
        for note in missing:
            print(note)
        print("Not drawing the eight-bar comparison without all four matched workloads.")
        return False
    fig, ax = plt.subplots(figsize=(9.5, 4.65), constrained_layout=True)
    rows, labels = [], []
    for i, (e, n, t, g, f) in enumerate(examples):
        for j, (method, tracker) in enumerate(((f"AMD {a.pipeline_threads}t", t), ("H200", g))):
            y = 3 * i + j
            rows.append(y)
            labels.append(f"{e} EeV, {n:,} | {method}")
            total = tracker + f
            ax.barh(y, tracker, color="#4575b4", label="Tracking" if y == 0 else None)
            ax.barh(y, f, left=tracker, color="#f6c85f", label="CPU finish" if y == 0 else None)
            ax.annotate(
                f"Finish: {duration(f)}", xy=(total, y),
                xytext=(5, 0), textcoords="offset points",
                va="center", ha="left", fontsize=7,
                annotation_clip=False, clip_on=False,
            )
    ax.set_yticks(rows, labels, fontsize=8)
    ax.invert_yaxis()
    xmax = max(max(t, g) + f for _, _, t, g, f in examples)
    ax.set_xscale("symlog", linthresh=1e-3, subs=range(2, 10))
    ax.set_xlim(0, 20 * xmax)
    ax.set_xlabel("Estimated time [s]")
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="major", color="0.75", linewidth=0.7)
    ax.grid(axis="x", which="minor", color="0.90", linewidth=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False)
    fig.suptitle(f"Estimated pipeline times at $z_s$ = {a.redshift:g}, {a.field:g} nG\n"
                 "Same measured CPU finishing time added to both tracking paths")
    save(fig, a.output, "estimated_pipeline_times_1k_1M")
    return True


def efficiency(cpu, a):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True, constrained_layout=True)
    threads = sorted({p for timings in cpu.values() for p in timings})
    for ax, e in zip(axs, ENERGIES):
        for n, label in zip(COUNTS, COUNT_LABELS):
            r = cpu.get((e, n, a.field, a.redshift), {})
            one = r.get(1, (math.nan, math.nan))[1]
            y = [100 * one / (p * r.get(p, (math.nan, math.nan))[1]) for p in threads]
            ax.plot(threads, y, "o-", ms=3.4, label=label)
        ax.axhline(100, color="0.45", ls="--", lw=.9)
        ax.set(xscale="log", title=f"{e} EeV", xlabel="AMD OpenMP threads")
        ax.set_xticks(threads, [str(p) for p in threads])
        ax.grid(axis="y", alpha=.23)
    axs[0].set_ylabel("Parallel efficiency [%]")
    axs[0].legend(title="Injected protons", fontsize=7, frameon=False)
    fig.suptitle(f"OpenMP tracking efficiency at $z_s$ = {a.redshift:g}, {a.field:g} nG")
    save(fig, a.output, "openmp_efficiency")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("out"), help="Sweep tables parent")
    p.add_argument("--cpu-csv", type=Path, help="Override out/cpu_scaling/cpu_scaling.csv")
    p.add_argument("--redshift", type=float, choices=REDSHIFTS, default=.1)
    p.add_argument("--field", type=float, choices=FIELDS, default=1.)
    p.add_argument("--pipeline-threads", type=int, default=32)
    p.add_argument("--finish-csv", type=Path,
                   help="Optional measured finish time override: proton_eev,particles,b_ng,z_label,finish_s")
    p.add_argument("--efficiency", action="store_true", help="Plot efficiency even if finishing data exist")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.pipeline_threads < 1:
        p.error("--pipeline-threads must be positive")
    a.output = a.output or a.base / "benchmark_extra" / f"z{a.redshift:g}_B{a.field:g}"
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    try:
        cpu, gpu = load_cpu(a.cpu_csv or a.base / "cpu_scaling/cpu_scaling.csv", a.redshift)
        a.output.mkdir(parents=True, exist_ok=True)
        absolute(cpu, gpu, a)
        crossover(cpu, gpu, a)
        finish = load_finish(a.base, a.finish_csv, a.redshift)
        made_pipeline = pipeline(cpu, gpu, finish, a)
        if not made_pipeline or a.efficiency:
            efficiency(cpu, a)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Plotting error: {exc}\n")


if __name__ == "__main__":
    main()
