#!/usr/bin/env python3
"""Three-energy AMD/H200 crossover maps from existing Madar timing records."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ENERGIES = (2, 20, 200)
COUNTS = (1_000, 10_000, 100_000, 1_000_000)
COUNT_LABELS = ("1k", "10k", "100k", "1M")
FIELDS = (.001, .01, .1, 1., 10.)
REDSHIFTS = (.001, .01, .1, 1.)
KEYS = ("proton_eev", "particles", "b_ng", "z_label")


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


def get_cells(cpu, gpu, z):
    matrices, labels = {}, {}
    for e in ENERGIES:
        values = np.full((len(FIELDS), len(COUNTS)), np.nan)
        labels[e] = {}
        for i, b in enumerate(FIELDS):
            for j, n in enumerate(COUNTS):
                k = (e, n, b, z)
                g = gpu.get(k)
                measured = [(times[0], threads)
                            for threads, times in cpu.get(k, {}).items()
                            if math.isfinite(times[0])]
                if g is None or not measured:
                    continue
                t, threads = min(measured)
                ratio = t / g
                values[i, j] = math.log2(ratio)
                faster = (f"H200 {ratio:.3g}×" if ratio > 1
                          else f"AMD {1 / ratio:.3g}×" if ratio < 1
                          else "Tie")
                labels[e][i, j] = f"{threads}t\n{faster}"
        matrices[e] = values
    return matrices, labels


def plot(matrices, labels, z, field, bound, out, title):
    rows = list(range(len(FIELDS))) if field is None else [FIELDS.index(field)]
    fig, axs = plt.subplots(1, len(ENERGIES), sharey=True,
                            figsize=(10.8, 3.5 if field is None else 1.95),
                            constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e5e5e5")
    for ax, e in zip(axs, ENERGIES):
        matrix = matrices[e][rows, :]
        im = ax.imshow(matrix, cmap=cmap, vmin=-bound, vmax=bound,
                       aspect="auto", origin="lower", interpolation="nearest")
        for display_i, source_i in enumerate(rows):
            for j in range(len(COUNTS)):
                v = matrix[display_i, j]
                label = labels[e].get((source_i, j), "n/a")
                ax.text(j, display_i, label, ha="center", va="center",
                        fontsize=7.5, color="white" if abs(v) > .65 * bound else "black")
        ax.set(title=f"{e} EeV", xlabel="Injected protons")
        ax.set_xticks(range(len(COUNTS)))
        ax.set_xticklabels(COUNT_LABELS)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{FIELDS[i]:g}" for i in rows])
    axs[0].set_ylabel("RMS field [nG]")
    fig.colorbar(im, ax=list(axs),
                 label=r"$\log_2(T_{\rm AMD,min}/T_{\rm H200})$", shrink=.87)
    if title:
        context = f"shell label {z:g}" + (f", {field:g} nG" if field is not None else "")
        fig.suptitle(title if isinstance(title, str) else f"CPU–H200 tracking crossover | {context}")
    stem = f"cpu_h200_crossover_2_20_200EeV_z{z:g}"
    if field is not None:
        stem += f"_B{field:g}"
    for suffix in ("pdf", "png"):
        path = out / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300)
        print(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-csv", type=Path, default=Path("out/cpu_scaling/cpu_scaling.csv"))
    p.add_argument("--output", type=Path, default=Path("out/crossover_3energies"))
    p.add_argument("--redshift", type=float, choices=REDSHIFTS, help="Only plot this shell label")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--split-fields", action="store_true",
                       help="Write one figure per redshift and field instead of all fields in one")
    modes.add_argument("--field", type=float, choices=FIELDS, help="Only plot this field")
    p.add_argument("--no-title", action="store_true", help="Omit the overall title, keep energy labels")
    a = p.parse_args()
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    try:
        redshifts = REDSHIFTS if a.redshift is None else (a.redshift,)
        fields = FIELDS if a.split_fields else (a.field,)
        data = {}
        for z in redshifts:
            cpu, gpu = load_cpu(a.cpu_csv, z)
            data[z] = get_cells(cpu, gpu, z)
        finite = [float(np.max(np.abs(m[np.isfinite(m)])))
                  for matrices, _ in data.values() for m in matrices.values()
                  if np.isfinite(m).any()]
        if not finite:
            raise ValueError("No matched AMD and H200 tracking times for the selected redshift(s).")
        bound = max(1., max(finite))
        a.output.mkdir(parents=True, exist_ok=True)
        for z, (matrices, labels) in data.items():
            missing = sum(int(np.isnan(m).sum()) for m in matrices.values())
            if missing:
                print(f"z_s={z:g}: {missing}/60 cases lack matched timings (n/a).")
            for field in fields:
                plot(matrices, labels, z, field, bound, a.output, not a.no_title)
    except (OSError, ValueError, KeyError) as e:
        p.exit(1, f"Crossover plot: {e}\n")


if __name__ == "__main__":
    main()


