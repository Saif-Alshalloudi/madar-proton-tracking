#!/usr/bin/env python3
"""Create three single-column 2×2 prod CPU / historical H200 figures."""

import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import median

ENERGIES = (2, 20, 200)
PROTONS = (1_000, 100_000)
FIELDS = (.001, .01, .1, 1., 10.)
REDSHIFTS = (.001, .01, .1, 1.)
THREADS = (1, 2, 4, 8, 16, 32, 64, 128)


def positive(value):
    t = float(value)
    if not math.isfinite(t) or t <= 0:
        raise ValueError(f"Not a positive finite time: {value!r}")
    return t


def read_results(src, redshifts, threads):
    needed = set(itertools.product(ENERGIES, PROTONS, FIELDS, redshifts, threads))
    data = {}
    with src.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["partition"] != "prod":
                continue
            key = (float(r["proton_eev"]), int(r["particles"]), float(r["b_ng"]),
                   float(r["z_label"]), int(r["threads"]))
            if key not in needed:
                continue
            if key in data:
                raise ValueError(f"Duplicate CPU result: {key}")
            raw_h200 = r["old_h200_s"].strip()
            if r["same_outcomes_as_1"].lower() == "false":
                raise ValueError(f"CPU tracker outcomes differ from the 1-thread result: {key}")
            data[key] = (positive(r["cpu_median_s"]), positive(r["cpu_first_s"]),
                         positive(raw_h200) if raw_h200 else None)
    missing = sorted(needed - data.keys())
    if missing:
        raise ValueError(
            f"{len(data)}/{len(needed)} prod timings found. Missing {len(missing)}; "
            f"first missing (EeV, protons, nG, redshift, threads): {missing[0]}. "
            "Run cpu_scale.py collect again after the missing cases finish."
        )
    return data


def plot(data, redshifts, threads, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullLocator

    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.labelpad": 3, "axes.linewidth": .6, "pdf.fonttype": 42,
    })

    one_z = len(redshifts) == 1
    suffix = f"_z{redshifts[0]:g}" if one_z else ""
    for energy in ENERGIES:
        fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.3), sharex=True, sharey="row")
        try:
            for col, n in enumerate(PROTONS):
                top, bottom = axs[:, col]
                top.set_title(f"{n:,} protons")
                top.plot(threads, threads, ls="--", color="0.5", lw=.75, zorder=1)
                bottom.axhline(1, ls="--", color="0.5", lw=.75, zorder=1)
                for j, b in enumerate(FIELDS, start=1):
                    scaling, h200_speedup = [], []
                    for p in threads:
                        ts, gs = [], []
                        for z in redshifts:
                            med, first, old_gpu = data[energy, n, b, z, p]
                            ts.append(data[energy, n, b, z, 1][0] / med)
                            if old_gpu is not None:
                                gs.append(first / old_gpu)
                        scaling.append(median(ts))
                        h200_speedup.append(median(gs) if len(gs) == len(redshifts)
                                            else math.nan)
                    style = dict(color=f"C{j}", marker="o", ms=1, lw=0.5)
                    top.plot(threads, scaling, **style)
                    bottom.plot(threads, h200_speedup, **style)
                for ax in (top, bottom):
                    ax.set_yscale("log")
                    ax.grid(which="major", alpha=.25)
                    ax.grid(which="minor", axis="y", alpha=.12)
                if not any(math.isfinite(y) for line in bottom.lines[1:]
                           for y in line.get_ydata()):
                    bottom.text(.5, .5, "No matched H200 timings", transform=bottom.transAxes,
                                ha="center", va="center", fontsize=6, wrap=True)
            ax = axs[1, 0]
            ax.set_xscale("log", base=2)
            ax.set_xticks(threads)
            ax.set_xticklabels([str(t) for t in threads])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(.84, max(threads) * 1.22)
            for row in (0, 1):
                axs[row, 0].yaxis.set_major_locator(LogLocator(base=10, numticks=6))
            axs[0, 0].set_ylabel("CPU speedup\n(1 thread / p threads)")
            axs[1, 0].set_ylabel("H200 speedup\n(AMD CPU / H200)")
            fig.text(.58, .135, "CPU threads", ha="center", va="center")
            title = f"{energy} EeV proton injection"
            if one_z:
                title += f" | z = {redshifts[0]:g}"
            fig.suptitle(title, fontsize=8.5, y=.965)
            handles = [Line2D([0], [0], color=f"C{j}", marker="o",
                              ms=1, lw=0.5, label=f"{b:g}")
                       for j, b in enumerate(FIELDS, start=1)]
            fig.legend(handles=handles, title="RMS field (nG)",
                       loc="lower center", bbox_to_anchor=(.5, .012),
                       ncol=5, frameon=False, fontsize=6.5, title_fontsize=7,
                       handlelength=1.3, handletextpad=.3, columnspacing=.9,
                       borderaxespad=0)
            fig.subplots_adjust(left=.185, right=.975, bottom=.205, top=.85,
                                wspace=.16, hspace=.18)
            stem = out / f"cpu_scaling_p{energy}EeV_2x2{suffix}"
            for ext in ("png", "pdf"):
                path = Path(f"{stem}.{ext}")
                fig.savefig(path, dpi=300)
                print(path)
        finally:
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="?", type=Path, default=Path("out/cpu_scaling/cpu_scaling.csv"))
    p.add_argument("--output", type=Path, default=Path("out/paper_2x2"))
    p.add_argument("--redshift", type=float, choices=REDSHIFTS,
                   help="Plot one source redshift instead of the median across all four.")
    p.add_argument("--threads", default=",".join(map(str, THREADS)),
                   help="CSV thread counts; include 1 for the scaling baseline.")
    a = p.parse_args()
    try:
        threads = tuple(sorted({int(t) for t in a.threads.split(",")}))
        if not threads or threads[0] != 1:
            raise ValueError
    except ValueError:
        p.error("--threads must be a comma-separated list of positive integers including 1")
    redshifts = REDSHIFTS if a.redshift is None else (a.redshift,)
    try:
        data = read_results(a.csv, redshifts, threads)
        print(f"Loaded {len(data)} prod CPU timings.")
        missing_gpu = sum(g is None for _, _, g in data.values())
        if missing_gpu:
            print(f"No historical H200 match for {missing_gpu} CPU rows; "
                  "incomplete groups are left blank in the bottom row.")
        a.output.mkdir(parents=True, exist_ok=True)
        plot(data, redshifts, threads, a.output)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        p.exit(1, f"Plotting error: {exc}\n")


if __name__ == "__main__":
    main()
