#!/usr/bin/env python3

import argparse
import csv
import itertools
import math
from pathlib import Path

ENERGIES = (2.0, 200.0)
COUNTS = (1_000, 1_000_000)
REDSHIFTS = (0.001, 0.01, 0.1, 1.0)
COLORS = {
    0.001: "#313696",
    0.01: "#4575b4",
    0.1: "#f6c85f",
    1.0: "#f46d43",
    10.0: "#a50026",
}

RUNS = {
    "proton_matrix": {
        (2.0, 1_000), (2.0, 1_000_000),
    },
    "proton_matrix_extended": {
        (200.0, 1_000), (200.0, 1_000_000),
    },
}

TABLE = "interaction_lengths_CMB_Gilmore12_0-6_z_0.1-1000_EeV.csv"
ZCOL = "z_or_E_EeV"
PROTON_COLUMNS = ("CMB_p_ppp", "G12_p_ppp")
NU_LABELS = {2.0: "100 PeV", 200.0: "10 EeV"}


def require_columns(reader, path, required):
    missing = set(required).difference(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")


def read_simulation(base):
    wanted = set(itertools.product(ENERGIES, COUNTS, COLORS, REDSHIFTS))
    angles = {}
    for directory, matching in RUNS.items():
        path = base / directory / "results.csv"
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            require_columns(reader, path, ("status", "proton_eev", "particles", "b_ng",
                                           "z_label", "target_mean_deg"))
            for row in reader:
                if row["status"].strip() != "complete":
                    continue
                e, n, b, z = (float(row[k]) for k in
                              ("proton_eev", "particles", "b_ng", "z_label"))
                key = e, n, b, z
                if (e, n) not in matching or key not in wanted:
                    continue
                if key in angles:
                    raise ValueError(f"{path}: duplicate complete case {key}")
                raw = (row["target_mean_deg"] or "").strip()
                value = float(raw) if raw else math.nan
                if math.isinf(value) or value < 0:
                    raise ValueError(f"{path}: invalid mean angle {raw!r} for {key}")
                # Undefined means and exact zero are not shown on a log axis.
                angles[key] = value if value > 0 else math.nan
    missing = wanted.difference(angles)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} completed cases; first (EeV, count, nG, z) "
            f"is {min(missing)}. Refresh both results.csv files.")
    return angles


def read_lengths(path):
    table = []
    in_zero_block = False
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        require_columns(reader, path, (ZCOL, *PROTON_COLUMNS))
        for row in reader:
            token = (row[ZCOL] or "").strip()
            if token.startswith("z="):
                if in_zero_block:
                    break
                in_zero_block = float(token[2:]) == 0.0
            elif token and in_zero_block:
                e = float(token)
                lengths = tuple(float(row[k]) for k in PROTON_COLUMNS)
                if not math.isfinite(e) or e <= 0 or any(
                    math.isnan(x) or x <= 0 for x in lengths
                ):
                    raise ValueError(f"{path}: invalid interaction lengths at {e:g} EeV")
                table.append((e, *lengths))
    table.sort()
    if len(table) < 2 or len({r[0] for r in table}) != len(table):
        raise ValueError(f"{path}: need a z=0 block with unique energy rows")
    return table


def interaction_lengths(table, energy):
    """Log-log interpolate finite lengths; interpolate rates if one is infinite."""
    for row in table:
        if row[0] == energy:
            cmb, ebl = row[1:]
            break
    else:
        for lo, hi in zip(table, table[1:]):
            if lo[0] < energy < hi[0]:
                w = math.log(energy / lo[0]) / math.log(hi[0] / lo[0])

                def interp(a, b):
                    if math.isfinite(a) and math.isfinite(b):
                        return math.exp((1 - w) * math.log(a) + w * math.log(b))
                    rate = (1 - w) / a + w / b
                    return 1 / rate if rate else math.inf

                cmb, ebl = (interp(lo[j], hi[j]) for j in (1, 2))
                break
        else:
            raise ValueError(f"{energy:g} EeV lies outside the z=0 interaction table")
    rate = 1 / cmb + 1 / ebl
    if rate == 0:
        raise ValueError(f"No finite photopion rate at {energy:g} EeV")
    return cmb, ebl, 1 / rate


def shell_distance(z, n=256):
    """Same flat cosmology as the sweeps; z is only a shell label."""
    dz = z / n

    def g(x):
        return 1 / math.sqrt(0.315 * (1 + x)**3 + 0.685)

    return (299792.458 / 67.3) * (dz / 3) * (
        g(0) + g(z) + sum((4 if i % 2 else 2) * g(i * dz) for i in range(1, n))
    )


def effective_length(d, lam):
    x = d / lam
    if x < 1e-3:  # Avoid subtracting nearly equal lengths at short distances.
        return d * (0.5 - x / 12 + x**3 / 720)
    if x > 50:
        return lam
    return lam - d / math.expm1(x)


def angle_deg(d, lam, e, b, lc):
    s = effective_length(d, lam)
    return (0.84 * (10 / d) * (s / 10)**1.5 * math.sqrt(lc)
            * math.sqrt(2 / 3) * b * (100 / e))


def plot(angles, lengths, lc, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 2, figsize=(7, 7), sharex=True, sharey="row")
    zs = [10**(-3 + 3 * i / 240) for i in range(241)]
    distances = [shell_distance(z) for z in zs]
    for i, e in enumerate(ENERGIES):
        cmb, ebl, lam = interaction_lengths(lengths, e)
        print(f"{e:g} EeV: CMB {cmb:.5g}, Gilmore12 {ebl:.5g}, combined {lam:.5g} Mpc")
        for j, n in enumerate(COUNTS):
            ax = axs[i, j]
            ax.set_box_aspect(0.8)
            for b, color in COLORS.items():
                y = [angles[e, n, b, z] for z in REDSHIFTS]
                ax.plot(REDSHIFTS, y, "o-", color=color, ms=3.6, lw=1.25, zorder=3)
                # All estimates are dashed; no angle cut, mask or saturation.
                ax.plot(zs, [angle_deg(d, lam, e, b, lc) for d in distances],
                        "--", color=color, lw=1.15, zorder=2)
            ax.set(xscale="log", yscale="log", xlim=(0.0008, 1.25),
                   title=f"{e:g} EeV protons / {n:,} injected")
            ax.set_xticks(REDSHIFTS)
            ax.set_xticklabels([f"{z:g}" for z in REDSHIFTS])
            ax.grid(which="major", alpha=0.24)
            ax.grid(which="minor", alpha=0.10)
            if j == 0:
                ax.set_ylabel("Neutrino arrival offset [deg]")
            if i == 1:

                ax.set_xlabel("Source redshift (distance)")
            axs[0, 0].set_ylim(3e-3, 100)   # 2 EeV, both columns
            axs[1, 0].set_ylim(3e-4, 10)  # 200 EeV, both columns
    handles = [Line2D([], [], color=c, lw=1.8, label=f"{b:g} nG")
               for b, c in COLORS.items()]
    kinds = [Line2D([], [], color="0.2", ls="-", marker="o", ms=3.5, label="Simulation mean"),
             Line2D([], [], color="0.2", ls="--", label=r"Analytic estimate")]
    fig.legend(handles=handles, ncol=5, loc="lower center",
               bbox_to_anchor=(.5, .065), frameon=False)
    fig.legend(handles=kinds, ncol=2, loc="lower center",
               bbox_to_anchor=(.5, .02), frameon=False)
    fig.subplots_adjust(left=.11, right=.98, top=.88, bottom=.19, hspace=.28, wspace=.13)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = out / f"madar_angle_analytic_2_and_200EeV.{suffix}"
        fig.savefig(path, dpi=300)
        print(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("out"),
                   help="Parent directory of proton_matrix and proton_matrix_extended")
    p.add_argument("--lengths", type=Path, default=Path(TABLE),
                   help="Interaction-length CSV with a z=0 block; lengths in Mpc")
    p.add_argument("--output", type=Path, default=Path("out/analytic_comparison"))
    p.add_argument("--lc-mpc", type=float, default=1.0, help="Coherence length in Mpc")
    args = p.parse_args()
    if not math.isfinite(args.lc_mpc) or args.lc_mpc <= 0:
        p.error("--lc-mpc must be finite and positive")
    try:
        angles = read_simulation(args.base)
        lengths = read_lengths(args.lengths)
        print(f"Loaded {len(angles)} completed workloads; "
              f"{sum(math.isnan(x) for x in angles.values())} absent/nonpositive angles omitted.")
        plot(angles, lengths, args.lc_mpc, args.output)
    except (OSError, ValueError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
