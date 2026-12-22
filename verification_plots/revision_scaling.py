"""Time and memory against mesh size on the reduced TEAM 36 geometry (revision, R2.3).

Reads results/revision/scaling/summary.csv (optimisation/run_revision.py, experiment
"scaling") and writes the paper figure. Prints the log-log slopes fitted above 6,000 nodes.

    python verification_plots/revision_scaling.py [out.pdf]
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style)

sys.path.insert(0, str(Path(__file__).parent))
from helpers.mpl_style import apply_mpl_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "revision" / "scaling" / "summary.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "verification_plots" / "scaling.pdf"
WARM = {("em", 1.0)}  # ran first: its surrogate timings include warm-up


def load():
    rows = {"em": [], "thermal": []}
    for r in csv.DictReader(SRC.open()):
        rows[r["kind"]].append(r)
    for k in rows:
        rows[k].sort(key=lambda r: int(r["nodes"]))
    return rows


def col(rs, key, scale=1.0):
    return np.array([float(r[key]) * scale for r in rs])


def slope(n, y, nmin=6000):
    m = n >= nmin
    return np.polyfit(np.log(n[m]), np.log(y[m]), 1)[0]


def main():
    apply_mpl_style()
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "legend.fontsize": 9})
    rows = load()
    fig, (ax, axm) = plt.subplots(1, 2, figsize=(9.0, 4.4), constrained_layout=True)

    series = [  # kind, key, label, colour, linestyle, marker
        ("thermal", "fem_solve_s", "Thermal FEM, 250 steps (CPU)", "tab:orange", "-", "s"),
        ("thermal", "predict_s", "Thermal surrogate rollout (GPU)", "tab:green", "-", "s"),
        ("thermal", "epoch_s_median", "Thermal training epoch (GPU)", "tab:green", ":", "s"),
        ("em", "fem_solve_s", "EM FEM solve (CPU)", "tab:orange", "--", "o"),
        ("em", "predict_s", "EM surrogate prediction (GPU)", "tab:blue", "--", "o"),
        ("em", "epoch_s_median", "EM training epoch (GPU)", "tab:blue", ":", "o"),
    ]
    print("log-log slope above 6,000 nodes:")
    for kind, key, label, c, ls, mk in series:
        rs = rows[kind]
        n, y = col(rs, "nodes"), col(rs, key)
        warm = np.array([(kind, float(r["scale"])) in WARM and key != "fem_solve_s" for r in rs])
        ax.plot(n, y, ls=ls, color=c, lw=1.2, label=label)
        ax.scatter(n[~warm], y[~warm], color=c, marker=mk, s=18, zorder=3)
        ax.scatter(n[warm], y[warm], facecolors="none", edgecolors=c, marker=mk, s=18, zorder=3)
        print(f"  {kind:8s} {key:15s} {slope(n, y):.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Mesh nodes $N$"); ax.set_ylabel("Wall-clock time [s]")
    ax.grid(True, which="major", alpha=0.4)
    ax.set_xticks([3000, 10000, 30000], ["3,000", "10,000", "30,000"])
    ax.minorticks_off()
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3,
               frameon=False, fontsize=8.5)

    for kind, label, c, mk in [("em", "EM training", "tab:blue", "o"),
                               ("thermal", "Thermal training", "tab:green", "s")]:
        rs = rows[kind]
        n, m = col(rs, "nodes"), col(rs, "train_peak_mem_mib", 1 / 1024)
        axm.plot(n, m, color=c, marker=mk, ms=4, lw=1.2, label=label)
        print(f"  {kind:8s} train memory    {slope(n, m):.2f}  ({m[-1]:.1f} GB at {int(n[-1])})")
    axm.set_xlabel("Mesh nodes $N$"); axm.set_ylabel("Peak GPU memory in training [GB]")
    axm.set_xlim(left=0); axm.set_ylim(bottom=0)
    axm.grid(True, alpha=0.4)
    axm.legend(loc="upper left", frameon=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
