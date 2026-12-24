"""Convergence histories of the electromagnetic and thermal training (revision, R1.3 / R2.2).

Left and middle: relative error of A against FEM, checked every 100 epochs, for the published
run and for the loss x schedule grid of optimisation/run_revision.py ("gate", three seeds:
median line, min-max band). Right: thermal training loss, running median over 101 epochs
(retrained TEAM model: three seeds, median line and min-max band).
Reads the training_log.json files only.

    python verification_plots/revision_convergence.py [out.pdf]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style)
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).parent))
from helpers.mpl_style import apply_mpl_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "physics_informed"
REV = ROOT / "results" / "revision"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "verification_plots" / "convergence.pdf"

BLUE, ORANGE, GREEN, INK = "#2a78d6", "#eb6834", "#008a17", "#191919"
RUNS = [  # loss, schedule, label, colour, linestyle: colour = loss, line style = schedule
    ("mass", "exp", "Original loss, exponential", BLUE, "--"),
    ("mass", "cosine", "Original loss, cosine", BLUE, "-"),
    ("precond", "exp", "Preconditioned loss, exponential", ORANGE, "--"),
    ("precond", "cosine", "Preconditioned loss, cosine", ORANGE, "-"),
]


def history(run: Path):
    return json.loads((run / "training_log.json").read_text())["training_history"]


def em_error(run: Path):
    e = history(run)["l2_error"]
    return np.array([x["epoch"] for x in e]), 100 * np.array([x["l2_A"] for x in e])


def thermal_loss(run: Path):
    y = median_filter(np.array(history(run)["train_loss"], float), size=101, mode="nearest")
    ep = np.arange(1, len(y) + 1)
    keep = np.unique(np.geomspace(50, len(y), 1500).astype(int)) - 1
    return ep[keep], y[keep]


def main():
    apply_mpl_style()
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
                         "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.0), constrained_layout=True)
    axes[1].sharey(axes[0])

    for ax, case, paper, title in [
        (axes[0], "aluminium", "em_aluminum", "(a) EM, aluminium"),
        (axes[1], "team", "em_team_36_problem", "(b) EM, TEAM 36"),
    ]:
        ep, err = em_error(PAPER / paper)
        ax.plot(ep, err, color=INK, lw=0.9, label="Published run (original loss, exponential)")
        print(f"{case}: published ends at {err[-1]:.2f} % after {ep[-1]} epochs")
        for loss, sched, label, c, ls in RUNS:
            h = [em_error(REV / "gate" / f"{case}_{loss}_{sched}_s{s}") for s in (0, 1, 2)]
            E = np.array([e for _, e in h])
            ax.fill_between(h[0][0], E.min(0), E.max(0), color=c, alpha=0.18, lw=0)
            ax.plot(h[0][0], np.median(E, 0), color=c, ls=ls, lw=1.3, label=label)
            print(f"  {loss:8s}{sched:7s} final {np.round(E[:, -1], 2)} %")
        ax.set_title(title)
        ax.set_xlim(100, 1.0e5)
    axes[0].set_ylabel(r"Relative error of $A$ [\%]")  # the "science" style uses LaTeX
    axes[0].set_ylim(0.05, 200)
    axes[1].tick_params(labelleft=False)

    ax = axes[2]
    for run, c, ls in [
        (PAPER / "thermal_ih_problem", INK, "--"),
        (PAPER / "thermal_team_36_problem", INK, "-"),
    ]:
        ep, y = thermal_loss(run)
        ax.plot(ep, y, color=c, ls=ls, lw=1.2)
        print(f"{run.name}: smoothed loss {y[0]:.3g} -> {y[-1]:.3g}")
    seeds = [thermal_loss(REV / "thermal_team" / f"thermal_team_exp_s{s}") for s in (0, 1, 2)]
    Y = np.array([y for _, y in seeds])
    ax.fill_between(seeds[0][0], Y.min(0), Y.max(0), color=GREEN, alpha=0.18, lw=0)
    ax.plot(seeds[0][0], np.median(Y, 0), color=GREEN, lw=1.2)
    print(f"retrained TEAM thermal: smoothed loss ends at {np.round(Y[:, -1], 5)}")
    ax.set_title("(c) Thermal")
    ax.set_xlim(50, 3e4)
    ax.set_ylim(3e-6, 0.5)
    ax.set_ylabel("Training loss")
    kw = dict(fontsize=9, color=INK)
    ax.text(60, 0.14, "TEAM 36, published", **kw)
    ax.text(4300, 0.0025, "TEAM 36,\nretrained", va="center", ha="right", **kw)
    ax.text(60, 5.5e-5, "Aluminium, published", **kw)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.grid(True, which="major", alpha=0.3, lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
