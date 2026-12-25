"""Figure 2 of the revised paper: change of the final peak temperature when the source is scaled.

FEM as a line; the thermal surrogate trained with and without random source scaling as markers
(mean and sample standard deviation over the finished seeds). Reads the summary.json files of
optimisation/final_runs.py only.

    python verification_plots/final_source_response.py [out.pdf]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style)

sys.path.insert(0, str(Path(__file__).parent))
from helpers.mpl_style import apply_mpl_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "verification_plots" / "source_response.pdf"
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#191919"
SERIES = [("full", "Surrogate, random source scaling", BLUE, "o"),
          ("noscale", "Surrogate, fixed source", ORANGE, "s")]


def rows(case, variant):
    """[seed][source factor] of the response test, for the seeds that have finished."""
    files = sorted(FINAL.glob(f"{case}_{variant}_s?/summary.json"))
    return [json.loads(f.read_text())["response"]["rows"] for f in files]


def main():
    apply_mpl_style()
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
                         "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), constrained_layout=True)
    for ax, case, title in zip(axes, ("aluminium", "team"),
                               ("(a) Aluminium billet", "(b) Reduced TEAM 36")):
        fem = rows(case, "full")[0]
        x = np.array([100 * (r["s"] - 1) for r in fem])
        # the unscaled source is the reference of every change: zero by definition
        ax.plot(np.insert(x, 2, 0), np.insert([r["dTmax_fem"] for r in fem], 2, 0),
                color=INK, lw=2, label="FEM", zorder=1)
        for variant, label, color, marker in SERIES:
            y = np.array([[r["dTmax_sur"] for r in seed] for seed in rows(case, variant)])
            ax.errorbar(x, y.mean(axis=0), yerr=y.std(axis=0, ddof=1) if len(y) > 1 else None,
                        fmt=marker, ms=8, mfc=color, mec="white", mew=1, ecolor=color, capsize=3,
                        ls="none", label=label, zorder=3)
            print(f"{case:10s} {variant:8s} {len(y)} seed(s)", y.mean(axis=0).round(2))
        ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=0)
        ax.set_title(title, loc="left")
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xlabel("Change of the heat source (\\%)" if plt.rcParams["text.usetex"]
                      else "Change of the heat source (%)")
    axes[0].set_ylabel("Change of peak temperature (K)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False,
               fontsize=10, columnspacing=1.5, handletextpad=0.4)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
