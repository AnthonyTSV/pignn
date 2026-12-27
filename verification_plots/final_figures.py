"""Figures of the revised paper from the results of optimisation/final_runs.py.

Main paper   contours_team (Figure 3), convergence (Figure 4), scaling (Figure 5);
             Figure 2 is drawn by final_source_response.py
Supplement   operating_map (S1), rollout (S4), skin_layers, contours_aluminium, peak_temperature (S8)

    python verification_plots/final_figures.py [--out DIR] [name ...]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style)
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).parent))
import contour_fields as cf  # noqa: E402
from helpers.mpl_style import apply_mpl_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FINAL, REV = ROOT / "results" / "final", ROOT / "results" / "revision"
SEEDS = (0, 1, 2)
# colours follow the subject: aluminium blue, TEAM orange; FEM and references in ink
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#191919", "#8a8a85"
CASES = (("aluminium", "Aluminium", BLUE), ("team", "TEAM 36", ORANGE))


def summary(name, base=FINAL):
    return json.loads((base / name / "summary.json").read_text())


def style():
    apply_mpl_style()
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                         "axes.titlelocation": "left"})


def band(ax, x, Y, color, label=None, **kw):
    """Median of the seeds as a line, their minimum and maximum as a band."""
    Y = np.asarray(Y)
    ax.fill_between(x, Y.min(0), Y.max(0), color=color, alpha=0.2, lw=0)
    ax.plot(x, np.median(Y, 0), color=color, label=label, **{"lw": 1.5, **kw})


# --------------------------------------------------------------------------- contours
def contours(case, out):
    """FEM chain (case A) against the fully learned chain (case D), seed 0."""
    z = np.load(FINAL / f"chain_{case}_s0" / "fields.npz")
    team = case == "team"
    mesh = cf.load_mesh(ROOT / (cf.TEAM_EM_DIR / "mesh.vol" if team else cf.AL_MESH))
    assert np.allclose(mesh.points_mm[:, :2], 1e3 * z["points"], atol=1e-4)
    assert np.array_equal(np.sort(mesh.wp_nodes), np.flatnonzero(z["wp"]))
    P, deg = cf.Panel, r"$^\circ$C"
    R_wp, q_band = (30.0, (28.0, 30.0)) if team else (15.0, (12.0, 15.0))
    k = R_wp / (q_band[1] - q_band[0])
    title = rf"$Q$, surface##($r$ $\times{k:.0f}$)" if team else rf"$Q$, surface layer##($r$ stretched $\times{k:.0f}$)"
    panels = [P("A", r"$|A|$", "|A|", "Wb/m", np.abs(z["A_fem"]), np.abs(z["A_sur"]), "all",
                (0.0, 75.0 if team else 38.0), (0, 30, 60) if team else (0, 15, 30)),
              P("Q", title, "Q", r"W/m$^3$", z["Q_fem"], z["Q_sur"], "wp", q_band,
                tuple(int(q) for q in q_band), display_width_mm=R_wp)]
    for s in (25, 125, 250) if team else (10, 50, 100):
        panels.append(P("T", rf"$T$, $t={z['time'][s]:.1f}$\,s", "T", deg, z["T_A"][s], z["T_D"][s],
                        "wp", (0.0, R_wp), (0, int(R_wp)), err_unit="K"))
    if team:
        stats = cf.make_figure(mesh, panels, [([0, 1, 2, 3, 4], (225.0, 775.0))], 0.0084,
                               out / "contours_team.pdf", gap_in=0.03, gap_group=0.12)
    else:
        stats = cf.make_figure(mesh, panels, [([0, 1], (62.0, 148.0)), ([2, 3, 4], (70.0, 140.0))],
                               0.0265, out / "contours_aluminium.pdf", row_gap=0.15)
    for s in stats:
        print(f"  {s['panel']:36s} FEM max {s['fem_max']:.5g}  chain max {s['sur_max']:.5g}  "
              f"largest error {s['max_abs_err']:.3g}  l2 {s['rel_l2_percent']:.2f} %")


# --------------------------------------------------------------------------- training
def history(run):
    return json.loads((run / "training_log.json").read_text())["training_history"]


def smooth_loss(run):
    """Running median over 101 epochs, relative to the mean of the first ten epochs."""
    y = np.array(history(run)["train_loss"], float)
    keep = np.unique(np.geomspace(1, len(y), 1200).astype(int)) - 1
    return keep + 1, (median_filter(y, size=101, mode="nearest") / y[:10].mean())[keep]


def convergence(out):
    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 3.0), constrained_layout=True)
    for case, name, color in CASES:
        runs = [history(REV / "gate" / f"{case}_precond_cosine_s{s}")["l2_error"] for s in SEEDS]
        E = np.array([[100 * x["l2_A"] for x in r] for r in runs])
        band(a, [x["epoch"] for x in runs[0]], E, color, name)
        print(f"  EM {case}: ends at {np.round(E[:, -1], 2)} %")
        runs = [smooth_loss(FINAL / f"{case}_full_s{s}") for s in SEEDS]
        band(b, runs[0][0], [y for _, y in runs], color, name)
        print(f"  thermal {case}: relative loss ends at {[f'{y[-1]:.1e}' for _, y in runs]}")
    a.set(title=r"(a) Electromagnetic", ylabel=r"Error in $A$ (\%)", ylim=(0.2, 150))
    b.set(title=r"(b) Thermal", ylabel="Training loss, relative to start", ylim=(3e-5, 2))
    a.legend(loc="lower left", frameon=False)

    # the same thermal model with the diagonally scaled residual instead: every seed by itself
    recipe = [smooth_loss(FINAL / f"team_full_s{s}") for s in SEEDS]
    band(c, recipe[0][0], [y for _, y in recipe], ORANGE, lw=1.2)
    for s, ls in zip(SEEDS, ("-", "--", ":")):
        x, y = smooth_loss(FINAL / f"team_oldloss_s{s}")
        c.plot(x, y, color=INK, lw=1.2, ls=ls)
        err = summary(f"team_oldloss_s{s}")["final_T_l2_pct"]
        print(f"  thermal TEAM, diagonal scaling, seed {s}: relative loss {y[-1]:.1e}, final error {err:.1f} %")
        c.annotate(rf"{err:.1f}\%" if err < 10 else rf"{err:.0f}\%", (x[-1], y[-1]), xytext=(3, 0),
                   textcoords="offset points", va="center", fontsize=8, color=INK, annotation_clip=False)
    err = np.mean([summary(f"team_full_s{s}")["final_T_l2_pct"] for s in SEEDS])
    c.annotate(rf"{err:.1f}\%", (recipe[0][0][-1], np.median([y[-1] for _, y in recipe])), xytext=(3, 0),
               textcoords="offset points", va="center", fontsize=8, color=INK, annotation_clip=False)
    c.plot([], [], color=ORANGE, lw=1.5, label="Preconditioned")
    c.plot([], [], color=INK, lw=1.2, label="Diagonal scaling")
    c.legend(loc="lower left", frameon=False, handlelength=1.4)
    c.set(title="(c) Thermal TEAM 36, two losses", ylim=(5e-4, 2))
    for ax in (a, b, c):
        ax.set(xscale="log", yscale="log", xlabel="Epoch")
        ax.grid(True, which="major", alpha=0.3, lw=0.5)
    a.set_xlim(100, 1e4)
    b.set_xlim(10, 1e4)
    c.set_xlim(10, 1e4)
    fig.savefig(out / "convergence.pdf")


# --------------------------------------------------------------------------- scaling
def scaling(out):
    style()
    kinds, scales = ("em", "thermal"), (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.13)
    done = all((FINAL / f"scaling_{k}_x{s}" / "summary.json").is_file() for k in kinds for s in scales)
    rows = {k: [summary(f"scaling_{k}_x{s}") if done else summary(f"{k}_s{s}", REV / "scaling")
                for s in scales] for k in kinds}
    rows = {k: [r for r in v if r["status"] == "ok"] for k, v in rows.items()}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), constrained_layout=True, sharex=True)
    name = {"em": "Electromagnetic", "thermal": "Thermal"}
    for ax, k in zip(axes, kinds):
        n = np.array([r["nodes"] for r in rows[k]])
        for key, label, color, mk in (("fem_solve_s", "FEM solve (CPU)", INK, "o"),
                                      ("predict_s", "Surrogate prediction (GPU)", BLUE, "s"),
                                      ("epoch_s_median", "Training epoch (GPU)", ORANGE, "^")):
            y = np.array([r[key] for r in rows[k]])
            warm = (k == "em") & (n < 3000) & (key != "fem_solve_s") & (not done)  # first job of that run
            ax.plot(n[~warm], y[~warm], color=color, marker=mk, ms=4.5, lw=1.4, label=label)
            m = n >= 6000
            print(f"  {k:8s}{key:15s} exponent above 6,000 nodes {np.polyfit(np.log(n[m]), np.log(y[m]), 1)[0]:.2f}, "
                  f"{y[0]:.3g} s to {y[-1]:.3g} s")
        ax.set(yscale="log", title=f"({'ab'[k == 'thermal']}) {name[k]}")
        mem = np.array([r["train_peak_mem_mib"] for r in rows[k]]) / 1024
        axes[2].plot(n, mem, color=ORANGE, marker="^" if k == "em" else "v", ms=4.5, lw=1.4,
                     ls="-" if k == "em" else "--", label=name[k])
        print(f"  {k:8s}memory in training {mem[0]:.2f} to {mem[-1]:.2f} GiB")
    axes[0].set_ylabel("Time per call (s)")
    axes[2].set(ylabel="Peak GPU memory (GiB)", title="(c) Memory in training", yscale="log")
    for ax in axes:
        ax.set(xscale="log", xlabel="Mesh nodes")
        ax.set_xticks([3000, 10000, 30000], ["3k", "10k", "30k"])
        ax.minorticks_off()
        ax.grid(True, which="major", alpha=0.3, lw=0.5)
    axes[2].set_yticks([0.5, 1, 2, 4, 8, 16], ["0.5", "1", "2", "4", "8", "16"])
    axes[2].set_ylim(0.35, 16)
    axes[2].legend(loc="upper left", frameon=False)
    if done:  # the losses use a dense inverse up to 12,000 unknowns, a sparse factorisation above
        axes[2].axvline(14500, ymax=0.8, color=INK, lw=0.8, ls=":")
        for x, ha, text in ((13400, "right", "dense"), (15700, "left", "sparse")):
            axes[2].text(x, 0.42, text, ha=ha, color=INK, fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    if not done:
        fig.suptitle("PROVISIONAL: the orange training curves are of the earlier losses. Run E11.",
                     color="#d03b3b", fontsize=11)
        print("  PROVISIONAL: E11 of final_runs.py has not been run")
    fig.savefig(out / "scaling.pdf")


# --------------------------------------------------------------------------- supplement
def operating_map(out):
    """S1: errors of both parametric models over current and frequency, one shared mesh."""
    style()
    maps = [summary(f"points_onemesh_s{s}")["map"] for s in SEEDS]
    I, f = (sorted({r[k] for r in maps[0]}) for k in ("current", "frequency"))
    fields = (("(a) Electromagnetic, $A$", lambda r: r["em_A_l2_pct"]),
              ("(b) Joule heat, $Q$", lambda r: r["source_l2_pct"]),
              ("(c) Thermal, FEM source", lambda r: r["thermal_with_fem_source"]["spacetime_T_l2_pct"]),
              ("(d) Learned chain", lambda r: r["chain"]["spacetime_T_l2_pct"]))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.9), constrained_layout=True, sharex=True, sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#eaf2fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
    norm = matplotlib.colors.LogNorm(0.2, 12)
    for ax, (title, value) in zip(axes.flat, fields):
        Z = np.zeros((len(f), len(I)))
        for m in maps:
            for r in m:
                Z[f.index(r["frequency"]), I.index(r["current"])] += value(r) / len(maps)
        im = ax.pcolormesh(np.arange(len(I) + 1), np.arange(len(f) + 1), Z, cmap=cmap, norm=norm,
                           edgecolors="white", lw=1)
        for i in range(len(f)):
            for j in range(len(I)):
                trained = f[i] % 1000 == 0 and I[j] % 1000 == 0
                ax.text(j + 0.5, i + 0.5, rf"\textbf{{{Z[i, j]:.1f}}}" if trained else f"{Z[i, j]:.1f}",
                        ha="center", va="center", fontsize=8, color="white" if Z[i, j] > 1.6 else INK)
        ax.plot([0, 7, 7], [7, 7, 0], color=INK, lw=1.2)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(I)) + 0.5, [f"{x / 1e3:g}" for x in I])
        ax.set_yticks(np.arange(len(f)) + 0.5, [f"{x / 1e3:g}" for x in f])
        ax.tick_params(which="both", length=0)
        print(f"  {title}: {Z[:7, :7].mean():.2f} % inside 2-5 kA and kHz, largest there {Z[:7, :7].max():.2f} %, "
              f"overall {Z.max():.2f} %")
    for ax in axes[1]:
        ax.set_xlabel("Coil current (kA)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    cb = fig.colorbar(im, ax=axes, shrink=0.7, ticks=[0.2, 0.5, 1, 2, 5, 10], format="%g")
    cb.set_label(r"Relative error (\%), mean of three seeds")
    cb.ax.minorticks_off()
    fig.savefig(out / "operating_map.pdf")


def rollout(out):
    """S4: error of every step beyond the training horizon. TEAM 36 is shown to 2x only:
    later the FEM temperature itself is far above melting."""
    style()
    fig, ax = plt.subplots(figsize=(4.6, 3.2), constrained_layout=True)
    for (case, name, color), last in zip(CASES, (10, 2)):
        z = [np.load(FINAL / f"rollout_{case}_s{s}" / "fields.npz") for s in SEEDS]
        x = z[0]["time"] / (z[0]["time"][-1] / 10)
        on = (x > 0) & (x <= last + 1e-9)
        Y = np.array([d["l2_pct"][on] for d in z])
        band(ax, x[on], Y, color, name, lw=1.4)
        i = int(np.argmin(np.abs(x - 2)))
        print(f"  {name}: FEM peak at 2x {z[0]['Tmax_fem'][i]:.0f} C, at 10x {z[0]['Tmax_fem'][-1]:.0f} C")
    ax.axvline(1, color=MUTED, lw=0.9, ls="--")
    ax.text(1.05, 0.013, "end of training horizon", fontsize=8, color=INK, ha="left")
    ax.set(xscale="log", yscale="log", xlabel="Time / training horizon",
           ylabel=r"Error of the step (\%)", xlim=(0.02, 10), ylim=(0.01, 40))
    ax.set_xticks([0.1, 0.5, 1, 2, 5, 10], ["0.1", "0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.grid(True, which="major", alpha=0.3, lw=0.5)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(out / "rollout.pdf")


def skin_layers(out):
    """S8: |J| across the billet at mid height, relative to the FEM maximum of each test."""
    style()
    z, r = np.load(FINAL / "extra" / "skin.npz"), None
    r = z["r_mm"]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.6), constrained_layout=True, sharex=True, sharey="row",
                             height_ratios=[2.2, 1])
    for (ax, err), mu in zip(axes.T, (1, 10, 50, 100)):
        F, S = z[f"fem_{mu}"], z[f"sur_{mu}"]
        ax.plot(r, F / F.max(), color=INK, lw=1.4, label="FEM")
        pick = np.unique(np.round(np.interp(np.r_[np.linspace(1, 11, 5), np.linspace(12, 14.95, 7)], r,
                                            np.arange(len(r)))).astype(int))
        ax.plot(r[pick], S.mean(0)[pick] / F.max(), "o", ms=4.5, mfc=ORANGE, mec="white", mew=0.6,
                label="Surrogate, mean of three seeds")
        band(err, r, 100 * (S - F) / F.max(), ORANGE, lw=1.1)
        err.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(rf"$\mu_r={mu}$")
        err.set_xlabel("$r$ (mm)")
        for x in (ax, err):
            x.grid(True, which="major", alpha=0.3, lw=0.5)
    axes[0, 0].set(ylabel=r"$|J|$ / FEM maximum", xlim=(0, 15), ylim=(-0.03, 1.08))
    axes[1, 0].set(ylabel=r"Error (\%)", ylim=(-3.4, 3.4))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(out / "skin_layers.pdf")


def peak_temperature(out):
    """S8: peak temperature of the FEM chain, and how far cases B, C and D are from it."""
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), constrained_layout=True, sharex="col")
    cases = (("B", "B: learned source, FEM", BLUE, "-"), ("C", "C: FEM source, learned", AQUA, "--"),
             ("D", "D: fully learned", ORANGE, "-"))
    for (top, low), (case, name, _), tag in zip(axes.T, CASES, "ab"):
        z = [np.load(FINAL / f"chain_{case}_s{s}" / "fields.npz") for s in SEEDS]
        wp, t = z[0]["wp"], z[0]["time"]
        peak = lambda d, c: d[f"T_{c}"][:, wp].max(axis=1).astype(float)
        ref = peak(z[0], "A")
        top.plot(t, ref, color=INK, lw=1.4, label="A: FEM")
        for c, label, color, ls in cases:
            D = np.array([peak(d, c) - ref for d in z])
            band(low, t, D, color, label, lw=1.3, ls=ls)
            print(f"  {name} {c}: final peak {D[:, -1].mean():+.2f} K, largest {np.abs(D).max():.2f} K")
        low.axhline(0, color=INK, lw=0.8)
        top.set(title=f"({tag}) {name}", xlim=(0, t[-1]))
        low.set_xlabel("Time (s)")
        for ax in (top, low):
            ax.grid(True, which="major", alpha=0.3, lw=0.5)
    axes[0, 0].set_ylabel(r"Peak temperature of A ($^\circ$C)")
    axes[1, 0].set_ylabel("Difference from A (K)")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(out / "peak_temperature.pdf")


FIGURES = dict(contours_team=lambda o: contours("team", o), contours_aluminium=lambda o: contours("aluminium", o),
               convergence=convergence, scaling=scaling, operating_map=operating_map, rollout=rollout,
               skin_layers=skin_layers, peak_temperature=peak_temperature)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name", help=", ".join(FIGURES))
    ap.add_argument("--out", type=Path, default=cf.PAPER_FIG_DIR / "final")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for n in a.names or FIGURES:
        print(n)
        FIGURES[n](a.out)
