"""Contour plots of FEM reference, surrogate and absolute error (Reviewer 1, comment 4).

For each case the figure shows |A| (time-harmonic, computed once), the Joule heat
density Q and the temperature T at three time instants. Every field is shown as
FEM reference | surrogate | |surrogate - FEM|. FEM and surrogate share one colour
scale per field; the error has its own colour bar.

Data (all nodal values on the first-order mesh vertices):

Aluminium (coupled chain, source-substitution study)
  mesh       results/coupled_physics_informed/test_ih_problem/results_data/mesh.vol
             (same vertices and numbering as the study's mesh, checked via its VTK)
  |A|, Q     results/coupled_physics_informed/ih_sensitivity_study/results_data/sources.npz
             (a_fem / a_gnn are scaled by A* = 2e-3; q_fem / q_gnn = 0.5 sigma omega^2 |A|^2)
  T          case_A_fem_source_fem_thermal  -> FEM reference (FEM source, FEM thermal)
             case_D_gnn_source_pignn_thermal -> surrogate (learned source, learned thermal)

Reduced TEAM 36 (surrogates tested separately)
  |A|, Q     results/physics_informed/em_team_36_problem/results_data/results_em.npz (A* = 3.9e-3)
  T          results/physics_informed/thermal_team_36_problem/results_data/results_thermal.npz
             (both FEM and PI-GNN thermal driven by the FEM source)

Run from the repository root:
    .venv/bin/python verification_plots/contour_fields.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import netgen.meshing as nm
import ngsolve as ng
import numpy as np
import scienceplots  # noqa: F401  (registers the "science" style)
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator

PAPER_FIG_DIR = Path("/mnt/c/Users/mrant/Documents/university/Masters/Padua_paper/figures")
FALLBACK_DIR = Path("verification_plots/contour_fields")

AL_DIR = Path("results/coupled_physics_informed/ih_sensitivity_study")
AL_MESH = Path("results/coupled_physics_informed/test_ih_problem/results_data/mesh.vol")
TEAM_EM_DIR = Path("results/physics_informed/em_team_36_problem/results_data")
TEAM_TH_DIR = Path("results/physics_informed/thermal_team_36_problem/results_data")

AL = dict(a_star=2e-3, sigma=37037037.0, freq=3000.0, steps=(10, 50, 100), dt=0.1)
TEAM = dict(a_star=3.9e-3, sigma=4761904.0, freq=2000.0, steps=(25, 125, 250), dt=0.1)

FONT = 8
plt.style.use(["science"])
plt.rcParams.update(
    {
        "font.size": FONT,
        "axes.labelsize": FONT,
        "axes.titlesize": FONT,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.top": False,
        "ytick.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "savefig.bbox": "standard",  # keep the exact page width (science style uses "tight")
    }
)

FIELD_CMAP = {"A": "viridis", "Q": "viridis", "T": "inferno"}
ERROR_CMAP = "Reds"
N_LEVELS = 24


# --------------------------------------------------------------------------- mesh
@dataclass
class MeshData:
    points_mm: np.ndarray  # (nv, 2) r, z in mm
    tri_all: mtri.Triangulation
    tri_wp: mtri.Triangulation
    wp_nodes: np.ndarray
    outlines: list = field(default_factory=list)  # boundary segments of workpiece and coil


def _boundary_segments(elements: list[list[int]], points: np.ndarray) -> np.ndarray:
    edges: dict[tuple[int, int], int] = {}
    for verts in elements:
        for a, b in zip(verts, verts[1:] + verts[:1]):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    segs = [points[[a, b]] for (a, b), n in edges.items() if n == 1]
    return np.asarray(segs)


def load_mesh(path: Path) -> MeshData:
    ngmesh = nm.Mesh(dim=2)
    ngmesh.Load(str(path))
    mesh = ng.Mesh(ngmesh)
    pts = np.array([v.point for v in mesh.vertices]) * 1e3

    tris_all, tris_wp = [], []
    by_mat: dict[str, list[list[int]]] = {}
    for el in mesh.Elements(ng.VOL):
        v = [x.nr for x in el.vertices]
        by_mat.setdefault(el.mat, []).append(v)
        # split quads into two triangles
        t = [v] if len(v) == 3 else [[v[0], v[1], v[2]], [v[0], v[2], v[3]]]
        tris_all += t
        if el.mat == "mat_workpiece":
            tris_wp += t

    wp_nodes = np.unique(np.asarray(tris_wp))
    outlines = [
        _boundary_segments(by_mat[m], pts) for m in ("mat_workpiece", "mat_coil") if m in by_mat
    ]
    return MeshData(
        points_mm=pts,
        tri_all=mtri.Triangulation(pts[:, 0], pts[:, 1], np.asarray(tris_all)),
        tri_wp=mtri.Triangulation(pts[:, 0], pts[:, 1], np.asarray(tris_wp)),
        wp_nodes=wp_nodes,
        outlines=outlines,
    )


# --------------------------------------------------------------------------- data
@dataclass
class Panel:
    key: str  # "A", "Q", "T"
    title: str
    symbol: str  # used in colour-bar labels
    unit: str
    fem: np.ndarray
    sur: np.ndarray
    domain: str  # "all" or "wp"
    rlim: tuple[float, float]
    r_ticks: tuple[float, ...]
    display_width_mm: float | None = None  # set for a radially stretched band
    err_unit: str | None = None  # unit of the difference, if it is not that of the field


def joule_heat(a_scaled: np.ndarray, sigma: float, freq: float, wp_nodes: np.ndarray):
    """Nodal Q = 0.5 sigma omega^2 |A|^2 on workpiece nodes (as in IHNNSolver.compute_joule_heat)."""
    omega = 2 * np.pi * freq
    q = np.zeros(a_scaled.shape[0])
    q[wp_nodes] = 0.5 * sigma * omega**2 * np.abs(a_scaled[wp_nodes]) ** 2
    return q


def aluminium_panels(mesh: MeshData):
    src = np.load(AL_DIR / "results_data/sources.npz")
    a_fem = src["a_fem"] * AL["a_star"]
    a_gnn = src["a_gnn"] * AL["a_star"]
    q_fem = joule_heat(a_fem, AL["sigma"], AL["freq"], mesh.wp_nodes)
    q_gnn = joule_heat(a_gnn, AL["sigma"], AL["freq"], mesh.wp_nodes)
    assert np.allclose(q_fem, src["q_fem"], rtol=1e-12, atol=1e-6)
    assert np.allclose(q_gnn, src["q_gnn"], rtol=1e-12, atol=1e-6)

    case_a = np.load(AL_DIR / "case_A_fem_source_fem_thermal/results_data/results_thermal.npz")
    case_d = np.load(AL_DIR / "case_D_gnn_source_pignn_thermal/results_data/results_thermal.npz")
    assert str(case_a["source_key"]) == "q_fem" and str(case_a["thermal_key"]) == "fem"
    assert str(case_d["source_key"]) == "q_gnn" and str(case_d["thermal_key"]) == "pignn"
    t_fem = case_a["predicted"]  # Case A rollout = FEM source + FEM thermal
    t_sur = case_d["predicted"]  # Case D rollout = learned source + learned thermal
    assert np.array_equal(case_d["exact"], t_fem), "Case D reference is not Case A"
    time = case_a["time"]

    wp_r = (0.0, 15.0)
    q_band = (12.0, 15.0)
    stretch = (wp_r[1] - wp_r[0]) / (q_band[1] - q_band[0])
    panels = [
        Panel("A", r"$|A|$", r"|A|", "Wb/m", np.abs(a_fem), np.abs(a_gnn), "all", (0.0, 38.0), (0, 15, 30)),
        Panel("Q", rf"$Q$, surface layer##($r$ stretched $\times{stretch:.0f}$)", "Q",
              r"W/m$^3$", q_fem, q_gnn, "wp", q_band, (12, 15), display_width_mm=wp_r[1] - wp_r[0]),
    ]
    for s in AL["steps"]:
        panels.append(
            Panel("T", rf"$T$, $t={time[s]:.1f}$\,s##(step {s})", "T", r"$^\circ$C",
                  t_fem[s], t_sur[s], "wp", wp_r, (0, 15))
        )
    extra = {"A_complex": (a_fem, a_gnn), "T_all": (t_fem, t_sur), "time": time}
    return panels, extra


def team_panels(mesh: MeshData):
    em = np.load(TEAM_EM_DIR / "results_em.npz")
    a_fem = em["exact"] * TEAM["a_star"]
    a_gnn = em["predicted"] * TEAM["a_star"]
    q_fem = joule_heat(a_fem, TEAM["sigma"], TEAM["freq"], mesh.wp_nodes)
    q_gnn = joule_heat(a_gnn, TEAM["sigma"], TEAM["freq"], mesh.wp_nodes)

    th = np.load(TEAM_TH_DIR / "results_thermal.npz")
    t_fem, t_sur = th["exact"], th["predicted"]
    time = np.arange(t_fem.shape[0]) * TEAM["dt"]

    wp_r = (0.0, 30.0)
    q_band = (28.0, 30.0)
    stretch = (wp_r[1] - wp_r[0]) / (q_band[1] - q_band[0])
    panels = [
        Panel("A", r"$|A|$", r"|A|", "Wb/m", np.abs(a_fem), np.abs(a_gnn), "all", (0.0, 75.0), (0, 30, 60)),
        Panel("Q", rf"$Q$, surface##($r$ $\times{stretch:.0f}$)", "Q", r"W/m$^3$",
              q_fem, q_gnn, "wp", q_band, (28, 30), display_width_mm=wp_r[1] - wp_r[0]),
    ]
    for s in TEAM["steps"]:
        panels.append(
            Panel("T", rf"$T$, $t={time[s]:.1f}$\,s##(step {s})", "T", r"$^\circ$C",
                  t_fem[s], t_sur[s], "wp", wp_r, (0, 30))
        )
    extra = {"A_complex": (a_fem, a_gnn), "T_all": (t_fem, t_sur), "time": time}
    return panels, extra


# --------------------------------------------------------------------------- plotting
def _sci_scale(vmax: float, unit: str):
    """Return (factor, label suffix) so that ticks are O(1-1000) and the unit stays SI."""
    if vmax <= 0:
        return 1.0, f"[{unit}]"
    exp = int(np.floor(np.log10(vmax)))
    if -1 <= exp <= 3:
        return 1.0, f"[{unit}]"
    return 10.0**-exp, rf"[$10^{{{exp}}}$ {unit}]"


def _nodes_in_window(mesh: MeshData, panel: Panel, zlim) -> np.ndarray:
    nodes = mesh.wp_nodes if panel.domain == "wp" else np.arange(mesh.points_mm.shape[0])
    p = mesh.points_mm[nodes]
    inside = (
        (p[:, 0] >= panel.rlim[0] - 1e-9) & (p[:, 0] <= panel.rlim[1] + 1e-9)
        & (p[:, 1] >= zlim[0] - 1e-9) & (p[:, 1] <= zlim[1] + 1e-9)
    )
    return nodes[inside]


def _draw(ax, tri, values, levels, cmap, rlim, zlim):
    # zorder below the rasterization threshold -> filled contours are rasterized in the PDF
    cs = ax.tricontourf(tri, values, levels=levels, cmap=cmap, extend="neither", zorder=-1)
    ax.set_rasterization_zorder(0)
    ax.set_xlim(*rlim)
    ax.set_ylim(*zlim)
    ax.set_aspect("auto")
    return cs


def make_figure(mesh: MeshData, panels: list[Panel], rows: list[tuple[list[int], tuple[float, float]]],
                scale_in_per_mm: float, out_path: Path, fig_width: float = 6.25,
                gap_in: float = 0.04, gap_group: float = 0.16, row_gap: float = 0.0):
    """rows: list of (panel indices, z-limits in mm). Every panel shares one length scale."""
    left, right = 0.40, 0.10
    top_pad, title_h = 0.04, 0.40
    xlabel_h, cbar_h, cbar_gap, cbar_lab = 0.27, 0.065, 0.03, 0.30
    cbar_block = 2 * (cbar_h + cbar_lab) + cbar_gap

    row_heights = [title_h + (zl[1] - zl[0]) * scale_in_per_mm + xlabel_h + cbar_block for _, zl in rows]
    fig_h = top_pad + sum(row_heights) + row_gap * (len(rows) - 1) + 0.02
    fig = plt.figure(figsize=(fig_width, fig_h))
    stats = []

    y_top = fig_h - top_pad
    for (row, zlim), row_h in zip(rows, row_heights):
        panel_h = (zlim[1] - zlim[0]) * scale_in_per_mm
        widths = [
            (p.display_width_mm if p.display_width_mm else p.rlim[1] - p.rlim[0]) * scale_in_per_mm
            for p in (panels[i] for i in row)
        ]
        group_w = [3 * w + 2 * gap_in for w in widths]
        total = sum(group_w) + gap_group * (len(row) - 1)
        avail = fig_width - left - right
        if total > avail + 1e-6:
            raise ValueError(f"Row too wide: {total:.2f} in > {avail:.2f} in; reduce scale_in_per_mm")
        x0 = left + (avail - total) / 2
        y_panel = y_top - title_h - panel_h

        for gi, pi in enumerate(row):
            p = panels[pi]
            w = widths[gi]
            gw = group_w[gi]
            tri = mesh.tri_wp if p.domain == "wp" else mesh.tri_all
            nodes = _nodes_in_window(mesh, p, zlim)
            all_nodes = mesh.wp_nodes if p.domain == "wp" else np.arange(mesh.points_mm.shape[0])

            vmax = max(p.fem[nodes].max(), p.sur[nodes].max())
            vmin = 0.0 if p.key in ("A", "Q") else min(p.fem[nodes].min(), p.sur[nodes].min())
            fac, unit_lab = _sci_scale(vmax, p.unit)
            err = np.abs(p.sur - p.fem)
            emax = err[nodes].max()
            efac, eunit_lab = _sci_scale(emax, p.err_unit or p.unit)
            levels = np.linspace(vmin * fac, vmax * fac, N_LEVELS + 1)
            elevels = np.linspace(0.0, emax * efac, N_LEVELS + 1)

            axes = [
                fig.add_axes([(x0 + ci * (w + gap_in)) / fig_width, y_panel / fig_h, w / fig_width, panel_h / fig_h])
                for ci in range(3)
            ]
            cs = _draw(axes[0], tri, p.fem * fac, levels, FIELD_CMAP[p.key], p.rlim, zlim)
            _draw(axes[1], tri, p.sur * fac, levels, FIELD_CMAP[p.key], p.rlim, zlim)
            ecs = _draw(axes[2], tri, err * efac, elevels, ERROR_CMAP, p.rlim, zlim)

            for ci, (ax, name) in enumerate(zip(axes, ("FEM", "Surr.", r"$|\Delta|$"))):
                ax.set_title(name, fontsize=7, pad=2)
                ax.set_xticks(p.r_ticks)
                labels = ax.set_xticklabels([f"{t:g}" for t in p.r_ticks])
                # keep edge labels inside the strip so neighbouring strips do not collide
                if np.isclose(p.r_ticks[0], p.rlim[0]):
                    labels[0].set_horizontalalignment("left")
                if np.isclose(p.r_ticks[-1], p.rlim[1]):
                    labels[-1].set_horizontalalignment("right")
                ax.tick_params(axis="x", pad=1.5)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
                if ci == 0 and gi == 0:
                    ax.set_ylabel(r"$z$ [mm]", labelpad=2)
                else:
                    ax.tick_params(axis="y", labelleft=False)
                if p.key == "A":
                    for seg in mesh.outlines:
                        ax.add_collection(LineCollection(seg, colors="w", linewidths=0.35, alpha=0.9))
                for spine in ax.spines.values():
                    spine.set_linewidth(0.4)
            axes[1].set_xlabel(r"$r$ [mm]", labelpad=1)

            title, _, subtitle = p.title.partition("##")
            fig.text((x0 + gw / 2) / fig_width, (y_top - 0.02) / fig_h, title,
                     ha="center", va="top", fontsize=FONT)
            if subtitle:
                fig.text((x0 + gw / 2) / fig_width, (y_top - 0.17) / fig_h, subtitle,
                         ha="center", va="top", fontsize=7)

            # colour bars stacked under the group: field (FEM + surrogate), then error
            yc1 = y_panel - xlabel_h - cbar_h
            yc2 = yc1 - cbar_lab - cbar_gap - cbar_h
            for yc, mappable, lab in (
                (yc1, cs, rf"${p.symbol}$ {unit_lab}"),
                (yc2, ecs, rf"$|\Delta {p.symbol}|$ {eunit_lab}"),
            ):
                cax = fig.add_axes([x0 / fig_width, yc / fig_h, gw / fig_width, cbar_h / fig_h])
                cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
                cb.locator = MaxNLocator(nbins=4 if gw > 1.2 else 3, min_n_ticks=2)
                cb.update_ticks()
                cb.ax.tick_params(labelsize=7, length=1.5, width=0.4, pad=1.0)
                cb.outline.set_linewidth(0.4)
                cb.set_label(lab, fontsize=FONT, labelpad=1.0)
                if cb.solids is not None:
                    cb.solids.set_rasterized(True)

            fem_all, sur_all = p.fem[all_nodes], p.sur[all_nodes]
            stats.append({
                "panel": p.title.replace("##", " ").replace("$", "").replace("\\,", " "),
                "fem_max": float(fem_all.max()),
                "sur_max": float(sur_all.max()),
                "max_abs_err": float(np.abs(sur_all - fem_all).max()),
                "max_abs_err_in_window": float(emax),
                "rel_l2_percent": float(100 * np.linalg.norm(sur_all - fem_all) / np.linalg.norm(fem_all)),
                "unit": p.unit,
            })
            x0 += gw + gap_group
        y_top -= row_h + row_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400)
    plt.close(fig)
    return stats


def _print_stats(name, stats, extra, wp_nodes, steps):
    print(f"\n=== {name} ===")
    for s in stats:
        print(
            f"{s['panel']:<40s} FEM max {s['fem_max']:.6g}  sur max {s['sur_max']:.6g}  "
            f"max|err| {s['max_abs_err']:.4g} (window {s['max_abs_err_in_window']:.4g})  "
            f"rel l2 {s['rel_l2_percent']:.3f} %  [{s['unit']}]"
        )
    a_f, a_s = extra["A_complex"]
    print(f"complex A: max|A_s - A_f| = {np.abs(a_s - a_f).max():.4g} Wb/m, "
          f"rel l2 = {100 * np.linalg.norm(a_s - a_f) / np.linalg.norm(a_f):.3f} %")
    t_f, t_s = extra["T_all"]
    tf, ts = t_f[:, wp_nodes], t_s[:, wp_nodes]
    print(f"T space-time rel l2 (steps>=1) = {100 * np.linalg.norm(ts[1:] - tf[1:]) / np.linalg.norm(tf[1:]):.3f} %")
    print(f"final peak T: FEM {tf[-1].max():.2f}, surrogate {ts[-1].max():.2f}")
    for k in steps:
        print(f"  step {k}: t = {extra['time'][k]:.1f} s, peak T FEM {tf[k].max():.2f} sur {ts[k].max():.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=PAPER_FIG_DIR if PAPER_FIG_DIR.is_dir() else FALLBACK_DIR)
    args = parser.parse_args()

    all_rows = []

    mesh_al = load_mesh(AL_MESH)
    assert len(mesh_al.wp_nodes) == 638
    panels, extra = aluminium_panels(mesh_al)
    stats = make_figure(mesh_al, panels, rows=[([0, 1], (62.0, 148.0)), ([2, 3, 4], (70.0, 140.0))],
                        scale_in_per_mm=0.0265, out_path=args.out_dir / "contours_aluminium.pdf")
    _print_stats("Aluminium (FEM = Case A, surrogate = Case D)", stats, extra, mesh_al.wp_nodes, AL["steps"])
    all_rows += [{"case": "aluminium", **s} for s in stats]

    mesh_team = load_mesh(TEAM_EM_DIR / "mesh.vol")
    mesh_team_th = load_mesh(TEAM_TH_DIR / "mesh.vol")
    assert np.array_equal(mesh_team.points_mm, mesh_team_th.points_mm)
    assert len(mesh_team.wp_nodes) == 1979
    panels, extra = team_panels(mesh_team)
    stats = make_figure(mesh_team, panels, rows=[([0, 1, 2, 3, 4], (225.0, 775.0))],
                        scale_in_per_mm=0.0084, gap_in=0.03, gap_group=0.12, out_path=args.out_dir / "contours_team.pdf")
    _print_stats("TEAM 36 (EM: FEM vs PI-GNN; thermal: FEM vs PI-GNN, both with FEM source)",
                 stats, extra, mesh_team.wp_nodes, TEAM["steps"])
    all_rows += [{"case": "team36", **s} for s in stats]

    csv_path = Path("verification_plots/contour_fields_stats.csv")
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved figures to {args.out_dir} and stats to {csv_path}")


if __name__ == "__main__":
    main()
