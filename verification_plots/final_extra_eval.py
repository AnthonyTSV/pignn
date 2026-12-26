"""Evaluations behind two supplement items that the queue of final_runs.py did not save.
Loads trained models only, nothing is trained.

  skin   |J| = sigma omega |A| across the workpiece at mid height, FEM and surrogate, for the
         skin-layer tests (results/final/controlled_skin*_s*)        -> extra/skin.npz
  loss   error of A and of the Joule source for every loss, schedule and seed
         (results/revision/gate)                                     -> extra/em_loss.json

    python verification_plots/final_extra_eval.py [skin] [loss]
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "optimisation")]
import final_runs as F  # noqa: E402
import run_revision as R  # noqa: E402

OUT = ROOT / "results" / "final" / "extra"
CKPT = "pimgn_trained_model.pth"


def skin(tmp):
    r = np.linspace(0.0, 14.95e-3, 300)
    data = {"r_mm": 1e3 * r}
    for mu in (1, 10, 50, 100):
        em = F.em_problem(f"skin{mu}")
        A = F.fem_A(em)
        wp = R.workpiece_nodes(em.mesh)
        xy = R.vertex_xy(em.mesh)
        z = 0.5 * (xy[wp, 1].min() + xy[wp, 1].max())
        line = R.P1Interp(em.mesh, np.column_stack([r, np.full_like(r, z)]), (7.5e-3, z))
        J = lambda a: em.sigma_workpiece * em.sigma_star * 2 * np.pi * em.frequency * em.A_star * np.abs(line(a))
        sur = []
        for s in F.SEEDS:
            name = f"controlled_skin{mu}_s{s}"
            p = np.asarray(F.em_model(em, ROOT / "results/final" / name / CKPT, tmp).predict(0))
            want = json.loads((ROOT / "results/final" / name / "summary.json").read_text())["final_l2"]
            got = R.rel_l2(p, A)
            assert abs(got - want) < 2e-3 * want + 1e-6, (name, got, want)  # same model, same error
            sur.append(J(p))
        data[f"fem_{mu}"], data[f"sur_{mu}"] = J(A), np.array(sur)
        dev = 100 * np.abs(data[f"sur_{mu}"] - J(A)).max(axis=1) / J(A).max()
        print(f"mu_r {mu}: largest deviation {np.round(dev, 2)} % of the FEM maximum", flush=True)
    np.savez_compressed(OUT / "skin.npz", **data)


def loss(tmp):
    rows = []
    for case in ("aluminium", "team"):
        em = F.em_problem(case)
        A, wp = F.fem_A(em), R.workpiece_nodes(em.mesh)
        q = F.joule(em, A)
        for kind in ("mass", "precond"):
            for sched in ("exp", "cosine"):
                for s in F.SEEDS:
                    name = f"{case}_{kind}_{sched}_s{s}"
                    d = json.loads((ROOT / "results/revision/gate" / name / "summary.json").read_text())
                    p = np.asarray(F.em_model(em, ROOT / "results/revision/gate" / name / CKPT, tmp).predict(0))
                    got = 100 * R.rel_l2(p, A)
                    assert abs(got - 100 * d["final_l2"]) < 2e-3 * got + 1e-4, (name, got, d["final_l2"])
                    rows.append(dict(case=case, loss=kind, schedule=sched, seed=s, A_pct=got,
                                     Q_pct=100 * R.rel_l2(F.joule(em, p)[wp], q[wp]),
                                     epochs_to=d["epochs_to"]))
                print(case, kind, sched, *(f"A {r['A_pct']:.2f} Q {r['Q_pct']:.2f}" for r in rows[-3:]), flush=True)
    (OUT / "em_loss.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        for name in sys.argv[1:] or ["skin", "loss"]:
            {"skin": skin, "loss": loss}[name](Path(t))
