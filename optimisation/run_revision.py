"""Named experiments for the COMPEL revision, for the 16 GB GPU.

Every experiment is a list of independent jobs. A job writes into
``results/revision/<experiment>/<job>/`` and ends by writing ``summary.json``; a job
with a ``summary.json`` is skipped on the next run (use ``--force`` to redo it), so a
queue can be stopped and restarted.

    python optimisation/run_revision.py list                      # experiments and job counts
    python optimisation/run_revision.py list gate                 # job names of one experiment
    python optimisation/run_revision.py run gate --workers 4      # run all jobs, 4 at once
    python optimisation/run_revision.py run gate --only team_precond --dry-run
    python optimisation/run_revision.py job gate team_precond_cosine_s0   # one job, this process
    python optimisation/run_revision.py summary gate              # table + summary.csv

Experiments (reviewer comment in brackets):

  gate         EM loss x LR schedule x seed on aluminium and TEAM 36            [R1.3, R2.2]
  ablation     EM aluminium, layers {4,8,12,16} x width {64,128}                 [R1.3]
  param_em     parametric EM on the 4x4 (I, f) grid at mu_r = 100, the
               material of the parametric thermal model                          [R1.6]
  heldout      coupled EM -> Q -> thermal chain at unseen (I, f) against FEM      [R1.6]
  scaling      time and peak memory per epoch / per prediction vs mesh size,
               EM and thermal TEAM 36, with the FEM time on the same machine     [R2.3]
  coarse2fine  a model trained on the paper TEAM mesh, evaluated on finer meshes [R2.4]
  thermal_team TEAM 36 thermal retrained from scratch on the fast path, 3 seeds   [R2.2]

Added 22 Dec (plan experiments 1-4):

  multires      train on one or two TEAM mesh resolutions, evaluate on finer
                meshes; FEM interpolation baseline                              [R2.4]
  precond_var   cheaper preconditioners: K_re^-1, P at 4x omega*sigma, Jacobi,
                incomplete LU; records the cost of building P                    [R2.2]
  param_thermal parametric (I, f) thermal model on the fast path, paper and
                denser f grid, then the held-out chain with it                  [R1.6]
  team_chain    TEAM 36 four-case chain (A-D), published and revised models     [R2.2]

Defaults: torch.compile on for training (``--no-compile`` to switch off), TF32 off
(``--tf32`` to switch on; it moves results slightly). ``scaling`` always runs one job at a
time, because concurrent jobs would distort the timings.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "new_pignn", ROOT / "verification_plots"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_ROOT = Path(os.environ.get("REVISION_OUT", ROOT / "results" / "revision"))  # env override
PAPER = ROOT / "results" / "physics_informed"
PAPER_CKPT = {
    "em_team": PAPER / "em_team_36_problem" / "pimgn_trained_model.pth",
    "em_aluminium": PAPER / "em_aluminum" / "pimgn_trained_model.pth",
    "thermal_team": PAPER / "thermal_team_36_problem" / "pimgn_trained_model.pth",
    "thermal_param": PAPER / "thermal_ih_current_freq" / "pimgn_trained_model.pth",
}
MM = 1e-3
TEAM_LAYERS = [0.04899417051926398, 0.06859183872696957, 0.09602857421775739,
               0.13444000390486033, 0.18821600546680448, 0.2635024076535262]
GRID = [2000.0, 3000.0, 4000.0, 5000.0]  # training currents and frequencies (both axes)
HELDOUT_CASES = [  # (I, f, kind)
    (3000, 3000, "train"),  # control: a training point
    (2500, 2500, "interior"), (2500, 4500, "interior"), (3500, 3500, "interior"),
    (4500, 2500, "interior"), (4500, 4500, "interior"),
    (5500, 3000, "extrapolation"), (3000, 5500, "extrapolation"),
]
SCALES = [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.13]


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
@contextlib.contextmanager
def quiet(enabled=True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def rel_l2(a, b):
    import numpy as np

    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_name():
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float))
    tmp.replace(path)


def team_mesh(scale: float):
    """TEAM 36 mesh with all element sizes scaled (the recipe of the paper mesh at 1.0)."""
    from new_pignn.ih_geometry_and_mesh import (
        IHGeometryAndMesh, BilletParams, RectangularInductorParams,
    )

    with quiet():
        b = IHGeometryAndMesh(
            BilletParams(diameter=60 * MM, height=500 * MM),
            RectangularInductorParams(
                coil_inner_diameter=96 * MM, coil_height=500 * MM, winding_count=10,
                profile_width=20 * MM, profile_height=40 * MM, is_hollow=True,
                wall_thickness=3 * MM),
            h_workpiece=5 * MM * scale, h_coil=8 * MM * scale, h_air=100 * MM * scale,
            air_width=300 * MM, air_height_factor=2.0,
            workpiece_boundary_layer_thicknesses=[t * MM for t in TEAM_LAYERS])
        return b.generate()


def em_problem(case: str, scale: float = 1.0):
    from new_pignn.em_eddy_problems import (
        em_team_36_problem, eddy_current_problem_different_mu_r,
    )

    with quiet():
        if case == "team":
            return em_team_36_problem(mesh=None if scale == 1.0 else team_mesh(scale))
        if case == "aluminium":
            assert scale == 1.0, "mesh scaling is only set up for TEAM 36"
            return eddy_current_problem_different_mu_r(
                mu_r_workpiece=1, sigma_workpiece=37037037, a_star=2e-3)
    raise ValueError(case)


def param_em_problem(current, frequency):
    """EM problem of the parametric thermal model (create_ih_problem_curr_freq): mu_r = 100."""
    from new_pignn.em_eddy_problems import eddy_current_problem_different_currents

    with quiet():
        return eddy_current_problem_different_currents(
            current=float(current), frequency=float(frequency),
            mu_r_workpiece=100, sigma_workpiece=6289308)


def base_config(save_dir: Path, opts, **kw):
    cfg = {
        "epochs": opts.epochs,
        "lr": 1e-3,
        "min_lr": 1e-5,
        "save_dir": str(save_dir),
        "log_filename": "training_log.json",
        "save_interval": 1000,
        "save_epoch_interval": 100,
        "generate_ground_truth_for_validation": False,
        "training_mode": "physics",
        "physics_loss": True,
        "data_weight": 0.0,
        "batch_size": 1,
        "compile": opts.compile,
        "tf32": opts.tf32,
    }
    cfg.update(kw)
    return cfg


def em_config(save_dir, opts, **kw):
    return base_config(save_dir, opts, enforce_axis_regularity=True, **kw)


def thermal_config(save_dir, opts, **kw):
    return base_config(save_dir, opts, time_window=10, noise_sigma=1e-2, **kw)


def eval_config(save_dir, ckpt, kind, **kw):
    """Config that only loads a checkpoint (no training, no compile, no TF32)."""
    o = argparse.Namespace(epochs=1, compile=False, tf32=False)
    arch = {}
    summ = Path(ckpt).parent / "summary.json"
    if summ.is_file():  # a checkpoint from this runner: reuse its architecture
        model = json.loads(summ.read_text()).get("model", {})
        arch = {k: model[k] for k in ("hidden_dim", "num_layers") if k in model}
    saved = Path(ckpt).parent / "run_config.json"
    if saved.is_file():  # a checkpoint from final_runs.py: reuse its source features too
        run = json.loads(saved.read_text())
        arch.update({k: run[k] for k in ("hidden_dim", "num_layers", "source_feature",
                                         "source_ref") if run.get(k) is not None})
    make = em_config if kind == "em" else thermal_config
    cfg = make(save_dir, o, resume_from=str(ckpt), **arch, **kw)
    if kind == "em":
        cfg["require_checkpoint"] = True
    return cfg


def l2_history(logger, n_problems):
    """Mean L2 error over problems at each periodic evaluation: [(epoch, l2), ...]."""
    by_epoch = {}
    for e in logger.log_data["training_history"]["l2_error"]:
        v = e.get("l2_A", e.get("l2_total"))
        if v is not None:
            by_epoch.setdefault(e["epoch"], []).append(float(v))
    return [(ep, sum(v) / len(v)) for ep, v in sorted(by_epoch.items()) if len(v) == n_problems]


def first_epoch_below(hist, thr):
    return next((ep for ep, v in hist if v <= thr), None)


def train_em(problems, cfg, out: Path, extra: dict):
    """Train an EM model, evaluate it against FEM on its training problems, write summary."""
    import numpy as np
    import torch
    from new_pignn.trainer_em import PIMGNTrainerEM

    idx = list(range(len(problems)))
    tr = PIMGNTrainerEM(problems, cfg)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tr.train(train_problems_indices=idx)
    train_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    tr.save_logs()
    tr.save_checkpoint(str(out / "pimgn_trained_model.pth"), epoch=cfg["epochs"] - 1)

    with quiet():
        pred, gt, _ = tr.evaluate_with_ground_truth(problem_indices=idx)
    errs = [rel_l2(p, g) for p, g in zip(pred, gt)]
    hist = l2_history(tr.logger, len(idx))
    times = tr.logger.log_data["training_history"]["epoch_times"]
    summary = {
        **extra,
        "model": {"hidden_dim": int(cfg.get("hidden_dim", 128)),
                  "num_layers": int(cfg.get("num_layers", 12)),
                  "params": n_params(tr.model)},
        "config": {k: v for k, v in cfg.items() if k != "save_dir"},
        "gpu": gpu_name(),
        "epochs": cfg["epochs"],
        "train_s": train_s,
        "epoch_s_median": float(np.median(times[10:] if len(times) > 20 else times)),
        "peak_mem_mib": peak,
        "final_l2": float(np.mean(errs)),
        "final_l2_max": float(np.max(errs)),
        "final_l2_per_problem": errs,
        "epochs_to": {f"{p}pct": first_epoch_below(hist, p / 100) for p in (10, 5, 3, 2, 1)},
        "l2_history": hist,
    }
    q = [source_error(p, a, b) for p, a, b in zip(problems, pred, gt)]
    if all(v is not None for v in q):
        summary["source_l2_pct_per_problem"] = q
        summary["source_l2_pct"] = float(np.mean(q))
    pre = getattr(tr, "_precond", None)
    if pre and getattr(problems[idx[0]], "complex", False):  # cost of building P, against one sparse factorisation of the complex FEM matrix
        summary["precond_build_s"] = [float(p.build_s) for _, p in sorted(pre.items())]
        summary["fem_factor_s"] = fem_factor_time(tr.all_fem_solvers[idx[0]])
    return summary


def workpiece_nodes(mesh):
    """Boolean mask of the vertices that belong to a workpiece element."""
    import numpy as np

    mask = np.zeros(mesh.nv, dtype=bool)
    for el in mesh.ngmesh.Elements2D():
        if mesh.ngmesh.GetMaterial(el.index) == "mat_workpiece":
            mask[[v.nr - 1 for v in el.vertices]] = True
    return mask


def source_error(em, A_sur, A_fem):
    """Relative l2 error [%] of the nodal Joule heat in the workpiece; None without one."""
    if not getattr(em, "complex", False) or not getattr(em, "sigma_workpiece", 0):
        return None
    wp, n = workpiece_nodes(em.mesh), em.mesh.nv
    return 100 * rel_l2(nodal_joule(A_sur, em, n)[wp], nodal_joule(A_fem, em, n)[wp])


def fem_factor_time(fem, reps=3):
    """Median time of one sparse LU of the complex EM matrix restricted to the free dofs."""
    import scipy.sparse.linalg as spla
    from new_pignn.fast_physics import _to_scipy

    Kr, Ki = fem.bilinear_form
    free = fem._free_dofs_mask().cpu().numpy()
    K = (_to_scipy(Kr) + 1j * _to_scipy(Ki))[free][:, free].tocsc()
    return _time_it(lambda: spla.splu(K), reps, 1)


def em_eval(ckpt, scale, out: Path):
    """An EM checkpoint evaluated against FEM on the TEAM 36 mesh of one scale."""
    from new_pignn.trainer_em import PIMGNTrainerEM

    out.mkdir(parents=True, exist_ok=True)
    prob = em_problem("team", scale)
    with quiet():
        tr = PIMGNTrainerEM([prob], eval_config(out, ckpt, "em"))
        pred, gt, _ = tr.evaluate_with_ground_truth(problem_indices=[0])
    return dict(nodes=prob.mesh.nv, l2_A_pct=100 * rel_l2(pred[0], gt[0]))


def t_metrics(P, G):
    """Temperature errors of P against G, both [steps, nodes] on the same nodes."""
    m = min(len(P), len(G))
    return dict(spacetime_T_l2_pct=100 * rel_l2(P[1:m].ravel(), G[1:m].ravel()),
                final_T_l2_pct=100 * rel_l2(P[m - 1], G[m - 1]),
                Tmax_fem=float(G[m - 1].max()), Tmax_sur=float(P[m - 1].max()))


def thermal_eval(ckpt, scale, out: Path):
    """A thermal TEAM 36 checkpoint rolled out with the FEM source on the mesh of one scale."""
    import numpy as np
    from new_pignn.thermal_problems import ih_team_36_problem
    from new_pignn.trainer import PIMGNTrainer

    out.mkdir(parents=True, exist_ok=True)
    with quiet():
        prob = ih_team_36_problem(mesh_scale=scale)
        tr = PIMGNTrainer([prob], eval_config(out, ckpt, "thermal"))
        pred, gt, _ = tr.evaluate_with_ground_truth(problem_indices=[0])
    wp = np.asarray(prob.wp_node_mask, dtype=bool)
    return dict(nodes=prob.mesh.nv,
                **t_metrics(np.asarray(pred[0])[:, wp], np.asarray(gt[0])[:, wp]))


def vertex_xy(mesh):
    import numpy as np

    return np.array([p.p[:2] for p in mesh.ngmesh.Points()], dtype=float)


class P1Interp:
    """Evaluate nodal P1 fields of ``mesh`` at the points ``pts`` (exact P1 interpolation).

    Points are pulled towards ``centre`` by a relative 1e-7, so that points on an interface
    or on the outer boundary are found inside the intended elements."""

    def __init__(self, mesh, pts, centre):
        import numpy as np
        import ngsolve as ng

        self.fes = ng.H1(mesh, order=1)
        assert self.fes.ndof == mesh.nv, "P1 dofs must be the vertices"
        c = np.asarray(centre, dtype=float)
        q = c + (np.asarray(pts, dtype=float) - c) * (1 - 1e-7)
        self.mips = mesh(q[:, 0], q[:, 1])
        self.gf = ng.GridFunction(self.fes)

    def __call__(self, vals):
        import numpy as np

        vals = np.asarray(vals)[: self.fes.ndof]
        if np.iscomplexobj(vals):
            return self(vals.real) + 1j * self(vals.imag)
        self.gf.vec.FV().NumPy()[:] = vals
        return np.asarray(self.gf(self.mips)).ravel()


# --------------------------------------------------------------------------------------
# Experiments: each has jobs(opts) -> [dict(name=..., ...)] and run(job, opts, out) -> dict
# --------------------------------------------------------------------------------------
class Experiment:
    defaults: dict = {}
    timing = False  # True: never run jobs concurrently

    def jobs(self, opts):
        raise NotImplementedError

    def run(self, job, opts, out: Path):
        raise NotImplementedError


class Gate(Experiment):
    """Paper loss vs preconditioned loss, exponential (paper) vs cosine schedule."""

    defaults = dict(epochs=10000, seeds=[0, 1, 2], losses=["mass", "precond"],
                    schedules=["exp", "cosine"], cases=["aluminium", "team"])

    def jobs(self, o):
        return [dict(name=f"{c}_{l}_{s}_s{seed}", case=c, loss=l, schedule=s, seed=seed)
                for c in o.cases for l in o.losses for s in o.schedules for seed in o.seeds]

    def run(self, j, o, out):
        cfg = em_config(out, o, em_loss=j["loss"], schedule=j["schedule"], seed=j["seed"])
        return train_em([em_problem(j["case"])], cfg, out, dict(j))


class Ablation(Experiment):
    defaults = dict(epochs=10000, seeds=[0], losses=["precond"], schedules=["cosine"],
                    layers=[4, 8, 12, 16], widths=[64, 128], cases=["aluminium"])

    def jobs(self, o):
        return [dict(name=f"{c}_L{L}_W{W}_{l}_{s}_s{seed}", case=c, num_layers=L,
                     hidden_dim=W, loss=l, schedule=s, seed=seed)
                for c in o.cases for L in o.layers for W in o.widths
                for l in o.losses for s in o.schedules for seed in o.seeds]

    def run(self, j, o, out):
        cfg = em_config(out, o, em_loss=j["loss"], schedule=j["schedule"], seed=j["seed"],
                        num_layers=j["num_layers"], hidden_dim=j["hidden_dim"])
        return train_em([em_problem(j["case"])], cfg, out, dict(j))


class ParamEM(Experiment):
    """The parametric EM model of the paper's (I, f) study, but at mu_r = 100 so that it
    matches the parametric thermal model (the published (I, f) EM model is mu_r = 1)."""

    defaults = dict(epochs=10000, seeds=[0], losses=["precond"], schedules=["cosine"])

    def jobs(self, o):
        return [dict(name=f"param_em_{l}_{s}_s{seed}", loss=l, schedule=s, seed=seed)
                for l in o.losses for s in o.schedules for seed in o.seeds]

    def run(self, j, o, out):
        problems = [param_em_problem(i, f) for i in GRID for f in GRID]
        cfg = em_config(out, o, em_loss=j["loss"], schedule=j["schedule"], seed=j["seed"],
                        batch_size=2)
        s = train_em(problems, cfg, out, dict(j))
        s["grid"] = [[i, f] for i in GRID for f in GRID]
        return s


def nodal_joule(A_nd, em, n):
    """Q_i = 1/2 sigma omega^2 |A_i|^2 at the vertices (what get_source_function gives for P1)."""
    import numpy as np

    A = np.asarray(A_nd) * em.A_star
    sigma = em.sigma_workpiece * em.sigma_star
    omega = 2 * np.pi * em.frequency
    return 0.5 * sigma * omega**2 * np.abs(A[:n]) ** 2


class Heldout(Experiment):
    """EM surrogate -> nodal Joule source -> thermal surrogate, against EM FEM -> thermal FEM,
    at (I, f) outside the 4x4 training grid. Also reports the thermal surrogate driven by the
    FEM source, which separates the thermal error from the EM error."""

    defaults = dict(epochs=0)

    def em_ckpt(self, o):
        if o.em_ckpt:
            return Path(o.em_ckpt)
        # a finished param_em job, preferring the preconditioned / cosine / seed 0 run
        done = sorted((OUT_ROOT / "param_em").glob("*/summary.json"),
                      key=lambda p: p.parent.name != "param_em_precond_cosine_s0")
        return (done[0].parent if done else OUT_ROOT / "param_em" / "none") / "pimgn_trained_model.pth"

    def jobs(self, o):
        ck = self.em_ckpt(o)
        label = ("chain_" + ck.parent.name) if ck.is_file() else "thermal_only"
        if o.thermal_ckpt:  # keep results of other thermal models apart
            label += "__th_" + Path(o.thermal_ckpt).parent.name
        cases = HELDOUT_CASES
        if o.cases_if:
            cases = [(float(a), float(b), "custom") for a, b in
                     (c.split(":") for c in o.cases_if.split(","))]
        return [dict(name=f"{label}/I{int(i)}_f{int(f)}", current=i, frequency=f, kind=k,
                     em_ckpt=str(ck) if ck.is_file() else None) for i, f, k in cases]

    def run(self, j, o, out):
        import numpy as np
        from new_pignn.thermal_problems import create_ih_problem_curr_freq
        from new_pignn.fem import FEMSolver
        from new_pignn.fem_em import FEMSolverEM
        from new_pignn.trainer import PIMGNTrainer
        from new_pignn.trainer_em import PIMGNTrainerEM
        import torch

        I, f = j["current"], j["frequency"]
        with quiet():
            th = create_ih_problem_curr_freq(current=I, frequency=f)
        mesh, n = th.mesh, th.mesh.nv
        wp = np.asarray(th.wp_node_mask, dtype=bool)
        q_fem_problem = np.asarray(th.source_function, dtype=float).copy()

        t0 = time.time()
        with quiet():
            T_fem = np.asarray(FEMSolver(mesh, order=1, problem=th).solve_transient_problem(th))
        fem_thermal_s = time.time() - t0

        ck_th = Path(o.thermal_ckpt) if o.thermal_ckpt else PAPER_CKPT["thermal_param"]
        with quiet():
            th_tr = PIMGNTrainer([th], eval_config(out / "thermal", ck_th, "thermal"))

        def rollout():
            th_tr._fast.pop(0, None)  # the thermal graph carries the source: rebuild it
            p = th_tr.rollout(problem_idx=0)
            p = p[0] if isinstance(p, tuple) else p
            return np.asarray([np.asarray(x) for x in p])

        def t_metrics(T):
            Tf, Ts = T_fem[:, wp], T[:, wp]
            m = min(len(Tf), len(Ts))
            return {"final_T_l2_pct": 100 * rel_l2(Ts[m - 1], Tf[m - 1]),
                    "spacetime_T_l2_pct": 100 * rel_l2(Ts[1:m].ravel(), Tf[1:m].ravel()),
                    "Tmax_fem": float(Tf[m - 1].max()), "Tmax_sur": float(Ts[m - 1].max())}

        with quiet():
            T_th = rollout()
        res = {**j, "n_nodes": n, "fem_thermal_s": fem_thermal_s,
               "thermal_ckpt": str(ck_th), "thermal_with_fem_source": t_metrics(T_th)}

        if j["em_ckpt"]:
            em = param_em_problem(I, f)
            same = em.mesh.nv == n and np.allclose(
                np.array([p.p for p in em.mesh.ngmesh.Points()]),
                np.array([p.p for p in mesh.ngmesh.Points()]))
            if not same:
                raise RuntimeError("EM and thermal meshes differ: the chain needs one mesh")
            with quiet():
                A_fem = np.asarray(FEMSolverEM(mesh, order=1, problem=em,
                                               device=torch.device("cpu")).solve(em))
                em_tr = PIMGNTrainerEM([em], eval_config(out / "em", j["em_ckpt"], "em"))
                A_sur = np.asarray(em_tr.predict(problem_idx=0))
            q_fem = nodal_joule(A_fem, em, n)
            q_sur = nodal_joule(A_sur, em, n)
            th.source_function = np.where(wp, q_sur, 0.0)
            with quiet():
                T_chain = rollout()
            res.update({
                "em_A_l2_pct": 100 * rel_l2(A_sur, A_fem),
                "source_l2_pct": 100 * rel_l2(q_sur[wp], q_fem[wp]),
                "source_check_pct": 100 * rel_l2(q_fem[wp], q_fem_problem[wp]),
                "power_ratio_sur_fem": float(q_sur[wp].sum() / q_fem[wp].sum()),
                "chain": t_metrics(T_chain),
            })
        return res


def _time_it(fn, reps, warm):
    import numpy as np

    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


class Scaling(Experiment):
    """Training time per epoch, prediction time and peak GPU memory against mesh size."""

    defaults = dict(epochs=40)
    timing = True

    def jobs(self, o):
        scales = o.scales or SCALES
        return [dict(name=f"{k}_s{s}", kind=k, scale=s) for k in ("em", "thermal")
                for s in scales]

    def run(self, j, o, out):
        import numpy as np
        import torch
        from new_pignn.fem import FEMSolver
        from new_pignn.fem_em import FEMSolverEM
        from new_pignn.thermal_problems import ih_team_36_problem
        from new_pignn.trainer import PIMGNTrainer
        from new_pignn.trainer_em import PIMGNTrainerEM

        s = j["scale"]
        res = dict(j, gpu=gpu_name(), compile=o.compile, tf32=o.tf32)
        cuda = torch.cuda.is_available()
        if j["kind"] == "em":
            prob = em_problem("team", s)
            mesh = prob.mesh
            res["fem_solve_s"] = _time_it(lambda: FEMSolverEM(
                mesh, order=1, problem=prob, device=torch.device("cpu")).solve(prob), 3, 1)
            cfg = em_config(out, o, epochs=o.epochs, verify_fast_path=False, em_loss=o.loss_s)
            make = lambda: PIMGNTrainerEM([prob], cfg)
            infer = lambda tr: tr.predict(problem_idx=0)
            warm_inf, reps_inf = 3, 10
        else:
            with quiet():
                prob = ih_team_36_problem(mesh_scale=s)
            mesh = prob.mesh
            t0 = time.time()
            with quiet():
                FEMSolver(mesh, order=1, problem=prob).solve_transient_problem(prob)
            res["fem_solve_s"] = time.time() - t0
            cfg = thermal_config(out, o, epochs=getattr(o, "thermal_epochs", max(3, o.epochs // 10)),
                                 verify_fast_path=False, **getattr(o, "thermal_kw", {}))
            make = lambda: PIMGNTrainer([prob], cfg)
            infer = lambda tr: tr.rollout(problem_idx=0)
            warm_inf, reps_inf = 1, 3
        res.update(nodes=mesh.nv, elements=mesh.ne)
        try:
            with quiet():
                tr = make()
            res["params"] = n_params(tr.model)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            with quiet():
                tr.train(train_problems_indices=[0])
            res["train_peak_mem_mib"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
            t = tr.logger.log_data["training_history"]["epoch_times"]
            skip = min(len(t) - 1, max(1, len(t) // 4))  # drop compile / first-use epochs
            res["epoch_s_median"] = float(np.median(t[skip:]))
            res["epochs_timed"] = len(t) - skip
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            with quiet(), torch.no_grad():
                res["predict_s"] = _time_it(lambda: infer(tr), reps_inf, warm_inf)
            res["predict_peak_mem_mib"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
            res["status"] = "ok"
        except torch.cuda.OutOfMemoryError as e:  # the memory wall is a result too
            res.update(status="oom", error=str(e).splitlines()[0])
        return res


class CoarseToFine(Experiment):
    """A model trained on the paper TEAM 36 mesh, evaluated without retraining on finer
    meshes. EM uses --em-ckpt (default: the paper model); thermal uses --thermal-ckpt."""

    defaults = dict(epochs=0)

    def jobs(self, o):
        scales = o.scales or [1.0, 0.7, 0.5, 0.35]
        em_ck = Path(o.em_ckpt) if o.em_ckpt else PAPER_CKPT["em_team"]
        th_ck = Path(o.thermal_ckpt) if o.thermal_ckpt else PAPER_CKPT["thermal_team"]
        lab = lambda p, d: "paper" if p == d else p.parent.name
        return ([dict(name=f"em_{lab(em_ck, PAPER_CKPT['em_team'])}_s{s}", kind="em",
                      scale=s, ckpt=str(em_ck)) for s in scales]
                + [dict(name=f"thermal_{lab(th_ck, PAPER_CKPT['thermal_team'])}_s{s}",
                        kind="thermal", scale=s, ckpt=str(th_ck)) for s in scales])

    def run(self, j, o, out):
        evaluate = em_eval if j["kind"] == "em" else thermal_eval
        return dict(j, **evaluate(j["ckpt"], j["scale"], out))


class ThermalTeam(Experiment):
    """TEAM 36 thermal from scratch with the fast path (paper run: 10,085 epochs, 72.5 h)."""

    defaults = dict(epochs=10000, seeds=[0, 1, 2], schedules=["exp"])

    def jobs(self, o):
        return [dict(name=f"thermal_team_{s}_s{seed}", schedule=s, seed=seed)
                for s in o.schedules for seed in o.seeds]

    def run(self, j, o, out):
        import numpy as np
        import torch
        from new_pignn.thermal_problems import ih_team_36_problem
        from new_pignn.trainer import PIMGNTrainer

        with quiet():
            prob = ih_team_36_problem()
        cfg = thermal_config(out, o, schedule=j["schedule"], seed=j["seed"],
                             generate_ground_truth_for_validation=True, save_interval=300)
        tr = PIMGNTrainer([prob], cfg)
        t0 = time.time()
        tr.train(train_problems_indices=[0])
        train_s = time.time() - t0
        tr.save_logs()
        tr.save_checkpoint(str(out / "pimgn_trained_model.pth"), epoch=cfg["epochs"] - 1)
        with quiet():
            pred, gt, _ = tr.evaluate_with_ground_truth(problem_indices=[0])
        wp = np.asarray(prob.wp_node_mask, dtype=bool)
        P, G = np.asarray(pred[0])[:, wp], np.asarray(gt[0])[:, wp]
        m = min(len(P), len(G))
        times = tr.logger.log_data["training_history"]["epoch_times"]
        return dict(j, gpu=gpu_name(), train_s=train_s, epochs=cfg["epochs"],
                    epoch_s_median=float(np.median(times)), params=n_params(tr.model),
                    model={"hidden_dim": 128, "num_layers": 12},
                    spacetime_T_l2_pct=100 * rel_l2(P[1:m].ravel(), G[1:m].ravel()),
                    final_T_l2_pct=100 * rel_l2(P[m - 1], G[m - 1]))


# --------------------------------------------------------------------------------------
# Experiments added 22 Dec (plan: experiments 1-4)
# --------------------------------------------------------------------------------------
def ckpt_of(exp, job):
    return OUT_ROOT / exp / job / "pimgn_trained_model.pth"


def parse_set(ts: str):
    return [float(x) for x in ts.split("+")]


class MultiRes(Experiment):
    """Train on one or more TEAM 36 mesh resolutions, evaluate on finer meshes without
    retraining [R2.4]. Train set "1.0" reuses the gate (EM, preconditioned + cosine) and
    thermal_team checkpoints of the same seed when they exist. "1.4+1.0" trains only on
    meshes no finer than the paper mesh, so every evaluation mesh below 1.0 is finer than
    anything seen in training: the reviewer's train-coarse / deploy-fine test.
    fem_interp jobs give the baseline: the FEM solution of a coarse mesh interpolated (P1)
    onto the finer mesh, against the FEM solution of that mesh."""

    defaults = dict(epochs=10000, seeds=[0, 1, 2], kinds=["em", "thermal", "fem"],
                    train_sets=["1.0", "1.0+0.5", "1.4+1.0"],
                    thermal_sets=["1.0", "1.0+0.5"], thermal_seeds=[0],
                    fem_from=[1.0, 1.4], eval_scales=[1.0, 0.7, 0.5, 0.35, 0.25])

    def jobs(self, o):
        J = []
        if "em" in o.kinds:
            J += [dict(name=f"em_{ts}_s{seed}", kind="em", train_set=ts, seed=seed,
                       reuse=str(ckpt_of("gate", f"team_precond_cosine_s{seed}")) if ts == "1.0" else None)
                  for ts in o.train_sets for seed in o.seeds]
        if "thermal" in o.kinds:
            J += [dict(name=f"thermal_{ts}_s{seed}", kind="thermal", train_set=ts, seed=seed,
                       reuse=str(ckpt_of("thermal_team", f"thermal_team_exp_s{seed}")) if ts == "1.0" else None)
                  for ts in o.thermal_sets for seed in o.thermal_seeds]
        if "fem" in o.kinds:
            J += [dict(name=f"fem_interp_from{s}", kind="fem_interp", src=s) for s in o.fem_from]
        return J

    def run(self, j, o, out):
        if j["kind"] == "fem_interp":
            return self.fem_interp(j, o, out)
        import numpy as np
        res = dict(j)
        ckpt = Path(j["reuse"]) if j.get("reuse") else None
        if ckpt is not None and ckpt.is_file():
            res["trained_here"] = False
        else:
            scales = parse_set(j["train_set"])
            if j["kind"] == "em":
                problems = [em_problem("team", s) for s in scales]
                cfg = em_config(out, o, em_loss="precond", schedule="cosine", seed=j["seed"])
                res.update(train_em(problems, cfg, out, {}))
            else:
                from new_pignn.thermal_problems import ih_team_36_problem
                from new_pignn.trainer import PIMGNTrainer

                with quiet():
                    problems = [ih_team_36_problem(mesh_scale=s) for s in scales]
                # the thermal_team recipe (paper loss and schedule), several meshes per epoch
                cfg = thermal_config(out, o, schedule="exp", seed=j["seed"],
                                     generate_ground_truth_for_validation=True, save_interval=300)
                tr = PIMGNTrainer(problems, cfg)
                t0 = time.time()
                tr.train(train_problems_indices=list(range(len(problems))))
                times = tr.logger.log_data["training_history"]["epoch_times"]
                res.update(train_s=time.time() - t0, epochs=cfg["epochs"], gpu=gpu_name(),
                           epoch_s_median=float(np.median(times)), params=n_params(tr.model),
                           nodes_train=[p.mesh.nv for p in problems])
                tr.save_logs()
                tr.save_checkpoint(str(out / "pimgn_trained_model.pth"), epoch=cfg["epochs"] - 1)
                del tr
            ckpt = out / "pimgn_trained_model.pth"
            res["trained_here"] = True
        res["ckpt"] = str(ckpt)
        evaluate = em_eval if j["kind"] == "em" else thermal_eval
        res["eval"] = {f"s{s}": evaluate(ckpt, s, out / f"eval_s{s}") for s in o.eval_scales}
        return res

    def fem_interp(self, j, o, out):
        import numpy as np
        import torch
        from new_pignn.fem import FEMSolver
        from new_pignn.fem_em import FEMSolverEM
        from new_pignn.thermal_problems import ih_team_36_problem

        cpu = torch.device("cpu")
        src = j["src"]

        def em_fem(s):
            p = em_problem("team", s)
            with quiet():
                return p, np.asarray(FEMSolverEM(p.mesh, order=1, problem=p, device=cpu).solve(p))

        def th_fem(s):
            with quiet():
                p = ih_team_36_problem(mesh_scale=s)
                T = np.asarray(FEMSolver(p.mesh, order=1, problem=p).solve_transient_problem(p))
            return p, T

        em_s, A_s = em_fem(src)
        th_s, T_s = th_fem(src)
        res = dict(j, nodes_src=em_s.mesh.nv, eval={})
        for s in o.eval_scales:
            if s >= src:  # only meshes finer than the source
                continue
            em_f, A_f = em_fem(s)
            xy = vertex_xy(em_f.mesh)
            A_i = P1Interp(em_s.mesh, xy, xy.mean(axis=0))(A_s)
            r = dict(nodes=em_f.mesh.nv, l2_A_pct=100 * rel_l2(A_i, A_f[: len(A_i)]))
            th_f, T_f = th_fem(s)
            wp = np.asarray(th_f.wp_node_mask, dtype=bool)
            xy = vertex_xy(th_f.mesh)[wp]
            centre = 0.5 * (xy.min(axis=0) + xy.max(axis=0))  # inside the billet
            interp = P1Interp(th_s.mesh, xy, centre)
            T_i = np.stack([interp(T) for T in T_s])
            r.update(t_metrics(T_i, T_f[:, wp]))
            res["eval"][f"s{s}"] = r
        return res


PRECOND_VARIANTS = {  # name -> trainer config of the preconditioned EM loss
    "exact": dict(precond_kind="exact"),                       # gate: P = (K_re + K_im)^-1
    "kre": dict(precond_kind="exact", precond_im_scale=0.0),   # K_re^-1: no frequency, no sigma
    "a0.25": dict(precond_kind="exact", precond_im_scale=0.25),
    "a4": dict(precond_kind="exact", precond_im_scale=4.0),    # built at 4x omega*sigma
    "jacobi": dict(precond_kind="jacobi"),                     # diagonal only, no factorisation
    "ilu": dict(precond_kind="ilu"),                           # incomplete LU, drop 1e-3, fill 2
}


class PrecondVar(Experiment):
    """Is the exact per-problem factorisation in the preconditioned loss needed? [R2.2]
    Variants of P (see PRECOND_VARIANTS) with the cosine schedule; compare with gate
    *_precond_cosine (exact P) and *_mass_cosine (no P). Case "param" (opt-in) trains the
    parametric (I, f) model of param_em with each variant."""

    defaults = dict(epochs=10000, seeds=[0, 1, 2], variants=["kre", "a4", "jacobi", "ilu"],
                    cases=["aluminium", "team"], schedules=["cosine"])

    def jobs(self, o):
        return [dict(name=f"{c}_{v}_{s}_s{seed}", case=c, variant=v, schedule=s, seed=seed)
                for c in o.cases for v in o.variants for s in o.schedules for seed in o.seeds]

    def run(self, j, o, out):
        kw = dict(PRECOND_VARIANTS[j["variant"]])
        if j["case"] == "param":
            problems = [param_em_problem(i, f) for i in GRID for f in GRID]
            kw["batch_size"] = 2
        else:
            problems = [em_problem(j["case"])]
        cfg = em_config(out, o, em_loss="precond", schedule=j["schedule"], seed=j["seed"], **kw)
        return train_em(problems, cfg, out, dict(j))


THERMAL_GRIDS = {  # (currents, frequencies); "dense" avoids every held-out frequency
    "paper": (GRID, GRID),
    "dense": (GRID, [2000.0, 2600.0, 3200.0, 3800.0, 4400.0, 5000.0]),
}


class ParamThermal(Experiment):
    """The parametric (I, f) thermal model retrained on the fast path, on the paper's 4x4
    grid and on a denser frequency grid, then the held-out chain of `heldout` with the new
    model [R1.6]. The published model: 2,000 epochs, exponential decay, 10 h."""

    defaults = dict(epochs=2000, seeds=[0], grids=["paper", "dense"], schedules=["cosine"])

    def jobs(self, o):
        return [dict(name=f"param_thermal_{g}_{s}_s{seed}", grid=g, schedule=s, seed=seed)
                for g in o.grids for s in o.schedules for seed in o.seeds]

    def run(self, j, o, out):
        import numpy as np
        from new_pignn.thermal_problems import create_ih_problem_curr_freq
        from new_pignn.trainer import PIMGNTrainer

        Is, fs = THERMAL_GRIDS[j["grid"]]
        with quiet():
            problems = [create_ih_problem_curr_freq(current=i, frequency=f) for i in Is for f in fs]
        idx = list(range(len(problems)))
        cfg = thermal_config(out, o, schedule=j["schedule"], seed=j["seed"], batch_size=2,
                             generate_ground_truth_for_validation=True, save_interval=100)
        tr = PIMGNTrainer(problems, cfg)
        t0 = time.time()
        tr.train(train_problems_indices=idx)
        train_s = time.time() - t0
        tr.save_logs()
        ckpt = out / "pimgn_trained_model.pth"
        tr.save_checkpoint(str(ckpt), epoch=cfg["epochs"] - 1)
        with quiet():
            pred, gt, _ = tr.evaluate_with_ground_truth(problem_indices=idx)
        errs = []
        for p, P, G in zip(problems, pred, gt):
            wp = np.asarray(p.wp_node_mask, dtype=bool)
            errs.append(t_metrics(np.asarray(P)[:, wp], np.asarray(G)[:, wp])["spacetime_T_l2_pct"])
        times = tr.logger.log_data["training_history"]["epoch_times"]
        res = dict(j, gpu=gpu_name(), train_s=train_s, epochs=cfg["epochs"],
                   epoch_s_median=float(np.median(times)), params=n_params(tr.model),
                   n_settings=len(problems), grid=[[i, f] for i in Is for f in fs],
                   train_spacetime_pct_mean=float(np.mean(errs)),
                   train_spacetime_pct_max=float(np.max(errs)),
                   train_spacetime_pct=errs)
        del tr

        # held-out chain with the new thermal model and the param_em EM model
        h = Heldout()
        o2 = argparse.Namespace(**vars(o))
        o2.thermal_ckpt, o2.em_ckpt = str(ckpt), None
        em_ck = h.em_ckpt(o2)
        res["heldout"] = []
        for i, f, kind in HELDOUT_CASES:
            hj = dict(name=f"I{int(i)}_f{int(f)}", current=i, frequency=f, kind=kind,
                      on_grid=bool(i in Is and f in fs),
                      em_ckpt=str(em_ck) if em_ck.is_file() else None)
            hout = out / "heldout" / hj["name"]
            hout.mkdir(parents=True, exist_ok=True)
            res["heldout"].append(h.run(hj, o2, hout))
        return res


class TeamChain(Experiment):
    """Reduced TEAM 36 coupled chain with the four source / thermal-solver combinations
    (A FEM+FEM, B learned source + FEM, C FEM source + learned, D learned + learned), as in
    the aluminium case. "paper" uses the published models; "revised_s<k>" pairs gate
    team_precond_cosine_s<k> with thermal_team_exp_s<k>. Evaluation only."""

    defaults = dict(epochs=0, seeds=[0, 1, 2])

    def pairs(self, o):
        p = {"paper": (PAPER_CKPT["em_team"], PAPER_CKPT["thermal_team"])}
        for s in o.seeds:
            p[f"revised_s{s}"] = (ckpt_of("gate", f"team_precond_cosine_s{s}"),
                                  ckpt_of("thermal_team", f"thermal_team_exp_s{s}"))
        return p

    def jobs(self, o):
        J = []
        for name, (e, t) in self.pairs(o).items():
            if e.is_file() and t.is_file():
                J.append(dict(name=name, em_ckpt=str(e), thermal_ckpt=str(t)))
            else:
                print(f"team_chain: {name} skipped, checkpoint missing", file=sys.stderr)
        return J

    def run(self, j, o, out):
        import numpy as np
        import torch
        import ngsolve as ng
        from new_pignn.em_eddy_problems import em_team_36_problem
        from new_pignn.fem import FEMSolver
        from new_pignn.fem_em import FEMSolverEM
        from new_pignn.thermal_problems import ih_team_36_problem
        from new_pignn.trainer import PIMGNTrainer
        from new_pignn.trainer_em import PIMGNTrainerEM

        with quiet():
            th = ih_team_36_problem()
            em = em_team_36_problem(mesh=th.mesh)
        mesh, n = th.mesh, th.mesh.nv
        wp = np.asarray(th.wp_node_mask, dtype=bool)
        q_problem = np.asarray(th.source_function, dtype=float).copy()

        # lumped axisymmetric weights w_i = int_wp 2 pi r phi_i, so P = sum_i Q_i w_i
        fes = ng.H1(mesh, order=1)
        lf = ng.LinearForm(fes)
        lf += 2 * np.pi * ng.x * fes.TestFunction() * ng.dx(definedon=mesh.Materials("mat_workpiece"))
        lf.Assemble()
        w = lf.vec.FV().NumPy().copy()

        def joule(A):
            return np.where(wp, nodal_joule(A, em, n), 0.0)

        def fem_T(q):
            th.source_function = q
            with quiet():
                return np.asarray(FEMSolver(mesh, order=1, problem=th).solve_transient_problem(th))

        with quiet():
            A_fem = np.asarray(FEMSolverEM(mesh, order=1, problem=em,
                                           device=torch.device("cpu")).solve(em))
            em_tr = PIMGNTrainerEM([em], eval_config(out / "em", j["em_ckpt"], "em"))
            A_sur = np.asarray(em_tr.predict(problem_idx=0))
            th_tr = PIMGNTrainer([th], eval_config(out / "thermal", j["thermal_ckpt"], "thermal"))
        q_fem, q_sur = joule(A_fem), joule(A_sur)

        def sur_T(q):
            th.source_function = q
            th_tr._fast.pop(0, None)  # the thermal graph carries the source: rebuild it
            with quiet():
                p = th_tr.rollout(problem_idx=0)
            p = p[0] if isinstance(p, tuple) else p
            return np.asarray([np.asarray(x) for x in p])

        T = {"A": fem_T(q_fem), "B": fem_T(q_sur), "C": sur_T(q_fem), "D": sur_T(q_sur)}
        ref = T["A"][:, wp]
        res = dict(j, n_nodes=n,
                   em_A_l2_pct=100 * rel_l2(A_sur[:n], A_fem[:n]),
                   source_l2_pct=100 * rel_l2(q_sur[wp], q_fem[wp]),
                   source_check_pct=100 * rel_l2(q_fem[wp], q_problem[wp]),
                   power_fem_kw=float(q_fem @ w) / 1e3, power_sur_kw=float(q_sur @ w) / 1e3,
                   Tmax_A=float(ref[-1].max()))
        for c in "BCD":
            m = t_metrics(T[c][:, wp], ref)
            m["dTmax_K"] = m["Tmax_sur"] - m["Tmax_fem"]
            res[c] = m
        return res


EXPERIMENTS = {
    "gate": Gate(), "ablation": Ablation(), "param_em": ParamEM(), "heldout": Heldout(),
    "scaling": Scaling(), "coarse2fine": CoarseToFine(), "thermal_team": ThermalTeam(),
    "multires": MultiRes(), "precond_var": PrecondVar(), "param_thermal": ParamThermal(),
    "team_chain": TeamChain(),
}


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
PASS = ["epochs", "seeds", "losses", "schedules", "cases", "layers", "widths", "scales",
        "em_ckpt", "thermal_ckpt", "cases_if", "loss_s", "kinds", "train_sets", "eval_scales",
        "variants", "grids"]


def resolve(exp: Experiment, opts):
    o = argparse.Namespace(**vars(opts))
    for k, v in exp.defaults.items():
        if getattr(o, k, None) is None:
            setattr(o, k, v)
    return o


def passthrough(opts):
    """The user's overrides, as arguments for a child `job` process."""
    args = []
    for k in PASS:
        v = getattr(opts, k, None)
        if v is None:
            continue
        flag = "--" + k.replace("_", "-")
        args += [flag] + ([str(x) for x in v] if isinstance(v, list) else [str(v)])
    args += ["--compile" if opts.compile else "--no-compile"]
    if opts.tf32:
        args.append("--tf32")
    return args


def run_job(exp_name, job_name, opts):
    exp = EXPERIMENTS[exp_name]
    o = resolve(exp, opts)
    job = next((j for j in exp.jobs(o) if j["name"] == job_name), None)
    if job is None:
        sys.exit(f"no job {job_name!r} in {exp_name}; see `list {exp_name}`")
    out = OUT_ROOT / exp_name / job_name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = exp.run(job, o, out)
    res["wall_s"] = time.time() - t0
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / "summary.json", res)
    print(f"[done] {exp_name}/{job_name} in {res['wall_s']:.0f} s")


def run_all(exp_name, opts):
    exp = EXPERIMENTS[exp_name]
    o = resolve(exp, opts)
    jobs = [j for j in exp.jobs(o) if not opts.only or any(s in j["name"] for s in opts.only)]
    todo = [j for j in jobs if opts.force or not (OUT_ROOT / exp_name / j["name"] / "summary.json").is_file()]
    workers = 1 if exp.timing else max(1, opts.workers)
    print(f"{exp_name}: {len(jobs)} jobs, {len(jobs) - len(todo)} done, "
          f"{len(todo)} to run, {workers} at a time")
    if opts.dry_run:
        for j in todo:
            print("  ", j["name"])
        return 0

    def one(j):
        out = OUT_ROOT / exp_name / j["name"]
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "job", exp_name, j["name"]]
        cmd += passthrough(opts)
        t0 = time.time()
        with open(out / "log.txt", "a") as log:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            log.flush()
            # One inductor cache per job: concurrent jobs sharing the default cache can read
            # half-written kernels (Windows: "null bytes" / missing triton_* attribute).
            env = dict(os.environ)
            env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(
                Path(tempfile.gettempdir()) / "pignn_inductor" / exp_name / j["name"].replace("/", "_")))
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                env=env).returncode
        status = "ok" if rc == 0 else f"FAILED (exit {rc}, see {out / 'log.txt'})"
        print(f"  {j['name']}: {status} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        return rc

    with ThreadPoolExecutor(workers) as pool:
        rcs = list(pool.map(one, todo))
    failed = sum(rc != 0 for rc in rcs)
    print(f"{exp_name}: {len(todo) - failed} finished, {failed} failed")
    return 1 if failed else 0


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k not in ("config", "model"):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, dict)):
            continue
        else:
            out[key] = v
    return out


def summarise(exp_name):
    root = OUT_ROOT / exp_name
    rows = []
    for p in sorted(root.rglob("summary.json")):
        d = json.loads(p.read_text())
        r = flatten(d)
        if "model" in d:
            r.update({f"model.{k}": v for k, v in d["model"].items()})
        rows.append(r)
    if not rows:
        print(f"{exp_name}: no finished jobs under {root}")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(root / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{exp_name}: {len(rows)} finished jobs -> {root / 'summary.csv'}")

    if exp_name == "multires":  # mean +- std over seeds of the error on each mesh
        groups = {}
        for r in rows:
            groups.setdefault(r["name"].rsplit("_s", 1)[0], []).append(r)
        scales = sorted({k[5:].rsplit(".", 1)[0] for r in rows for k in r if k.startswith("eval.")},
                        key=lambda x: -float(x[1:]))
        print("  " + f"{'run':30s} {'n':>2s} " + " ".join(f"{s:>13s}" for s in scales))
        for g, rs in sorted(groups.items()):
            metrics = {"em": ["l2_A_pct"], "thermal": ["spacetime_T_l2_pct"],
                       "fem_interp": ["l2_A_pct", "spacetime_T_l2_pct"]}[rs[0]["kind"]]
            for m in metrics:
                cells = []
                for sc in scales:
                    v = [r[f"eval.{sc}.{m}"] for r in rs if r.get(f"eval.{sc}.{m}") is not None]
                    if not v:
                        cells.append(f"{'-':>13s}")
                        continue
                    mu = sum(v) / len(v)
                    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / max(1, len(v) - 1))
                    cells.append(f"{mu:7.2f} ± {sd:4.2f}")
                lab = g + (" (A)" if m == "l2_A_pct" else " (T)")
                print(f"  {lab:30s} {len(rs):2d} " + " ".join(cells))
        print("  (A): relative l2 error of A [%]; (T): space-time temperature error [%]")
    elif exp_name in ("gate", "ablation", "param_em", "precond_var"):  # mean +- std over seeds
        groups = {}
        for r in rows:
            g = r["name"].rsplit("_s", 1)[0]
            groups.setdefault(g, []).append(r)
        print(f"  {'run':34s} {'n':>2s} {'final L2 %':>14s} {'ep->3%':>8s} {'s/epoch':>8s} {'params':>9s}")
        for g, rs in sorted(groups.items()):
            v = [100 * r["final_l2"] for r in rs]
            mu = sum(v) / len(v)
            sd = math.sqrt(sum((x - mu) ** 2 for x in v) / max(1, len(v) - 1))
            e3 = [r.get("epochs_to.3pct") for r in rs]
            e3s = "/".join("-" if e is None else str(e) for e in e3)
            print(f"  {g:34s} {len(rs):2d} {mu:8.2f} ± {sd:4.2f} {e3s:>8s} "
                  f"{rs[0]['epoch_s_median']:8.3f} {rs[0].get('model.params', 0):9d}")
    else:
        show = [k for k in keys if k not in ("name", "finished", "config", "gpu", "em_ckpt",
                                              "thermal_ckpt", "ckpt", "error")]
        print("  " + " | ".join(show))
        for r in rows:
            print("  " + " | ".join(
                f"{r.get(k):.4g}" if isinstance(r.get(k), float) else str(r.get(k, ""))
                for k in show))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["list", "run", "job", "summary"])
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("job_name", nargs="?")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="+", help="run only jobs whose name contains one of these")
    ap.add_argument("--force", action="store_true", help="rerun finished jobs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--losses", nargs="+", choices=["mass", "precond"])
    ap.add_argument("--schedules", nargs="+", choices=["exp", "cosine", "constant"])
    ap.add_argument("--cases", nargs="+", choices=["aluminium", "team", "param"],
                    help="param: precond_var only")
    ap.add_argument("--kinds", nargs="+", choices=["em", "thermal", "fem"], help="multires")
    ap.add_argument("--train-sets", dest="train_sets", nargs="+",
                    help="multires EM: mesh scales joined by +, e.g. 1.0+0.5 1.4+1.0")
    ap.add_argument("--eval-scales", dest="eval_scales", type=float, nargs="+", help="multires")
    ap.add_argument("--variants", nargs="+", choices=list(PRECOND_VARIANTS), help="precond_var")
    ap.add_argument("--grids", nargs="+", choices=list(THERMAL_GRIDS), help="param_thermal")
    ap.add_argument("--layers", type=int, nargs="+")
    ap.add_argument("--widths", type=int, nargs="+")
    ap.add_argument("--scales", type=float, nargs="+")
    ap.add_argument("--em-ckpt", dest="em_ckpt")
    ap.add_argument("--thermal-ckpt", dest="thermal_ckpt")
    ap.add_argument("--cases-if", dest="cases_if",
                    help="heldout: comma-separated I:f pairs, e.g. 2500:3500,4500:4500")
    ap.add_argument("--loss-s", dest="loss_s", default=None, choices=["mass", "precond"],
                    help="scaling: EM loss to time (default mass, the paper loss)")
    ap.add_argument("--compile", dest="compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--tf32", action="store_true")
    opts = ap.parse_args(argv)
    if opts.loss_s is None:
        opts.loss_s = "mass"
    os.chdir(ROOT)

    names = list(EXPERIMENTS) if opts.experiment in (None, "all") else [opts.experiment]
    for n in names:
        if n not in EXPERIMENTS:
            sys.exit(f"unknown experiment {n!r}; one of {', '.join(EXPERIMENTS)}")

    if opts.command == "list":
        for n in names:
            jobs = EXPERIMENTS[n].jobs(resolve(EXPERIMENTS[n], opts))
            done = sum((OUT_ROOT / n / j["name"] / "summary.json").is_file() for j in jobs)
            print(f"{n:13s} {len(jobs):3d} jobs, {done} done")
            if opts.experiment not in (None, "all"):
                for j in jobs:
                    print("   ", j["name"])
        return 0
    if opts.command == "summary":
        for n in names:
            summarise(n)
        return 0
    if opts.command == "job":
        run_job(opts.experiment, opts.job_name, opts)
        return 0
    rc = 0
    for n in names:
        rc |= run_all(n, opts)
    return rc


if __name__ == "__main__":
    sys.exit(main())
