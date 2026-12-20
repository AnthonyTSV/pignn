"""End-to-end timing of the coupled TEAM 36 chain (reviewer R1.2) and FEM at matched accuracy.

FEM chain:       EM FEM solve -> nodal Joule source -> thermal FEM (250 backward-Euler steps).
Surrogate chain: EM surrogate -> nodal Joule source -> thermal surrogate rollout (25 bundles).
Both chains start from a built mesh and problem objects; mesh generation, checkpoint loading and
training are excluded. The surrogate chain rebuilds the thermal graph cache for the new source.

Also runs the thermal FEM at coarser time steps to find the step at which FEM matches the
surrogate's accuracy against the dt = 0.1 s reference.

Run from the repository root:  python verification_plots/end_to_end_timing.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import ngsolve as ng

import new_pignn.thermal_problems as tp
from new_pignn.containers import TimeConfig
from new_pignn.em_eddy_problems import em_team_36_problem
from new_pignn.fem import FEMSolver
from new_pignn.fem_em import FEMSolverEM
from new_pignn.trainer import PIMGNTrainer
from new_pignn.trainer_em import PIMGNTrainerEM

EM_CKPT = ROOT / "results/physics_informed/em_team_36_problem/pimgn_trained_model.pth"
TH_CKPT = ROOT / "results/physics_informed/thermal_team_36_problem/pimgn_trained_model.pth"
OUT = ROOT / "verification_plots/computational_speedup/end_to_end.json"
REPEATS, WARMUPS = 5, 1


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(fn):
    for _ in range(WARMUPS):
        with quiet():
            fn()
        sync()
    t = []
    out = None
    for _ in range(REPEATS):
        sync()
        t0 = time.perf_counter()
        with quiet():
            out = fn()
        sync()
        t.append(time.perf_counter() - t0)
    return float(np.mean(t)), float(np.std(t, ddof=1)), out


def team_thermal_problem(dt):
    """ih_team_36_problem() with a different time step (same mesh, materials, source)."""
    orig = tp.TimeConfig
    tp.TimeConfig = lambda dt_=None, t_final=None, **kw: orig(dt=dt, t_final=t_final)
    try:
        with quiet():
            return tp.ih_team_36_problem()
    finally:
        tp.TimeConfig = orig


def nodal_joule(A_nd, em_problem, wp_nodes, n):
    """Q_i = 1/2 sigma omega^2 |A_i|^2 at workpiece vertices (as get_source_function does for P1)."""
    A = np.asarray(A_nd) * em_problem.A_star
    sigma = em_problem.sigma_workpiece * em_problem.sigma_star
    omega = 2 * np.pi * em_problem.frequency
    q = np.zeros(n)
    q[wp_nodes] = 0.5 * sigma * omega**2 * np.abs(A[wp_nodes]) ** 2
    return q


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    th = team_thermal_problem(0.1)
    mesh = th.mesh
    with quiet():
        em = em_team_36_problem(mesh=mesh)
    n = mesh.nv
    wp_nodes = np.flatnonzero(np.asarray(th.source_function) != 0)
    # include workpiece nodes where Q happens to be 0
    wp = set()
    for el in mesh.ngmesh.Elements2D():
        if mesh.ngmesh.GetMaterial(el.index) == "mat_workpiece":
            wp.update(v.nr - 1 for v in el.vertices)
    wp_nodes = np.array(sorted(wp))

    # --- FEM chain -------------------------------------------------------------------------
    def fem_chain(problem=th):
        A = FEMSolverEM(mesh, order=1, problem=em, device=torch.device("cpu")).solve(em)
        problem.source_function = nodal_joule(A, em, wp_nodes, n)
        T = FEMSolver(mesh, order=1, problem=problem).solve_transient_problem(problem)
        return A, np.asarray(T)

    # sanity: our nodal Q from FEM A equals the problem's source
    with quiet():
        A_fem = FEMSolverEM(mesh, order=1, problem=em, device=torch.device("cpu")).solve(em)
    q_fem = nodal_joule(A_fem, em, wp_nodes, n)
    src_check = rel_l2(q_fem[wp_nodes], np.asarray(th.source_function)[wp_nodes])

    fem_mean, fem_std, (A_fem, T_fem) = measure(fem_chain)

    # component timings of the FEM chain
    em_mean, em_std, _ = measure(
        lambda: FEMSolverEM(mesh, order=1, problem=em, device=torch.device("cpu")).solve(em))

    # --- surrogate chain -------------------------------------------------------------------
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with quiet():
        em_tr = PIMGNTrainerEM([em], config={
            "epochs": 1, "lr": 1e-3, "generate_ground_truth_for_validation": False,
            "save_dir": str(ROOT / "verification_plots/computational_speedup/em_pignn_e2e"),
            "enforce_axis_regularity": True, "training_mode": "physics", "data_weight": 0.0,
            "physics_loss": True, "batch_size": 1, "resume_from": str(EM_CKPT),
            "require_checkpoint": True, "verify_fast_path": False})
        th_s = team_thermal_problem(0.1)
        th_tr = PIMGNTrainer([th_s], config={
            "epochs": 1, "lr": 1e-3, "time_window": 10, "noise_sigma": 1e-2,
            "generate_ground_truth_for_validation": False,
            "save_dir": str(ROOT / "verification_plots/computational_speedup/thermal_pignn_e2e"),
            "training_mode": "physics", "data_weight": 0.0, "physics_loss": True,
            "batch_size": 1, "resume_from": str(TH_CKPT), "verify_fast_path": False})

    def sur_chain():
        A = em_tr.predict(problem_idx=0)
        th_s.source_function = nodal_joule(A, em, wp_nodes, n)
        th_tr._fast.pop(0, None)  # the thermal graph depends on the source: rebuild it
        preds = th_tr.rollout(problem_idx=0)
        if isinstance(preds, tuple):  # reference path returns (predictions, ...)
            preds = preds[0]
        return A, np.asarray([np.asarray(p) for p in preds])

    sur_mean, sur_std, (A_sur, T_sur) = measure(sur_chain)
    sem_mean, sem_std, _ = measure(lambda: em_tr.predict(problem_idx=0))

    # accuracy of the fully learned TEAM chain against the FEM chain
    q_sur = nodal_joule(A_sur, em, wp_nodes, n)
    Tf, Ts = T_fem[:, wp_nodes], T_sur[:, wp_nodes]
    acc = {
        "source_l2_pct": 100 * rel_l2(q_sur[wp_nodes], q_fem[wp_nodes]),
        "final_T_l2_pct": 100 * rel_l2(Ts[-1], Tf[-1]),
        "spacetime_T_l2_pct": 100 * rel_l2(Ts[1:].ravel(), Tf[1:].ravel()),
        "Tmax_fem": float(Tf[-1].max()), "Tmax_sur": float(Ts[-1].max()),
    }

    # --- FEM at coarser time steps (matched accuracy) ----------------------------------------
    coarse = []
    for dt in [0.2, 0.5, 1.0, 2.5, 5.0]:
        p = team_thermal_problem(dt)
        p.source_function = q_fem
        m, s, (_, T_c) = measure(lambda p=p: fem_chain(p))
        stride = int(round(dt / 0.1))
        ref = Tf[::stride]
        Tc = T_c[:, wp_nodes]
        coarse.append({
            "dt": dt, "steps": len(T_c) - 1, "chain_s": m, "chain_std_s": s,
            "final_T_l2_pct": 100 * rel_l2(Tc[-1], ref[-1]),
            "spacetime_T_l2_pct": 100 * rel_l2(Tc[1:].ravel(), ref[1:].ravel()),
            "Tmax": float(Tc[-1].max()),
        })

    res = {
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "repeats": REPEATS, "warmups": WARMUPS, "n_nodes": n, "n_workpiece": len(wp_nodes),
        "source_check_rel_l2": src_check,
        "fem_chain_s": [fem_mean, fem_std], "fem_em_s": [em_mean, em_std],
        "surrogate_chain_s": [sur_mean, sur_std], "surrogate_em_s": [sem_mean, sem_std],
        "speedup": fem_mean / sur_mean,
        "learned_chain_accuracy": acc, "fem_coarse_dt": coarse,
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
