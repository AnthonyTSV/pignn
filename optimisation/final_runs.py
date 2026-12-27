"""Final reruns for the revised paper: experiments E1-E8 of Padua_paper/paper_structure.md.

One recipe for every model, one command for the whole queue, for the 16 GB GPU machine.
Works in PowerShell, cmd and bash; run it from the repository root with the project's Python:

    python optimisation/final_runs.py smoke            # first: every kind of job, a few epochs
    python optimisation/final_runs.py all              # E1 gate, then everything else
    python optimisation/final_runs.py status           # what is done, what is left
    python optimisation/final_runs.py summary          # tables -> results/final/tables.md

    python optimisation/final_runs.py run --only E1    # one experiment (or part of a job name)
    python optimisation/final_runs.py list             # all jobs with their experiment

``all`` trains the E1 model first and stops if it fails the gate (see ``gate``); start it again
with --ignore-gate to continue anyway. E1 also trains the "l2" form of the thermal loss: if only
that one passes, ``all --loss l2`` uses it for every model and writes to results/final_l2. Finished jobs are skipped, and an interrupted thermal
training continues from its last checkpoint (every 100 epochs), so after a crash, a reboot or
Ctrl+C run the same command again.

Each job writes results/final/<job>/: log.txt, run_config.json, training_log.json, checkpoint,
fields.npz (for the figures) and summary.json. Reused, not retrained: the electromagnetic
models in results/revision/gate and results/revision/param_em.

Recipe. Thermal: preconditioned loss r^T (M/dt + K)^-1 r relative to the source's own value,
bundles of 10 steps, input noise 0.01 K, clipping at norm 1, cosine schedule 1e-3 -> 1e-5,
source features linear in q, and a random source factor in [0.7, 1.3] per epoch, applied to the
graph input and to the loss (no labels). Electromagnetic: preconditioned loss, cosine schedule,
10,000 epochs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_revision as R  # noqa: E402  (shared helpers; also puts the repository on sys.path)

ROOT = R.ROOT
OUT = Path(os.environ.get("FINAL_OUT", ROOT / "results" / "final"))
SMOKE_OUT = ROOT / "results" / "final_smoke"
CKPT = "pimgn_trained_model.pth"

THERMAL = dict(thermal_loss="energy", schedule="cosine", source_feature="linear",
               source_scale_range=[0.7, 1.3], source_weighting=True, max_grad_norm=1.0,
               noise_sigma=1e-2)
VARIANTS = {  # E5: one change each against the recipe
    "full": {},
    "noscale": dict(source_scale_range=None),
    "oldloss": dict(thermal_loss="jacobi"),  # the loss of the submitted paper
    "l2": dict(thermal_loss="l2"),  # the other preconditioned norm, compared in E1
    "nonoise": dict(noise_sigma=0.0),
    "noclip": dict(max_grad_norm=None),
}
I_REF = 5000.0  # parametric model: one problem per frequency at this current, Q ~ I^2
PARAM = dict(source_scale_range=[(2000.0 / I_REF) ** 2, 1.0], source_scale_power=2.0, batch_size=2)
# Follow-up on the parametric models. In E4 every training mesh belonged to one frequency, so both
# models could read the frequency off the mesh. E9 ("onemesh"): one mesh for all frequencies.
# E10 ("mixed"): random meshes that say nothing about the frequency, and eight TEAM 36 meshes.
# Never trained on: the meshes of the held-out settings, and TEAM scales 0.7, 0.35 and 0.25.
ONE_MESH = (2e-3, 5000.0)  # workpiece element size [m], frequency the skin layers are made for [Hz]
MIXED_H, MIXED_LAYERS = (1.6e-3, 2.4e-3), (1800.0, 6200.0)  # ranges of the same two numbers
MIXED_EPOCHS, MIXED_BATCH = 4000, 4  # 40 steps per epoch: as many steps as E4
MULTI_SCALES = (1.0, 0.95, 0.85, 0.8, 0.65, 0.6, 0.55, 0.5)
MULTI_EPOCHS = 2500  # as many steps as E7
SWAP_AXIS = [2000.0 + 500.0 * k for k in range(8)]  # mesh and source frequencies of the swap test
RESPONSE = [0.8, 0.9, 1.1, 1.2]  # source factors of the response test
GATE_RESPONSE, GATE_ERROR = 0.10, 2.0  # E1: within 10 % of FEM at +-20 %, final error < 2 %
MESH_SCALES = [1.0, 0.7, 0.5, 0.35, 0.25]
SEEDS = [0, 1, 2]


# --------------------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------------------
def thermal_problem(case):
    from new_pignn import thermal_problems as tp

    make = {"aluminium": tp.create_ih_problem, "team": tp.ih_team_36_problem,
            "diffusion": tp.create_simple_problem, "boundaries": tp.create_bc_verification_problem,
            "source": tp.create_volumetric_heat_source_problem,
            "kT": tp.create_temp_dependent_material_problem}[case]
    with R.quiet():
        return make()


def em_problem(case, mesh=None):
    from new_pignn import em_eddy_problems as ep
    from new_pignn.em_magnetostatic_problems import magnetostatic_problem_4

    with R.quiet():
        if case == "team":
            return ep.em_team_36_problem(mesh=mesh)
        if case == "aluminium":
            return R.em_problem("aluminium")
        if case.startswith("magnetostatic"):
            return magnetostatic_problem_4(winding_count=int(case[-1]))
        if case.startswith("harmonic"):
            return (ep.eddy_current_problem_1 if case[-1] == "1" else ep.eddy_current_problem_2)()
        if case.startswith("skin"):
            return ep.eddy_current_problem_different_mu_r(mu_r_workpiece=int(case[4:]))
    raise ValueError(case)


def param_mesh(h_workpiece, layer_frequency):
    """Mesh of the parametric case for any element size of the workpiece and any frequency of
    its skin layers. (2 mm, f) is the mesh of ``create_ih_problem_curr_freq`` at f."""
    from new_pignn import ih_geometry_and_mesh as gm
    from new_pignn.mesh_utils import get_fixed_skin_layer_thicknesses

    with R.quiet():
        return gm.IHGeometryAndMesh(
            gm.BilletParams(diameter=0.030, height=0.070),
            gm.RectangularInductorParams(coil_inner_diameter=0.050, coil_height=0.040,
                                         winding_count=1, profile_width=0.007, profile_height=0.007),
            h_workpiece=h_workpiece, h_air=60e-3, h_coil=1e-3,
            workpiece_boundary_layer_thicknesses=get_fixed_skin_layer_thicknesses(
                frequency=layer_frequency, mu_r=100, sigma=6289308)).generate()


def param_em(mesh, current, frequency):
    """``R.param_em_problem`` (mu_r = 100) on a mesh of our choice."""
    from new_pignn import em_eddy_problems as ep

    mat, names = ep.MaterialPropertiesEM, ["bc_air", "bc_axis", "bc_workpiece_left"]
    with R.quiet():
        return ep.GenericEddyCurrentProblem(
            mesh, names, {k: 0 for k in names}, A_star=3.4e-3, coil_area=0.007 * 0.007,
            material_properties={"mat_workpiece": mat(mu=100, sigma=6289308),
                                 "mat_air": mat(mu=1.0, sigma=0), "mat_coil": mat(mu=1.0, sigma=0)},
        ).get_problem(current=float(current), frequency=float(frequency))


def joule(em, A):
    """Nodal Joule source of a potential, zero outside the workpiece."""
    import numpy as np

    return np.where(R.workpiece_nodes(em.mesh), R.nodal_joule(A, em, em.mesh.nv), 0.0)


def param_problem(mesh, current, frequency):
    """``create_ih_problem_curr_freq`` on a mesh of our choice."""
    from new_pignn.containers import ConvectionBC, MaterialPropertiesHeat, TimeConfig
    from new_pignn.thermal_problems import GenericHeatEquationProblem

    em = param_em(mesh, current, frequency)
    with R.quiet():
        return GenericHeatEquationProblem(
            mesh=mesh, time_config=TimeConfig(dt=0.05, t_final=5),
            boundary_conditions={f"bc_workpiece_{k}": ConvectionBC(value=(10, 20))
                                 for k in ("top", "right", "bottom")},
            material_properties=MaterialPropertiesHeat(rho=7870, cp=461, k=86),
            initial_condition=22.0, thermal_domain_materials=["mat_workpiece"],
            source_function=joule(em, fem_A(em)), axisymmetric=True, mesh_type="ih_mesh").get_problem()


def train_meshes(plan, freqs, n=16):
    """[(source frequency, mesh)] of the training problems of E9 and E10."""
    if plan == "onemesh":
        mesh = param_mesh(*ONE_MESH)
        return [(f, mesh) for f in freqs]
    return [(f, param_mesh(h, layer)) for f, h, layer in mixed_design(freqs, n)]


def test_mesh(plan, frequency):
    """Where a plan is tested: its one mesh, or the usual mesh of that frequency."""
    return param_mesh(*ONE_MESH) if plan == "onemesh" else param_mesh(2e-3, frequency)


def mixed_design(freqs, n=16):
    """(source frequency, element size, skin-layer frequency) of every problem. The sources of
    one frequency get one mesh from each part of both mesh ranges, so that neither says
    anything about the source. The meshes do not depend on the seed of the training."""
    import numpy as np

    rng, m = np.random.default_rng(0), n // len(freqs)

    def spread(lo, hi):  # [frequency, problem]: one draw per frequency in each of m parts
        x = np.empty((len(freqs), m))
        for part in range(m):  # the draws of one part are shuffled over the frequencies
            x[:, part] = (part + (rng.permutation(len(freqs)) + rng.random(len(freqs))) / len(freqs)) / m
        return lo + (hi - lo) * np.array([rng.permutation(row) for row in x])

    h, layer = spread(*MIXED_H), spread(*MIXED_LAYERS)
    return [(f, float(h[i, j]), float(layer[i, j])) for i, f in enumerate(freqs) for j in range(m)]


def active_nodes(problem):
    import numpy as np

    wp = getattr(problem, "wp_node_mask", None)
    return np.ones(problem.mesh.nv, dtype=bool) if wp is None else np.asarray(wp, dtype=bool)


def set_horizon(problem, dt=None, factor=1.0):
    from new_pignn.containers import TimeConfig

    tc = problem.time_config
    problem.time_config = TimeConfig(dt=dt or tc.dt, t_final=tc.t_final * factor)
    return problem


# --------------------------------------------------------------------------------------
# Solving and measuring
# --------------------------------------------------------------------------------------
def fem_T(problem, q=None):
    import numpy as np
    from new_pignn.fem import FEMSolver

    if q is not None:
        problem.source_function = q
    with R.quiet():
        fem = FEMSolver(problem.mesh, order=1, problem=problem)
        return np.asarray(fem.solve_transient_problem(problem))


def surrogate_T(trainer, idx=0, q=None):
    """Rollout of a thermal model, after replacing the problem's source by ``q``."""
    import numpy as np

    if q is not None:
        trainer.problems[idx].source_function = q
        trainer._fast.pop(idx, None)  # the thermal graph carries the source: rebuild it
    with R.quiet():
        p = trainer.rollout(problem_idx=idx)
    return np.asarray([np.asarray(x) for x in p])


def thermal_model(problem, ckpt, out):
    from new_pignn.trainer import PIMGNTrainer

    if not Path(ckpt).is_file():
        raise FileNotFoundError(ckpt)
    with R.quiet():
        return PIMGNTrainer([problem], R.eval_config(out / "eval_thermal", ckpt, "thermal"))


def em_model(problem, ckpt, out):
    from new_pignn.trainer_em import PIMGNTrainerEM

    if not Path(ckpt).is_file():
        raise FileNotFoundError(ckpt)
    with R.quiet():
        return PIMGNTrainerEM([problem], R.eval_config(out / "eval_em", ckpt, "em"))


def fem_A(em):
    import numpy as np
    import torch
    from new_pignn.fem_em import FEMSolverEM

    with R.quiet():
        return np.asarray(FEMSolverEM(em.mesh, order=1, problem=em,
                                      device=torch.device("cpu")).solve(em))


def nodal_function(mesh, values):
    import ngsolve as ng
    import numpy as np

    gf = ng.GridFunction(ng.H1(mesh, order=1, complex=bool(np.iscomplexobj(values))))
    gf.vec.FV().NumPy()[:] = np.asarray(values)[: mesh.nv]
    return gf


def boundary_loss(problem, T):
    """Convective and radiative heat loss [W] of the workpiece for one nodal temperature."""
    import ngsolve as ng
    from new_pignn.containers import CombinedBC, ConvectionBC, RadiationBC, RobinBC
    from new_pignn.fem import KELVIN_OFFSET, STEFAN_BOLTZMANN

    gf, res = nodal_function(problem.mesh, T), {"convective_W": 0.0, "radiative_W": 0.0}
    weight = 2 * math.pi * ng.x if getattr(problem, "axisymmetric", False) else 1.0
    for name, bc in problem.boundary_conditions.items():
        combined = bc.value if isinstance(bc, CombinedBC) else {}
        conv = bc.value if isinstance(bc, (RobinBC, ConvectionBC)) else combined.get("convection")
        rad = bc.value if isinstance(bc, RadiationBC) else combined.get("radiation")
        on = problem.mesh.Boundaries(name)
        if conv:
            res["convective_W"] += ng.Integrate(
                weight * float(conv[0]) * (gf - float(conv[1])), problem.mesh, ng.BND, definedon=on)
        if rad:
            res["radiative_W"] += ng.Integrate(
                weight * float(rad[0]) * STEFAN_BOLTZMANN
                * ((gf + KELVIN_OFFSET) ** 4 - (float(rad[1]) + KELVIN_OFFSET) ** 4),
                problem.mesh, ng.BND, definedon=on)
    return res


def deposited_power(em, A, q):
    """Joule power [kW] in the workpiece, both ways it can be computed (choose one in the
    paper): ``integral`` of 1/2 sigma omega^2 |A_h|^2, and ``nodal`` = the integral of the
    interpolated nodal source, which is what the thermal model receives."""
    import ngsolve as ng
    import numpy as np

    gf = nodal_function(em.mesh, np.asarray(A) * em.A_star)
    sigma, omega = em.sigma_workpiece * em.sigma_star, 2 * math.pi * em.frequency
    wp = em.mesh.Materials("mat_workpiece")
    density = 0.5 * sigma * omega**2 * ng.Norm(gf) ** 2
    integral = ng.Integrate(2 * math.pi * ng.x * density, em.mesh, order=4, definedon=wp)
    nodal = ng.Integrate(2 * math.pi * ng.x * nodal_function(em.mesh, q), em.mesh, order=3,
                         definedon=wp)
    return dict(integral_kw=float(np.real(integral)) / 1e3, nodal_kw=float(nodal) / 1e3)


def mesh_arrays(mesh):
    """Points and elements for plotting; triangles repeat their last vertex."""
    import numpy as np

    el = [[v.nr - 1 for v in e.vertices] for e in mesh.ngmesh.Elements2D()]
    return dict(points=R.vertex_xy(mesh), elements=np.array([(e + e[-1:])[:4] for e in el]))


def response_test(problem, trainer, factors=RESPONSE):
    """Multiply the source by s and compare the change of the final temperature with FEM."""
    import numpy as np

    wp, q0 = active_nodes(problem), np.asarray(problem.source_function, dtype=float).copy()
    F, S = fem_T(problem, q0)[:, wp], surrogate_T(trainer, 0, q0)[:, wp]
    rows = []
    for s in factors:
        f, u = fem_T(problem, s * q0)[:, wp], surrogate_T(trainer, 0, s * q0)[:, wp]
        rows.append(dict(
            s=s, dTmax_fem=float(f[-1].max() - F[-1].max()), dTmax_sur=float(u[-1].max() - S[-1].max()),
            dTmean_fem=float((f[-1] - F[-1]).mean()), dTmean_sur=float((u[-1] - S[-1]).mean()),
            final_T_l2_pct=100 * R.rel_l2(u[-1], f[-1])))
    problem.source_function = q0
    trainer._fast.pop(0, None)
    # least-squares slope of the surrogate's change against FEM's: 1 follows FEM, 0 ignores it
    slope = lambda k: float(sum(r[f"{k}_fem"] * r[f"{k}_sur"] for r in rows)
                            / sum(r[f"{k}_fem"] ** 2 for r in rows))
    return dict(rows=rows, slope_Tmax=slope("dTmax"), slope_Tmean=slope("dTmean"))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_thermal(problems, out, opts, epochs, seed, **kw):
    """Train one thermal model with the recipe; continues an interrupted run of the same
    configuration. Returns the trainer and the training part of the summary."""
    import numpy as np
    import torch
    from new_pignn.trainer import PIMGNTrainer

    cfg = R.thermal_config(out, argparse.Namespace(
        epochs=epochs, compile=opts.compile, tf32=False), seed=seed, save_interval=300,
        **{k: v for k, v in {**THERMAL, **kw}.items() if k != "noise_sigma"})
    cfg["noise_sigma"] = {**THERMAL, **kw}["noise_sigma"]
    requested = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "save_dir"}))
    ckpt, saved, log = out / CKPT, out / "run_config.json", out / "training_log.json"
    previous = json.loads(saved.read_text()).get("requested") if saved.is_file() else None
    if ckpt.is_file() and previous == requested and not opts.fresh:
        cfg["resume_from"] = str(ckpt)
    elif log.is_file():
        log.unlink()  # this job's own log of an unfinished run, or the logger appends to it
    tr = PIMGNTrainer(problems, cfg)
    R.write_json(saved, {**cfg, "requested": requested})
    history = tr.logger.log_data["training_history"]
    for key in ("train_loss", "val_loss", "epoch_times", "clip_fraction"):
        if key in history:  # the log may be ahead of the checkpoint
            del history[key][tr.start_epoch:]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = tr.start_epoch
    tr.train(train_problems_indices=list(range(len(problems))))
    tr.save_logs()
    if tr.start_epoch < epochs:
        tr.save_checkpoint(str(ckpt), epoch=epochs - 1)
    times, clip = history["epoch_times"], history.get("clip_fraction", [])
    tenth = max(1, len(clip) // 10)
    return tr, dict(
        seed=seed, gpu=R.gpu_name(), epochs=epochs, resumed_from_epoch=start,
        train_s=float(np.sum(times)), epoch_s_median=float(np.median(times)),
        peak_mem_mib=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
        final_loss=float(np.mean(tr.losses[-20:])),
        clip_fraction=float(np.mean(clip)) if clip else None,
        clip_fraction_first_tenth=float(np.mean(clip[:tenth])) if clip else None,
        model=dict(hidden_dim=128, num_layers=12, params=R.n_params(tr.model)),
        config={k: v for k, v in cfg.items() if k != "save_dir"})


def job_thermal(out, opts, case, variant="full", seed=0):
    """E1, E2, E3, E5: one thermal model of the aluminium or TEAM 36 case, then its error,
    its response to the source and its boundary losses, all with the FEM source."""
    import numpy as np

    problem = thermal_problem(case)
    tr, res = train_thermal([problem], out, opts, opts.epochs or 10000, seed, **VARIANTS[variant])
    wp = active_nodes(problem)
    F, S = fem_T(problem), surrogate_T(tr)
    res.update(case=case, variant=variant, **R.t_metrics(S[:, wp], F[:, wp]))
    res["dTmax_K"] = res["Tmax_sur"] - res["Tmax_fem"]
    res["boundary_loss"] = {"fem": boundary_loss(problem, F[-1]), "sur": boundary_loss(problem, S[-1])}
    res["response"] = response_test(problem, tr, RESPONSE[::3] if opts.smoke else RESPONSE)
    np.savez_compressed(out / "fields.npz", T_fem=F.astype(np.float32), T_sur=S.astype(np.float32),
                        wp=wp, time=problem.time_config.time_steps_export, **mesh_arrays(problem.mesh))
    return res


def job_param(out, opts, seed=0):
    """E4: one thermal model over current and frequency. Four problems (one per training
    frequency, at 5 kA) with the current varied continuously between 2 and 5 kA through the
    source factor (I / 5 kA)^2. Then the training range and the held-out chain."""
    import numpy as np
    from new_pignn.thermal_problems import create_ih_problem_curr_freq

    freqs = R.GRID[:2] if opts.smoke else R.GRID
    with R.quiet():
        problems = [create_ih_problem_curr_freq(current=I_REF, frequency=f) for f in freqs]
    q = [np.asarray(p.source_function, dtype=float).copy() for p in problems]
    tr, res = train_thermal(problems, out, opts, opts.epochs or 8000, seed, **PARAM)
    res["train_range"] = []
    for k, (p, f) in enumerate(zip(problems, freqs)):
        wp = active_nodes(p)
        for current in R.GRID:
            src = (current / I_REF) ** 2 * q[k]
            m = R.t_metrics(surrogate_T(tr, k, src)[:, wp], fem_T(p, src)[:, wp])
            res["train_range"].append(dict(current=current, frequency=f, **m))
    err = [r["spacetime_T_l2_pct"] for r in res["train_range"]]
    res.update(train_spacetime_pct_mean=float(np.mean(err)), train_spacetime_pct_max=float(np.max(err)))
    del tr
    cases = R.HELDOUT_CASES[:2] if opts.smoke else R.HELDOUT_CASES
    res["heldout"] = heldout(out, out / CKPT, cases)
    return res


def job_param_plan(out, opts, plan, seed=0):
    """E9, E10: the thermal model of E4, trained on one mesh or on random meshes."""
    freqs, mixed = (R.GRID[:2] if opts.smoke else R.GRID), plan == "mixed"
    problems = [param_problem(mesh, I_REF, f)
                for f, mesh in train_meshes(plan, freqs, 4 if opts.smoke else 16)]
    tr, res = train_thermal(problems, out, opts, opts.epochs or (MIXED_EPOCHS if mixed else 8000), seed,
                            **{**PARAM, **(dict(batch_size=MIXED_BATCH) if mixed else {})})
    return dict(res, plan=plan, nodes_train=[p.mesh.nv for p in problems])


def job_em_plan(out, opts, plan, seed=0):
    """E9, E10: the parametric electromagnetic model (four currents x four frequencies),
    trained on one mesh or with a random mesh for each of the 16 settings."""
    if (out / "training_log.json").is_file():
        (out / "training_log.json").unlink()  # own log of an unfinished run
    freqs = R.GRID[:2] if opts.smoke else R.GRID
    pairs = train_meshes(plan, freqs, 4 * len(freqs))
    if plan == "onemesh":
        pairs = [pair for pair in pairs for _ in R.GRID]
    problems = [param_em(mesh, R.GRID[k % 4], f) for k, (f, mesh) in enumerate(pairs)]
    cfg = R.em_config(out, argparse.Namespace(
        epochs=opts.epochs or 10000, compile=opts.compile, tf32=False),
        em_loss="precond", schedule="cosine", seed=seed, batch_size=2)
    return R.train_em(problems, cfg, out, dict(plan=plan, seed=seed,
                                               nodes_train=[p.mesh.nv for p in problems]))


def param_ckpts(plan, seed):
    """(electromagnetic, thermal) checkpoints of a plan; the first plan has one EM model."""
    if plan == "param":
        return R.ckpt_of("param_em", "param_em_precond_cosine_s0"), OUT / f"param_s{seed}" / CKPT
    return OUT / f"em_{plan}_s{seed}" / CKPT, OUT / f"param_{plan}_s{seed}" / CKPT


def chain_point(mesh, current, frequency, em_ck, th_ck, out):
    """Both models at one setting on one mesh, alone and chained, against the FEM chain."""
    em, th = param_em(mesh, current, frequency), param_problem(mesh, current, frequency)
    wp, A = active_nodes(th), fem_A(em)
    A_sur = em_model(em, em_ck, out).predict(0)
    q, q_sur = joule(em, A), joule(em, A_sur)
    tr, T = thermal_model(th, th_ck, out), fem_T(th, q)[:, wp]
    return dict(current=current, frequency=frequency, n_nodes=mesh.nv, q_max=float(q.max()),
                em_A_l2_pct=100 * R.rel_l2(A_sur, A), source_l2_pct=100 * R.rel_l2(q_sur[wp], q[wp]),
                thermal_with_fem_source=R.t_metrics(surrogate_T(tr, 0, q)[:, wp], T),
                chain=R.t_metrics(surrogate_T(tr, 0, q_sur)[:, wp], T))


def job_points(out, opts, plan, seed=0):
    """E9, E10: the held-out settings and the whole range of 2-5.5 kA and kHz in steps of 0.5."""
    em_ck, th_ck = param_ckpts(plan, seed)
    axis = SWAP_AXIS[::7] if opts.smoke else SWAP_AXIS
    meshes = {f: test_mesh(plan, f) for f in axis}
    rows = [chain_point(meshes[f], i, f, em_ck, th_ck, out) for f in axis for i in axis]
    at = {(r["current"], r["frequency"]): r for r in rows}
    held = [dict(at[i, f], kind=kind) for i, f, kind in R.HELDOUT_CASES if (i, f) in at]
    return dict(plan=plan, seed=seed, heldout=held, map=rows)


def job_swap(out, opts, plan="param", seed=0):
    """Mesh made for one frequency, source of another, 3 kA: do the models follow the source or
    recognise the mesh? Also how the peak temperature rise grows with f (exponent of a fit)."""
    import numpy as np

    em_ck, th_ck = param_ckpts(plan, seed)
    axis, rows, exponents = SWAP_AXIS[::7] if opts.smoke else SWAP_AXIS, [], []
    for fm in axis:
        mesh = param_mesh(2e-3, fm)
        part = [dict(chain_point(mesh, 3000.0, fs, em_ck, th_ck, out), mesh_f=fm) for fs in axis]
        rise = lambda k: [r["thermal_with_fem_source"][k] - 22.0 for r in part]
        fit = lambda y: float(np.polyfit(np.log(axis), np.log(y), 1)[0])
        exponents.append(dict(mesh_f=fm, fem=fit(rise("Tmax_fem")), sur=fit(rise("Tmax_sur")),
                              q_max=fit([r["q_max"] for r in part])))
        rows += part

    def mean(value, same):
        v = [value(r) for r in rows if r["mesh_f"] in R.GRID and r["frequency"] in R.GRID
             and (r["mesh_f"] == r["frequency"]) == same]
        return float(np.mean(v)) if v else None

    res = dict(plan=plan, seed=seed, rows=rows, exponents=exponents)
    for name, value in (("A", lambda r: r["em_A_l2_pct"]), ("Q", lambda r: r["source_l2_pct"]),
                        ("T", lambda r: r["thermal_with_fem_source"]["spacetime_T_l2_pct"])):
        res[f"{name}_own_pct"], res[f"{name}_swapped_pct"] = mean(value, True), mean(value, False)
    return res


def heldout(out, thermal_ckpt, cases):
    """EM surrogate -> source -> thermal surrogate against FEM at the given (I, f)."""
    o = argparse.Namespace(thermal_ckpt=str(thermal_ckpt), em_ckpt=None)
    em_ckpt = R.ckpt_of("param_em", "param_em_precond_cosine_s0")
    rows = []
    for current, f, kind in cases:
        job = dict(name=f"I{int(current)}_f{int(f)}", current=current, frequency=f, kind=kind,
                   em_ckpt=str(em_ckpt) if em_ckpt.is_file() else None)
        sub = out / "heldout" / job["name"]
        sub.mkdir(parents=True, exist_ok=True)
        rows.append(R.Heldout().run(job, o, sub))
    return rows


def job_controlled_thermal(out, opts, case, seed=0):
    """E6: the four thermal tests on simple domains, with the same recipe."""
    problem = thermal_problem(case)
    tr, res = train_thermal([problem], out, opts, opts.epochs or 3000, seed)
    act = active_nodes(problem)
    res.update(case=case, n_nodes=problem.mesh.nv,
               **R.t_metrics(surrogate_T(tr)[:, act], fem_T(problem)[:, act]))
    if getattr(problem, "source_function", None) is not None:
        res["response"] = response_test(problem, tr)
    return res


def job_controlled_em(out, opts, case, seed=0):
    """E6: magnetostatic, harmonic and skin-layer tests, with the electromagnetic recipe."""
    if (out / "training_log.json").is_file():
        (out / "training_log.json").unlink()  # own log of an unfinished run
    problem = em_problem(case)
    cfg = R.em_config(out, argparse.Namespace(
        epochs=opts.epochs or 10000, compile=opts.compile, tf32=False),
        em_loss="precond", schedule="cosine", seed=seed)
    return R.train_em([problem], cfg, out, dict(case=case, seed=seed, n_nodes=problem.mesh.nv))


def job_multimesh(out, opts, seed=0, scales=(1.0, 0.5), epochs=10000, evaluate=True):
    """E7, E10: TEAM 36 thermal model trained on several meshes, evaluated on finer ones."""
    from new_pignn.thermal_problems import ih_team_36_problem

    with R.quiet():
        problems = [ih_team_36_problem(mesh_scale=s) for s in (scales[::len(scales) - 1] if opts.smoke else scales)]
    tr, res = train_thermal(problems, out, opts, opts.epochs or epochs, seed)
    del tr
    res["scales_train"] = list(scales)
    res["nodes_train"] = [p.mesh.nv for p in problems]
    if evaluate:
        res["eval"] = mesh_transfer(out / CKPT, out, opts)
    return res


def mesh_transfer(ckpt, out, opts):
    scales = MESH_SCALES[:2] if opts.smoke else MESH_SCALES
    return {f"s{s}": R.thermal_eval(ckpt, s, out / f"eval_s{s}") for s in scales}


# --------------------------------------------------------------------------------------
# Evaluation (E8)
# --------------------------------------------------------------------------------------
def em_ckpt(case, seed):
    return R.ckpt_of("gate", f"{case}_precond_cosine_s{seed}")


def thermal_ckpt(case, seed, variant="full"):
    return OUT / f"{case}_{variant}_s{seed}" / CKPT


def job_chain(out, opts, case, seed=0):
    """Four-case chain: A FEM + FEM, B learned source + FEM, C FEM source + learned thermal,
    D fully learned. Saves every field for the contour and peak-temperature figures."""
    import numpy as np

    th = thermal_problem(case)
    em = em_problem(case, mesh=th.mesh)
    n, wp = th.mesh.nv, active_nodes(th)
    if em.mesh.nv != n or not np.allclose(R.vertex_xy(em.mesh), R.vertex_xy(th.mesh)):
        raise RuntimeError("EM and thermal meshes differ: the chain needs one mesh")
    q_problem = np.asarray(th.source_function, dtype=float).copy()
    A = {"fem": fem_A(em), "sur": np.asarray(em_model(em, em_ckpt(case, seed), out).predict(0))}
    Q = {k: np.where(wp, R.nodal_joule(v, em, n), 0.0) for k, v in A.items()}
    tr = thermal_model(th, thermal_ckpt(case, seed), out)
    T = {"A": fem_T(th, Q["fem"]), "B": fem_T(th, Q["sur"]),
         "C": surrogate_T(tr, 0, Q["fem"]), "D": surrogate_T(tr, 0, Q["sur"])}
    ref = T["A"][:, wp]
    res = dict(case=case, seed=seed, n_nodes=n, gpu=R.gpu_name(),
               em_A_l2_pct=100 * R.rel_l2(A["sur"][:n], A["fem"][:n]),
               em_A_workpiece_l2_pct=100 * R.rel_l2(A["sur"][:n][wp], A["fem"][:n][wp]),
               source_l2_pct=100 * R.rel_l2(Q["sur"][wp], Q["fem"][wp]),
               source_check_pct=100 * R.rel_l2(Q["fem"][wp], q_problem[wp]),
               power={k: deposited_power(em, A[k], Q[k]) for k in A},
               Tmax_A=float(ref[-1].max()))
    for c in "BCD":
        m = R.t_metrics(T[c][:, wp], ref)
        res[c] = dict(m, dTmax_K=m["Tmax_sur"] - m["Tmax_fem"])
    res["boundary_loss"] = {c: boundary_loss(th, T[c][-1]) for c in "ABCD"}
    np.savez_compressed(
        out / "fields.npz", wp=wp, time=th.time_config.time_steps_export,
        A_fem=A["fem"][:n] * em.A_star, A_sur=A["sur"][:n] * em.A_star, Q_fem=Q["fem"],
        Q_sur=Q["sur"], **{f"T_{c}": T[c].astype(np.float32) for c in "ABCD"},
        **mesh_arrays(th.mesh))
    return res


def job_rollout(out, opts, case, seed=0):
    """Rollouts of 1, 2, 5 and 10 times the training horizon, with the FEM source."""
    import numpy as np

    factors = [1, 2] if opts.smoke else [1, 2, 5, 10]
    problem = set_horizon(thermal_problem(case), factor=factors[-1])
    base = problem.time_config.num_steps // factors[-1]
    tr = thermal_model(problem, thermal_ckpt(case, seed), out)
    wp = active_nodes(problem)
    F, S = fem_T(problem)[:, wp], surrogate_T(tr)[:, wp]
    per_step = np.array([100 * R.rel_l2(s, f) for s, f in zip(S, F)])
    np.savez_compressed(out / "fields.npz", time=problem.time_config.time_steps_export,
                        l2_pct=per_step, Tmax_fem=F.max(axis=1), Tmax_sur=S.max(axis=1))
    return dict(case=case, seed=seed, horizons={
        f"x{k}": dict(R.t_metrics(S[: k * base + 1], F[: k * base + 1]),
                      max_step_pct=float(per_step[: k * base + 1].max())) for k in factors})


def job_transfer(out, opts, seed=0):
    """The single-mesh TEAM 36 thermal model on finer meshes (baseline of E7)."""
    return dict(seed=seed, eval=mesh_transfer(thermal_ckpt("team", seed), out, opts))


def job_param_map(out, opts):
    """Error maps over current and frequency for Supplement S1, seed 0."""
    axis = [2000.0, 5500.0] if opts.smoke else [2000.0 + 500.0 * k for k in range(8)]
    cases = [(i, f, "map") for i in axis for f in axis]
    return dict(rows=heldout(out, OUT / "param_s0" / CKPT, cases))


def job_old_models(out, opts):
    """Response test of the models trained before the fix (published, and 21-22 Dec)."""
    ckpts = {"aluminium": {"published": R.PAPER / "thermal_ih_problem" / CKPT},
             "team": {"published": R.PAPER_CKPT["thermal_team"],
                      **{f"dec22_s{s}": R.ckpt_of("thermal_team", f"thermal_team_exp_s{s}")
                         for s in SEEDS}}}
    res = {}
    for case, models in ckpts.items():
        for name, ck in models.items():
            if ck.is_file():
                p = thermal_problem(case)
                res[f"{case}_{name}"] = response_test(p, thermal_model(p, ck, out),
                                                      RESPONSE[::3] if opts.smoke else RESPONSE)
    return dict(models=res)


def job_timing(out, opts, case):
    """End-to-end times of both chains and FEM at larger time steps, on an idle machine.
    Mesh generation, checkpoint loading and training are excluded, as in end_to_end_timing.py."""
    import numpy as np

    repeats = 2 if opts.smoke else 5

    def measure(fn):
        fn()  # warm-up
        t = []
        for _ in range(repeats):
            R.sync()
            t0 = time.perf_counter()
            value = fn()
            R.sync()
            t.append(time.perf_counter() - t0)
        return [float(np.mean(t)), float(np.std(t, ddof=1))], value

    th = thermal_problem(case)
    em = em_problem(case, mesh=th.mesh)
    n, wp = th.mesh.nv, active_nodes(th)
    joule = lambda A: np.where(wp, R.nodal_joule(A, em, n), 0.0)
    em_tr = em_model(em, em_ckpt(case, 0), out)
    th_tr = thermal_model(thermal_problem(case), thermal_ckpt(case, 0), out)
    th_tr.config["verify_fast_path"] = False  # a check, not part of a prediction
    th_tr.use_physics_loss = False  # a new source would also rebuild the training loss

    res = dict(case=case, gpu=R.gpu_name(), n_nodes=n, repeats=repeats)
    res["fem_em_s"], A = measure(lambda: fem_A(em))
    res["surrogate_em_s"], _ = measure(lambda: em_tr.predict(0))
    res["fem_chain_s"], T = measure(lambda: fem_T(th, joule(fem_A(em))))
    res["surrogate_chain_s"], S = measure(lambda: surrogate_T(th_tr, 0, joule(em_tr.predict(0))))
    res["speedup"] = res["fem_chain_s"][0] / res["surrogate_chain_s"][0]
    ref, q = T[:, wp], joule(A)
    res["surrogate_accuracy"] = R.t_metrics(S[:, wp], ref)
    dt0, res["fem_larger_dt"] = th.time_config.dt, []
    for k in ([5] if opts.smoke else [2, 5, 10, 25, 50]):
        p = set_horizon(thermal_problem(case), dt=dt0 * k)
        t, Tc = measure(lambda p=p: fem_T(p, joule(fem_A(em))))
        res["fem_larger_dt"].append(dict(dt=dt0 * k, steps=len(Tc) - 1, chain_s=t,
                                         **R.t_metrics(Tc[:, wp], ref[::k])))
    return res


def job_timing_followup(out, opts):
    """Training time per epoch of the E9 and E10 models, measured like the others."""
    import numpy as np

    o, res = argparse.Namespace(**{**vars(opts), "fresh": True}), dict(gpu=R.gpu_name(), models={})
    for name, fn, kw, total, few in (
            ("thermal_param_onemesh", job_param_plan, dict(plan="onemesh"), 8000, 40),
            ("thermal_param_mixed", job_param_plan, dict(plan="mixed"), MIXED_EPOCHS, 24),
            ("em_param_onemesh", job_em_plan, dict(plan="onemesh"), 10000, 60),
            ("em_param_mixed", job_em_plan, dict(plan="mixed"), 10000, 60),
            ("thermal_team_multimesh", job_multimesh,
             dict(scales=MULTI_SCALES, epochs=MULTI_EPOCHS, evaluate=False), MULTI_EPOCHS, 12)):
        sub = out / name
        sub.mkdir(parents=True, exist_ok=True)
        o.epochs = 4 if opts.smoke else few
        with R.quiet():
            fn(sub, o, **kw)
        t = json.loads((sub / "training_log.json").read_text())["training_history"]["epoch_times"]
        s = float(np.median(t[len(t) // 4:]))  # without the compile epochs
        res["models"][name] = dict(epoch_s=s, epochs=total, hours=s * total / 3600)
    return res


def job_scaling(out, opts, kind, scale):
    """E11: ``R.Scaling`` (time and peak memory against mesh size on the TEAM 36 geometry) with
    the losses and features of the final recipe. Up to 12,000 unknowns the losses use a dense
    inverse on the GPU, above that a sparse factorisation on the CPU."""
    o = argparse.Namespace(
        epochs=20 if opts.smoke else 40, compile=opts.compile, tf32=False, loss_s="precond",
        thermal_epochs=3 if opts.smoke else 20,  # the first epochs of a run are faster
        thermal_kw={k: v for k, v in THERMAL.items() if k != "noise_sigma"})
    if (out / "training_log.json").is_file():
        (out / "training_log.json").unlink()  # own log of an unfinished run
    res = R.Scaling().run(dict(kind=kind, scale=scale), o, out)
    if res["status"] != "ok":
        print(f"{kind} at scale {scale}: {res['status']}", flush=True)
    return res


def job_timing_training(out, opts):
    """Training time per epoch of every main model, one at a time on an idle machine; the
    times of the training jobs themselves are inflated by the jobs running next to them."""
    import numpy as np
    from new_pignn.thermal_problems import create_ih_problem_curr_freq
    from new_pignn.trainer_em import PIMGNTrainerEM

    few = lambda k: 4 if opts.smoke else k
    epoch_s = lambda t: float(np.median(t[len(t) // 4:]))  # without the compile epochs
    res = dict(gpu=R.gpu_name(), models={})
    o = argparse.Namespace(**{**vars(opts), "fresh": True})
    with R.quiet():
        param = [create_ih_problem_curr_freq(current=I_REF, frequency=f) for f in R.GRID]
    for name, problems, epochs, kw in (
            ("thermal_aluminium", [thermal_problem("aluminium")], 10000, {}),
            ("thermal_team", [thermal_problem("team")], 10000, {}),
            ("thermal_param", param, 8000, PARAM)):
        sub = out / name
        sub.mkdir(parents=True, exist_ok=True)
        with R.quiet():
            tr, _ = train_thermal(problems, sub, o, few(40), 0, **kw)
        s = epoch_s(tr.logger.log_data["training_history"]["epoch_times"])
        res["models"][name] = dict(epoch_s=s, epochs=epochs, hours=s * epochs / 3600)
    grid = [R.param_em_problem(i, f) for i in R.GRID for f in R.GRID]
    for name, problems, kw in (("em_aluminium", [em_problem("aluminium")], {}),
                               ("em_team", [em_problem("team")], {}),
                               ("em_param", grid, dict(batch_size=2))):
        sub = out / name
        sub.mkdir(parents=True, exist_ok=True)
        if (sub / "training_log.json").is_file():
            (sub / "training_log.json").unlink()
        cfg = R.em_config(sub, argparse.Namespace(epochs=few(200), compile=opts.compile, tf32=False),
                          em_loss="precond", schedule="cosine", seed=0, **kw)
        with R.quiet():
            tr = PIMGNTrainerEM(problems, cfg)
            tr.train(train_problems_indices=list(range(len(problems))))
        s = epoch_s(tr.logger.log_data["training_history"]["epoch_times"])
        res["models"][name] = dict(epoch_s=s, epochs=10000, hours=s * 10000 / 3600)
    return res


# --------------------------------------------------------------------------------------
# The queue: name -> (experiment, stage, function, arguments, jobs it needs)
# --------------------------------------------------------------------------------------
STAGES = ["gate", "train", "evaluate", "timing"]
CONTROLLED_TH = ["diffusion", "boundaries", "source", "kT"]
CONTROLLED_EM = ["magnetostatic1", "magnetostatic2", "harmonic1", "harmonic2",
                 "skin1", "skin10", "skin50", "skin100"]


def all_jobs():
    J = {}

    def add(name, exp, stage, fn, needs=(), **kw):
        J[name] = dict(name=name, exp=exp, stage=stage, fn=fn, kw=kw, needs=list(needs))

    def model(exp, stage, case, variant, seed):
        add(f"{case}_{variant}_s{seed}", exp, stage, job_thermal, case=case, variant=variant, seed=seed)

    # most important first: a queue cut short still leaves the main results
    model("E1", "gate", "aluminium", "full", 0)
    if THERMAL["thermal_loss"] != "l2":
        model("E1", "gate", "aluminium", "l2", 0)
    for s in SEEDS:
        model("E3", "train", "team", "full", s)
    for s in SEEDS[1:]:
        model("E2", "train", "aluminium", "full", s)
    for s in SEEDS:
        add(f"param_s{s}", "E4", "train", job_param, seed=s)
    for v in ("noscale", "oldloss"):
        model("E5", "train", "team", v, 0)
    for v in ("noscale", "oldloss", "nonoise", "noclip"):
        for s in SEEDS:
            model("E5", "train", "aluminium", v, s)
    for c in CONTROLLED_TH:
        for s in SEEDS:
            add(f"controlled_{c}_s{s}", "E6", "train", job_controlled_thermal, case=c, seed=s)
    for c in CONTROLLED_EM:
        for s in SEEDS:
            add(f"controlled_{c}_s{s}", "E6", "train", job_controlled_em, case=c, seed=s)
    add("team_twomesh_s0", "E7", "train", job_multimesh, seed=0)

    # follow-up of 25 December, after the first 81 jobs: most important first again
    for s in SEEDS:
        add(f"param_onemesh_s{s}", "E9", "train", job_param_plan, plan="onemesh", seed=s)
        add(f"em_onemesh_s{s}", "E9", "train", job_em_plan, plan="onemesh", seed=s)
    for s in SEEDS[1:]:  # the TEAM comparisons had one seed
        for v in ("noscale", "oldloss"):
            model("E5", "train", "team", v, s)
    for s in SEEDS:
        add(f"param_mixed_s{s}", "E10", "train", job_param_plan, plan="mixed", seed=s)
        add(f"em_mixed_s{s}", "E10", "train", job_em_plan, plan="mixed", seed=s)
        add(f"team_multimesh_s{s}", "E10", "train", job_multimesh, seed=s, scales=MULTI_SCALES,
            epochs=MULTI_EPOCHS)
    for s in SEEDS:
        add(f"swap_param_s{s}", "E9", "evaluate", job_swap, [f"param_s{s}"], plan="param", seed=s)
    for plan, exp in (("onemesh", "E9"), ("mixed", "E10")):
        for s in SEEDS:
            both = [f"param_{plan}_s{s}", f"em_{plan}_s{s}"]
            add(f"points_{plan}_s{s}", exp, "evaluate", job_points, both, plan=plan, seed=s)
            if plan == "mixed":
                add(f"swap_mixed_s{s}", exp, "evaluate", job_swap, both, plan=plan, seed=s)
    add("timing_followup", "E9", "timing", job_timing_followup)

    for case in ("aluminium", "team"):
        for s in SEEDS:
            add(f"chain_{case}_s{s}", "E8", "evaluate", job_chain, [f"{case}_full_s{s}"], case=case, seed=s)
    for case in ("aluminium", "team"):
        for s in SEEDS:
            add(f"rollout_{case}_s{s}", "E8", "evaluate", job_rollout, [f"{case}_full_s{s}"],
                case=case, seed=s)
    for s in SEEDS:
        add(f"transfer_team_s{s}", "E8", "evaluate", job_transfer, [f"team_full_s{s}"], seed=s)
    add("param_map", "E8", "evaluate", job_param_map, ["param_s0"])
    add("old_models", "E8", "evaluate", job_old_models)
    for case in ("aluminium", "team"):
        add(f"timing_{case}", "E8", "timing", job_timing, [f"{case}_full_s0"], case=case)
    add("timing_training", "E8", "timing", job_timing_training)
    for kind in ("em", "thermal"):
        for scale in R.SCALES:
            add(f"scaling_{kind}_x{scale}", "E11", "timing", job_scaling, kind=kind, scale=scale)
    return J


SMOKE_JOBS = ["aluminium_full_s0", "aluminium_l2_s0", "aluminium_oldloss_s0", "team_full_s0", "param_s0", "controlled_diffusion_s0",
              "controlled_kT_s0", "controlled_magnetostatic1_s0", "controlled_skin100_s0",
              "team_twomesh_s0", "chain_aluminium_s0", "chain_team_s0", "rollout_aluminium_s0",
              "transfer_team_s0", "param_map", "old_models", "timing_aluminium", "timing_training",
              "param_onemesh_s0", "em_onemesh_s0", "param_mixed_s0", "em_mixed_s0",
              "team_multimesh_s0", "swap_param_s0", "points_onemesh_s0", "points_mixed_s0",
              "swap_mixed_s0", "timing_followup", "scaling_em_x1.0", "scaling_thermal_x1.0"]


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def summary_of(name):
    p = OUT / name / "summary.json"
    return json.loads(p.read_text()) if p.is_file() else None


def select(opts):
    """Jobs to consider: the whole queue, or those matching --only (E3, chain_team, ...)."""
    jobs = [j for j in all_jobs().values() if not opts.smoke or j["name"] in SMOKE_JOBS]
    if opts.only:
        jobs = [j for j in jobs if any(o == j["exp"] or (o not in EXPERIMENTS and o in j["name"])
                                       for o in opts.only)]
        if not jobs:
            sys.exit(f"no job matches {' '.join(opts.only)}; see `list`")
    return jobs


EXPERIMENTS = [f"E{k}" for k in range(1, 12)]


def child_command(name, opts):
    cmd = [sys.executable, str(Path(__file__).resolve()), "job", name]
    cmd += ["--smoke"] if opts.smoke else []
    cmd += ["--fresh"] if opts.force else []
    cmd += ["--loss", opts.loss]
    cmd += ["--epochs", str(opts.epochs)] if opts.epochs else []
    cmd += [] if opts.compile else ["--no-compile"]
    return cmd


def run_job(name, opts):
    """One job in this process (what the queue starts for every job)."""
    job = all_jobs().get(name) or sys.exit(f"no job {name!r}; see `list`")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = job["fn"](out, opts, **job["kw"])
    res = dict(name=name, experiment=job["exp"], **res, wall_s=time.time() - t0,
               finished=stamp())
    R.write_json(out / "summary.json", res)
    print(f"[done] {name} in {res['wall_s']:.0f} s")


def run_stage(stage, jobs, opts):
    """Run the unfinished jobs of one stage, --workers at a time. Returns the failed names."""
    todo = [j for j in jobs if j["stage"] == stage
            and (opts.force or not (OUT / j["name"] / "summary.json").is_file())]
    ready = [j for j in todo if all((OUT / n / "summary.json").is_file() for n in j["needs"])]
    for j in todo:
        if j not in ready:
            missing = [n for n in j["needs"] if not (OUT / n / "summary.json").is_file()]
            print(f"  {j['name']}: not started, needs {', '.join(missing)}")
    blocked = [j["name"] for j in todo if j not in ready]
    if not ready:
        return blocked
    workers = 1 if stage == "timing" else max(1, opts.workers)
    print(f"{stamp()}  stage {stage}: {len(ready)} jobs, {workers} at a time", flush=True)
    stop, running, lock = threading.Event(), set(), threading.Lock()

    def one(j):
        if stop.is_set():
            return False
        out = OUT / j["name"]
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        # one compile cache per job: jobs sharing a cache can read half-written files (Windows)
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(
            Path(tempfile.gettempdir()) / "pignn_inductor" / OUT.name / j["name"]))
        cmd, t0 = child_command(j["name"], opts), time.time()
        with open(out / "log.txt", "a", encoding="utf-8") as log:
            log.write(f"\n=== {stamp()} {' '.join(cmd)}\n")
            log.flush()
            with lock:
                if stop.is_set():
                    return False
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
                running.add(proc)
            rc = proc.wait()
            with lock:
                running.discard(proc)
        ok = rc == 0 and (out / "summary.json").is_file()
        if not stop.is_set():
            print(f"{stamp()}  {j['name']}: "
                  f"{'ok' if ok else f'FAILED (exit {rc}), see ' + str(out / 'log.txt')} "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
        return ok

    pool = ThreadPoolExecutor(workers)
    futures = {pool.submit(one, j): j["name"] for j in ready}
    try:
        pending = set(futures)
        while pending:  # short waits, so that Ctrl+C is seen on Windows
            _, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
    except KeyboardInterrupt:
        stop.set()
        with lock:
            for proc in running:
                proc.terminate()
        pool.shutdown(wait=True)
        sys.exit("\nstopped; run the same command again to continue")
    pool.shutdown(wait=True)
    return blocked + [name for f, name in futures.items() if not f.result()]


def gate_passed(name):
    """E1 criterion for one aluminium model, with its numbers printed. None if unfinished."""
    s = summary_of(name)
    if s is None:
        print(f"{name}: not finished")
        return None
    rows = [r for r in s["response"]["rows"] if r["s"] in (0.8, 1.2)]
    follows = all(abs(r["dTmax_sur"] - r["dTmax_fem"]) <= GATE_RESPONSE * abs(r["dTmax_fem"]) for r in rows)
    accurate = s["final_T_l2_pct"] < GATE_ERROR
    print(f"{name} (thermal loss: {s['config']['thermal_loss']}, {s['epochs']} epochs)")
    for r in rows:
        print(f"  source x{r['s']}: peak temperature changes by {r['dTmax_sur']:+.2f} K, "
              f"FEM {r['dTmax_fem']:+.2f} K")
    print(f"  response within {100 * GATE_RESPONSE:.0f} % of FEM: {'yes' if follows else 'NO'}")
    print(f"  final error {s['final_T_l2_pct']:.2f} %, limit {GATE_ERROR:g} %: {'yes' if accurate else 'NO'}")
    return follows and accurate


def gate_verdict():
    """E1: does the thermal model of the recipe follow its source?"""
    passed = gate_passed("aluminium_full_s0")
    other = gate_passed("aluminium_l2_s0") if THERMAL["thermal_loss"] != "l2" else None
    if passed is not None:
        print(f"E1 gate: {'PASSED' if passed else 'FAILED'}")
        if not passed and other:
            print("The l2 form of the loss passes: use it with `all --loss l2`.")
    return passed


def check_inputs(jobs):
    """Report the GPU and any missing checkpoint that the queue reuses."""
    import torch

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU: {R.gpu_name()}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free; torch {torch.__version__}")
    else:
        print("WARNING: torch sees no GPU, training would take weeks")
    need = {}
    for j in jobs:
        if j["fn"] is job_chain:
            need.setdefault(em_ckpt(j["kw"]["case"], j["kw"]["seed"]), []).append(j["name"])
        elif j["fn"] is job_timing:
            need.setdefault(em_ckpt(j["kw"]["case"], 0), []).append(j["name"])
        elif j["fn"] in (job_param, job_param_map) or j["kw"].get("plan") == "param":
            need.setdefault(R.ckpt_of("param_em", "param_em_precond_cosine_s0"), []).append(j["name"])
    missing = {p: names for p, names in need.items() if not p.is_file()}
    for p, names in missing.items():
        print(f"MISSING {p}\n        needed by {', '.join(names)}")
    return not missing


def run(opts, jobs, gated):
    OUT.mkdir(parents=True, exist_ok=True)
    if not check_inputs(jobs) and not opts.ignore_missing:
        sys.exit("copy the missing checkpoints here, or add --ignore-missing to run the rest")
    failed = []
    for stage in STAGES:
        failed += run_stage(stage, jobs, opts)
        if stage == "gate" and gated:
            passed = gate_verdict()
            if not passed and not opts.ignore_gate:
                print("Stopped before the long runs. Look at the numbers above; to train the rest "
                      "anyway, run the same command with --ignore-gate.")
                return 3
    if not opts.smoke:
        summarise()
    print(f"{stamp()}  finished; "
          + (f"{len(failed)} not completed: {', '.join(failed)}" if failed else "every job completed"))
    return 1 if failed else 0


def last_epoch(name):
    log = OUT / name / "log.txt"
    if not log.is_file():
        return ""
    with open(log, "rb") as fh:
        fh.seek(max(0, log.stat().st_size - 20000))
        lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.startswith("Epoch")]
    age = (time.time() - log.stat().st_mtime) / 60
    return (lines[-1].split("|")[0].strip().lower() + ", " if lines else "") + f"log written {age:.0f} min ago"


def status(jobs):
    done = 0
    for j in jobs:
        ok = (OUT / j["name"] / "summary.json").is_file()
        done += ok
        print(f"  {j['exp']} {j['stage']:9s} {j['name']:30s} {'done' if ok else last_epoch(j['name']) or '-'}")
    print(f"{done} of {len(jobs)} jobs done")


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def pm(values, digits=2):
    v = [float(x) for x in values if x is not None]
    if not v:
        return "-"
    mean = sum(v) / len(v)
    if len(v) == 1:
        return f"{mean:.{digits}f}"
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1))
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def table(title, head, rows):
    if not rows:
        return []
    line = lambda c: "| " + " | ".join(str(x) for x in c) + " |"
    return [f"## {title}", "", line(head), line(["---"] * len(head)), *map(line, rows), ""]


def summarise():
    """Write every table of the paper that these runs feed. Mean ± sample deviation over seeds."""
    jobs = [j for j in all_jobs()]
    S = {n: s for n in jobs if (s := summary_of(n)) is not None}
    seeds = lambda prefix: [S[n] for n in (f"{prefix}_s{k}" for k in SEEDS) if n in S]
    col = lambda rows, *path: [_dig(r, path) for r in rows]
    doc = ["# Results of the final runs", "",
           f"{len(S)} of {len(jobs)} jobs finished. Errors in %, temperatures in K or °C; "
           "mean ± sample standard deviation over n seeds.", ""]

    rows = []
    for c in CONTROLLED_TH + CONTROLLED_EM:
        r = seeds(f"controlled_{c}")
        if r and c in CONTROLLED_TH:
            rows.append([c, len(r), "-", "-", pm(col(r, "spacetime_T_l2_pct")), pm(col(r, "final_T_l2_pct"))])
        elif r:
            rows.append([c, len(r), pm([100 * x["final_l2"] for x in r]), pm(col(r, "source_l2_pct")), "-", "-"])
    doc += table("Table 2: controlled tests (E6)",
                 ["Test", "n", "A", "Q", "T space-time", "T final"], rows)

    rows, src = [], []
    for case in ("aluminium", "team"):
        r = seeds(f"chain_{case}")
        if not r:
            continue
        src.append([case, len(r), pm(col(r, "em_A_l2_pct")), pm(col(r, "em_A_workpiece_l2_pct")),
                    pm(col(r, "source_l2_pct")), pm(col(r, "power", "fem", "integral_kw"), 3),
                    pm(col(r, "power", "sur", "integral_kw"), 3), pm(col(r, "power", "fem", "nodal_kw"), 3),
                    pm(col(r, "power", "sur", "nodal_kw"), 3)])
        for c, label in (("B", "learned source, FEM"), ("C", "FEM source, learned"), ("D", "fully learned")):
            loss = lambda x, k: sum(x["boundary_loss"][k].values())
            rows.append([case, f"{c}: {label}", len(r), pm(col(r, c, "spacetime_T_l2_pct")),
                         pm(col(r, c, "final_T_l2_pct")), pm(col(r, c, "dTmax_K")),
                         pm([100 * (loss(x, c) / loss(x, "A") - 1) for x in r])])
    doc += table("Table 3: four-case chains (E8)", ["Case", "Chain", "n", "T space-time", "T final",
                 "Peak T minus FEM [K]", "Boundary heat loss against FEM [%]"], rows)
    doc += table("Learned sources in the chains", ["Case", "n", "A", "A in workpiece", "Q", "P FEM, integral [kW]",
                 "P learned, integral", "P FEM, nodal [kW]", "P learned, nodal"], src)

    rows = []
    for case in ("aluminium", "team"):
        for v in VARIANTS:
            r = seeds(f"{case}_{v}")
            if r:
                rows.append([case, v, len(r), pm(col(r, "spacetime_T_l2_pct")), pm(col(r, "final_T_l2_pct")),
                             pm(col(r, "response", "slope_Tmax")), pm(col(r, "clip_fraction"), 3),
                             pm(col(r, "clip_fraction_first_tenth"), 3)])
    for name, m in (S.get("old_models") or {}).get("models", {}).items():
        case, label = name.split("_", 1)
        rows.append([case, f"old: {label}", 1, "-", "-", pm([m["slope_Tmax"]]), "-", "-"])
    doc += table("Response to the source, loss, noise and clipping (E1-E3, E5)",
                 ["Case", "Variant", "n", "T space-time", "T final", "Response slope (1 = FEM, 0 = ignores Q)",
                  "Steps above the clipping norm", "same, first tenth of training"], rows)
    rows = []
    for case in ("aluminium", "team"):
        for v in ("full", "noscale", "oldloss"):
            r = seeds(f"{case}_{v}")
            for k, f in enumerate(r[0]["response"]["rows"] if r else []):
                rows.append([case, v, f"{f['s']:.1f}", f"{f['dTmax_fem']:+.2f}",
                             pm([x["response"]["rows"][k]["dTmax_sur"] for x in r])])
    doc += table("Figure 2: change of the final peak temperature [K]",
                 ["Case", "Variant", "Source factor", "FEM", "Surrogate"], rows)

    for prefix, title in (("param", "Table 4a: unseen settings, one training mesh per frequency (E4)"),
                          ("points_onemesh", "Table 4a: unseen settings, one mesh for all frequencies (E9)"),
                          ("points_mixed", "Table 4a: unseen settings, trained on random meshes (E10)")):
        r, rows = seeds(prefix), []
        if not r:
            continue
        for k, h in enumerate(r[0]["heldout"]):
            H = [x["heldout"][k] for x in r]
            rows.append([f"{h['current'] / 1e3:g} kA, {h['frequency'] / 1e3:g} kHz", h["kind"], len(H),
                         *(pm(col(H if prefix != "param" else H[:1], m))  # E4 has one electromagnetic model
                           for m in ("em_A_l2_pct", "source_l2_pct")),
                         pm(col(H, "thermal_with_fem_source", "spacetime_T_l2_pct")),
                         pm(col(H, "chain", "spacetime_T_l2_pct")), pm(col(H, "chain", "final_T_l2_pct"))])
        doc += table(title, ["Point", "Kind", "n", "A", "Q",
                     "T, FEM source, space-time", "T, chain, space-time", "T, chain, final"], rows)
        if prefix == "param":
            doc += [f"Training frequencies, 2-5 kA, 16 settings: mean {pm(col(r, 'train_spacetime_pct_mean'))}, "
                    f"largest {pm(col(r, 'train_spacetime_pct_max'))} (T with FEM source, space-time).", ""]
        else:  # 2 to 5 kA and kHz in steps of 0.5, split by whether the frequency was trained
            for name, on in (("Training frequencies", True), ("Unseen frequencies", False)):
                part = [[m for m in x["map"] if max(m["current"], m["frequency"]) <= 5000
                         and (m["frequency"] in R.GRID) == on] for x in r]
                avg = lambda f: pm([sum(map(f, v)) / len(v) for v in part if v])
                top = lambda f: pm([max(map(f, v)) for v in part if v])
                T = lambda m: m["chain"]["spacetime_T_l2_pct"]
                doc += [f"{name}, 2-5 kA in steps of 0.5: chain mean {avg(T)}, largest {top(T)}; "
                        f"A mean {avg(lambda m: m['em_A_l2_pct'])}, Q mean {avg(lambda m: m['source_l2_pct'])}.", ""]

    rows = []
    for plan in ("param", "mixed"):
        r = seeds(f"swap_{plan}")
        if r:
            exp = lambda k: pm([sum(e[k] for e in x["exponents"]) / len(x["exponents"]) for x in r])
            pair = lambda k, x: f"{pm(col(x, k + '_own_pct'))} / {pm(col(x, k + '_swapped_pct'))}"
            rows.append(["one mesh per frequency" if plan == "param" else "random meshes", len(r),
                         *(pair(k, r[:1] if plan == "param" else r) for k in "AQ"), pair("T", r),
                         exp("fem"), exp("sur"), exp("q_max")])
    doc += table("Swap test: mesh and source of the same / of different training frequencies (E9, E10)",
                 ["Trained on", "n", "A", "Q", "T, FEM source", "Exponent of f: peak rise, FEM",
                  "peak rise, surrogate", "peak source"], rows)

    rows = []
    for label, r in (("one mesh", seeds("transfer_team")), ("two meshes", seeds("team_twomesh")),
                     ("eight meshes", seeds("team_multimesh"))):
        for s in MESH_SCALES:
            e = [x["eval"][f"s{s}"] for x in r if f"s{s}" in x["eval"]]
            if e:
                rows.append([label, len(e), s, e[0]["nodes"], pm(col(e, "spacetime_T_l2_pct")),
                             pm(col(e, "final_T_l2_pct"))])
    doc += table("Table 4b: thermal TEAM 36 model on other meshes (E7, E10)",
                 ["Trained on", "n", "Mesh scale", "Nodes", "T space-time", "T final"], rows)

    rows = []
    for case in ("aluminium", "team"):
        r = seeds(f"rollout_{case}")
        for k in (r[0]["horizons"] if r else []):
            rows.append([case, k, len(r), *(pm(col(r, "horizons", k, m)) for m in
                         ("spacetime_T_l2_pct", "final_T_l2_pct", "max_step_pct"))])
    doc += table("Supplement S4: rollout length (E8)",
                 ["Case", "Horizon", "n", "T space-time", "T final", "Largest step"], rows)

    rows, train = [], {**(S.get("timing_training") or {}).get("models", {}),
                       **(S.get("timing_followup") or {}).get("models", {})}
    for case in ("aluminium", "team"):
        t = S.get(f"timing_{case}")
        if t:
            sec = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
            rows.append([case, "surrogate chain", "-", sec(t["surrogate_chain_s"]),
                         pm([t["surrogate_accuracy"]["spacetime_T_l2_pct"]])])
            rows.append([case, "FEM chain", "reference", sec(t["fem_chain_s"]), "0"])
            rows += [[case, "FEM chain", f"{f['dt']:g}", sec(f["chain_s"]), pm([f["spacetime_T_l2_pct"]])]
                     for f in t["fem_larger_dt"]]
            hours = [train.get(f"{k}_{case}", {}).get("hours") for k in ("em", "thermal")]
            saved = t["fem_chain_s"][0] - t["surrogate_chain_s"][0]
            if all(hours) and saved > 0:
                rows.append([case, "break-even against the reference FEM", "-",
                             f"{3600 * sum(hours) / saved:,.0f} runs", "-"])
            # the largest FEM time step that is at least as accurate as the surrogate
            for key, what in (("spacetime_T_l2_pct", "space-time"), ("final_T_l2_pct", "final")):
                ok = [f for f in t["fem_larger_dt"] if f[key] <= t["surrogate_accuracy"][key]]
                if ok:
                    f = max(ok, key=lambda f: f["dt"])
                    gain = f["chain_s"][0] - t["surrogate_chain_s"][0]
                    runs = f", break-even {3600 * sum(hours) / gain:,.0f} runs" if all(hours) and gain > 0 else ""
                    rows.append([case, f"FEM matched in {what} error", f"{f['dt']:g}",
                                 f"{f['chain_s'][0] / t['surrogate_chain_s'][0]:.1f} x the surrogate's time{runs}",
                                 pm([f[key]])])
    doc += table("Table 5: end-to-end cost (E8)", ["Case", "Solver", "dt [s]", "Time [s]", "T space-time"], rows)
    doc += table("Training time, one job at a time (E8)", ["Model", "Epochs", "s per epoch", "Hours"],
                 [[k, m["epochs"], f"{m['epoch_s']:.3f}", f"{m['hours']:.2f}"] for k, m in train.items()])

    (OUT / "tables.md").write_text("\n".join(doc), encoding="utf-8")
    print(f"{len(S)} of {len(jobs)} jobs summarised in {OUT / 'tables.md'}")


def _dig(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "all", "run", "gate", "status", "list", "summary", "job"])
    ap.add_argument("name", nargs="?", help="job: the job to run in this process")
    ap.add_argument("--workers", type=int, default=3, help="jobs at once (default 3; timing always 1)")
    ap.add_argument("--only", nargs="+", help="experiments (E1 ... E11) or parts of job names")
    ap.add_argument("--loss", choices=["energy", "l2"], default="energy",
                    help="thermal loss of the recipe; l2 writes to results/final_l2")
    ap.add_argument("--ignore-gate", action="store_true", help="all: continue although E1 failed")
    ap.add_argument("--ignore-missing", action="store_true", help="run although a reused checkpoint is missing")
    ap.add_argument("--force", action="store_true", help="redo finished jobs from scratch")
    ap.add_argument("--epochs", type=int, help="override the number of epochs (for tests)")
    ap.add_argument("--no-compile", dest="compile", action="store_false", help="train without torch.compile")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--fresh", action="store_true", help=argparse.SUPPRESS)
    opts = ap.parse_args(argv)
    os.chdir(ROOT)
    if opts.command == "smoke":  # short versions of every kind of job, in their own folder
        opts.smoke, opts.force, opts.ignore_gate = True, True, True
        opts.epochs = opts.epochs or 3
    THERMAL["thermal_loss"] = opts.loss
    if opts.smoke:
        OUT = SMOKE_OUT
    elif opts.loss == "l2" and "FINAL_OUT" not in os.environ:
        OUT = OUT.with_name("final_l2")

    if opts.command == "job":
        run_job(opts.name, opts)
        return 0
    if opts.command == "gate":
        return {True: 0, False: 3, None: 2}[gate_verdict()]
    if opts.command == "summary":
        summarise()
        return 0
    jobs = select(opts)
    if opts.command == "status":
        status(jobs)
        return 0
    if opts.command == "list":
        for j in jobs:
            print(f"  {j['exp']} {j['stage']:9s} {j['name']}")
        print(f"{len(jobs)} jobs")
        return 0
    return run(opts, jobs, gated=opts.command == "all")


if __name__ == "__main__":
    sys.exit(main())
