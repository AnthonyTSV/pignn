"""Check the GPU fast path in the trainers against the reference path, and time both.

Uses the paper's TEAM 36 checkpoints. Run from the repository root:
    python optimisation/verify_integration.py            # thermal + EM
    python optimisation/verify_integration.py thermal    # one of them
Add --compile / --tf32 to also time those options on the fast path.
"""
from pathlib import Path as _P
import sys as _s

_HERE = _P(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / "verification_plots", _ROOT / "new_pignn"):
    _s.path.insert(0, str(_p))
OUT = _HERE / "out"
OUT.mkdir(exist_ok=True)

import argparse, contextlib, copy, io, time
import numpy as np
import torch
import speed_test as st
from new_pignn.trainer import PIMGNTrainer
from new_pignn.trainer_em import PIMGNTrainerEM

ap = argparse.ArgumentParser()
ap.add_argument("which", nargs="?", default="all", choices=["all", "thermal", "em"])
ap.add_argument("--compile", action="store_true")
ap.add_argument("--tf32", action="store_true")
ap.add_argument("--reps", type=int, default=10)
args = ap.parse_args()
dev = "cuda"
sync = torch.cuda.synchronize


def quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def timeit(fn, reps):
    fn(); sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def compare_steps(tr_ref, tr_fast, call):
    """One training step each from identical weights; Adam step disabled; compare."""
    out = []
    for tr in (tr_ref, tr_fast):
        step = tr.optimizer.step
        tr.optimizer.step = lambda *a, **k: None
        loss = call(tr)
        tr.optimizer.step = step
        out.append((loss, grads(tr.model).double()))
    (l0, g0), (l1, g1) = out
    cos = float(g0 @ g1 / (g0.norm() * g1.norm()))
    return abs(l1 - l0) / abs(l0), cos, float(g1.norm() / g0.norm())


def thermal():
    print("\n=== Thermal (TEAM 36) ===")
    problem = quiet(lambda: st._make_thermal_problem(0, 0))
    base = {
        "epochs": 1, "lr": 1e-3, "time_window": 10, "noise_sigma": 0.0,
        "generate_ground_truth_for_validation": False, "save_dir": str(OUT / "thermal_verify"),
        "training_mode": "physics", "data_weight": 0.0, "physics_loss": True,
        "batch_size": 1, "resume_from": str(st.DEFAULT_THERMAL_CHECKPOINT),
    }
    tr_ref = quiet(lambda: PIMGNTrainer([problem], {**base, "fast_path": False}))
    tr_fast = PIMGNTrainer([problem], {**base, "fast_path": True})
    tr_fast._fast_for(0)
    assert tr_fast._fast.get(0) is not None, "fast path was disabled"

    ref = np.asarray(quiet(lambda: tr_ref.rollout(0)), dtype=np.float64)
    fast = np.asarray(tr_fast.rollout(0), dtype=np.float64)
    wp = problem.wp_node_mask
    d = np.abs(ref[:, wp] - fast[:, wp]).max()
    print(f"rollout: {ref.shape[0]} states, max |T_fast - T_ref| in workpiece = {d:.2e} degC "
          f"(max T {ref[:, wp].max():.0f} degC)")

    T_mid = ref[100].astype(np.float32)
    rel, cos, ratio = compare_steps(
        tr_ref, tr_fast, lambda tr: tr.train_step(T_mid.copy(), 10.0, 0)[0])
    print(f"train_step at step 100: loss rel. diff {rel:.1e}, grad cosine {cos:.6f}, "
          f"grad-norm ratio {ratio:.4f}")

    for name, tr in (("reference", tr_ref), ("fast path", tr_fast)):
        tr.optimizer.step = lambda *a, **k: None
        t_step = timeit(lambda: quiet(lambda: tr.train_step(T_mid.copy(), 10.0, 0)), args.reps)
        t_roll = timeit(lambda: quiet(lambda: tr.rollout(0)), max(2, args.reps // 4))
        print(f"{name:10s}: train window {t_step*1e3:7.1f} ms | rollout (250 steps) {t_roll:6.2f} s")
    if args.compile or args.tf32:
        tr_c = quiet(lambda: PIMGNTrainer([problem], {**base, "fast_path": True,
                                                       "compile": args.compile, "tf32": args.tf32}))
        tr_c.optimizer.step = lambda *a, **k: None
        for _ in range(3):
            quiet(lambda: tr_c.train_step(T_mid.copy(), 10.0, 0))
        t_step = timeit(lambda: quiet(lambda: tr_c.train_step(T_mid.copy(), 10.0, 0)), args.reps)
        quiet(lambda: tr_c.rollout(0))
        t_roll = timeit(lambda: quiet(lambda: tr_c.rollout(0)), max(2, args.reps // 4))
        fast_c = np.asarray(tr_c.rollout(0), dtype=np.float64)
        print(f"{'+compile' if args.compile else ''}{'+tf32' if args.tf32 else ''}: "
              f"train window {t_step*1e3:7.1f} ms | rollout {t_roll:6.2f} s | "
              f"max |dT| vs ref {np.abs(fast_c[:, wp] - ref[:, wp]).max():.2e}")


def em():
    print("\n=== EM (TEAM 36) ===")
    problem = quiet(lambda: st._make_em_problem(0, 0))
    base = {
        "epochs": 1, "lr": 1e-3, "generate_ground_truth_for_validation": False,
        "save_dir": str(OUT / "em_verify"), "enforce_axis_regularity": True,
        "training_mode": "physics", "data_weight": 0.0, "physics_loss": True,
        "batch_size": 1, "resume_from": str(st.DEFAULT_EM_CHECKPOINT),
        "require_checkpoint": True,
    }
    tr_ref = quiet(lambda: PIMGNTrainerEM([problem], {**base, "fast_path": False}))
    tr_fast = quiet(lambda: PIMGNTrainerEM([problem], {**base, "fast_path": True}))
    a_ref, a_fast = tr_ref.predict(0), tr_fast.predict(0)
    print(f"predict: rel. diff {np.linalg.norm(a_fast - a_ref) / np.linalg.norm(a_ref):.1e}")
    rel, cos, ratio = compare_steps(tr_ref, tr_fast, lambda tr: tr.train_step(0)[0])
    print(f"train_step: loss rel. diff {rel:.1e}, grad cosine {cos:.6f}, grad-norm ratio {ratio:.4f}")
    for name, tr in (("reference", tr_ref), ("fast path", tr_fast)):
        tr.optimizer.step = lambda *a, **k: None
        t_step = timeit(lambda: tr.train_step(0), args.reps)
        t_pred = timeit(lambda: tr.predict(0), args.reps)
        print(f"{name:10s}: train step {t_step*1e3:7.1f} ms | predict {t_pred*1e3:6.1f} ms")
    tr_p = quiet(lambda: PIMGNTrainerEM([problem], {**base, "fast_path": True, "em_loss": "precond",
                                                    "compile": args.compile, "tf32": args.tf32}))
    tr_p.optimizer.step = lambda *a, **k: None
    for _ in range(3):
        tr_p.train_step(0)
    t_step = timeit(lambda: tr_p.train_step(0), args.reps)
    t_pred = timeit(lambda: tr_p.predict(0), args.reps)
    label = "precond" + ("+compile" if args.compile else "") + ("+tf32" if args.tf32 else "")
    print(f"{label:10s}: train step {t_step*1e3:7.1f} ms | predict {t_pred*1e3:6.1f} ms")


if args.which in ("all", "thermal"):
    thermal()
if args.which in ("all", "em"):
    em()
