"""Compare EM training losses on the reduced TEAM 36 problem, from scratch.

loss=mass     : current paper loss  ||r||^2_{M_L^{-1}} / n_free
loss=precond  : preconditioned loss  r^T P r, P = (K_re + K_im)_ff^{-1}  (SPD, label-free,
                depends only on the operator, not on the solution)

Same model, init seed, Adam, lr schedule (1e-3, x0.9995/step, floor 1e-5), grad clip 1.0,
and the graph is built once and cached on the GPU.
"""
from pathlib import Path as _P
import sys as _s
_HERE = _P(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / 'verification_plots', _HERE):
    _s.path.insert(0, str(_p))
OUT = _HERE / 'out'
OUT.mkdir(exist_ok=True)
import argparse, contextlib, io, json, sys, time, copy
from pathlib import Path

import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, torch

p = argparse.ArgumentParser()
p.add_argument('--loss', choices=['mass', 'precond'], required=True)
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--eval-every', type=int, default=50)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--out', type=str, required=True)
a = p.parse_args()


def q(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


import speed_test as st
dev = 'cuda'
problem = q(lambda: st._make_em_problem(0, 0))
tr = q(lambda: st._make_em_trainer(problem, st.DEFAULT_EM_CHECKPOINT, dev,
                                   OUT, False))
gc, fem = tr.all_graph_creators[0], tr.all_fem_solvers[0]
data, aux = gc.create_graph(A_current=None, material_node_field=problem.material_field,
                            mu_r_node_field=problem.mu_r_field, sigma_field=problem.sigma_field,
                            current_density_field=problem.current_density_field,
                            dirichlet_values=problem.dirichlet_values_array, omega=problem.kappa,
                            current=problem.normalized_current)
fg, nm, _ = gc.create_free_node_subgraph(data, aux)
fd = fg.to(dev)
f2o = nm['free_to_original'].to(dev)
n_total = int(nm['n_original'])

# --- operators on free dofs (graph free nodes == FEM free dofs here: Dirichlet values are 0)
Kr, Ki = fem.bilinear_form
free = fem._free_dofs_mask().cpu().numpy()
assert np.array_equal(np.sort(nm['free_to_original'].cpu().numpy()), np.where(free)[0])
assert np.allclose(problem.dirichlet_values_array, 0)


def to_sp(t):
    t = t.coalesce().cpu()
    i = t.indices().numpy(); v = t.values().numpy()
    return sp.csr_matrix((v, (i[0], i[1])), shape=t.shape)


Kr_s, Ki_s = to_sp(Kr), to_sp(Ki)
f = fem.linear_form.cpu().numpy()
idx = nm['free_to_original'].cpu().numpy()            # free-graph order
Krf, Kif = Kr_s[idx][:, idx], Ki_s[idx][:, idx]
ff = f[idx]
A_ref = spla.spsolve((Krf + 1j * Kif).tocsc(), ff.astype(complex))   # exact discrete solution
A_ref_full = np.zeros(n_total, complex); A_ref_full[idx] = A_ref

Krf_t = torch.tensor(Krf.toarray(), device=dev)       # dense is fine at ~2.5k dofs
Kif_t = torch.tensor(Kif.toarray(), device=dev)
ff_t = torch.tensor(ff, device=dev)
mL = fem.lumped_mass_diag.to(dev)[f2o]
n_free = len(idx)

if a.loss == 'precond':
    Pinv = torch.tensor((Krf + Kif).toarray())
    L = torch.linalg.cholesky(Pinv)
    P = torch.cholesky_inverse(L).to(dev)
    del Pinv, L

# --- fresh model
torch.manual_seed(a.seed); np.random.seed(a.seed)
model = copy.deepcopy(tr.model)
for m in model.modules():
    if hasattr(m, 'reset_parameters') and m is not model:
        m.reset_parameters()
model.train()
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: max(1e-5 / a.lr, 0.9995 ** e))


def forward():
    out = model(fd)
    out = tr._apply_axis_regularized_ansatz(out, fd.pos, problem).double()
    return out[:, 0], out[:, 1]


def loss_fn(ar, ai):
    rr = Krf_t @ ar - Kif_t @ ai - ff_t
    ri = Krf_t @ ai + Kif_t @ ar
    if a.loss == 'mass':
        return ((rr ** 2 + ri ** 2) / mL).sum() / n_free
    return (rr @ (P @ rr) + ri @ (P @ ri)) / n_free


def err():
    with torch.no_grad():
        model.eval(); ar, ai = forward(); model.train()
    A = ar.cpu().numpy() + 1j * ai.cpu().numpy()
    e_c = np.linalg.norm(A - A_ref) / np.linalg.norm(A_ref)
    e_abs = np.linalg.norm(np.abs(A) - np.abs(A_ref)) / np.linalg.norm(np.abs(A_ref))
    return float(e_c), float(e_abs)


hist = {'epoch': [], 'err_complex': [], 'err_abs': [], 'loss': [], 'time': []}
t0 = time.perf_counter()
for ep in range(a.epochs + 1):
    if ep % a.eval_every == 0:
        ec, ea = err()
        hist['epoch'].append(ep); hist['err_complex'].append(ec); hist['err_abs'].append(ea)
        hist['time'].append(time.perf_counter() - t0)
        hist['loss'].append(float(lv) if ep else None)
        print(f'{a.loss} ep {ep:6d}  err|A| {ea:.3e}  errA {ec:.3e}  t {hist["time"][-1]:.0f}s', flush=True)
        json.dump(hist, open(a.out, 'w'))
    if ep == a.epochs:
        break
    opt.zero_grad(set_to_none=True)
    ar, ai = forward()
    loss = loss_fn(ar, ai)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    lv = loss.item()
