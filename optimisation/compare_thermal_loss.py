from pathlib import Path as _P
import sys as _s
_HERE = _P(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / 'verification_plots', _HERE):
    _s.path.insert(0, str(_p))
OUT = _HERE / 'out'
OUT.mkdir(exist_ok=True)
import sys, time, contextlib, io
import torch, numpy as np
from pathlib import Path
import speed_test as st
from fast_thermal_residual import FastThermalResidual
def q(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()
sync = torch.cuda.synchronize
prob = q(lambda: st._make_thermal_problem(0,0))
tr = q(lambda: st._make_thermal_trainer(prob, st.DEFAULT_THERMAL_CHECKPOINT, 'cuda', OUT))
fem = tr.all_fem_solvers[0]; gc = tr.all_graph_creators[0]
# a realistic mid-rollout state: roll the trained model 100 steps
states = q(lambda: tr.rollout(0))
T_cur = np.asarray(states[100], dtype=np.float64)
data, aux = gc.create_graph(T_current=T_cur, t_scalar=10.0, material_node_field=prob.k_table.evaluate_array(T_cur),
    neumann_values=getattr(prob,'neumann_values_array',None), dirichlet_values=getattr(prob,'dirichlet_values_array',None),
    robin_values=getattr(prob,'robin_values_array',None), source_values=getattr(prob,'source_function',None),
    k_table_ref_values=getattr(prob,'k_table_ref_values',None))
fd, nm, fa = tr._create_subgraph(gc, data, aux, 0)
fd = fd.to('cuda')
t = time.perf_counter(); FR = FastThermalResidual(fem, prob); print(f'fast residual setup {time.perf_counter()-t:.2f}s')
T_cur_t = torch.tensor(T_cur, dtype=torch.float64, device='cuda')
f2o = nm['free_to_original'].to('cuda')
dt = prob.time_config.dt

def old():
    pred = tr.model(fd)
    L = tr.compute_physics_informed_loss(pred, T_cur_t, dt, 0, aux, nm, start_time=10.0)
    return L
def new():
    pred = tr.model(fd)
    return FR.loss(pred, T_cur_t, f2o, prob.n_nodes)

Lo, Ln = old(), new()
print(f'loss old {Lo.item():.10e}  new {Ln.item():.10e}  rel diff {abs(Lo.item()-Ln.item())/Lo.item():.2e}')
# gradient comparison
tr.model.zero_grad(); old().backward(); go = torch.cat([p.grad.flatten() for p in tr.model.parameters() if p.grad is not None])
tr.model.zero_grad(); new().backward(); gn = torch.cat([p.grad.flatten() for p in tr.model.parameters() if p.grad is not None])
print(f'grad cosine(old,new) {torch.nn.functional.cosine_similarity(go,gn,0).item():.4f}  |gn|/|go| {(gn.norm()/go.norm()).item():.3f}')
for name, fn in [('old', old), ('new', new)]:
    for _ in range(2): tr.model.zero_grad(); fn().backward()
    sync(); t=time.perf_counter()
    for _ in range(5): tr.model.zero_grad(); fn().backward()
    sync(); print(f'{name}: forward+loss+backward per window {(time.perf_counter()-t)/5*1e3:.0f} ms')
    sync(); t=time.perf_counter()
    with torch.no_grad():
        pred = tr.model(fd); sync(); t1=time.perf_counter()
        for _ in range(5):
            L = old() if name=='old' else FR.loss(pred, T_cur_t, f2o, prob.n_nodes)
    sync(); print(f'{name}: loss only {(time.perf_counter()-t1)/5*1e3:.1f} ms')
