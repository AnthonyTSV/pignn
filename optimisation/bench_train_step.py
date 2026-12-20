"""Benchmark forward+backward of the thermal MeshGraphNet: original vs exact split-edge forward,
with fp32 / TF32 / bf16-autocast, plus torch.compile. Uses live parameters (trainable)."""
from pathlib import Path as _P
import sys as _s
_HERE = _P(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / 'verification_plots', _HERE):
    _s.path.insert(0, str(_p))
OUT = _HERE / 'out'
OUT.mkdir(exist_ok=True)
import sys, time, contextlib, io
from pathlib import Path
import torch, torch.nn.functional as F, numpy as np
import speed_test as st


def q(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def mlp(seq, x):
    return seq[3](seq[2](F.relu(seq[0](x))))


def fast_forward(model, x_in, e_in, snd, rcv, g_in=None):
    """Exact re-association of MeshGraphNet.forward for a single graph, differentiable."""
    H = model.hidden_dim
    x = mlp(model.node_encoder, x_in); e = mlp(model.edge_encoder, e_in)
    g = mlp(model.global_encoder, g_in.view(1, -1)) if model.has_global_in else x.new_zeros(1, H)
    N = x.shape[0]
    for L in model.gnn_layers:
        W, b = L.edge_mlp[0].weight, L.edge_mlp[0].bias
        sr = x @ W[:, :2 * H].T.reshape(2, H, H).transpose(0, 1).reshape(H, 2 * H) if False else None
        ps = x @ W[:, :H].T; pr = x @ W[:, H:2 * H].T
        h = ps[snd] + pr[rcv] + e @ W[:, 2 * H:3 * H].T + (g @ W[:, 3 * H:].T + b)
        e = e + L.edge_mlp[3](L.edge_mlp[2](F.relu(h)))
        agg = torch.zeros(N, H, device=x.device, dtype=e.dtype).index_add_(0, rcv, e)
        Wn, bn = L.node_mlp[0].weight, L.node_mlp[0].bias
        hn = x @ Wn[:, :H].T + agg @ Wn[:, H:2 * H].T + (g @ Wn[:, 2 * H:].T + bn)
        x = x + L.node_mlp[3](L.node_mlp[2](F.relu(hn)))
        gi = torch.cat([x.mean(0, keepdim=True), e.mean(0, keepdim=True), g], -1)
        g = g + mlp(L.global_mlp, gi)
    if model.use_cnn:
        return x_in[:, 4:5] + model.output_head(x.unsqueeze(1)).squeeze(1)
    return model.output_head(x)


which = sys.argv[1] if len(sys.argv) > 1 else 'thermal'
outdir = OUT
if which == 'thermal':
    prob = q(lambda: st._make_thermal_problem(0, 0))
    tr = q(lambda: st._make_thermal_trainer(prob, st.DEFAULT_THERMAL_CHECKPOINT, 'cuda', outdir))
    gc = tr.all_graph_creators[0]
    T0 = prob.initial_condition.copy()
    data, aux = gc.create_graph(T_current=T0, t_scalar=0.0, material_node_field=prob.k_table.evaluate_array(T0),
        neumann_values=getattr(prob, 'neumann_values_array', None), dirichlet_values=getattr(prob, 'dirichlet_values_array', None),
        robin_values=getattr(prob, 'robin_values_array', None), source_values=getattr(prob, 'source_function', None),
        k_table_ref_values=getattr(prob, 'k_table_ref_values', None))
    fd, _, _ = tr._create_subgraph(gc, data, aux, 0)
else:
    prob = q(lambda: st._make_em_problem(0, 0))
    tr = q(lambda: st._make_em_trainer(prob, st.DEFAULT_EM_CHECKPOINT, 'cuda', outdir, False))
    gc = tr.all_graph_creators[0]
    data, aux = gc.create_graph(A_current=None, material_node_field=prob.material_field, mu_r_node_field=prob.mu_r_field,
        sigma_field=prob.sigma_field, current_density_field=prob.current_density_field,
        dirichlet_values=prob.dirichlet_values_array, omega=prob.kappa, current=prob.normalized_current)
    fd, _, _ = gc.create_free_node_subgraph(data, aux)
fd = fd.to('cuda')
m = tr.model.train()
snd, rcv = fd.edge_index[0].contiguous(), fd.edge_index[1].contiguous()
g_in = getattr(fd, 'global_attr', None)
print(f'{which}: nodes {fd.num_nodes} edges {fd.edge_index.shape[1]} gpu {torch.cuda.get_device_name()}')

with torch.no_grad():
    ref = m(fd); alt = fast_forward(m, fd.x, fd.edge_attr, snd, rcv, g_in)
    print(f'exactness: rel diff {((ref - alt).norm() / ref.norm()).item():.2e}')


def bench(name, fn, n=10):
    for _ in range(3):
        m.zero_grad(set_to_none=True); fn().float().square().mean().backward()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(n):
        m.zero_grad(set_to_none=True); fn().float().square().mean().backward()
    torch.cuda.synchronize()
    print(f'{name:38s} fwd+bwd {(time.perf_counter() - t) / n * 1e3:7.1f} ms   peak mem {torch.cuda.max_memory_allocated() / 2**20:6.0f} MiB')


orig = lambda: m(fd)
fast = lambda: fast_forward(m, fd.x, fd.edge_attr, snd, rcv, g_in)
torch.backends.cuda.matmul.allow_tf32 = False
bench('original fp32', orig)
bench('split-edge fp32', fast)
torch.backends.cuda.matmul.allow_tf32 = True
bench('original TF32', orig)
bench('split-edge TF32', fast)


def bf16(fn):
    def w():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return fn()
    return w


bench('original bf16 autocast', bf16(orig))
bench('split-edge bf16 autocast', bf16(fast))
try:
    cfast = torch.compile(fast_forward, dynamic=False)
    cf = lambda: cfast(m, fd.x, fd.edge_attr, snd, rcv, g_in)
    bench('split-edge TF32 + torch.compile', cf)
    bench('split-edge bf16 + torch.compile', bf16(cf))
except Exception as ex:
    print('torch.compile failed:', type(ex).__name__, str(ex)[:200])
