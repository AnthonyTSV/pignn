"""GPU fast paths for the PI-MGN trainers (COMPEL revision).

Everything here reproduces the existing computation; it does not change the method:

* ``GPUStiffness``        differentiable GPU assembly of the axisymmetric diffusion operator
                          K(T) for a tabulated k(T). Replaces the per-step NGSolve reassembly.
* ``FastThermalResidual`` the trainer's thermal physics loss for a whole time bundle in one
                          batched GPU evaluation (mass, K(T), Robin, sources, radiation,
                          Jacobi scaling).
* ``ThermalGraphCache``   builds the (workpiece / free-node) graph once and afterwards only
                          rewrites the temperature-dependent columns on the GPU.
* ``EMPrecondLoss``       optional preconditioned EM loss  r^T P r,  P = (K_re + K_im)_ff^-1.
                          This one *is* a method change (a different, label-free loss) and is
                          opt-in through ``config["em_loss"] = "precond"``.

The trainers verify the fast paths against the reference implementation when they are
built (``config["verify_fast_path"]``, on by default) and fall back if they disagree.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import ngsolve as ng
from torch_geometric.data import Data

KELVIN_OFFSET = 273.15
# PyTorch default for cuDNN convolutions (True); restored when tf32 is off.
_CUDNN_TF32_DEFAULT = torch.backends.cudnn.allow_tf32


# --------------------------------------------------------------------------------------
# Runtime switches
# --------------------------------------------------------------------------------------
def configure_runtime(model, config: dict, device: torch.device) -> None:
    """Apply the opt-in runtime settings shared by both trainers.

    config["fast_path"]  (default True): exact split of the first edge/node Linear.
    config["tf32"]       (default False): TF32 matmuls (Ampere+); ~10-bit mantissa.
    config["compile"]    (default False): torch.compile the tensor forward pass.
    """
    model.set_split_first_linear(bool(config.get("fast_path", True)))
    if device.type == "cuda":
        # These flags are process-wide: set them both ways so a trainer created with
        # tf32=False does not inherit TF32 from an earlier trainer in the same process.
        tf32 = bool(config.get("tf32", False))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32 or _CUDNN_TF32_DEFAULT
    if config.get("compile", False):
        model.enable_compile()


def seed_everything(seed) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA). ``None`` leaves the RNGs alone.

    This fixes the weight initialisation, problem shuffling and input noise. Runs are still
    not bit-identical on the GPU, because scatter-add uses atomics.
    """
    if seed is None:
        return
    import random

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_lr_lambda(config: dict):
    """Learning-rate multiplier per epoch for ``LambdaLR``, chosen by ``config["schedule"]``.

    "exp" (default, the paper's schedule): max(min_lr / lr, lr_decay ** epoch).
    "cosine": cosine from lr to min_lr over ``schedule_epochs`` (default: ``epochs``),
              after an optional linear warm-up of ``warmup_epochs``; min_lr afterwards.
    "constant": lr throughout.
    """
    import math

    lr = float(config["lr"])
    floor = float(config.get("min_lr", 1e-5)) / lr
    kind = str(config.get("schedule", "exp")).lower()
    if kind == "exp":
        decay = float(config.get("lr_decay", 0.9995))
        return lambda epoch: max(floor, decay**epoch)
    if kind == "cosine":
        total = int(config.get("schedule_epochs", config["epochs"]))
        warm = int(config.get("warmup_epochs", 0))
        span = max(1, total - warm)

        def cosine(epoch):
            if epoch < warm:
                return (epoch + 1) / warm
            t = min(1.0, (epoch - warm) / span)
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))

        return cosine
    if kind == "constant":
        return lambda epoch: 1.0
    raise ValueError("schedule must be 'exp', 'cosine' or 'constant'.")


def _coo_parts(t: torch.Tensor):
    t = t.coalesce()
    return t.indices(), t.values()


def _sparse_diag(t: torch.Tensor, n: int) -> torch.Tensor:
    idx, val = _coo_parts(t)
    on = idx[0] == idx[1]
    d = torch.zeros(n, dtype=val.dtype, device=val.device)
    return d.index_add_(0, idx[0, on], val[on])


def _to_scipy(t: torch.Tensor) -> sp.csr_matrix:
    idx, val = _coo_parts(t.detach().cpu())
    return sp.csr_matrix(
        (val.numpy(), (idx[0].numpy(), idx[1].numpy())), shape=tuple(t.shape)
    )


def interp_clamped(x: torch.Tensor, xa: torch.Tensor, ya: torch.Tensor) -> torch.Tensor:
    """``np.interp`` (flat extrapolation) in torch, differentiable in ``x``."""
    xc = x.clamp(xa[0], xa[-1])
    i = torch.searchsorted(xa, xc.detach().contiguous(), right=True).clamp(1, len(xa) - 1)
    x0, x1, y0, y1 = xa[i - 1], xa[i], ya[i - 1], ya[i]
    return y0 + (y1 - y0) * (xc - x0) / (x1 - x0)


# --------------------------------------------------------------------------------------
# K(T) assembly on the GPU
# --------------------------------------------------------------------------------------
# NGSolve integrates the P1-triangle stiffness (integrand r grad.grad) with the 1-point
# centroid rule and bilinear quads with 2x2 Gauss. With these rules K(T) matches
# NGSolve's assembly to ~4e-15.
_TRI_QP = np.array([[1 / 3, 1 / 3]])
_TRI_W = np.array([0.5])
_g = 1 / np.sqrt(3)
_QUAD_QP = np.array(
    [[(1 - _g) / 2, (1 - _g) / 2], [(1 + _g) / 2, (1 - _g) / 2],
     [(1 + _g) / 2, (1 + _g) / 2], [(1 - _g) / 2, (1 + _g) / 2]]
)
_QUAD_W = np.full(4, 0.25)


def _shape_tri(xi, eta):
    N = np.array([1 - xi - eta, xi, eta])
    dN = np.array([[-1, -1], [1, 0], [0, 1]], float)
    return N, dN


def _shape_quad(xi, eta):
    N = np.array([(1 - xi) * (1 - eta), xi * (1 - eta), xi * eta, (1 - xi) * eta])
    dN = np.array(
        [[-(1 - eta), -(1 - xi)], [(1 - eta), -xi], [eta, xi], [-eta, (1 - xi)]]
    )
    return N, dN


class GPUStiffness:
    """K_ij(T) = sum_e sum_q k(T_h(x_q)) w_q |J| r_q grad(phi_i) . grad(phi_j) on the GPU.

    Precomputed once: per (element, quadrature point, i, j) contribution the geometric
    coefficient, the quadrature-point index and the global (row, col); plus the
    interpolation T_q = sum_a N_a(x_q) T_a. Handles P1 triangles and bilinear quads.
    """

    def __init__(self, mesh: ng.Mesh, region, k_args, k_vals, device,
                 axisymmetric: bool = True, dtype=torch.float64):
        pts = np.array([v.point for v in mesh.vertices])
        rows, cols, coef, qidx = [], [], [], []
        phi_q, phi_n, phi_w = [], [], []
        q = 0
        for el in mesh.Elements(ng.VOL):
            if region is not None and el.mat != region:
                continue
            vs = [v.nr for v in el.vertices]
            xy = pts[vs][:, :2]
            if len(vs) == 3:
                QP, W, shape = _TRI_QP, _TRI_W, _shape_tri
            elif len(vs) == 4:
                QP, W, shape = _QUAD_QP, _QUAD_W, _shape_quad
            else:
                raise NotImplementedError(f"element with {len(vs)} vertices")
            for (xi, eta), w in zip(QP, W):
                N, dN = shape(xi, eta)
                J = dN.T @ xy
                detJ = np.linalg.det(J)
                G = dN @ np.linalg.inv(J).T
                r = (N @ xy)[0] if axisymmetric else 1.0
                Ke = (G @ G.T) * (w * abs(detJ) * r)
                for a in range(len(vs)):
                    for b in range(len(vs)):
                        rows.append(vs[a]); cols.append(vs[b])
                        coef.append(Ke[a, b]); qidx.append(q)
                    phi_q.append(q); phi_n.append(vs[a]); phi_w.append(N[a])
                q += 1

        def t(a, dt=torch.long):
            return torch.tensor(np.asarray(a), dtype=dt, device=device)

        self.rows, self.cols, self.coef, self.qidx = t(rows), t(cols), t(coef, dtype), t(qidx)
        self.phi_q, self.phi_n, self.phi_w = t(phi_q), t(phi_n), t(phi_w, dtype)
        self.n_qp, self.n = q, len(pts)
        self.k_args, self.k_vals = t(k_args, dtype), t(k_vals, dtype)
        self.diag_mask = self.rows == self.cols

    def values(self, T: torch.Tensor) -> torch.Tensor:
        """Matrix entries (aligned with rows/cols) for nodal T of shape [n] or [n, m]."""
        if T.dim() == 1:
            Tq = torch.zeros(self.n_qp, dtype=T.dtype, device=T.device).index_add_(
                0, self.phi_q, self.phi_w * T[self.phi_n])
            return self.coef * interp_clamped(Tq, self.k_args, self.k_vals)[self.qidx]
        Tq = torch.zeros(self.n_qp, T.shape[1], dtype=T.dtype, device=T.device).index_add_(
            0, self.phi_q, self.phi_w[:, None] * T[self.phi_n])
        return self.coef[:, None] * interp_clamped(Tq, self.k_args, self.k_vals)[self.qidx]

    def sparse(self, T: torch.Tensor) -> torch.Tensor:
        return torch.sparse_coo_tensor(
            torch.stack([self.rows, self.cols]), self.values(T), (self.n, self.n)
        ).coalesce()


# --------------------------------------------------------------------------------------
# Thermal physics loss
# --------------------------------------------------------------------------------------
THERMAL_NORMS = ("jacobi", "energy", "l2")


class FastThermalResidual:
    """Batched GPU version of ``PIMGNTrainer.compute_physics_informed_loss``.

    R_k = (M/dt)(T_k - T_{k-1}) + K(T_k) T_k - f + r_rad(T_k),   k = 1..w,
    divided by |diag(M/dt + K(T_k)) + radiation Jacobian|, squared and averaged over
    the free workpiece nodes and the bundle. K(T) = K_diff(T) + K_robin, where the
    constant Robin part is NGSolve's K(T0) minus the GPU diffusion part at T0.

    Same value as the reference. The gradient additionally contains dK/dT, which the
    reference drops because it reassembles K from detached temperatures.

    ``norm`` selects how the same residual is measured:
      "jacobi"  (default) as above.
      "energy"  r^T P r / C with P = (M/dt + K(T0))_ff^-1 and C = sum(M/dt), the thermal
                counterpart of ``EMPrecondLoss``; in K^2.
      "l2"      ||P r||^2_M / sum(M): the mean squared error of each implicit step, in K^2.
    P is fixed, label-free and built once from the operator at the initial temperature. The
    Jacobi scaling barely sees smooth errors when conduction dominates: on the aluminium case
    0.01 K of mesh-scale noise costs 12 times more than a source that is 20 % too weak.

    Up to ``dense_limit`` active nodes P is a dense inverse on the GPU, whose memory grows with
    the square of the mesh size. Above it "energy" uses a sparse factorisation on the CPU
    instead, as ``EMPrecondLoss`` does: the same loss and gradient, one solve per evaluation.
    """

    def __init__(self, fem, problem, device, norm: str = "jacobi", dense_limit: int = 12000):
        if norm not in THERMAL_NORMS:
            raise ValueError(f"thermal loss must be one of {THERMAL_NORMS}, got {norm!r}")
        self.norm = norm
        self.dev = device
        self.dt = float(problem.time_config.dt)
        n = int(problem.n_nodes)
        self.n = n
        k_table = getattr(problem, "k_table", None)
        self._T0 = problem.initial_condition

        if k_table is not None:
            self.G = GPUStiffness(
                problem.mesh,
                getattr(problem, "material_region", None),
                k_table.args, k_table.values, device=device,
                axisymmetric=bool(getattr(problem, "axisymmetric", False)),
            )
            T0 = np.asarray(problem.initial_condition, dtype=np.float64)
            K_full = fem._assemble_stiffness_at_temperature(T0).coalesce().to(device)
            K_d = self.G.sparse(torch.as_tensor(T0, dtype=torch.float64, device=device))
            K_rob = (K_full - K_d).coalesce()
            idx, val = K_rob.indices(), K_rob.values()
            keep = val.abs() > 1e-13 * K_full.values().abs().max()
            K_rob = torch.sparse_coo_tensor(idx[:, keep], val[keep], (n, n)).coalesce()
        else:
            self.G = None
            K_rob = fem.stiffness_matrix_mat.coalesce().to(device)
        self.K_rob = K_rob
        self.K_rob_diag = _sparse_diag(K_rob, n)

        M = fem.mass_matrix_mat.coalesce().to(device)
        self.M = M
        self.M_diag = _sparse_diag(M, n)
        self.f = fem.neumann_vec.to(device=device, dtype=torch.float64)
        self.f_src = fem.source_load_vector().to(device=device, dtype=torch.float64)
        self.rad = [
            dict(B=t["matrix"].coalesce().to(device),
                 d=t["diag"].to(device=device, dtype=torch.float64),
                 es=float(t["eps_sigma"]), Ta=float(t["ambient_kelvin"]))
            for t in getattr(fem, "radiation_boundary_terms", [])
        ]
        free = fem._free_dofs_mask.to(device)
        wp = getattr(problem, "wp_node_mask", None)
        self.free = free
        self.mask = free & torch.as_tensor(wp, dtype=torch.bool, device=device) if wp is not None else free
        self.bnd = fem._create_boundary_dofs_vector(problem, device, torch.float64)
        self.last_residual_sq = None
        self.P = self.solver = None
        on = torch.nonzero(self.mask).squeeze(1)
        if norm != "jacobi" and len(on) > dense_limit:
            if norm != "energy":
                raise ValueError(f"thermal loss {norm!r} needs the dense inverse: more than "
                                 f"{dense_limit} active nodes")
            K0 = _to_scipy(K_rob)
            if self.G is not None:
                T0_t = torch.as_tensor(np.asarray(self._T0), dtype=torch.float64, device=device)
                K0 = K0 + _to_scipy(self.G.sparse(T0_t))
            keep = on.cpu().numpy()
            M_ff = _to_scipy(M).tocsr()[keep][:, keep]
            A = M_ff / self.dt + K0.tocsr()[keep][:, keep]
            self.solver = spla.factorized((0.5 * (A + A.T)).tocsc())
            self.capacity = float(M_ff.sum())
        elif norm != "jacobi":
            K0 = K_rob.to_dense()
            if self.G is not None:
                T0_t = torch.as_tensor(np.asarray(self._T0), dtype=torch.float64, device=device)
                K0 = K0 + self.G.sparse(T0_t).to_dense()
            M_ff = M.to_dense()[on][:, on]
            A = M_ff / self.dt + K0[on][:, on]
            self.P = torch.cholesky_inverse(torch.linalg.cholesky(0.5 * (A + A.T)))
            self.capacity = float(M_ff.sum())
            if norm == "l2":
                self.P = self.P @ M_ff @ self.P  # P M P, so that r^T P r = ||A^-1 r||^2_M

    def _preconditioned(self, R):
        """Per-node contributions r * P r of [n_active, w] residuals, scaled to K^2 so that
        their sum over the nodes is the loss of one step."""
        scale = self.capacity / self.dt if self.norm == "energy" else self.capacity
        if self.solver is not None:
            r = R.detach().cpu().numpy()
            Z = torch.from_numpy(np.column_stack([self.solver(r[:, j]) for j in range(r.shape[1])])).to(R)
            # value r * P r; its sum has the gradient 2 P r, because P is symmetric
            return (2.0 * R * Z - (R * Z).detach()) / scale
        return R * (self.P @ R) / scale

    def source_rms(self) -> float:
        """Strength of the source in the units of the loss: the square root of the loss that
        the source load alone produces."""
        if self.norm != "jacobi":
            return float(self._preconditioned(self.f_src[self.mask][:, None]).sum().sqrt())
        diag = self.M_diag / self.dt + self.K_rob_diag
        if self.G is not None:
            T0 = torch.as_tensor(np.asarray(self._T0), dtype=torch.float64, device=self.dev)
            diag = diag + _sparse_diag(self.G.sparse(T0), self.n)
        r = self.f_src / diag.abs().clamp_min(1e-30)
        return float((r[self.mask] ** 2).mean().sqrt())

    def loss(self, pred_free, T_current_full, free_to_original, source_scale: float = 1.0,
             norm: str | None = None):
        """pred_free: [n_free, w]; T_current_full: [n] (state before the bundle).

        ``source_scale`` multiplies the volumetric source and nothing else (the ambient
        loads of the boundary conditions share the load vector and stay unscaled).
        ``norm="jacobi"`` evaluates the reference norm whatever this object was built with."""
        norm = norm or self.norm
        f = self.f if source_scale == 1.0 else self.f + (source_scale - 1.0) * self.f_src
        n, w = self.n, pred_free.shape[1]
        nf = ~self.free
        P = torch.zeros(n, w, dtype=torch.float64, device=self.dev)
        P = P.index_put((free_to_original,), pred_free.to(torch.float64))
        P = torch.where(nf[:, None], self.bnd[:, None], P)
        T0 = T_current_full.to(device=self.dev, dtype=torch.float64)
        prev = torch.cat([T0[:, None], P[:, :-1]], dim=1)
        prev = torch.where(nf[:, None], self.bnd[:, None], prev)

        mm = torch.sparse.mm
        R = mm(self.M, P - prev) / self.dt + mm(self.K_rob, P) - f[:, None]
        diag = self.M_diag[:, None] / self.dt + self.K_rob_diag[:, None]
        if self.G is not None:
            G = self.G
            vals = G.values(P)  # [contrib, w]
            R = R + torch.zeros(n, w, dtype=torch.float64, device=self.dev).index_add_(
                0, G.rows, vals * P[G.cols])
            diag = diag + torch.zeros(n, w, dtype=torch.float64, device=self.dev).index_add_(
                0, G.rows[G.diag_mask], vals[G.diag_mask])
        Tk = P + KELVIN_OFFSET
        for t in self.rad:
            R = R + mm(t["B"], t["es"] * (Tk ** 4 - t["Ta"] ** 4))
            diag = diag + t["d"][:, None] * (4.0 * t["es"]) * Tk ** 3
        if norm != "jacobi":
            c = self._preconditioned(R[self.mask])  # [n_active, w]
            self.last_residual_sq = c.detach().T
            return c.sum() / w
        R = R / diag.abs().clamp_min(1e-30)
        r2 = R[self.mask] ** 2  # [n_active, w]
        self.last_residual_sq = r2.detach().T
        return r2.mean()


# --------------------------------------------------------------------------------------
# Thermal graph cache
# --------------------------------------------------------------------------------------
class ThermalGraphCache:
    """Static graph on the GPU; only T, k(T) and the edge temperature difference change.

    Node features: [one-hot(4), T, k(T) or material, ...static...];
    edge features: [rel. position, distance, T_receiver - T_sender].
    """

    T_COL, K_COL = 4, 5
    SOURCE_COLS = slice(-2, None)  # source pattern and source strength

    def __init__(self, trainer, problem_idx):
        problem = trainer.problems[problem_idx]
        gc = trainer.all_graph_creators[problem_idx]
        # with a reference strength both source features are linear in the source
        self.linear_source = gc.source_ref is not None
        dev = trainer.device
        self.problem = problem
        self.dev = dev
        T0 = np.asarray(problem.initial_condition, dtype=np.float64)
        data, aux = trainer._build_graph_reference(problem_idx, T0, 0.0)
        sub, nm, _ = trainer._create_subgraph(gc, data, aux, problem_idx)

        self.x0 = sub.x.to(dev)
        self.e0 = sub.edge_attr.to(dev)
        self.edge_index = sub.edge_index.to(dev)
        self.global_attr = None if sub.global_attr is None else sub.global_attr.to(dev)
        self.num_nodes = int(sub.num_nodes)
        self.f2o = nm["free_to_original"].to(dev)
        self.snd_full = self.f2o[self.edge_index[0]]
        self.rcv_full = self.f2o[self.edge_index[1]]
        self.aux = aux
        self.node_mapping = dict(nm)
        self.node_mapping["free_to_original"] = self.f2o
        self.n_nodes = int(problem.n_nodes)

        k_table = getattr(problem, "k_table", None)
        self.k_args = self.k_vals = None
        if k_table is not None:
            self.k_args = torch.tensor(k_table.args, dtype=torch.float64, device=dev)
            self.k_vals = torch.tensor(k_table.values, dtype=torch.float64, device=dev)

        dv = getattr(problem, "dirichlet_values_array", None)
        self.dirichlet_mask = aux["dirichlet_mask"].to(dev)
        self.dirichlet_vals = (
            None if dv is None else torch.as_tensor(np.asarray(dv), dtype=torch.float32, device=dev)
        )
        wp = getattr(problem, "wp_node_mask", None)
        self.outside_wp = None if wp is None else ~torch.as_tensor(wp, dtype=torch.bool, device=dev)
        self.T_init = torch.as_tensor(T0, dtype=torch.float32, device=dev)

    def as_state(self, T) -> torch.Tensor:
        if torch.is_tensor(T):
            return T.to(device=self.dev, dtype=torch.float32)
        return torch.as_tensor(np.asarray(T), dtype=torch.float32, device=self.dev)

    def graph(self, T_full: torch.Tensor, source_scale: float = 1.0) -> Data:
        """Graph for the full-node temperature ``T_full`` (float32, on the device), with
        the source multiplied by ``source_scale``."""
        x = self.x0.clone()
        if source_scale != 1.0:
            if not self.linear_source:
                raise ValueError("source scaling needs config['source_feature'] = 'linear'")
            x[:, self.SOURCE_COLS] *= source_scale
        x[:, self.T_COL] = T_full[self.f2o]
        if self.k_args is not None:
            x[:, self.K_COL] = interp_clamped(
                T_full[self.f2o].double(), self.k_args, self.k_vals).float()
        e = self.e0.clone()
        e[:, -1] = T_full[self.rcv_full] - T_full[self.snd_full]
        return Data(x=x, edge_index=self.edge_index, edge_attr=e,
                    global_attr=self.global_attr, num_nodes=self.num_nodes)

    def full_state(self, pred_free: torch.Tensor, reset_outside_wp: bool) -> torch.Tensor:
        """Scatter free-node values ([n_free] or [n_free, m]) to full nodes + Dirichlet.

        ``reset_outside_wp`` reproduces train_step (non-workpiece nodes = initial
        condition); rollout leaves them at zero, as the reference rollout does.
        """
        vec = pred_free.dim() == 1
        p = pred_free[:, None] if vec else pred_free
        s = torch.zeros(self.n_nodes, p.shape[1], dtype=torch.float32, device=self.dev)
        s[self.f2o] = p.float()
        if self.dirichlet_vals is not None:
            s[self.dirichlet_mask] = self.dirichlet_vals[self.dirichlet_mask][:, None]
        if reset_outside_wp and self.outside_wp is not None:
            s[self.outside_wp] = self.T_init[self.outside_wp][:, None]
        return s[:, 0] if vec else s


# --------------------------------------------------------------------------------------
# Preconditioned EM loss
# --------------------------------------------------------------------------------------
class _SpdSolve(torch.autograd.Function):
    """z = A^-1 r with a (CPU) sparse factorisation of a symmetric A; differentiable in r."""

    @staticmethod
    def forward(ctx, r, solver):
        ctx.solver = solver
        z = solver(r.detach().cpu().numpy())
        return torch.from_numpy(np.ascontiguousarray(z)).to(r)

    @staticmethod
    def backward(ctx, g):
        z = ctx.solver(g.detach().cpu().numpy())
        return torch.from_numpy(np.ascontiguousarray(z)).to(g), None


class _LinOp(torch.autograd.Function):
    """z = P r with P applied on the CPU by ``fwd``; the backward applies P^T by ``bwd``."""

    @staticmethod
    def forward(ctx, r, fwd, bwd):
        ctx.bwd = bwd
        z = fwd(r.detach().cpu().numpy())
        return torch.from_numpy(np.ascontiguousarray(z)).to(r)

    @staticmethod
    def backward(ctx, g):
        z = ctx.bwd(g.detach().cpu().numpy())
        return torch.from_numpy(np.ascontiguousarray(z)).to(g), None, None


PRECOND_KINDS = ("exact", "jacobi", "ilu")


class EMPrecondLoss:
    """L = (r_re^T P r_re + r_im^T P r_im) / n_free,  P ~ (K_re + alpha s K_im)_ff^-1.

    r = K a - f is the same discrete residual as the paper's loss; only the norm differs.
    P depends on the operator alone (no labels) and turns the h^-4-conditioned
    ||r||^2_{M^-1} into an energy-like norm. s = sign of K_im's diagonal, so the
    preconditioner is SPD whatever sign convention K_im uses.

    kind      "exact"  (default) P = B^-1, B = (K_re + alpha s K_im)_ff: dense Cholesky inverse
                       on the GPU up to ``dense_limit`` free dofs, sparse LU on the CPU above.
              "jacobi" P = diag(B)^-1 (no factorisation at all).
              "ilu"    P = incomplete LU of B (scipy spilu, ``ilu_drop_tol``/``ilu_fill``),
                       applied on the CPU; not exactly symmetric, so the backward uses P^T.
    im_scale  alpha. 1 (default) is the operator of this problem. 0 drops the eddy-current
              term: P = K_re^-1 is then independent of frequency and conductivity, so one
              factorisation serves every (f, sigma) on a mesh. alpha != 1 is P built at
              alpha times this problem's omega*sigma.
    ``build_s`` records the time spent building P.
    """

    def __init__(self, fem, device, dense_limit: int = 12000, kind: str = "exact",
                 im_scale: float = 1.0, ilu_drop_tol: float = 1e-3, ilu_fill: float = 2.0):
        import time as _time

        t0 = _time.perf_counter()
        if kind not in PRECOND_KINDS:
            raise ValueError(f"precond kind must be one of {PRECOND_KINDS}, got {kind!r}")
        self.kind, self.im_scale = kind, float(im_scale)
        if isinstance(fem.bilinear_form, (tuple, list)):
            Kr, Ki = fem.bilinear_form
        else:  # magnetostatics: real operator, called with a_im = 0
            Kr = fem.bilinear_form
            Ki = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long, device=Kr.device),
                torch.zeros(0, dtype=torch.float64, device=Kr.device), tuple(Kr.shape))
        self.dev = device
        self.free = fem._free_dofs_mask().to(device)
        free_np = self.free.cpu().numpy()
        Kr_s, Ki_s = _to_scipy(Kr), _to_scipy(Ki)
        s = 1.0 if Ki_s.diagonal()[free_np].sum() >= 0 else -1.0
        A = (Kr_s + self.im_scale * s * Ki_s)[free_np][:, free_np].tocsc()
        self.n_free = int(free_np.sum())
        self.Kr = Kr.coalesce().to(device)
        self.Ki = Ki.coalesce().to(device)
        self.f = fem.linear_form.to(device=device, dtype=torch.float64)
        self.P = self.d = self.solver = None
        if kind == "jacobi":
            self.d = torch.tensor(1.0 / A.diagonal(), dtype=torch.float64, device=device)
        elif kind == "ilu":
            ilu = spla.spilu(A, drop_tol=float(ilu_drop_tol), fill_factor=float(ilu_fill))
            cols = lambda b, trans: np.column_stack(
                [ilu.solve(b[:, j], trans) for j in range(b.shape[1])])
            self._ilu_fwd = lambda b: cols(b, "N")
            self._ilu_bwd = lambda b: cols(b, "T")
            self.ilu_nnz = int(ilu.nnz)
        elif self.n_free <= dense_limit:
            Ad = torch.tensor(A.toarray(), dtype=torch.float64, device=device)
            self.P = torch.cholesky_inverse(torch.linalg.cholesky(Ad))
        else:
            self.solver = spla.factorized(A)
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        self.build_s = _time.perf_counter() - t0

    def _apply_P(self, R):
        if self.d is not None:
            return R * self.d[:, None]
        if self.kind == "ilu":
            return _LinOp.apply(R, self._ilu_fwd, self._ilu_bwd)
        if self.P is not None:
            return self.P @ R
        return _SpdSolve.apply(R, lambda b: np.column_stack(
            [self.solver(b[:, j]) for j in range(b.shape[1])]))

    def __call__(self, a_re: torch.Tensor, a_im: torch.Tensor) -> torch.Tensor:
        a_re = a_re.to(torch.float64); a_im = a_im.to(torch.float64)
        AA = torch.stack([a_re, a_im], dim=1)  # [n, 2]
        KrA = torch.sparse.mm(self.Kr, AA)
        KiA = torch.sparse.mm(self.Ki, AA)
        r_re = KrA[:, 0] - KiA[:, 1] - self.f
        r_im = KrA[:, 1] + KiA[:, 0]
        R = torch.stack([r_re[self.free], r_im[self.free]], dim=1)  # [n_free, 2]
        return (R * self._apply_P(R)).sum() / self.n_free
