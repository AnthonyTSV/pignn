"""Batched, fully-GPU, differentiable thermal residual (drop-in for compute_physics_informed_loss).

R_k = (M/dt)(T_k - T_{k-1}) + K(T_k) T_k + K_rob T_k - f + r_rad(T_k),
scaled by diag(M/dt + K(T_k) + K_rob) + radiation Jacobian diag, squared, mean over
active nodes and bundle steps. Identical value to the reference; gradient now includes
dK/dT (the reference detaches K(T)).
"""
import numpy as np, torch
from gpu_assembly import GPUStiffness


class FastThermalResidual:
    def __init__(self, fem, problem, device='cuda'):
        self.dev = device
        dt = problem.time_config.dt
        self.dt = dt
        self.G = GPUStiffness(problem.mesh, getattr(problem, 'material_region', None),
                              problem.k_table.args, problem.k_table.values, device=device)
        # constant Robin part = NGSolve K(T) (diffusion+Robin) - GPU diffusion at the same T
        T0 = np.asarray(problem.initial_condition, float)
        K_full = fem._assemble_stiffness_at_temperature(T0).coalesce()
        Kd = self._dense_from(self.G, T0)
        K_rob = (K_full.to_dense() - Kd).to_sparse().coalesce()
        self.K_rob = K_rob.to(device)
        self.K_rob_diag = torch.diagonal(K_rob.to_dense()).to(device)
        M = fem.mass_matrix_mat.coalesce()
        self.M = M.to(device)
        self.M_diag = torch.diagonal(M.to_dense()).to(device)
        self.f = fem.neumann_vec.to(device)
        self.rad = [dict(B=t['matrix'].to(device), d=t['diag'].to(device), es=t['eps_sigma'],
                         Ta=t['ambient_kelvin']) for t in fem.radiation_boundary_terms]
        free = fem._free_dofs_mask
        wp = getattr(problem, 'wp_node_mask', None)
        mask = free & torch.as_tensor(wp, dtype=torch.bool) if wp is not None else free
        self.mask = mask.to(device)
        self.free = free.to(device)
        bnd = fem._create_boundary_dofs_vector(problem, torch.device('cpu'), torch.float64)
        self.bnd = bnd.to(device)

    @staticmethod
    def _dense_from(G, T):
        n = G.n
        Tt = torch.tensor(T, dtype=torch.float64, device=G.coef.device)
        vals = G.coef * G.kq(Tt)[G.qidx]
        K = torch.zeros(n, n, dtype=torch.float64, device=G.coef.device)
        K.index_put_((G.rows, G.cols), vals, accumulate=True)
        return K.cpu()

    def loss(self, pred_free, T_current_full, free_to_original, n_nodes):
        """pred_free: [n_free, w] (graph), T_current_full: [n] tensor."""
        w = pred_free.shape[1]
        P = torch.zeros(n_nodes, w, dtype=torch.float64, device=self.dev)
        P[free_to_original] = pred_free.double()
        nf = ~self.free
        P[nf] = self.bnd[nf, None]
        prev = torch.cat([T_current_full.double()[:, None], P[:, :-1]], 1)
        prev[nf] = self.bnd[nf, None]
        G = self.G
        # K(T_k) T_k for every bundle step at once
        Tq = torch.zeros(G.n_qp, w, dtype=torch.float64, device=self.dev).index_add_(
            0, G.phi_q, G.phi_w[:, None] * P[G.phi_n])
        kq = G.k_of_T(Tq)                                    # [n_qp, w]
        vals = G.coef[:, None] * kq[G.qidx]                  # [contrib, w]
        KT = torch.zeros(n_nodes, w, dtype=torch.float64, device=self.dev).index_add_(
            0, G.rows, vals * P[G.cols])
        Kdiag = torch.zeros(n_nodes, w, dtype=torch.float64, device=self.dev).index_add_(
            0, G.rows[G.diag_mask], vals[G.diag_mask])
        R = torch.sparse.mm(self.M, P - prev) / self.dt + KT + torch.sparse.mm(self.K_rob, P) - self.f[:, None]
        diag = self.M_diag[:, None] / self.dt + Kdiag + self.K_rob_diag[:, None]
        Tk = P + 273.15
        for t in self.rad:
            R = R + torch.sparse.mm(t['B'], t['es'] * (Tk ** 4 - t['Ta'] ** 4))
            diag = diag + t['d'][:, None] * 4 * t['es'] * Tk ** 3
        R = R / diag.abs().clamp_min(1e-30)
        return (R[self.mask] ** 2).mean()
