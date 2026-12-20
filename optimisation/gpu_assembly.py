"""GPU, differentiable assembly of the axisymmetric diffusion operator K(T) for k = k(T).

K_ij(T) = sum_e sum_q k(T_h(x_q)) * w_q * r_q * grad(phi_i)(x_q) . grad(phi_j)(x_q)

Precomputed once (numpy): for every (element, quadrature point, i, j) contribution the
geometric coefficient C, the quadrature-point index q and the global (row, col).
At run time:   T_q = Phi T   (interpolation, gather)
               k_q = table(T_q)  (torch piecewise-linear, differentiable)
               (K T)_i = sum C * k_q * T_col     (one gather + one index_add)
Only P1 triangles and bilinear quads (what Netgen produces here) are handled.
"""
import numpy as np
import torch
import ngsolve as ng

# NGSolve integrates P1 trig stiffness (integrand r*grad.grad, order 1) with the 1-point centroid rule;
# quads with 2x2 Gauss. Verified to match NGSolve's K(T) to 4e-15.
_TRI_QP = np.array([[1/3, 1/3]])
_TRI_W = np.array([0.5])
_g = 1 / np.sqrt(3)
_QUAD_QP = np.array([[(1-_g)/2, (1-_g)/2], [(1+_g)/2, (1-_g)/2], [(1+_g)/2, (1+_g)/2], [(1-_g)/2, (1+_g)/2]])
_QUAD_W = np.full(4, 0.25)


def _tri(xy, xi, eta):
    N = np.array([1 - xi - eta, xi, eta])
    dN = np.array([[-1, -1], [1, 0], [0, 1]], float)
    return N, dN


def _quad(xy, xi, eta):
    N = np.array([(1-xi)*(1-eta), xi*(1-eta), xi*eta, (1-xi)*eta])
    dN = np.array([[-(1-eta), -(1-xi)], [(1-eta), -xi], [eta, xi], [-eta, (1-xi)]])
    return N, dN


class GPUStiffness:
    def __init__(self, mesh: ng.Mesh, region: str | None, k_args, k_vals, device='cuda',
                 axisymmetric=True, dtype=torch.float64, tri_order=None, quad_order=None):
        rules = {}
        if tri_order is not None:
            ir = ng.IntegrationRule(ng.TRIG, tri_order)
            rules[3] = (np.array([p[:2] for p in ir.points]), np.array(ir.weights))
        if quad_order is not None:
            ir = ng.IntegrationRule(ng.QUAD, quad_order)
            rules[4] = (np.array([p[:2] for p in ir.points]), np.array(ir.weights))
        pts = np.array([v.point for v in mesh.vertices])
        rows, cols, coef, qidx = [], [], [], []
        phi_q, phi_n, phi_w = [], [], []          # interpolation T_q = sum phi * T_n
        q = 0
        for el in mesh.Elements(ng.VOL):
            if region is not None and el.mat != region:
                continue
            vs = [v.nr for v in el.vertices]
            xy = pts[vs]
            if len(vs) == 3:
                QP, W = rules.get(3, (_TRI_QP, _TRI_W)); shp = _tri
            elif len(vs) == 4:
                QP, W = rules.get(4, (_QUAD_QP, _QUAD_W)); shp = _quad
            else:
                raise NotImplementedError(len(vs))
            for (xi, eta), w in zip(QP, W):
                N, dN = shp(xy, xi, eta)
                J = dN.T @ xy                       # 2x2
                detJ = np.linalg.det(J)
                G = dN @ np.linalg.inv(J).T          # grads in physical coords [n,2]
                x = N @ xy
                r = x[0] if axisymmetric else 1.0
                Ke = (G @ G.T) * (w * abs(detJ) * r)
                for a_ in range(len(vs)):
                    for b_ in range(len(vs)):
                        rows.append(vs[a_]); cols.append(vs[b_]); coef.append(Ke[a_, b_]); qidx.append(q)
                    phi_q.append(q); phi_n.append(vs[a_]); phi_w.append(N[a_])
                q += 1
        t = lambda a, dt=torch.long: torch.tensor(np.asarray(a), dtype=dt, device=device)
        self.rows, self.cols, self.coef, self.qidx = t(rows), t(cols), t(coef, dtype), t(qidx)
        self.phi_q, self.phi_n, self.phi_w = t(phi_q), t(phi_n), t(phi_w, dtype)
        self.n_qp, self.n = q, len(pts)
        self.k_args = t(k_args, dtype); self.k_vals = t(k_vals, dtype)
        self.diag_mask = self.rows == self.cols

    def k_of_T(self, T):
        """Clamped piecewise-linear table, differentiable in T (np.interp semantics)."""
        xa, ya = self.k_args, self.k_vals
        Tc = T.clamp(xa[0], xa[-1])
        i = torch.searchsorted(xa, Tc.detach().contiguous(), right=True).clamp(1, len(xa) - 1)
        x0, x1, y0, y1 = xa[i - 1], xa[i], ya[i - 1], ya[i]
        return y0 + (y1 - y0) * (Tc - x0) / (x1 - x0)

    def kq(self, T_coef):
        Tq = torch.zeros(self.n_qp, dtype=T_coef.dtype, device=T_coef.device).index_add_(
            0, self.phi_q, self.phi_w * T_coef[self.phi_n])
        return self.k_of_T(Tq)

    def apply(self, T_coef, T_vec):
        """(K(T_coef) @ T_vec, diag K(T_coef)); T_vec may be [n] or [n, m]."""
        vals = self.coef * self.kq(T_coef)[self.qidx]
        if T_vec.dim() == 1:
            y = torch.zeros(self.n, dtype=vals.dtype, device=vals.device).index_add_(
                0, self.rows, vals * T_vec[self.cols])
        else:
            y = torch.zeros(self.n, T_vec.shape[1], dtype=vals.dtype, device=vals.device).index_add_(
                0, self.rows, vals[:, None] * T_vec[self.cols])
        d = torch.zeros(self.n, dtype=vals.dtype, device=vals.device).index_add_(
            0, self.rows[self.diag_mask], vals[self.diag_mask])
        return y, d
