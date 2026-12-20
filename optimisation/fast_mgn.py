"""Exact, weight-compatible fast inference for the trained MeshGraphNet.

Tricks (no retraining, identical math up to float rounding):
 1. Split the first edge Linear on concat[xs,xr,xe,g] into per-node projections
    (N x 128) that are gathered to edges, so only xe goes through an E-level matmul.
 2. Static graph: edge_index / batch / CSR order prepared once.
 3. Optional CUDA-graph capture to remove Python + launch overhead.
"""
import torch, torch.nn as nn, torch.nn.functional as F


def _mlp(seq, x):
    l1, _, l2, ln = seq
    return ln(l2(F.relu(l1(x))))


class FastLayer(nn.Module):
    def __init__(self, layer, H):
        super().__init__()
        W = layer.edge_mlp[0].weight.detach(); b = layer.edge_mlp[0].bias.detach()
        self.Ws, self.Wr, self.We, self.Wg = (W[:, i*H:(i+1)*H].contiguous() for i in range(4))
        # fuse sender/receiver projections into one N x 2H matmul
        self.Wsr = torch.cat([self.Ws, self.Wr], 0)       # [2H, H]
        self.b1 = b
        self.e2 = layer.edge_mlp[2]; self.eln = layer.edge_mlp[3]
        Wn = layer.node_mlp[0].weight.detach(); bn = layer.node_mlp[0].bias.detach()
        self.Wnx, self.Wna, self.Wng = (Wn[:, i*H:(i+1)*H].contiguous() for i in range(3))
        self.bn = bn
        self.n2 = layer.node_mlp[2]; self.nln = layer.node_mlp[3]
        self.glob = layer.global_mlp
        self.H = H

    def forward(self, x, e, g, snd, rcv, N):
        H = self.H
        sr = x @ self.Wsr.T                                  # [N, 2H]
        h = sr[snd, :H] + sr[rcv, H:] + e @ self.We.T + (g @ self.Wg.T + self.b1)
        e = e + self.eln(self.e2(F.relu(h)))
        agg = torch.zeros(N, H, device=x.device, dtype=e.dtype).index_add_(0, rcv, e)
        hn = x @ self.Wnx.T + agg @ self.Wna.T + (g @ self.Wng.T + self.bn)
        x = x + self.nln(self.n2(F.relu(hn)))
        gi = torch.cat([x.mean(0, keepdim=True), e.mean(0, keepdim=True), g], -1)
        g = g + _mlp(self.glob, gi)
        return x, e, g


class FastMGN(nn.Module):
    """Single-graph (B=1) fast path for a trained MeshGraphNet."""
    def __init__(self, model):
        super().__init__()
        self.m = model
        H = model.hidden_dim
        self.layers = nn.ModuleList([FastLayer(l, H) for l in model.gnn_layers])

    def forward(self, x_in, e_in, snd, rcv, g_in=None):
        m = self.m
        x = _mlp(m.node_encoder, x_in); e = _mlp(m.edge_encoder, e_in)
        if m.has_global_in:
            g = _mlp(m.global_encoder, g_in.view(1, -1))
        else:
            g = x.new_zeros(1, m.hidden_dim)
        N = x.shape[0]
        for L in self.layers:
            x, e, g = L(x, e, g, snd, rcv, N)
        if m.use_cnn:
            out = m.output_head(x.unsqueeze(1)).squeeze(1)
            return x_in[:, 4:5] + out
        return m.output_head(x)


class GraphRunner:
    """Static graph on GPU + optional CUDA graph capture."""
    def __init__(self, fast, x, e, edge_index, g=None, cuda_graph=True, dtype=None):
        self.fast = fast
        self.x = x.clone(); self.e = e.clone()
        self.snd = edge_index[0].contiguous(); self.rcv = edge_index[1].contiguous()
        self.g = None if g is None else g.clone()
        self.graph = None
        self.dtype = dtype
        if cuda_graph:
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3): self._run()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self.out = self._run()

    def _run(self):
        if self.dtype is not None:
            with torch.autocast('cuda', dtype=self.dtype):
                return self.fast(self.x, self.e, self.snd, self.rcv, self.g).float()
        return self.fast(self.x, self.e, self.snd, self.rcv, self.g)

    @torch.no_grad()
    def __call__(self):
        if self.graph is None:
            return self._run()
        self.graph.replay()
        return self.out
