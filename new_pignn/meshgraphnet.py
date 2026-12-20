"""
Data-driven MeshGraphNet implementation for learning PDE solutions.

This module implements a standard data-driven MeshGraphNet that learns from ground truth
FEM data, as described in the MeshGraphNets paper. It includes:
- Message passing layers with proper normalization
- Data normalization utilities
- A simplified architecture compatible with the graph structures from GraphCreator
"""

import torch
import torch.nn as nn
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.data import Data
from torch_scatter import scatter
from typing import List, Tuple, Optional
import numpy as np


def mlp_2layer(in_dim: int, out_dim: int) -> nn.Sequential:
    """2-layer MLP with ReLU and LayerNorm(out_dim) as in the paper."""
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
        nn.LayerNorm(out_dim),
    )


class MeshGraphNetLayer(MessagePassing):
    """
    Message passing layer for data-driven MeshGraphNet.
    Simplified version that works with standard graph structures from GraphCreator.
    """

    def __init__(self, hidden_dim: int, aggr: str = "sum", split_first_linear: bool = True):
        super(MeshGraphNetLayer, self).__init__()
        self.aggr = aggr  # sum, mean, max
        # Evaluate the first edge/node Linear in split form (exact, ~3x cheaper).
        # Not a parameter, so it does not change the state_dict.
        self.split_first_linear = split_first_linear

        # Edge MLP: [x_sender, x_receiver, x_edge, g] -> delta_edge (128)
        self.edge_mlp = mlp_2layer(in_dim=hidden_dim * 4, out_dim=hidden_dim)

        # Node MLP: [x_node, aggr_msgs, g] -> delta_node (128)
        self.node_mlp = mlp_2layer(in_dim=hidden_dim * 3, out_dim=hidden_dim)

        # Global MLP: [mean_nodes, mean_edges, g] -> delta_global (128)
        self.global_mlp = mlp_2layer(in_dim=hidden_dim * 3, out_dim=hidden_dim)

    def forward(
        self,
        x_v: torch.Tensor,  # [N, 128]
        x_e: torch.Tensor,  # [E, 128]
        g: torch.Tensor,  # [B, 128]
        edge_index: torch.Tensor,  # [2, E]
        batch: Optional[torch.Tensor],  # [N]
    ):
        if getattr(self, "split_first_linear", True):
            return self._forward_split(x_v, x_e, g, edge_index, batch)
        return self._forward_concat(x_v, x_e, g, edge_index, batch)

    def _forward_concat(self, x_v, x_e, g, edge_index, batch):
        """Original formulation: the edge MLP sees concat[x_s, x_r, x_e, g] per edge."""
        # ---- Edge update ----
        senders, receivers = edge_index[0], edge_index[1]
        # Use receiver's graph id to index the corresponding global
        if batch is None:
            # Single-graph fallback
            edge_batch = x_v.new_zeros((x_e.size(0),), dtype=torch.long)
            node_batch = x_v.new_zeros((x_v.size(0),), dtype=torch.long)
        else:
            node_batch = batch
            edge_batch = node_batch[receivers]  # edges belong to the receiver's graph

        xs = x_v[senders]  # [E, 128]
        xr = x_v[receivers]  # [E, 128]
        g_e = g[edge_batch]  # [E, 128]

        edge_input = torch.cat([xs, xr, x_e, g_e], dim=-1)  # [E, 512]
        delta_e = self.edge_mlp(edge_input)  # [E, 128]
        x_e = x_e + delta_e  # residual

        # ---- Node aggregation (messages = updated edges) ----
        # Keep local aggregation as a sum so message strength is not diluted.
        msgs = x_e  # [E, 128]
        aggr_msgs = scatter(
            msgs, receivers, dim=0, dim_size=x_v.size(0), reduce=self.aggr
        )  # [N, 128]
        g_v = g[node_batch]  # [N, 128]

        node_input = torch.cat([x_v, aggr_msgs, g_v], dim=-1)  # [N, 384]
        delta_v = self.node_mlp(node_input)  # [N, 128]
        x_v = x_v + delta_v  # residual

        # ---- Global update ----
        # Use means instead of sums so latent scale does not drift with mesh size.
        B = g.size(0)
        mean_nodes = scatter(x_v, node_batch, dim=0, dim_size=B, reduce="mean")  # [B,128]
        mean_edges = scatter(x_e, edge_batch, dim=0, dim_size=B, reduce="mean")  # [B,128]

        g_input = torch.cat([mean_nodes, mean_edges, g], dim=-1)  # [B, 384]
        delta_g = self.global_mlp(g_input)  # [B, 128]
        g = g + delta_g  # residual

        return x_v, x_e, g

    def _forward_split(self, x_v, x_e, g, edge_index, batch):
        """Same function as ``_forward_concat``, evaluated in a cheaper order.

        The first Linear of the edge MLP acts on concat[x_s, x_r, x_e, g]. Splitting its
        weight W = [W_s | W_r | W_e | W_g] gives
            W concat[x_s, x_r, x_e, g] = (x W_s^T)[s] + (x W_r^T)[r] + x_e W_e^T + g W_g^T,
        so the sender/receiver/global projections are computed once per node (or graph)
        and gathered, instead of building and multiplying an [E, 4H] tensor. The node MLP
        is split the same way. The parameters are the same tensors, so checkpoints, the
        optimiser state and gradients are unchanged; outputs agree to float rounding.
        """
        H = x_v.size(1)
        senders, receivers = edge_index[0], edge_index[1]

        lin_e = self.edge_mlp[0]
        W = lin_e.weight
        # sr[:, :H] = x W_s^T and sr[:, H:] = x W_r^T, in one [N, 2H] matmul
        sr = x_v @ torch.cat([W[:, :H], W[:, H : 2 * H]], dim=0).T
        g_term = g @ W[:, 3 * H :].T + lin_e.bias  # [B, H]

        lin_n = self.node_mlp[0]
        Wn = lin_n.weight
        gn_term = g @ Wn[:, 2 * H :].T + lin_n.bias  # [B, H]

        if batch is None:
            g_e = g_term  # broadcasts over edges
            g_v = gn_term
        else:
            edge_batch = batch[receivers]
            g_e = g_term[edge_batch]
            g_v = gn_term[batch]

        h = sr[senders, :H] + sr[receivers, H:] + x_e @ W[:, 2 * H : 3 * H].T + g_e
        x_e = x_e + self.edge_mlp[3](self.edge_mlp[2](self.edge_mlp[1](h)))

        aggr_msgs = scatter(
            x_e, receivers, dim=0, dim_size=x_v.size(0), reduce=self.aggr
        )
        hn = x_v @ Wn[:, :H].T + aggr_msgs @ Wn[:, H : 2 * H].T + g_v
        x_v = x_v + self.node_mlp[3](self.node_mlp[2](self.node_mlp[1](hn)))

        if batch is None:
            mean_nodes = x_v.mean(dim=0, keepdim=True)
            mean_edges = x_e.mean(dim=0, keepdim=True)
        else:
            B = g.size(0)
            mean_nodes = scatter(x_v, batch, dim=0, dim_size=B, reduce="mean")
            mean_edges = scatter(x_e, edge_batch, dim=0, dim_size=B, reduce="mean")

        g_input = torch.cat([mean_nodes, mean_edges, g], dim=-1)
        g = g + self.global_mlp(g_input)

        return x_v, x_e, g


class MeshGraphNet(nn.Module):
    """
    Data-driven MeshGraphNet for learning PDE solutions from ground truth data.

    This is a simplified implementation that works with the graph structures created
    by GraphCreator and trains with MSE loss against FEM ground truth.
    """

    def __init__(
        self,
        input_dim_node: int,
        input_dim_edge: int,
        hidden_dim: int = 128,
        output_dim: int = 1,
        input_dim_global: int = 0,
        num_layers: int = 12,
        complex_em: bool = False,
        mixed_em: bool = False,
    ):
        super(MeshGraphNet, self).__init__()

        self.time_window = output_dim

        self.input_dim_node = input_dim_node
        self.input_dim_edge = input_dim_edge
        self.hidden_dim = hidden_dim  # latent dimension
        self.output_dim = output_dim  # predict multiple time steps

        # Number of message passing layers
        self.num_layers = num_layers

        self.node_encoder = mlp_2layer(input_dim_node, hidden_dim)
        self.edge_encoder = mlp_2layer(input_dim_edge, hidden_dim)
        self.has_global_in = input_dim_global > 0
        self.global_encoder = (
            mlp_2layer(input_dim_global, hidden_dim) if self.has_global_in else None
        )

        # Message passing layers
        self.gnn_layers = nn.ModuleList(
            [MeshGraphNetLayer(hidden_dim) for _ in range(self.num_layers)]
        )
        self.complex_em = complex_em
        self.mixed_em = mixed_em
        self._build_output_head()
        # torch.compile'd forward_tensors (see enable_compile); kept out of the module tree
        object.__setattr__(self, "_compiled_forward", None)

    def _build_output_head(self):
        """
        For time_window=20, match the paper exactly:
          Conv1d(1->8, k=15, s=4) -> ReLU -> Conv1d(8->1, k=10, s=1) to get length 20.
        For 5 or 10, reuse (k1=15, s1=4), compute k2 = L1 - T + 1 with L1 = floor((128-k1)/s1)+1 = 29.
        Otherwise, fall back to a linear projection.
        """
        T = self.time_window
        if T == 1:
            self.use_cnn = False
            self.output_head = nn.Linear(self.hidden_dim, 1)
            return

        if T == 20:
            self.use_cnn = True
            self.output_head = nn.Sequential(
                nn.Conv1d(1, 8, kernel_size=15, stride=4),
                nn.ReLU(),
                nn.Conv1d(8, 1, kernel_size=10, stride=1),
            )
            return

        if T in (5, 10):
            # L1 = 29 with k1=15, s1=4; choose k2 to hit the exact length
            k1, s1 = 15, 4
            L1 = (128 - k1) // s1 + 1  # 29
            k2 = L1 - T + 1  # 25 for T=5; 20 for T=10
            self.use_cnn = True
            self.output_head = nn.Sequential(
                nn.Conv1d(1, 8, kernel_size=k1, stride=s1),
                nn.ReLU(),
                nn.Conv1d(8, 1, kernel_size=k2, stride=1),
            )
            return

        # fallback: simple linear projection 128 -> T
        self.use_cnn = False
        self.output_head = nn.Linear(self.hidden_dim, T)
        self._init_thermal_output_head()

        if self.complex_em:
            # For complex EM, we predict only A
            self.output_dim = 2  # [A_real, A_imag]
            self.output_head = nn.Linear(self.hidden_dim, self.output_dim)
            # self.decoder_A = nn.Sequential(
            #     nn.Linear(self.hidden_dim, self.hidden_dim),
            #     nn.ReLU(),
            #     nn.Linear(self.hidden_dim, 2),
            # )
            # # Learnable output scale initialized to expected solution magnitude (A ~ 1.0)
            # self.output_scale_A = nn.Parameter(torch.tensor([1.0, 1.0]))

        if self.mixed_em:
            self.decoder_A = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 2),
            )
            self.decoder_phi = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 2),
            )
            self.output_dim = 4  # [A_real, A_imag, phi_real, phi_imag]

            # Learnable output scales - initialized to expected solution magnitude
            # This helps with gradient flow when starting from near-zero outputs
            # Default: A ~ 1.0, phi ~ 0.4
            self.output_scale_A = nn.Parameter(torch.tensor([1.0, 1.0]))
            self.output_scale_phi = nn.Parameter(torch.tensor([0.4, 0.4]))

            # Initialize decoder biases to small non-zero values for symmetry breaking
            # This ensures gradients flow from the start
            self._init_complex_decoders()

    def _init_thermal_output_head(self):
        if self.complex_em or self.mixed_em:
            return

        if not self.use_cnn: # thermal
            return

        final = self.output_head[-1] if isinstance(self.output_head, nn.Sequential) else self.output_head
        nn.init.normal_(final.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(final.bias)

    def _init_complex_decoders(self):
        """
        Initialize decoders for complex EM to ensure proper gradient flow.

        The key insight: At zero output, the A equation has zero residual (no source term),
        so gradients for A_real are zero. We initialize with small non-zero biases
        to break this symmetry and allow learning from the start.
        """
        # Get the final linear layers
        final_A = self.decoder_A[-1]
        final_phi = self.decoder_phi[-1]

        # Initialize biases to small random values (not zero)
        # This breaks symmetry and provides gradients for all components
        with torch.no_grad():
            # Small random initialization centered at 0.1 for real parts, 0 for imag
            final_A.bias.data = torch.tensor([0.1, 0.05])
            final_phi.bias.data = torch.tensor([0.05, 0.02])

            # Slightly increase weight magnitude for better gradient flow
            final_A.weight.data *= 2.0
            final_phi.weight.data *= 2.0

    def forward(self, data: Data, coil_mask=None) -> torch.Tensor:
        """
        Args:
            data.x:          [N, input_dim_node]
            data.edge_attr:  [E, input_dim_edge]
            data.edge_index: [2, E]
            data.batch:      [N] (optional)
            data.u or data.global_attr/globals/g: [B, input_dim_global] (optional)
        Returns:
            [N, time_window] predictions for each node
        """
        batch = getattr(data, "batch", None)
        if batch is None:
            B = 1
        else:
            num_graphs = getattr(data, "num_graphs", None)
            B = int(num_graphs) if num_graphs is not None else int(batch.max().item()) + 1

        g_in = None
        if self.has_global_in:
            g_in = getattr(data, "global_attr", None)
            if g_in is None:
                # If not provided, use zeros to preserve interface
                g_in = data.x.new_zeros((B, self.global_encoder[0].in_features))
            # Ensure g_in is 2D [B, input_dim_global]
            if g_in.dim() == 1:
                g_in = g_in.unsqueeze(0)

        fn = getattr(self, "_compiled_forward", None) or self.forward_tensors
        return fn(data.x, data.edge_attr, data.edge_index, g_in, batch, B)

    def enable_compile(self, **compile_kwargs):
        """Run ``forward_tensors`` through torch.compile (opt-in; first call compiles).

        ``dynamic=True`` by default so one compiled graph serves meshes of any size.
        """
        compile_kwargs.setdefault("dynamic", True)
        object.__setattr__(
            self, "_compiled_forward", torch.compile(self.forward_tensors, **compile_kwargs)
        )
        return self

    def forward_tensors(
        self,
        x_in: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_index: torch.Tensor,
        g_in: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        B: int = 1,
    ) -> torch.Tensor:
        """Tensor-only forward pass (what ``forward(data)`` calls); compile-friendly."""
        x: torch.Tensor = self.node_encoder(x_in)  # [N, 128]
        e: torch.Tensor = self.edge_encoder(edge_attr)  # [E, 128]

        if self.has_global_in:
            g = self.global_encoder(g_in)  # [B, 128]
        else:
            g = x.new_zeros((B, self.hidden_dim))

        # Processor stack
        for layer in self.gnn_layers:
            x, e, g = layer(x, e, g, edge_index, batch)

        # Temporal bundling / decoding
        if self.use_cnn:
            out = self.output_head(x.unsqueeze(1)).squeeze(1)  # [N, T]
            T_current = x_in[:, 4:5]
            out = T_current + out # Predicting deltas from current T to help with learning
        else:
            if self.complex_em:
                out = self.output_head(x)  # [N, 2] -> (A_real, A_imag)
            if self.mixed_em:
                out = self.output_head(x)  # [N, T]
                A_out = self.decoder_A(x)  # [N, 2] -> (A_real, A_imag)
                phi_out = self.decoder_phi(x)  # [N, 2] -> (phi_real, phi_imag)

                # Apply learnable output scaling for proper magnitude
                A_scaled = A_out  # * self.output_scale_A
                phi_scaled = phi_out  # * self.output_scale_phi

                out = torch.zeros(
                    (x.size(0), self.output_dim), device=x.device, dtype=x.dtype
                )
                # Match trainer expectation: [A_real, A_imag, phi_real, phi_imag]
                out[:, 0] = A_scaled[:, 0]
                out[:, 1] = A_scaled[:, 1]
                out[:, 2] = phi_scaled[:, 0]
                out[:, 3] = phi_scaled[:, 1]
            else:
                out = self.output_head(x)  # [N, T]

        return out

    def set_split_first_linear(self, enabled: bool = True):
        """Switch every processor layer between the split and the original concat form."""
        for layer in self.gnn_layers:
            layer.split_first_linear = bool(enabled)
        return self

    def __repr__(self):
        return f"MeshGraphNet(layers={self.num_layers}, hidden_dim={self.hidden_dim})"
