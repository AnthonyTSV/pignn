import numpy as np
import ngsolve as ng
from ngsolve.meshes import Make1DMesh
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing



def build_graph(N: int) -> Data:

    nodes = np.linspace(0, 1, N + 1) #coordinates of each mesh point

    is_bc = np.zeros(N + 1, dtype=np.float32)
    is_bc[0] = is_bc[-1] = 1.0 #Dirichlet boundary nodes

    x_feat = torch.tensor( np.stack([nodes,nodes,is_bc], axis = 1), dtype=torch.float) #node feature matrix, col 0:node position, col 1: f(x) = x, col 2: boundary flag

    src, dst = [],[] #source, destination

    for i in range(N + 1):
        if i > 0:
            src.append(i); dst.append(i-1) #add a directed edge pointing left

        if i < N:
            src.append(i); dst.append(i + 1) #add a dircted edge pointing right

    src = np.array(src); dst = np.array(dst)
    edge_index = torch.tensor([src,dst], dtype=torch.long) #stacks src and dst

    dx = nodes[dst] - nodes[src] #For each edge, computes the signed distance from source node to destination node
    edge_attr = torch.tensor(np.stack([dx, np.abs(dx)], axis=1),dtype=torch.float)  #edge feature matrix

    return Data(x=x_feat, edge_index=edge_index, edge_attr=edge_attr) #package everything in to PyG data object


def solve_fem_reference(
    N: int,
    beta: float = 0.0,
    source_fn=None,
    neumann_left: float | None = None,
    neumann_right: float | None = None,
    dirichlet_left: bool = True,
    dirichlet_right: bool = True,
):
    A, b, nodes, free = assemble_fem_full_torch(
        N=N,
        beta=beta,
        source_fn=source_fn,
        neumann_left=neumann_left,
        neumann_right=neumann_right,
        dirichlet_left=dirichlet_left,
        dirichlet_right=dirichlet_right,
    )

    A_free = A[free][:, free]
    b_free = b[free]

    u_ref = torch.zeros(N + 1, dtype=A.dtype)
    u_ref[free] = torch.linalg.solve(A_free, b_free)

    return (
        u_ref.detach().cpu().numpy(),
        nodes.detach().cpu().numpy(),
    )

def assemble_fem_full_torch(
    N: int,
    beta: float = 0.0,
    source_fn=None,
    neumann_left: float | None = None,
    neumann_right: float | None = None,
    dirichlet_left: bool = True,
    dirichlet_right: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
):
    device = device or torch.device("cpu")

    if source_fn is None:
        source_fn = lambda x: x   

    h = 1.0 / N
    nodes = torch.linspace(0.0, 1.0, N + 1, device=device, dtype=dtype)

    A = torch.zeros((N + 1, N + 1), device=device, dtype=dtype)
    b = torch.zeros(N + 1, device=device, dtype=dtype)

    local_diffusion = torch.tensor(
        [[1.0 / h, -1.0 / h],
         [-1.0 / h,  1.0 / h]],
        device=device,
        dtype=dtype,
    )

    local_convection = beta * torch.tensor(
        [[-0.5, 0.5],
         [-0.5, 0.5]],
        device=device,
        dtype=dtype,
    )

    local_A = local_diffusion + local_convection

    sqrt3 = torch.sqrt(torch.tensor(3.0, device=device, dtype=dtype))

    for e in range(N):
        xL = nodes[e]
        xR = nodes[e + 1]

        dofs = torch.tensor([e, e + 1], device=device, dtype=torch.long)

        A[dofs[:, None], dofs[None, :]] += local_A

        mid = 0.5 * (xL + xR)
        offset = h / (2.0 * sqrt3)

        xg = torch.stack([mid - offset, mid + offset])
        wg = torch.full((2,), h / 2.0, device=device, dtype=dtype)

        phi_L = (xR - xg) / h
        phi_R = (xg - xL) / h

        s_g = source_fn(xg)

        b[e]     += torch.sum(wg * s_g * phi_L)
        b[e + 1] += torch.sum(wg * s_g * phi_R)


    if neumann_left is not None:
        b[0] += torch.as_tensor(neumann_left, device=device, dtype=dtype)

    if neumann_right is not None:
        b[-1] += torch.as_tensor(neumann_right, device=device, dtype=dtype)

    free_nodes = []

    for i in range(N + 1):
        if i == 0 and dirichlet_left:
            continue
        if i == N and dirichlet_right:
            continue
        free_nodes.append(i)

    free = torch.tensor(free_nodes, device=device, dtype=torch.long)

    return A, b, nodes, free


def impose_dirichlet_1d(
    u_pred: torch.Tensor,
    left_value: float = 0.0,
    right_value: float = 0.0,
    dirichlet_left: bool = True,
    dirichlet_right: bool = True,
) -> torch.Tensor:

    u = u_pred.clone()

    if dirichlet_left:
        u[0] = torch.as_tensor(left_value, device=u.device, dtype=u.dtype)

    if dirichlet_right:
        u[-1] = torch.as_tensor(right_value, device=u.device, dtype=u.dtype)

    return u


def weak_form_residuals(
    u_pred: torch.Tensor,
    N: int,
    beta: float = 0.0,
    source_fn=None,
    neumann_left: float | None = None,
    neumann_right: float | None = None,
    left_value: float = 0.0,
    right_value: float = 0.0,
    dirichlet_left: bool = True,
    dirichlet_right: bool = True,
) -> torch.Tensor:

    A, b, _, free = assemble_fem_full_torch(
        N=N,
        beta=beta,
        source_fn=source_fn,
        neumann_left=neumann_left,
        neumann_right=neumann_right,
        dirichlet_left=dirichlet_left,
        dirichlet_right=dirichlet_right,
        device=u_pred.device,
        dtype=u_pred.dtype,
    )

    u_bc = impose_dirichlet_1d(
        u_pred,
        left_value=left_value,
        right_value=right_value,
        dirichlet_left=dirichlet_left,
        dirichlet_right=dirichlet_right,
    )

    R_full = A @ u_bc - b

    return R_full[free]


def physics_loss_weak(
    u_pred: torch.Tensor,
    N: int,
    beta: float = 0.0,
    source_fn=None,
    neumann_left: float | None = None,
    neumann_right: float | None = None,
    left_value: float = 0.0,
    right_value: float = 0.0,
    dirichlet_left: bool = True,
    dirichlet_right: bool = True,
) -> torch.Tensor:

    R = weak_form_residuals(
        u_pred,
        N=N,
        beta=beta,
        source_fn=source_fn,
        neumann_left=neumann_left,
        neumann_right=neumann_right,
        left_value=left_value,
        right_value=right_value,
        dirichlet_left=dirichlet_left,
        dirichlet_right=dirichlet_right,
    )

    h = 1.0 / N

    return torch.mean((R / h) ** 2)


def mlp(in_dim: int, hidden: int, out_dim: int, n_hidden: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden, hidden), nn.SiLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)  

class MGNLayer(MessagePassing):
 
    def __init__(self, node_dim: int, edge_dim: int, hidden: int):
        super().__init__(aggr="sum")
        self.edge_mlp = mlp(2 * node_dim + edge_dim, hidden, edge_dim)
        self.node_mlp = mlp(node_dim + edge_dim,     hidden, node_dim)
        self.ln_edge  = nn.LayerNorm(edge_dim)
        self.ln_node  = nn.LayerNorm(node_dim)
 
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ):
        row, col = edge_index
 
        e_in     = torch.cat([x[row], x[col], edge_attr], dim=-1)
        edge_attr = self.ln_edge(edge_attr + self.edge_mlp(e_in))  
 
        agg = self.propagate(edge_index, edge_attr=edge_attr)        
        n_in = torch.cat([x, agg], dim=-1)
        x    = self.ln_node(x + self.node_mlp(n_in))                
 
        return x, edge_attr
 
    def message(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return edge_attr
    

class MeshGraphNet(nn.Module):
 
    def __init__(
        self,
        node_in:  int,
        edge_in:  int,
        hidden:   int = 64,
        n_layers: int = 4,
    ):
        super().__init__()
        self.node_enc = mlp(node_in, hidden, hidden)
        self.edge_enc = mlp(edge_in, hidden, hidden)
        self.gnn      = nn.ModuleList(
            [MGNLayer(hidden, hidden, hidden) for _ in range(n_layers)]
        )
        self.decoder  = mlp(hidden, hidden, 1)
 
    def forward(self, data: Data) -> torch.Tensor:
        x  = self.node_enc(data.x)
        ea = self.edge_enc(data.edge_attr)
 
        for layer in self.gnn:
            x, ea = layer(x, data.edge_index, ea)
 
        return self.decoder(x).squeeze(-1)

def train(
    N:        int   = 20,
    hidden:   int   = 64,
    n_layers: int   = 4,
    epochs:   int   = 3000,
    lr:       float = 1e-3,
):
    beta = 1.0
    source_fn = lambda x: x

    neumann_left = None
    neumann_right = 0.5

    dirichlet_left = True
    dirichlet_right = False

    left_value = 0.0
    right_value = 0.0
    graph = build_graph(N)
    nodes = np.linspace(0, 1, N + 1)        
 
    graph.x         = graph.x.detach()
    graph.edge_attr = graph.edge_attr.detach()
 
    model = MeshGraphNet(node_in=3, edge_in=2, hidden=hidden, n_layers=n_layers)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
 
    print(f"Parameters : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Loss       : Physics-informed WEAK FORM (Galerkin variational residual)")
    print(f"Training for {epochs} epochs …\n")
 
    losses = []
 
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()

        u_pred = model(graph)

        loss = physics_loss_weak(
            u_pred,
            N=N,
            beta=beta,
            source_fn=source_fn,
            neumann_left=neumann_left,
            neumann_right=neumann_right,
            left_value=left_value,
            right_value=right_value,
            dirichlet_left=dirichlet_left,
            dirichlet_right=dirichlet_right,
        )

        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())

        if epoch % 100 == 0 or epoch == 1:
            print(f"  Epoch {epoch:5d}/{epochs} | weak-form loss = {loss.item():.3e}")

    # outside the loop
    u_ref, nodes_np = solve_fem_reference(
        N=N,
        beta=beta,
        source_fn=source_fn,
        neumann_left=neumann_left,
        neumann_right=neumann_right,
        dirichlet_left=dirichlet_left,
        dirichlet_right=dirichlet_right,
    )

    return (
        model,
        graph,
        nodes_np,
        u_ref,
        losses,
        N,
        left_value,
        right_value,
        dirichlet_left,
        dirichlet_right,
    )



 
def evaluate(
    model,
    graph,
    nodes,
    u_ref,
    losses,
    N,
    left_value,
    right_value,
    dirichlet_left,
    dirichlet_right,
):
    model.eval()

    with torch.no_grad():
        u_pred = model(graph).detach().cpu().numpy()

    if dirichlet_left:
        u_pred[0] = left_value

    if dirichlet_right:
        u_pred[-1] = right_value

    err = u_pred - u_ref
    abs_err = np.abs(err)

    h = 1.0 / N
    l2_error = np.sqrt(h * np.sum(err ** 2))

    l2_ref = np.sqrt(h * np.sum(u_ref ** 2))
    rel_l2_error = l2_error / l2_ref

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    fig.suptitle(
        f"PI-GNN vs FEM with L2 error = {l2_error:.3e}, relative L2 = {rel_l2_error:.3e}",
        fontsize=13,
    )

    # ------------------------------------------------------------
    # 1. PI-GNN vs FEM
    # ------------------------------------------------------------
    ax = axes[0]
    ax.plot(nodes, u_ref, "b-o", label="FEM reference", ms=5)
    ax.plot(nodes, u_pred, "r--s", label="PI-GNN", ms=5)
    ax.set(
        xlabel="x",
        ylabel="u(x)",
        title="PI-GNN vs FEM",
    )
    ax.legend()
    ax.grid(alpha=0.3)

    # ------------------------------------------------------------
    # 2. Absolute pointwise error
    # ------------------------------------------------------------
    ax = axes[1]
    ax.plot(nodes, abs_err, "g-o", ms=5)
    ax.set(
        xlabel="x",
        ylabel="|u_PI-GNN - u_FEM|",
        title=f"Pointwise Error\nmax = {abs_err.max():.3e}",
    )
    ax.grid(alpha=0.3)

    # ------------------------------------------------------------
    # 3. Training loss
    # ------------------------------------------------------------
    ax = axes[2]
    ax.semilogy(losses)
    ax.set(
        xlabel="Epoch",
        ylabel="Weak-form loss",
        title="Training Loss",
    )
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nError metrics")
    print("-----------------------------")
    print(f"L2 error          : {l2_error:.6e}")
    print(f"Relative L2 error : {rel_l2_error:.6e}")
    print(f"Max pointwise err : {abs_err.max():.6e}")
    print(f"Mean abs error    : {abs_err.mean():.6e}")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# 7.  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
 
if __name__ == "__main__":
    results = train(
        N        = 20,
        hidden   = 64,
        n_layers = 4,
        epochs   = 3000,
        lr       = 1e-3,
    )
    evaluate(*results)
