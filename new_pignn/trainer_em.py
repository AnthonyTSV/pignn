import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path
import time
from argparse import Namespace
from typing import List

try:
    from .logger import TrainingLogger
    from .meshgraphnet import MeshGraphNet
    from .fem_em import FEMSolverEM
    from .graph_creator_em import GraphCreatorEM
    from .fast_physics import EMPrecondLoss, configure_runtime, make_lr_lambda, seed_everything
    from .containers import MeshConfig, MeshProblem, MeshProblemEM
    from .train_problems import (
        create_em_problem,
        create_em_problem_complex,
        create_em_mixed,
    )
    from .em_magnetostatic_problems import (
        magnetostatic_problem_1,
        magnetostatic_problem_2,
        magnetostatic_problem_3,
        magnetostatic_problem_4,
    )
    from .em_eddy_problems import (
        eddy_current_problem_1,
        eddy_current_problem_2,
        eddy_current_problem_different_currents,
        eddy_current_problem_different_meshes,
        em_team_36_problem,
        test_boundary_layer,
        eddy_current_problem_different_mu_r,
        em_different_geometries
    )
except ImportError:
    from logger import TrainingLogger
    from meshgraphnet import MeshGraphNet
    from fem_em import FEMSolverEM
    from graph_creator_em import GraphCreatorEM
    from fast_physics import EMPrecondLoss, configure_runtime, make_lr_lambda, seed_everything
    from containers import MeshConfig, MeshProblem, MeshProblemEM
    from train_problems import (
        create_em_problem,
        create_em_problem_complex,
        create_em_mixed,
    )
    from em_magnetostatic_problems import (
        magnetostatic_problem_1,
        magnetostatic_problem_2,
        magnetostatic_problem_3,
        magnetostatic_problem_4,
    )
    from em_eddy_problems import (
        eddy_current_problem_1,
        eddy_current_problem_2,
        eddy_current_problem_different_currents,
        eddy_current_problem_different_meshes,
        em_team_36_problem,
        test_boundary_layer,
        eddy_current_problem_different_mu_r,
        em_different_geometries
    )
from torch_geometric.data import Data, Batch


def _load_compatible_model_state(model: nn.Module, state_dict: dict) -> tuple[list[str], list[str]]:
    """Load only checkpoint tensors whose keys and shapes match the current model."""
    model_state = model.state_dict()
    compatible_state = {}
    skipped = []

    for key, value in state_dict.items():
        if key not in model_state:
            skipped.append(key)
            continue
        if model_state[key].shape != value.shape:
            skipped.append(key)
            continue
        compatible_state[key] = value

    missing, unexpected = model.load_state_dict(compatible_state, strict=False)
    return list(missing), skipped + list(unexpected)


class PIMGNTrainerEM:
    """Trainer for Physics-Informed MeshGraphNet for Steady-State Electromagnetic Problems."""

    def __init__(self, problems: List[MeshProblemEM] | MeshProblemEM, config: dict):
        if isinstance(problems, MeshProblemEM):
            problems = [problems]

        self.problems = problems
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # config["seed"]: fixes initialisation, shuffling and noise (None: unseeded).
        seed_everything(config.get("seed"))
        self.enforce_axis_regularity = bool(
            config.get("enforce_axis_regularity", False)
        )
        training_mode = config.get("training_mode", None)
        if training_mode is not None:
            mode = str(training_mode).lower().replace("-", "_")
            mode_aliases = {
                "pinn": "physics",
                "physics_informed": "physics",
                "data_driven": "data",
                "supervised": "data",
                "mixed": "hybrid",
            }
            mode = mode_aliases.get(mode, mode)
            if mode not in {"physics", "data", "hybrid"}:
                raise ValueError(
                    "training_mode must be one of 'physics', 'data', or 'hybrid'."
                )
            self.use_physics_loss = mode in {"physics", "hybrid"}
            self.use_data_loss = mode in {"data", "hybrid"}
        else:
            self.use_physics_loss = bool(config.get("physics_loss", True))
            self.use_data_loss = (
                bool(config.get("data_loss", False))
                or float(config.get("data_weight", 0.0)) > 0.0
                or not self.use_physics_loss
            )
            if self.use_physics_loss and self.use_data_loss:
                mode = "hybrid"
            elif self.use_physics_loss:
                mode = "physics"
            else:
                mode = "data"

        if not self.use_physics_loss and not self.use_data_loss:
            raise ValueError("At least one of physics loss or data loss must be enabled.")

        self.training_mode = mode
        self.physics_weight = (
            float(config.get("physics_weight", 1.0)) if self.use_physics_loss else 0.0
        )
        self.data_weight_init = float(config.get("data_weight", 0.0))
        if self.use_data_loss and self.data_weight_init <= 0.0:
            self.data_weight_init = 1.0
            config["data_weight"] = self.data_weight_init
        if not self.use_data_loss:
            self.data_weight_init = 0.0
        default_data_weight_decay = 1.0 if mode == "data" else 0.9995
        self.data_weight_decay = float(
            config.get("data_weight_decay", default_data_weight_decay)
        )

        config["training_mode"] = self.training_mode
        config["physics_loss"] = self.use_physics_loss
        config["data_loss"] = self.use_data_loss
        config["physics_weight"] = self.physics_weight
        config["data_weight"] = self.data_weight_init
        config["data_weight_decay"] = self.data_weight_decay

        # Create FEM solvers for physics-informed loss computation for all problems
        self.all_fem_solvers: List[FEMSolverEM] = []
        for problem in problems:
            order = int(getattr(getattr(problem, "mesh_config", None), "order", 1))
            fem_solver = FEMSolverEM(
                problem.mesh, order=order, problem=problem, device=self.device
            )
            self.all_fem_solvers.append(fem_solver)
        self.is_complex = any(
            getattr(problem, "complex", False) for problem in problems
        )
        self.is_mixed = any(getattr(problem, "mixed", False) for problem in problems)

        # Pre-create GraphCreatorEM instances for all problems (avoid re-creation in train_step)
        self.all_graph_creators: List[GraphCreatorEM] = []
        for problem in problems:
            gc = GraphCreatorEM(
                mesh=problem.mesh,
                n_neighbors=2,
                dirichlet_names=problem.mesh_config.dirichlet_boundaries,
                r_star=problem.r_star,
            )
            self.all_graph_creators.append(gc)

        # Prepare sample data to determine input/output dimensions using first problem
        first_problem = problems[0]
        first_fes = self.all_fem_solvers[0].fes
        graph_creator = self.all_graph_creators[0]

        # Create sample graph to get dimensions
        if hasattr(first_problem, "refresh_derived_quantities"):
            first_problem.refresh_derived_quantities()
        material_field = getattr(first_problem, "material_field", None)
        mu_r_field = getattr(first_problem, "mu_r_field", None)
        sigma_field = getattr(first_problem, "sigma_field", None)
        current_density_field = getattr(first_problem, "current_density_field", None)
        dirichlet_vals = getattr(first_problem, "dirichlet_values_array", None)
        kappa = getattr(first_problem, "kappa", None)
        current = getattr(first_problem, "normalized_current", None)
        # coil_node_mask = getattr(first_problem, "coil_node_mask", None)

        sample_data, aux = graph_creator.create_graph(
            A_current=None,
            material_node_field=material_field,
            mu_r_node_field=mu_r_field,
            sigma_field=sigma_field,
            current_density_field=current_density_field,
            dirichlet_values=dirichlet_vals,
            omega=kappa,
            current=current,
            # coil_node_mask=coil_node_mask,
        )

        free_node_data, mapping, new_aux = graph_creator.create_free_node_subgraph(
            data=sample_data, aux=aux
        )

        input_dim_node = free_node_data.x.shape[1]
        input_dim_edge = free_node_data.edge_attr.shape[1]
        input_dim_global = (
            int(sample_data.global_attr.numel())
            if getattr(sample_data, "global_attr", None) is not None
            else 0
        )

        if self.is_mixed:
            output_dim = 4  # [A_real, A_imag, phi_real, phi_imag]
        elif self.is_complex:
            output_dim = 2  # [A_real, A_imag]
        else:
            output_dim = 1  # [A_real only]

        print(
            f"Input dimensions - Node: {input_dim_node}, Edge: {input_dim_edge}, Output: {output_dim} (complex={self.is_complex}, mixed={self.is_mixed})"
        )
        print("Steady-state electromagnetic problem")
        print(f"Training on {len(problems)} problems")

        # Create MeshGraphNet model for steady-state prediction
        self.model = MeshGraphNet(
            input_dim_node=input_dim_node,
            input_dim_edge=input_dim_edge,
            hidden_dim=int(config.get("hidden_dim", 128)),
            output_dim=output_dim,
            input_dim_global=input_dim_global,
            num_layers=int(config.get("num_layers", 12)),
            complex_em=self.is_complex,
            mixed_em=self.is_mixed,
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=config["lr"])
        # Use a slow exponential decay so training does not hit the LR floor
        # within the first few hundred epochs on harder multi-mesh runs.
        # config["schedule"]: "exp" (paper, default), "cosine" or "constant".
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=make_lr_lambda(config)
        )

        # Training history
        self.losses = []
        self.val_losses = []

        # Populated during training when physics loss is computed.
        # Can remain None if training loop is skipped (e.g., resume at final epoch).
        self.last_residuals = None

        # Component losses for mixed A-phi formulation (for logging)
        self._last_loss_A = 0.0
        self._last_loss_phi = 0.0
        self._last_data_loss = 0.0
        self._ground_truth_tensors = {}  # For data supervision

        # Initialize logger
        save_dir = config.get("save_dir", "results/physics_informed_em")
        log_filename = config.get("log_filename", "training_log.json")
        save_interval = config.get("save_interval", None)
        save_epoch_interval = config.get("save_epoch_interval", None)

        self.logger = TrainingLogger(
            save_dir=save_dir,
            filename=log_filename,
            save_interval=save_interval,
            save_epoch_interval=save_epoch_interval,
        )
        self.logger.log_config(config)
        self.logger.set_device(self.device)
        self.logger.log_problems(problems)

        # Load checkpoint if resuming training
        self.start_epoch = 0
        resume_from = config.get("resume_from", None)
        require_checkpoint = bool(config.get("require_checkpoint", False))
        strict_checkpoint = bool(config.get("strict_checkpoint", False))
        if resume_from and os.path.exists(resume_from):
            print(f"Resuming training from checkpoint: {resume_from}")
            # PyTorch 2.6 changed the default `weights_only` of torch.load from False -> True.
            # We store a full training checkpoint (optimizer/scheduler/etc.), so we must load
            # with `weights_only=False`. Only do this for trusted checkpoint files.
            try:
                checkpoint = torch.load(
                    resume_from, map_location=self.device, weights_only=False
                )
            except TypeError:
                # Backward compatibility with older PyTorch versions.
                checkpoint = torch.load(resume_from, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                # Full checkpoint with optimizer state
                try:
                    self.model.load_state_dict(checkpoint["model_state_dict"])
                    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                    self.start_epoch = checkpoint.get("epoch", 0) + 1
                    self.losses = checkpoint.get("losses", [])
                    self.val_losses = checkpoint.get("val_losses", [])
                    print(f"Resumed from epoch {self.start_epoch}")
                except RuntimeError as exc:
                    if strict_checkpoint:
                        raise RuntimeError(
                            "Checkpoint architecture is incompatible with the "
                            "current EM model/graph schema."
                        ) from exc
                    print(
                        "Checkpoint architecture differs from the current model; "
                        "loading only compatible model weights and resetting optimizer state."
                    )
                    missing, skipped = _load_compatible_model_state(
                        self.model, checkpoint["model_state_dict"]
                    )
                    print(f"Checkpoint load note: {exc}")
                    if skipped:
                        print(f"Skipped incompatible checkpoint keys: {skipped}")
                    if missing:
                        print(f"Model parameters left at initialization: {missing}")
            else:
                # Just model weights (backward compatibility)
                try:
                    self.model.load_state_dict(checkpoint)
                    print("Loaded model weights only (no optimizer state)")
                except RuntimeError as exc:
                    if strict_checkpoint:
                        raise RuntimeError(
                            "Checkpoint architecture is incompatible with the "
                            "current EM model/graph schema."
                        ) from exc
                    print(
                        "Checkpoint architecture differs from the current model; "
                        "loading only compatible model weights."
                    )
                    missing, skipped = _load_compatible_model_state(
                        self.model, checkpoint
                    )
                    print(f"Checkpoint load note: {exc}")
                    if skipped:
                        print(f"Skipped incompatible checkpoint keys: {skipped}")
                    if missing:
                        print(f"Model parameters left at initialization: {missing}")
        elif resume_from:
            message = f"Resume checkpoint not found: {resume_from}"
            if require_checkpoint:
                raise FileNotFoundError(message)
            print(f"{message}. Training will start from epoch 0.")

        # GPU fast path: cached free-node graph on the device + split first Linear.
        self.fast_path = bool(config.get("fast_path", True))
        self._graph_cache = {}
        configure_runtime(self.model, config, self.device)

        # Physics loss norm: "mass" = ||r||^2_{M_L^-1} (paper), "precond" = r^T P r with
        # P = (K_re + K_im)_ff^-1 (label-free, much better conditioned; A formulations only).
        self.em_loss = str(config.get("em_loss", "mass")).lower()
        if self.em_loss not in {"mass", "precond"}:
            raise ValueError("em_loss must be 'mass' or 'precond'.")
        if self.em_loss == "precond" and self.is_mixed:
            raise NotImplementedError(
                "em_loss='precond' is implemented for the A formulations only."
            )
        self._precond = {}

        # Generate ground truth for validation
        if config.get("generate_ground_truth_for_validation", False):
            print("Generating ground truth for validation...")
            self.all_ground_truth = []
            for i, problem in enumerate(problems):
                print(f"Solving problem {i+1}/{len(problems)} for validation...")
                if problem.complex:
                    ground_truth = self.all_fem_solvers[i].solve(problem)
                elif problem.mixed:
                    ground_truth = self.all_fem_solvers[i].solve_mixed_em(problem)
                else:
                    ground_truth = self.all_fem_solvers[i].solve(problem)
                self.all_ground_truth.append(ground_truth)
        else:
            self.all_ground_truth = None

    @staticmethod
    def _graph_key(problem):
        """Fingerprint of everything the EM graph is built from (cache invalidation)."""
        parts = []
        for name in (
            "material_field", "mu_r_field", "sigma_field",
            "current_density_field", "dirichlet_values_array",
        ):
            value = getattr(problem, name, None)
            parts.append(
                None if value is None
                else hash(np.ascontiguousarray(np.asarray(value)).tobytes())
            )
        parts.append(getattr(problem, "kappa", None))
        parts.append(getattr(problem, "normalized_current", None))
        return tuple(parts)

    def _free_graph(self, problem_idx):
        """(free_data on device, node_mapping, aux) for a problem.

        The EM graph does not depend on the prediction, so on the fast path it is built
        once and reused until the problem's inputs change (fingerprinted).
        """
        problem = self.problems[problem_idx]
        if hasattr(problem, "refresh_derived_quantities"):
            problem.refresh_derived_quantities()
        key = None
        if self.fast_path:
            key = self._graph_key(problem)
            hit = self._graph_cache.get(problem_idx)
            if hit is not None and hit[0] == key:
                return hit[1]

        graph_creator = self.all_graph_creators[problem_idx]
        data, aux = graph_creator.create_graph(
            A_current=None,
            material_node_field=getattr(problem, "material_field", None),
            mu_r_node_field=getattr(problem, "mu_r_field", None),
            sigma_field=getattr(problem, "sigma_field", None),
            current_density_field=getattr(problem, "current_density_field", None),
            dirichlet_values=getattr(problem, "dirichlet_values_array", None),
            omega=getattr(problem, "kappa", None),
            current=getattr(problem, "normalized_current", None),
        )
        free_data, node_mapping, _ = graph_creator.create_free_node_subgraph(
            data=data, aux=aux
        )
        free_data = free_data.to(self.device)
        if key is not None:
            node_mapping = {
                k: (v.to(self.device) if torch.is_tensor(v) else v)
                for k, v in node_mapping.items()
            }
            aux = dict(aux)
            aux["dirichlet_mask"] = aux["dirichlet_mask"].to(self.device)
        out = (free_data, node_mapping, aux)
        if key is not None:
            self._graph_cache[problem_idx] = (key, out)
        return out

    def _precond_for(self, problem_idx):
        if problem_idx not in self._precond:
            self._precond[problem_idx] = EMPrecondLoss(
                self.all_fem_solvers[problem_idx],
                self.device,
                dense_limit=int(self.config.get("precond_dense_limit", 12000)),
                kind=str(self.config.get("precond_kind", "exact")),
                im_scale=float(self.config.get("precond_im_scale", 1.0)),
                ilu_drop_tol=float(self.config.get("precond_ilu_drop_tol", 1e-3)),
                ilu_fill=float(self.config.get("precond_ilu_fill", 2.0)),
            )
        return self._precond[problem_idx]

    def _apply_axis_regularized_ansatz(
        self,
        prediction_free: torch.Tensor,
        free_pos: torch.Tensor,
        problem: MeshProblemEM,
    ) -> torch.Tensor:
        """Map raw network output A_tilde to A = r_hat * A_tilde on free nodes."""
        if not self.enforce_axis_regularity or prediction_free.numel() == 0:
            return prediction_free

        r_hat = (
            free_pos[:, 0].to(
                device=prediction_free.device,
                dtype=prediction_free.dtype,
            )
            / float(problem.r_star)
        ).unsqueeze(1)

        prediction_regularized = prediction_free.clone()
        if problem.mixed or problem.complex:
            prediction_regularized[:, :2] = prediction_regularized[:, :2] * r_hat
        else:
            prediction_regularized[:, :1] = prediction_regularized[:, :1] * r_hat

        return prediction_regularized

    def compute_physics_informed_loss(
        self,
        prediction_free,
        problem_idx,
        aux=None,
        node_mapping=None,
    ):
        """
        Compute FEM loss for steady-state EM problem.

        For complex A formulation:
        - A is predicted for all nodes

        For mixed A-φ formulation:
        - A is predicted for all nodes
        - φ is predicted for all nodes but only used for coil nodes

        The FEM DOF structure is [A_dofs | phi_dofs] where:
        - A_dofs: n_dofs_A values (one per mesh vertex)
        - phi_dofs: n_dofs_phi values (one per coil vertex only)
        """
        problem: MeshProblemEM = self.problems[problem_idx]
        fem_solver: FEMSolverEM = self.all_fem_solvers[problem_idx]

        free_to_original = node_mapping["free_to_original"].to(self.device)
        n_total = int(node_mapping.get("n_original"))

        # Get Dirichlet mask and values for enforcing boundary conditions
        dirichlet_mask = aux["dirichlet_mask"].to(self.device)
        dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
        if dirichlet_vals is not None:
            dirichlet_vals_tensor = torch.tensor(
                dirichlet_vals, dtype=torch.float64, device=self.device
            )
        else:
            dirichlet_vals_tensor = None

        if self.is_mixed:
            # Reconstruct full A prediction from free nodes
            # prediction_free has shape [N_free_nodes, 4] for [Areal, Aimag, phireal, phiimag]
            prediction_full_Areal = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_Aimag = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_Areal[free_to_original] = prediction_free[:, 0].to(
                dtype=torch.float64
            )
            prediction_full_Aimag[free_to_original] = prediction_free[:, 1].to(
                dtype=torch.float64
            )

            # Enforce Dirichlet BCs on A prediction
            if dirichlet_vals_tensor is not None:
                dirichlet_vals_float = dirichlet_vals_tensor.to(dtype=torch.float64)
                prediction_full_Areal[dirichlet_mask] = (
                    dirichlet_vals_float[dirichlet_mask].real
                    if dirichlet_vals_float.is_complex()
                    else dirichlet_vals_float[dirichlet_mask]
                )
                prediction_full_Aimag[dirichlet_mask] = 0

            # For phi, we need to extract predictions only for coil nodes
            # First reconstruct full phi predictions (on all graph nodes)
            prediction_full_phireal = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_phiimag = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_phireal[free_to_original] = prediction_free[:, 2].to(
                dtype=torch.float64
            )
            prediction_full_phiimag[free_to_original] = prediction_free[:, 3].to(
                dtype=torch.float64
            )

            # Extract phi values only for coil nodes (in the order expected by FEM)
            # fem_solver.coil_node_indices maps phi_dof_idx -> graph_node_idx
            coil_node_indices = torch.tensor(
                fem_solver.coil_node_indices, dtype=torch.long, device=self.device
            )
            phi_real_dofs = prediction_full_phireal[coil_node_indices]  # [n_dofs_phi]
            phi_imag_dofs = prediction_full_phiimag[coil_node_indices]  # [n_dofs_phi]

            # Use balanced loss computation that separates A and phi
            phi_weight = self.config.get("phi_weight", 1.0)
            loss_A, loss_phi, residual = (
                fem_solver.compute_mixed_energy_norm_loss_balanced(
                    prediction_full_Areal,  # [n_dofs_A]
                    prediction_full_Aimag,  # [n_dofs_A]
                    phi_real_dofs,  # [n_dofs_phi]
                    phi_imag_dofs,  # [n_dofs_phi]
                    phi_weight=phi_weight,
                )
            )
            # Store component losses for logging
            self._last_loss_A = loss_A.item()
            self._last_loss_phi = loss_phi.item()
        elif self.is_complex:
            prediction_full_Areal = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_Aimag = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_Areal[free_to_original] = prediction_free[:, 0].to(
                dtype=torch.float64
            )
            prediction_full_Aimag[free_to_original] = prediction_free[:, 1].to(
                dtype=torch.float64
            )
            # Enforce Dirichlet BCs on A prediction
            if dirichlet_vals_tensor is not None:
                dirichlet_vals_float = dirichlet_vals_tensor.to(dtype=torch.float64)
                prediction_full_Areal[dirichlet_mask] = (
                    dirichlet_vals_float[dirichlet_mask].real
                    if dirichlet_vals_float.is_complex()
                    else dirichlet_vals_float[dirichlet_mask]
                )
                prediction_full_Aimag[dirichlet_mask] = 0
            if self.em_loss == "precond":
                residual = self._precond_for(problem_idx)(
                    prediction_full_Areal, prediction_full_Aimag
                )
            else:
                residual = fem_solver.compute_complex_residual(
                    prediction_full_Areal,
                    prediction_full_Aimag,
                )
        else:
            prediction_full_real = torch.zeros(
                n_total, dtype=torch.float64, device=self.device
            )
            prediction_full_real[free_to_original] = prediction_free[:, 0].to(
                dtype=torch.float64
            )

            if self.em_loss == "precond":
                if dirichlet_vals_tensor is not None:
                    prediction_full_real[dirichlet_mask] = dirichlet_vals_tensor[
                        dirichlet_mask
                    ].to(dtype=torch.float64)
                residual = self._precond_for(problem_idx)(
                    prediction_full_real, torch.zeros_like(prediction_full_real)
                )
            else:
                residual = fem_solver.compute_energy_loss(
                    prediction_full_real,
                )

        return residual

    def _compute_data_supervision_loss(
        self,
        prediction_free: torch.Tensor,
        ground_truth: dict,
        node_mapping: dict,
        problem: MeshProblemEM,
        fem_solver: FEMSolverEM,
    ) -> torch.Tensor:
        """Compute normalized supervised loss against FEM/data targets."""
        if ground_truth is None:
            raise ValueError(
                "Data-driven EM training requires ground truth tensors. "
                "Use trainer.train(...), or pass ground_truth into train_step."
            )
        
        if problem.mixed:
            raise NotImplementedError("Data supervision loss for mixed A-phi formulation is not yet implemented.")

        free_to_original = node_mapping["free_to_original"].to(self.device)
        n_total = int(node_mapping.get("n_original"))

        pred_A_real = torch.zeros(n_total, dtype=torch.float64, device=self.device)
        pred_A_real[free_to_original] = prediction_free[:, 0].to(dtype=torch.float64)

        gt_A_real = ground_truth["A_real"].to(self.device, dtype=torch.float64)

        if problem.complex:
            if prediction_free.shape[1] < 2:
                raise ValueError("Complex EM data loss requires two A output channels.")
            pred_A_imag = torch.zeros(n_total, dtype=torch.float64, device=self.device)
            pred_A_imag[free_to_original] = prediction_free[:, 1].to(
                dtype=torch.float64
            )
            gt_A_imag = ground_truth["A_imag"].to(self.device, dtype=torch.float64)
            sq_error_A = (pred_A_real - gt_A_real) ** 2 + (
                pred_A_imag - gt_A_imag
            ) ** 2
            gt_A_norm_sq = (gt_A_real**2 + gt_A_imag**2).sum()
        else:
            sq_error_A = (pred_A_real - gt_A_real) ** 2
            gt_A_norm_sq = (gt_A_real**2).sum()

        data_loss_A = sq_error_A.mean() / (
            gt_A_norm_sq.clamp_min(1e-10) / float(n_total)
        )

        return data_loss_A

    def train_step_batched(
        self,
        problem_indices: List[int],
        ground_truths: dict = None,
        data_weight: float = 0.0,
    ):
        """
        Batched training step: build graphs for multiple problems, run a single
        forward pass through the model, then compute the configured losses.

        Args:
            problem_indices: List of problem indices to train on in this batch.
            ground_truths: Dict mapping problem_idx -> ground truth dict.
            data_weight: Weight for data supervision loss.

        Returns:
            Tuple of (avg_loss_value, dict of {prob_idx: prediction_full}).
        """
        self.optimizer.zero_grad()

        # ---- Build per-problem free-node graphs ----
        free_data_list: List[Data] = []
        per_problem_meta: List[dict] = []  # aux, node_mapping, problem info per graph

        for prob_idx in problem_indices:
            problem = self.problems[prob_idx]
            free_data, node_mapping, aux = self._free_graph(prob_idx)
            free_data_list.append(free_data)
            per_problem_meta.append({
                "prob_idx": prob_idx,
                "aux": aux,
                "node_mapping": node_mapping,
                "problem": problem,
            })

        # ---- Batch all free-node graphs into one ----
        batched_data = Batch.from_data_list(free_data_list)
        batched_data = batched_data.to(self.device)

        # ---- Single forward pass ----
        batched_prediction = self.model.forward(batched_data)

        # ---- Split predictions back per-problem ----
        batch_tensor = batched_data.batch  # [N_total] graph id per node
        total_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        total_loss_A = 0.0
        total_loss_phi = 0.0
        total_loss_data = 0.0
        predictions_out = {}

        for i, meta in enumerate(per_problem_meta):
            prob_idx = meta["prob_idx"]
            problem = meta["problem"]
            aux = meta["aux"]
            node_mapping = meta["node_mapping"]

            # Extract this problem's nodes from the batched prediction
            node_mask = batch_tensor == i
            prediction_free = batched_prediction[node_mask]

            # Apply axis regularisation ansatz
            free_pos = batched_data.pos[node_mask]
            prediction_free = self._apply_axis_regularized_ansatz(
                prediction_free, free_pos, problem,
            )

            physics_loss = torch.tensor(
                0.0, device=self.device, dtype=torch.float64
            )
            loss_A_value = 0.0
            loss_phi_value = 0.0
            if self.use_physics_loss:
                # Physics loss (per-problem, uses its own FEM solver)
                physics_loss = self.compute_physics_informed_loss(
                    prediction_free, prob_idx, aux, node_mapping,
                )
                loss_A_value = self._last_loss_A
                loss_phi_value = self._last_loss_phi

            d_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
            if self.use_data_loss:
                gt = ground_truths.get(prob_idx) if ground_truths else None
                d_loss = self._compute_data_supervision_loss(
                    prediction_free,
                    gt,
                    node_mapping,
                    problem,
                    self.all_fem_solvers[prob_idx],
                )

            total_loss = (
                total_loss
                + self.physics_weight * physics_loss
                + data_weight * d_loss
            )
            total_loss_A += loss_A_value
            total_loss_phi += loss_phi_value
            total_loss_data += d_loss.item() if isinstance(d_loss, torch.Tensor) else d_loss

            # Reconstruct full prediction for logging
            prediction_np = prediction_free.detach().cpu().numpy()
            n_total = int(node_mapping.get("n_original", problem.n_nodes))
            prediction_full = np.zeros(n_total, dtype=np.float64)
            free_to_orig_np = node_mapping["free_to_original"].cpu().numpy()
            prediction_full[free_to_orig_np] = prediction_np[:, 0]
            dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
            if dirichlet_vals is not None:
                dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()
                prediction_full[dirichlet_mask] = dirichlet_vals[dirichlet_mask]
            predictions_out[prob_idx] = prediction_full

        # Average the loss across problems in the batch
        n_batch = len(problem_indices)
        total_loss = total_loss / n_batch

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._last_loss_A = total_loss_A / n_batch
        self._last_loss_phi = total_loss_phi / n_batch
        self._last_data_loss = total_loss_data / n_batch

        return total_loss.item(), predictions_out

    def train_step(
        self, problem_idx, prediction=None, ground_truth=None, data_weight=0.0
    ):
        """
        Compute the configured steady-state loss with optional data supervision.

        Args:
            problem_idx: Index of the problem to train on
            prediction: Previous prediction (unused, kept for compatibility)
            ground_truth: Dict with 'A_real', 'A_imag', 'phi_real', 'phi_imag' tensors
            data_weight: Weight for data supervision loss (0 = pure physics)

        Returns the total loss value and prediction.
        """
        problem: MeshProblemEM = self.problems[problem_idx]
        fem_solver: FEMSolverEM = self.all_fem_solvers[problem_idx]

        # Use pre-created graph creator for this problem
        graph_creator = self.all_graph_creators[problem_idx]

        self.optimizer.zero_grad()

        # Free-node graph (cached on the device on the fast path)
        free_data, node_mapping, aux = self._free_graph(problem_idx)
        dirichlet_vals = getattr(problem, "dirichlet_values_array", None)

        # Predict the unconstrained field A_tilde and enforce A = r_hat * A_tilde.
        prediction_free = self.model.forward(free_data)
        prediction_free = self._apply_axis_regularized_ansatz(
            prediction_free,
            free_data.pos,
            problem,
        )

        physics_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        self._last_loss_A = 0.0
        self._last_loss_phi = 0.0
        if self.use_physics_loss:
            # Compute physics-informed loss for steady-state
            physics_loss = self.compute_physics_informed_loss(
                prediction_free,
                problem_idx,
                aux,
                node_mapping,
            )

        data_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        if self.use_data_loss:
            data_loss = self._compute_data_supervision_loss(
                prediction_free,
                ground_truth,
                node_mapping,
                problem,
                fem_solver,
            )
        self._last_data_loss = data_loss.item()

        # Combined loss
        total_loss = self.physics_weight * physics_loss + data_weight * data_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Convert prediction to numpy and reconstruct complex values
        prediction_np = prediction_free.detach().cpu().numpy()  # [N_free, 4]

        # Reconstruct full state as complex array
        n_total = int(node_mapping.get("n_original", problem.n_nodes))
        prediction_full = np.zeros(n_total, dtype=np.float64)
        free_to_original = node_mapping["free_to_original"].cpu().numpy()
        prediction_full[free_to_original] = prediction_np[:, 0]
        if dirichlet_vals is not None:
            dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()
            prediction_full[dirichlet_mask] = dirichlet_vals[dirichlet_mask]

        return total_loss.item(), prediction_full

    def train(self, train_problems_indices, val_problems_indices=None):
        """Main training loop for steady-state EM problems with multiple problems."""
        print(f"Starting PIMGN-EM training on {self.device}")
        print(
            f"Training mode: {self.training_mode} "
            f"(physics={self.use_physics_loss}, data={self.use_data_loss})"
        )
        print(
            f"Training on {len(train_problems_indices)} problems: {train_problems_indices}"
        )
        if val_problems_indices:
            print(
                f"Validation on {len(val_problems_indices)} problems: {val_problems_indices}"
            )

        # Initialize per-problem predictions with zeros
        predictions = {}
        for prob_idx in train_problems_indices:
            problem = self.problems[prob_idx]
            predictions[prob_idx] = np.zeros(problem.n_nodes, dtype=np.float64)

        # Generate ground truth once for periodic evaluation AND data supervision
        print("Generating ground truth for evaluation and data supervision...")
        eval_ground_truth = {}
        self._ground_truth_tensors = {}  # For data supervision during training
        for prob_idx in train_problems_indices:
            print(f"  Solving problem {prob_idx} ...")
            if self.problems[prob_idx].mixed:
                gfA, gfPhi, r1 = self.all_fem_solvers[prob_idx].solve_mixed_em(
                    self.problems[prob_idx]
                )
                # Extract DOF values from GridFunctions
                A_dofs = np.array(gfA.vec, dtype=np.complex128)
                phi_dofs = np.array(gfPhi.vec, dtype=np.complex128)
                eval_ground_truth[prob_idx] = np.concatenate([A_dofs, phi_dofs])

                # Store as tensors for data supervision (on graph nodes, not DOFs)
                # A is defined on all nodes, phi only on coil nodes
                fem_s = self.all_fem_solvers[prob_idx]
                self._ground_truth_tensors[prob_idx] = {
                    "A_real": torch.tensor(
                        A_dofs.real, dtype=torch.float64, device=self.device
                    ),
                    "A_imag": torch.tensor(
                        A_dofs.imag, dtype=torch.float64, device=self.device
                    ),
                    "phi_real": torch.tensor(
                        phi_dofs.real, dtype=torch.float64, device=self.device
                    ),
                    "phi_imag": torch.tensor(
                        phi_dofs.imag, dtype=torch.float64, device=self.device
                    ),
                    "coil_node_indices": torch.tensor(
                        fem_s.coil_node_indices, dtype=torch.long, device=self.device
                    ),
                }
            elif self.problems[prob_idx].complex:
                gfA = self.all_fem_solvers[prob_idx].solve(self.problems[prob_idx])
                A_dofs = np.array(gfA, dtype=np.complex128)
                eval_ground_truth[prob_idx] = A_dofs

                self._ground_truth_tensors[prob_idx] = {
                    "A_real": torch.tensor(
                        A_dofs.real, dtype=torch.float64, device=self.device
                    ),
                    "A_imag": torch.tensor(
                        A_dofs.imag, dtype=torch.float64, device=self.device
                    ),
                }
            else:
                A_dofs = np.array(
                    self.all_fem_solvers[prob_idx].solve(self.problems[prob_idx])
                )
                if np.iscomplexobj(A_dofs):
                    A_dofs = A_dofs.real
                A_dofs = A_dofs.astype(np.float64)
                eval_ground_truth[prob_idx] = A_dofs
                self._ground_truth_tensors[prob_idx] = {
                    "A_real": torch.tensor(
                        A_dofs, dtype=torch.float64, device=self.device
                    ),
                }
        print(f"Ground truth generated for {len(eval_ground_truth)} problems.")

        # Data supervision weight - starts high and decays
        data_weight_init = self.data_weight_init
        data_weight_decay = self.data_weight_decay

        n_train = len(train_problems_indices)

        for epoch in range(self.start_epoch, self.config["epochs"]):
            epoch_start = time.time()

            # Compute current data weight (decay schedule)
            data_weight = data_weight_init * (data_weight_decay**epoch)

            # --- Train on ALL problems each epoch (batched) ---
            batch_size = self.config.get("batch_size", 1)
            epoch_loss = 0.0
            epoch_loss_A = 0.0
            epoch_loss_phi = 0.0
            epoch_loss_data = 0.0
            n_batches = 0

            # Shuffle problems each epoch so the same mini-batches do not repeat forever.
            shuffled_indices = np.random.permutation(train_problems_indices).tolist()
            for batch_start in range(0, len(shuffled_indices), batch_size):
                batch_indices = shuffled_indices[batch_start : batch_start + batch_size]

                if len(batch_indices) > 1:
                    # Batched training: multiple problems in one forward pass
                    loss, batch_predictions = self.train_step_batched(
                        batch_indices,
                        ground_truths=self._ground_truth_tensors,
                        data_weight=data_weight,
                    )
                    for pidx, pred in batch_predictions.items():
                        predictions[pidx] = pred
                else:
                    # Single problem: use original path
                    prob_idx = batch_indices[0]
                    loss, prediction_next = self.train_step(
                        prob_idx,
                        prediction=predictions[prob_idx],
                        ground_truth=self._ground_truth_tensors.get(prob_idx),
                        data_weight=data_weight,
                    )
                    predictions[prob_idx] = prediction_next

                epoch_loss += loss
                epoch_loss_A += self._last_loss_A
                epoch_loss_phi += self._last_loss_phi
                epoch_loss_data += self._last_data_loss
                n_batches += 1

            # Average loss across mini-batches
            epoch_loss /= n_batches
            epoch_loss_A /= n_batches
            epoch_loss_phi /= n_batches
            epoch_loss_data /= n_batches

            self.losses.append(epoch_loss)

            # Validation (if validation problems are provided and ground truth is available)
            val_loss = None
            if val_problems_indices and self.all_ground_truth is not None:
                val_loss = self.validate(val_problems_indices)
                self.val_losses.append(val_loss)

            elapsed = time.time() - epoch_start
            self.logger.log_epoch(epoch, epoch_loss, val_loss, elapsed)

            if epoch % 10 == 0:
                elapsed = time.time() - epoch_start
                val_str = f" | Val Loss: {val_loss:.3e}" if val_loss is not None else ""
                # Show component losses for mixed EM problems
                loss_detail_str = ""
                if self.is_mixed:
                    loss_detail_str = (
                        f" | L_A: {epoch_loss_A:.3e} | L_φ: {epoch_loss_phi:.3e}"
                    )
                if self.use_data_loss:
                    loss_detail_str += (
                        f" | L_data: {epoch_loss_data:.3e} (w={data_weight:.2e})"
                    )
                prob_str = f" ({n_train} probs)" if n_train > 1 else ""
                print(
                    f"Epoch {epoch+1:4d} | Train Loss: {epoch_loss:.3e}{loss_detail_str}{val_str}{prob_str} | Time: {elapsed:.2f}s"
                )

            # Evaluate L2 error every 100 epochs
            if (epoch + 1) % 100 == 0:
                self.model.eval()
                for prob_idx in train_problems_indices:
                    pred = self.predict(problem_idx=prob_idx)
                    gt = eval_ground_truth[prob_idx]
                    if self.is_mixed:
                        # pred and gt are both complex arrays: [A_complex | phi_complex]
                        # Compare them directly (no real/imag split needed)
                        fem_solver = self.all_fem_solvers[prob_idx]
                        n_A = fem_solver.n_dofs_A
                        n_phi = fem_solver.n_dofs_phi
                        a_pred = pred[:n_A]
                        a_true = gt[:n_A]
                        free_mask = fem_solver._free_dofs_mask()
                        free_mask_phi = free_mask[n_A:].cpu().numpy()
                        phi_pred = pred[n_A : n_A + n_phi][free_mask_phi]
                        phi_true = gt[n_A : n_A + n_phi][free_mask_phi]
                        l2_A = np.linalg.norm(a_pred - a_true) / (
                            np.linalg.norm(a_true) + 1e-30
                        )
                        l2_phi = np.linalg.norm(phi_pred - phi_true) / (
                            np.linalg.norm(phi_true) + 1e-30
                        )
                        l2_total = np.linalg.norm(pred - gt) / (
                            np.linalg.norm(gt) + 1e-30
                        )
                        self.logger.log_training_l2(
                            epoch + 1,
                            prob_idx,
                            {
                                "l2_total": l2_total,
                                "l2_A": l2_A,
                                "l2_phi": l2_phi,
                            },
                        )
                        self.logger.log_evaluation(
                            l2_total, f"l2_total_p{prob_idx}", append=True
                        )
                        self.logger.log_evaluation(
                            l2_A, f"l2_A_p{prob_idx}", append=True
                        )
                        self.logger.log_evaluation(
                            l2_phi, f"l2_phi_p{prob_idx}", append=True
                        )
                        print(
                            f"  [Eval] Epoch {epoch+1} | Problem {prob_idx+1} "
                            f"| L2 total: {l2_total:.6e} | L2 A: {l2_A:.6e} | L2 phi: {l2_phi:.6e}"
                        )
                    elif self.is_complex:
                        # pred and gt are complex arrays: [A_complex]
                        l2_error = np.linalg.norm(pred - gt) / (
                            np.linalg.norm(gt) + 1e-30
                        )
                        self.logger.log_training_l2(
                            epoch + 1,
                            prob_idx,
                            {"l2_A": l2_error},
                        )
                        self.logger.log_evaluation(
                            l2_error, f"l2_A_p{prob_idx}", append=True
                        )
                        print(
                            f"  [Eval] Epoch {epoch+1} | Problem {prob_idx+1} | L2 Error: {l2_error:.6e}"
                        )
                    else:
                        if len(pred) == len(gt):
                            l2_error = np.linalg.norm(pred - gt) / np.linalg.norm(gt)
                            self.logger.log_training_l2(
                                epoch + 1,
                                prob_idx,
                                {"l2_A": l2_error},
                            )
                            print(
                                f"  [Eval] Epoch {epoch+1} | Problem {prob_idx+1} | L2 Error: {l2_error:.6e}"
                            )
                            self.logger.log_evaluation(
                                l2_error, f"l2_A_p{prob_idx}", append=True
                            )
                self.model.train()
                self.logger.save()
            if epoch % self.config.get("save_interval", 1000) == 0:
                path_to_checkpoint = self.config.get(
                    "save_dir", "results/physics_informed_em"
                )
                model_path = f"{path_to_checkpoint}/pimgn_trained_model.pth"
                self.save_checkpoint(model_path, epoch)

            self.scheduler.step()

        print(f"MeshGraphNet EM {self.training_mode} training completed!")

    def validate(self, val_problems_indices):
        raise NotImplementedError("Validation not implemented")

    def predict(self, problem_idx=0):
        """Predict steady-state solution for a specific problem."""
        self.model.eval()

        problem = self.problems[problem_idx]
        fem_solver: FEMSolverEM = self.all_fem_solvers[problem_idx]

        # Use pre-created graph creator for this problem
        graph_creator = self.all_graph_creators[problem_idx]

        with torch.no_grad():
            # Free-node graph (cached on the device on the fast path)
            free_data, node_mapping, aux = self._free_graph(problem_idx)
            dirichlet_vals = getattr(problem, "dirichlet_values_array", None)

            # Predict the unconstrained field A_tilde and enforce A = r_hat * A_tilde.
            prediction_free = self.model.forward(free_data)
            prediction_free = self._apply_axis_regularized_ansatz(
                prediction_free,
                free_data.pos,
                problem,
            )

            # Reconstruct full solution
            free_idx = node_mapping["free_to_original"].detach().cpu().numpy()
            dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()

            n_total = int(node_mapping.get("n_original", problem.n_nodes))

            if problem.mixed:
                # Reconstruct A predictions for all nodes
                pred = prediction_free.detach().cpu().numpy()  # [N_free, 4]

                prediction_full_Areal = np.zeros(n_total, dtype=np.float64)
                prediction_full_Aimag = np.zeros(n_total, dtype=np.float64)
                prediction_full_Areal[free_idx] = pred[:, 0]
                prediction_full_Aimag[free_idx] = pred[:, 1]

                # Enforce Dirichlet BCs on A
                if dirichlet_vals is not None:
                    dirichlet_vals_real = (
                        dirichlet_vals[dirichlet_mask].real
                        if np.iscomplexobj(dirichlet_vals)
                        else dirichlet_vals[dirichlet_mask]
                    )
                    prediction_full_Areal[dirichlet_mask] = dirichlet_vals_real
                    prediction_full_Aimag[dirichlet_mask] = 0

                # Reconstruct phi predictions for all nodes (will extract coil-only later)
                prediction_full_phireal = np.zeros(n_total, dtype=np.float64)
                prediction_full_phiimag = np.zeros(n_total, dtype=np.float64)
                prediction_full_phireal[free_idx] = pred[:, 2]
                prediction_full_phiimag[free_idx] = pred[:, 3]

                # Extract phi values only for coil nodes (in FEM DOF order)
                coil_node_indices = fem_solver.coil_node_indices
                phi_real_dofs = prediction_full_phireal[
                    coil_node_indices
                ]  # [n_dofs_phi]
                phi_imag_dofs = prediction_full_phiimag[
                    coil_node_indices
                ]  # [n_dofs_phi]

                # Build full DOF vector in FEM format: [A_dofs | phi_dofs]
                # A is complex: A_real + 1j * A_imag
                A_complex = prediction_full_Areal + 1j * prediction_full_Aimag
                phi_complex = phi_real_dofs + 1j * phi_imag_dofs

                # Return as concatenated DOF vector matching FEM structure
                prediction_full = np.concatenate([A_complex, phi_complex])
            elif problem.complex:
                pred = prediction_free.detach().cpu().numpy()  # [N_free, 2]
                prediction_full_Areal = np.zeros(n_total, dtype=np.float64)
                prediction_full_Aimag = np.zeros(n_total, dtype=np.float64)
                prediction_full_Areal[free_idx] = pred[:, 0]
                prediction_full_Aimag[free_idx] = pred[:, 1]

                # Enforce Dirichlet BCs on A
                if dirichlet_vals is not None:
                    dirichlet_vals_real = (
                        dirichlet_vals[dirichlet_mask].real
                        if np.iscomplexobj(dirichlet_vals)
                        else dirichlet_vals[dirichlet_mask]
                    )
                    prediction_full_Areal[dirichlet_mask] = dirichlet_vals_real
                    prediction_full_Aimag[dirichlet_mask] = 0

                prediction_full = prediction_full_Areal + 1j * prediction_full_Aimag
            else:
                prediction_full = np.zeros(n_total, dtype=np.float64)
                pred = prediction_free.detach().cpu().numpy()  # [N_free, 2]
                prediction_full[free_idx] = pred[:, 0]
                if dirichlet_vals is not None:
                    prediction_full[dirichlet_mask] = dirichlet_vals[dirichlet_mask]

        return prediction_full

    def evaluate_with_ground_truth(self, problem_indices=None):
        """
        Evaluate the trained model against ground truth FEM solution.

        This generates ground truth data and compares with PIMGN predictions.
        """
        if problem_indices is None:
            problem_indices = range(len(self.problems))

        print("Evaluating PIMGN-EM on multiple problems...")

        all_errors = []
        all_predictions = []
        all_ground_truth = []

        for i, problem_idx in enumerate(problem_indices):
            print(f"Evaluating problem {problem_idx + 1}...")

            problem = self.problems[problem_idx]
            fem_solver = self.all_fem_solvers[problem_idx]

            # Generate ground truth using FEM
            if problem.mixed:
                gfA, gfPhi, r1 = fem_solver.solve_mixed_em(problem)
                # Extract DOF values from GridFunctions to match prediction format
                A_dofs = np.array(gfA.vec, dtype=np.complex128)
                phi_dofs = np.array(gfPhi.vec, dtype=np.complex128)
                ground_truth = np.concatenate([A_dofs, phi_dofs])
            elif problem.complex:
                gfA = fem_solver.solve(problem)
                ground_truth = np.array(gfA, dtype=np.complex128)
            else:
                ground_truth = fem_solver.solve(problem)

            # Get prediction from trained model
            prediction = self.predict(problem_idx=problem_idx)

            # Compute error
            if len(prediction) == len(ground_truth):
                if self.is_mixed:
                    n_A = fem_solver.n_dofs_A
                    n_phi = fem_solver.n_dofs_phi
                    a_pred = prediction[:n_A]
                    a_true = ground_truth[:n_A]
                    free_mask = fem_solver._free_dofs_mask()
                    free_mask_phi = free_mask[n_A:].cpu().numpy()
                    phi_pred = prediction[n_A : n_A + n_phi][free_mask_phi]
                    phi_true = ground_truth[n_A : n_A + n_phi][free_mask_phi]
                    l2_A = np.linalg.norm(a_pred - a_true) / (
                        np.linalg.norm(a_true) + 1e-30
                    )
                    l2_phi = np.linalg.norm(phi_pred - phi_true) / (
                        np.linalg.norm(phi_true) + 1e-30
                    )
                    l2_error = np.linalg.norm(prediction - ground_truth) / (
                        np.linalg.norm(ground_truth) + 1e-30
                    )
                    # max_error = np.max(np.abs(prediction - ground_truth))
                    print(
                        f"Problem {problem_idx + 1} - L2 total: {l2_error:.6f} | L2 A: {l2_A:.6f} | L2 phi: {l2_phi:.6f}"
                    )
                elif self.is_complex:
                    l2_error = np.linalg.norm(prediction - ground_truth) / (
                        np.linalg.norm(ground_truth) + 1e-30
                    )
                    max_error = np.max(np.abs(prediction - ground_truth))
                    print(
                        f"Problem {problem_idx + 1} - L2 error: {l2_error:.6f}, Max error: {max_error:.6f}"
                    )
                else:
                    l2_error = np.linalg.norm(
                        prediction - ground_truth
                    ) / np.linalg.norm(ground_truth)
                    max_error = np.max(np.abs(prediction - ground_truth))
                    print(
                        f"Problem {problem_idx + 1} - L2 error: {l2_error:.6f}, Max error: {max_error:.6f}"
                    )
                all_errors.append(l2_error)
                all_predictions.append(prediction)
                all_ground_truth.append(ground_truth)
            else:
                print(
                    f"Warning: Size mismatch: pred={len(prediction)}, true={len(ground_truth)}"
                )

        # Overall statistics
        if all_errors:
            avg_error = np.mean(all_errors)
            print(f"\nOverall - Average L2 error: {avg_error:.6f}")

            self.logger.log_evaluation(all_errors, "l2_errors_per_problem")
            self.logger.log_evaluation(avg_error, "mean_l2_error")

        return all_predictions, all_ground_truth, all_errors

    def evaluate(self, problem_indices=None):
        """Evaluate the trained model on specified problems."""
        if problem_indices is None:
            problem_indices = range(len(self.problems))

        print("Evaluating model...")

        all_errors = []
        for prob_idx in problem_indices:
            print(f"Evaluating problem {prob_idx + 1}...")

            # Get prediction for this problem
            prediction = self.predict(problem_idx=prob_idx)

            # If we have ground truth, compute errors
            if self.all_ground_truth is not None:
                ground_truth = self.all_ground_truth[prob_idx]

                # Compute error
                l2_error = np.linalg.norm(prediction - ground_truth) / np.linalg.norm(
                    ground_truth
                )
                max_error = np.max(np.abs(prediction - ground_truth))
                all_errors.append(l2_error)
                print(
                    f"Problem {prob_idx + 1} - L2 error: {l2_error:.6f}, Max error: {max_error:.6f}"
                )
            else:
                print(
                    f"Problem {prob_idx + 1} - Prediction completed (no ground truth for comparison)"
                )

        # Overall statistics
        if all_errors:
            avg_error = np.mean(all_errors)
            print(f"\nOverall - Average L2 error: {avg_error:.6f}")

            self.logger.log_evaluation(all_errors, "l2_errors_per_problem")
            self.logger.log_evaluation(avg_error, "mean_l2_error")

        return all_errors

    def save_logs(self, filename="training_log.json"):
        self.logger.save(filename)

    def save_checkpoint(self, path: str, epoch: int):
        """Save a full checkpoint including model, optimizer, and scheduler state."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "losses": self.losses,
            "val_losses": self.val_losses,
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to: {path}")


def _run_experiment(
    problems: List[MeshProblemEM],
    config,
    experiment_name: str,
    train_indices=None,
    val_indices=None,
):
    """Run a PIMGN-EM experiment on one or more problems.

    Args:
        problems: List of MeshProblemEM instances to train on.
        config: Training configuration dict.
        experiment_name: Human-readable name for logging.
        train_indices: Indices into ``problems`` to use for training.
                       Defaults to all problems.
        val_indices: Optional indices for validation problems.
    """
    print("=" * 60)
    print(f"PIMGN TEST - {experiment_name.upper()}")
    print("=" * 60)

    save_path = config.get("save_dir", "results/physics_informed")
    os.makedirs(save_path, exist_ok=True)

    if train_indices is None:
        train_indices = list(range(len(problems)))

    trainer = PIMGNTrainerEM(problems, config)

    print(
        f"\nStarting {trainer.training_mode} training on {len(train_indices)} problem(s)..."
    )
    trainer.train(
        train_problems_indices=train_indices,
        val_problems_indices=val_indices,
    )

    print("\nEvaluating trained PIMGN...")
    last_residuals = getattr(trainer, "last_residuals", None)
    if last_residuals is not None:
        trainer.logger.log_evaluation(
            np.atleast_1d(np.abs(last_residuals)).tolist(),
            "residuals_per_time_step_abs",
        )
    else:
        print(
            "Note: No `last_residuals` available (training may have been skipped due to resume epoch >= configured epochs)."
        )

    # Evaluate and export results for every training problem
    try:
        predictions, ground_truth, errors = trainer.evaluate_with_ground_truth(
            problem_indices=train_indices
        )

        print("Exporting results...")
        for i, prob_idx in enumerate(train_indices):
            problem = problems[prob_idx]
            vtk_suffix = f"_p{prob_idx}" if len(train_indices) > 1 else ""
            if problem.complex:
                trainer.all_fem_solvers[prob_idx].export_to_vtk_complex(
                    ground_truth[i],
                    predictions[i],
                    filename=f"{save_path}/vtk/result_complex{vtk_suffix}",
                    suffix=vtk_suffix,
                )
            elif problem.mixed:
                trainer.all_fem_solvers[prob_idx].export_to_vtk_mixed(
                    ground_truth[i],
                    predictions[i],
                    filename=f"{save_path}/vtk/result_mixed{vtk_suffix}",
                )
            else:
                trainer.all_fem_solvers[prob_idx].export_to_vtk(
                    ground_truth[i],
                    predictions[i],
                    filename=f"{save_path}/vtk/result{vtk_suffix}",
                )
    except Exception as e:
        print(f"Ground truth evaluation failed: {e}")

    print("MeshGraphNet EM test completed!")
    print(f"Results saved to: {save_path}")
    trainer.save_logs()

    model_path = f"{save_path}/pimgn_trained_model.pth"
    trainer.save_checkpoint(model_path, epoch=config["epochs"] - 1)
    print(f"Trained model saved to: {model_path}")

    return trainer


# Backward-compatible alias
def _run_single_problem_experiment(
    problem: MeshProblemEM, config, experiment_name: str
):
    """Convenience wrapper for a single-problem experiment."""
    return _run_experiment([problem], config, experiment_name, train_indices=[0])


def train_pimgn_on_single_problem(resume_from: str = None):
    problem = create_em_problem()
    config = {
        "epochs": 1000,
        "lr": 1e-4,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/test_em_problem",
        "resume_from": resume_from,  # Path to checkpoint to resume from
        "data_weight": 0.0,
    }
    _run_single_problem_experiment(problem, config, "First order EM")


def train_pimgn_em_complex(resume_from: str = None):
    problem = create_em_problem_complex()
    config = {
        "epochs": 5000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/test_em_problem_complex",
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, "First order EM Complex")


def train_pimgn_magnetostatics(resume_from: str = None, coils=1):
    if coils == 1:
        problem = magnetostatic_problem_4(winding_count=1)
        save_dir = "results/physics_informed/magnetostatics_billet_1_rect_coil"
    elif coils == 2:
        problem = magnetostatic_problem_4(winding_count=2)
        save_dir = "results/physics_informed/magnetostatics_billet_2_rect_coil"
    else:
        raise ValueError("Invalid number of coils. Must be 1 or 2.")
    config = {
        "epochs": 50000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": save_dir,
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, "Magnetostatics")


def train_pimgn_eddy_current(resume_from: str = None, coils=1):
    if coils == 1:
        problem = eddy_current_problem_1()
        save_dir = "results/physics_informed/eddy_current_problem_1_rect_coil"
    elif coils == 2:
        problem = eddy_current_problem_2()
        save_dir = "results/physics_informed/eddy_current_problem_2_rect_coil"
    else:
        raise ValueError("Invalid number of coils. Must be 1 or 2.")
    config = {
        "epochs": 5000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": save_dir,
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, "Eddy Current")


def train_pimgn_eddy_current_different_currents(resume_from: str = None):
    freq_range = np.arange(2000, 6000, 1000)
    current_range = np.arange(2000, 6000, 1000)
    all_ranges = np.array(np.meshgrid(current_range, freq_range)).T.reshape(-1, 2)
    problems = [
        eddy_current_problem_different_currents(current=current, frequency=freq) for current, freq in all_ranges
    ]
    config = {
        "epochs": 10000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/eddy_current_problem_freqs_currents",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch (paper uses 2)
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    # _run_single_problem_experiment(problem, config, f"Eddy Current (Current: {current})")
    _run_experiment(
        problems,
        config,
        "Eddy Current with Different Currents",
        train_indices=list(range(len(problems))),
    )

def train_team_36(resume_from: str = None):
    problem = em_team_36_problem()
    config = {
        "epochs": 100000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_team_36_problem",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, f"EM Team 36 Problem")

def test_boundary_layers(resume_from: str = None):
    problem = test_boundary_layer()
    config = {
        "epochs": 13000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_boundary_layer_test",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, f"EM Boundary Layer Test")

def train_different_air_gap(resume_from: str = None):
    problems = [
        em_different_geometries(coil_inner_diameter=a) for a in [50e-3, 45e-3, 40e-3, 60e-3]
    ]
    config = {
        "epochs": 10000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_different_air_gaps",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        "EM Problem with Different Air Gaps",
        train_indices=list(range(len(problems))),
    )

def train_different_coil_offset(resume_from: str = None):
    problems = [
        em_different_geometries(y_offset=a) for a in [0, 25e-3, -25e-3, 10e-3, -10e-3]
    ]
    config = {
        "epochs": 10000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_different_coil_offsets",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        "EM Problem with Different Coil Offsets",
        train_indices=list(range(len(problems))),
    )

def train_different_aspect_ratios(resume_from: str = None):
    problems = [
        em_different_geometries(height=70e-3, diameter=30e-3, coil_inner_diameter=50e-3),  # Baseline
        em_different_geometries(height=50e-3, diameter=30e-3, coil_inner_diameter=50e-3),  # Shorter
        em_different_geometries(height=90e-3, diameter=30e-3, coil_inner_diameter=50e-3),  # Taller
        em_different_geometries(height=70e-3, diameter=20e-3, coil_inner_diameter=50e-3),  # Narrower
        em_different_geometries(height=70e-3, diameter=40e-3, coil_inner_diameter=50e-3),  # Wider
        em_different_geometries(height=50e-3, diameter=20e-3, coil_inner_diameter=50e-3),  # Shorter + Narrower
        em_different_geometries(height=90e-3, diameter=40e-3, coil_inner_diameter=50e-3),  # Taller + Wider
        em_different_geometries(height=50e-3, diameter=40e-3, coil_inner_diameter=50e-3),  # Shorter + Wider
    ]
    config = {
        "epochs": 10000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_different_aspect_ratios",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        "EM Problem with Different Aspect Ratios",
        train_indices=list(range(len(problems))),
    )

def train_different_mu_r(mu_r, resume_from: str = None):
    problem = eddy_current_problem_different_mu_r(mu_r_workpiece=mu_r)
    config = {
        "epochs": 50000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": f"results/physics_informed/em_different_mu_r/mu_r_{mu_r}",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, f"EM Problem with mu_r={mu_r}")

def train_different_mu_r_all(resume_from: str = None):
    mu_r_values = [1, 10, 50, 100]
    problems = [
        eddy_current_problem_different_mu_r(mu_r_workpiece=mu_r) for mu_r in mu_r_values
    ]
    config = {
        "epochs": 50000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": f"results/physics_informed/em_different_mu_r/all_mu_r",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        f"EM Problem with Different mu_r",
        train_indices=list(range(len(problems))),
    )

def train_em_aluminum(resume_from: str = None):
    problem = eddy_current_problem_different_mu_r(mu_r_workpiece=1, sigma_workpiece=37037037, a_star=2e-3)
    config = {
        "epochs": 50000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": f"results/physics_informed/em_aluminum",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_single_problem_experiment(problem, config, f"EM Problem with Aluminum")

def _sample_mu_r_sigma_latin_hypercube(
    n_samples: int,
    mu_r_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    seed: int | None = 42,
    log_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate LHS samples for physical mu_r and sigma_workpiece values."""
    from scipy.stats import qmc

    bounds = np.array([mu_r_bounds, sigma_bounds], dtype=np.float64)
    if np.any(bounds[:, 0] <= 0.0) or np.any(bounds[:, 1] <= 0.0):
        raise ValueError("mu_r_bounds and sigma_bounds must be positive.")

    sampling_bounds = np.log10(bounds) if log_scale else bounds
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    scaled_samples = qmc.scale(
        unit_samples,
        sampling_bounds[:, 0],
        sampling_bounds[:, 1],
    )
    if log_scale:
        scaled_samples = np.power(10.0, scaled_samples)

    return scaled_samples[:, 0], scaled_samples[:, 1]


def train_different_mu_r_and_sigma(resume_from: str = None):
    mu_r_values = np.array([1, 10, 50, 100], dtype=np.float64)
    sigma_values = np.array([1.3, 3, 6, 15], dtype=np.float64) * 1e6  # S/m
    n_samples = 20
    lhs_seed = 42
    # mu_r_samples, sigma_samples = _sample_mu_r_sigma_latin_hypercube(
    #     n_samples=n_samples,
    #     mu_r_bounds=(float(mu_r_values.min()), float(mu_r_values.max())),
    #     sigma_bounds=(float(sigma_values.min()), float(sigma_values.max())),
    #     seed=lhs_seed,
    #     log_scale=False,
    # )
    # parameter_samples = [
    #     {
    #         "sample_idx": idx,
    #         "mu_r_workpiece": float(mu_r),
    #         "sigma_workpiece": float(sigma),
    #     }
    #     for idx, (mu_r, sigma) in enumerate(zip(mu_r_samples, sigma_samples))
    # ]
    # print("Latin Hypercube training samples:")
    # for sample in parameter_samples:
    #     print(
    #         f"  {sample['sample_idx']:02d}: "
    #         f"mu_r={sample['mu_r_workpiece']:.6g}, "
    #         f"sigma={sample['sigma_workpiece']:.6e} S/m"
    #     )

    parameter_samples_grid = np.array(np.meshgrid(mu_r_values, sigma_values)).T.reshape(-1, 2)
    parameter_samples = [
        {
            "sample_idx": idx,
            "mu_r_workpiece": float(mu_r),
            "sigma_workpiece": float(sigma),
        } for idx, (mu_r, sigma) in enumerate(parameter_samples_grid)
    ]
    problems = []
    for sample in parameter_samples:
        problem = eddy_current_problem_different_mu_r(
            mu_r_workpiece=sample["mu_r_workpiece"],
            sigma_workpiece=sample["sigma_workpiece"],
        )
        problem.problem_id = sample["sample_idx"]
        problems.append(problem)

    config = {
        "epochs": 14000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_different_mu_r_sigma",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch
        # "lhs_seed": lhs_seed,
        # "parameter_samples": parameter_samples,
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        "EM Problem with LHS mu_r and sigma",
        train_indices=list(range(len(problems))),
    )

def train_different_geometeries(resume_from: str = None):
    # problems = [
    #     em_different_geometries(coil_inner_diameter=a) for a in [50e-3, 45e-3, 40e-3, 60e-3]
    # ] + [
    #     em_different_geometries(y_offset=a) for a in [0, 25e-3, -25e-3, 10e-3, -10e-3]
    # ] + [
    #     em_different_geometries(height=70e-3, diameter=30e-3, coil_inner_diameter=50e-3),  # Baseline
    #     em_different_geometries(height=50e-3, diameter=30e-3, coil_inner_diameter=50e-3),  # Shorter
    #     em_different_geometries(height=90e-3, diameter=30e-3, coil_inner_diameter=50e-3),  # Taller
    #     em_different_geometries(height=70e-3, diameter=20e-3, coil_inner_diameter=50e-3),  # Narrower
    #     em_different_geometries(height=70e-3, diameter=40e-3, coil_inner_diameter=50e-3),  # Wider
    #     em_different_geometries(height=50e-3, diameter=20e-3, coil_inner_diameter=50e-3),  # Shorter + Narrower
    #     em_different_geometries(height=90e-3, diameter=40e-3, coil_inner_diameter=50e-3),  # Taller + Wider
    #     em_different_geometries(height=50e-3, diameter=40e-3, coil_inner_diameter=50e-3),  # Shorter + Wider
    # ]
    from scipy.stats import qmc

    n_samples = 50
    lhs_seed = 42
    geometry_bounds = np.array(
        [
            [40e-3, 60e-3],  # coil_inner_diameter
            [-25e-3, 25e-3],  # y_offset
            [50e-3, 90e-3],  # height
            [20e-3, 40e-3],  # diameter
        ],
        dtype=np.float64,
    )
    sampler = qmc.LatinHypercube(d=geometry_bounds.shape[0], seed=lhs_seed)
    geometry_samples = qmc.scale(
        sampler.random(n=n_samples),
        geometry_bounds[:, 0],
        geometry_bounds[:, 1],
    )
    problems = []
    for idx, (coil_inner_diameter, y_offset, height, diameter) in enumerate(
        geometry_samples
    ):
        problem = em_different_geometries(
            coil_inner_diameter=float(coil_inner_diameter),
            y_offset=float(y_offset),
            height=float(height),
            diameter=float(diameter),
        )
        problem.problem_id = idx
        problems.append(problem)

    config = {
        "epochs": 10000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": "results/physics_informed/em_different_geometries",
        "enforce_axis_regularity": True,
        "data_weight": 0.0,
        "batch_size": 2,  # Number of problems per mini-batch
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        "EM Problem with LHS Geometries",
        train_indices=list(range(len(problems))),
    )

def train_different_mu_r_and_sigma_ablation_study(resume_from: str = None, num_training_pnts: int = 2, physics_loss: bool = True):
    if num_training_pnts == 2:
        values = [(1, 1.3e6), (100, 15e6)]
    elif num_training_pnts == 4:
        values = [
            (1, 1.3e6),
            (1, 15e6),
            (100, 1.3e6),
            (100, 15e6),
        ]
    elif num_training_pnts == 8:
        values = [
            (1, 1.3e6),
            (1, 3e6),
            (1, 6e6),
            (1, 15e6),
            (100, 1.3e6),
            (100, 15e6),
            (10, 1.3e6),
            (50, 1.3e6),
        ]
    elif num_training_pnts == 16:
        mu_r_values = [1, 10, 50, 100]
        sigma_values = np.array([1.3, 3, 6, 15]) * 1e6
        values = np.array(np.meshgrid(mu_r_values, sigma_values)).T.reshape(-1, 2)
    else:
        raise ValueError("Invalid number of training points. Must be 2, 4, 8, or 16.")
    problems = []
    for idx, (mu_r, sigma) in enumerate(values):
        problem = eddy_current_problem_different_mu_r(
            mu_r_workpiece=mu_r,
            sigma_workpiece=sigma,
        )
        problem.problem_id = idx
        problems.append(problem)

    config = {
        "epochs": 10000,
        "lr": 1e-3,
        "generate_ground_truth_for_validation": False,
        "save_dir": f"results/physics_informed/em_ablation_{num_training_pnts}_pnts_{'physics' if physics_loss else 'data'}",
        "enforce_axis_regularity": True,
        "training_mode": "physics" if physics_loss else "data",
        "data_weight": 0.0 if physics_loss else 1.0,
        "physics_loss": physics_loss,
        "batch_size": 2,  # Number of problems per mini-batch
        "resume_from": resume_from,  # Path to checkpoint to resume from
    }
    _run_experiment(
        problems,
        config,
        f"EM Problem with Different mu_r and sigma - Ablation {num_training_pnts} Training Points",
        train_indices=list(range(len(problems))),
    )

def ablation_study():
    # train_different_mu_r_and_sigma_ablation_study(num_training_pnts=2, physics_loss=False)
    # train_different_mu_r_and_sigma_ablation_study(num_training_pnts=4, physics_loss=False)
    # train_different_mu_r_and_sigma_ablation_study(num_training_pnts=8, physics_loss=False)
    # train_different_mu_r_and_sigma_ablation_study(num_training_pnts=16, physics_loss=False)
    train_different_mu_r_and_sigma_ablation_study(
        resume_from="results/physics_informed/em_ablation_2_pnts_physics/pimgn_trained_model.pth",
        num_training_pnts=2,
        physics_loss=True
    )
    # train_different_mu_r_and_sigma_ablation_study(num_training_pnts=4, physics_loss=True)
    # train_different_mu_r_and_sigma_ablation_study(num_training_pnts=8, physics_loss=True)

# def train_pimgn_em_mixed(resume_from: str = None):
#     problem = create_em_mixed()
#     config = {
#         "epochs": 1010,
#         "lr": 1e-3,
#         "generate_ground_truth_for_validation": False,
#         "save_dir": "results/physics_informed/test_em_problem_mixed",
#         "resume_from": resume_from,  # Path to checkpoint to resume from
#         "save_interval": 1000,  # Save checkpoint every N epochs
#         # Phi weight for balanced loss: increase if phi doesn't converge
#         # phi_weight=10 means phi loss contributes 10x more to total loss
#         "phi_weight": 0.1,
#         # Data supervision to avoid trivial solutions (u approx 0)
#         # The A equation is homogeneous - physics loss alone sometimes allows u=0
#         # Data supervision guides to correct solution, then decays
#         "data_weight": 0.0,  # Initial data supervision weight
#         "data_weight_decay": 0.9995,  # Decay per epoch (0.9995^1000 approx 0.6)
#     }
#     _run_single_problem_experiment(problem, config, "First order EM Mixed")


# def train_pimgn_em_multi(resume_from: str = None):
#     """Train PIMGN-EM on multiple problems simultaneously."""
#     # Create a list of problems with different configurations
#     problems = [
#         create_em_mixed(i_coil=1000, h_workpiece=8e-3, h_air=0.3, h_coil=3e-3),
#         create_em_mixed(i_coil=2000, h_workpiece=8e-3, h_air=0.3, h_coil=3e-3),
#         create_em_mixed(i_coil=3000, h_workpiece=8e-3, h_air=0.3, h_coil=3e-3),
#     ]
#     # Assign unique problem IDs
#     for i, p in enumerate(problems):
#         p.problem_id = i

#     config = {
#         "epochs": 20000,
#         "lr": 1e-3,
#         "generate_ground_truth_for_validation": False,
#         "save_dir": "results/physics_informed/test_em_multi",
#         "resume_from": resume_from,
#         "save_interval": 1000,
#         "phi_weight": 0.1,
#         "data_weight": 0.0,
#         "data_weight_decay": 0.9995,
#     }
#     train_indices = list(range(len(problems)))
#     _run_experiment(
#         problems, config, "Multi-problem EM Mixed", train_indices=train_indices
#     )


if __name__ == "__main__":
    # train_pimgn_on_single_problem()
    # train_pimgn_em_complex()
    # train_pimgn_em_mixed()
    # train_pimgn_em_multi()
    # train_pimgn_magnetostatics(coils=1, resume_from="results/physics_informed/magnetostatics_billet_1_rect_coil/pimgn_trained_model.pth")
    # train_pimgn_magnetostatics(coils=2, resume_from="results/physics_informed/magnetostatics_billet_2_rect_coil/pimgn_trained_model.pth")
    # train_pimgn_eddy_current(resume_from=None, coils=1)
    # train_pimgn_eddy_current(resume_from=None, coils=2)
    # train_pimgn_eddy_current_different_currents()
    # train_team_36(resume_from="results/physics_informed/em_team_36_problem/pimgn_trained_model.pth")
    # test_boundary_layers(resume_from="results/physics_informed/em_boundary_layer_test/pimgn_trained_model.pth")
    # train_different_mu_r(mu_r=1, resume_from="results/physics_informed/em_different_mu_r/mu_r_1/pimgn_trained_model.pth")
    # train_different_mu_r(mu_r=10, resume_from="results/physics_informed/em_different_mu_r/mu_r_10/pimgn_trained_model.pth")
    # train_different_mu_r(mu_r=50, resume_from="results/physics_informed/em_different_mu_r/mu_r_50/pimgn_trained_model.pth")
    # train_different_mu_r(mu_r=100)
    # train_different_mu_r_all(resume_from=None)
    # train_different_mu_r_and_sigma(resume_from="results/physics_informed/em_different_mu_r_sigma/pimgn_trained_model.pth")
    # train_em_aluminum(resume_from="results/physics_informed/em_aluminum/pimgn_trained_model.pth")
    # train_different_air_gap()
    # train_different_coil_offset()
    # train_different_aspect_ratios()
    # ablation_study()
    train_different_geometeries()
