import numpy as np
import os
import tempfile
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
    from .fem import FEMSolver
    from .graph_creator import GraphCreator
    from .containers import TimeConfig, MeshConfig, MeshProblem
    from .fast_physics import (
        FastThermalResidual, ThermalGraphCache, configure_runtime,
        make_lr_lambda, seed_everything,
    )
except ImportError:
    from logger import TrainingLogger
    from meshgraphnet import MeshGraphNet
    from fem import FEMSolver
    from graph_creator import GraphCreator
    from containers import TimeConfig, MeshConfig, MeshProblem
    from fast_physics import (
        FastThermalResidual, ThermalGraphCache, configure_runtime,
        make_lr_lambda, seed_everything,
    )
from torch_geometric.data import Data, Batch


def _load_checkpoint(path: str | Path, device: torch.device):
    """Load trusted training checkpoint and raise actionable error if file is corrupt."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        try:
            return torch.load(path, map_location=device)
        except RuntimeError as exc:
            if "failed finding central directory" in str(exc):
                raise RuntimeError(
                    f"Checkpoint at {path} is corrupted or incomplete. "
                    "PyTorch could not read zip central directory. "
                    "Replace file with valid checkpoint or retrain model to regenerate it."
                ) from exc
            raise
    except RuntimeError as exc:
        if "failed finding central directory" in str(exc):
            raise RuntimeError(
                f"Checkpoint at {path} is corrupted or incomplete. "
                "PyTorch could not read zip central directory. "
                "Replace file with valid checkpoint or retrain model to regenerate it."
            ) from exc
        raise


def _atomic_torch_save(obj, path: str | Path) -> None:
    """Write checkpoint atomically so interrupted saves do not leave partial zip files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)

        torch.save(obj, temp_path)
        os.replace(temp_path, path)
    except Exception:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise


class PIMGNTrainer:
    """Trainer for Physics-Informed MeshGraphNet (PIMGN)."""

    def __init__(self, problems: List[MeshProblem] | MeshProblem, config: dict):
        if isinstance(problems, MeshProblem):
            problems = [problems]

        self.problems = problems
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # config["seed"]: fixes initialisation, shuffling and noise (None: unseeded).
        seed_everything(config.get("seed"))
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

        # Time bundling configuration
        self.time_window = config.get("time_window", 20)

        self.noise_sigma = config.get("noise_sigma", 1e-2)

        # Norm of the thermal residual: "jacobi" (default), "energy" or "l2", see
        # FastThermalResidual. The last two need the fast path.
        self.thermal_loss = str(config.get("thermal_loss", "jacobi")).lower()
        if self.thermal_loss != "jacobi" and not config.get("fast_path", True):
            raise ValueError("thermal_loss other than 'jacobi' needs the fast path.")

        # Gradient clipping: norm limit, or None / 0 to switch it off.
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self._grad_exceeded = None  # steps of this epoch whose norm was above the limit
        self._grad_steps = 0

        # Random source scaling (label-free): every epoch, each problem's volumetric source
        # is multiplied by a factor drawn from source_scale_range, in the graph input and in
        # the loss, for its whole trajectory. The factor is uniform in s^(1/power): power 2
        # with s = (I / I_ref)^2 is uniform in the coil current I.
        rng = config.get("source_scale_range", None)
        self.source_scale_range = None if rng is None else (float(rng[0]), float(rng[1]))
        self.source_scale_power = float(config.get("source_scale_power", 1.0))
        # Divide each problem's loss by the (scaled) strength of its source, squared, so that
        # weakly heated settings count as much as strongly heated ones.
        self.source_weighting = bool(config.get("source_weighting", False))
        self._source_scale = {}  # problem index -> factor of the current epoch
        self._source_rms = {}
        self._source_rms_ref = None
        # Source features: "log10" (default) or "linear" in q / source_ref.
        source_feature = str(config.get("source_feature", "log10")).lower()
        if source_feature not in {"log10", "linear"}:
            raise ValueError("source_feature must be 'log10' or 'linear'.")
        source_ref = None
        if source_feature == "linear":
            source_ref = config.get("source_ref", None)
            if source_ref is None:
                source_ref = max(
                    (float(np.abs(np.asarray(p.source_function)).max())
                     for p in problems if getattr(p, "source_function", None) is not None),
                    default=1.0,
                )
            source_ref = float(source_ref)
            config["source_ref"] = source_ref  # needed again to evaluate the checkpoint
        if self.source_scale_range is not None:
            if source_feature != "linear" or not config.get("fast_path", True):
                raise ValueError(
                    "source_scale_range needs source_feature='linear' and the fast path."
                )
            if not 0 < self.source_scale_range[0] <= self.source_scale_range[1]:
                raise ValueError("source_scale_range must satisfy 0 < low <= high.")
            if config["data_loss"]:
                raise ValueError("source_scale_range has no labels: physics loss only.")

        # Create FEM solvers for physics-informed loss computation for all problems
        self.all_fem_solvers: List[FEMSolver] = []
        for problem in problems:
            fem_solver = FEMSolver(
                problem.mesh, order=problem.mesh_config.order, problem=problem
            )
            self.all_fem_solvers.append(fem_solver)

        # Pre-create GraphCreator instances for all problems (avoid re-creation each step)
        self.all_graph_creators: List[GraphCreator] = []
        for i, problem in enumerate(problems):
            gc = GraphCreator(
                mesh=problem.mesh,
                n_neighbors=2,
                dirichlet_names=problem.mesh_config.dirichlet_boundaries,
                neumann_names=getattr(problem.mesh_config, "neumann_boundaries", []),
                robin_names=getattr(problem.mesh_config, "robin_boundaries", []),
                connectivity_method="fem",
                fes=self.all_fem_solvers[i].fes,
            )
            gc.source_ref = source_ref
            self.all_graph_creators.append(gc)

        # Prepare sample data to determine input/output dimensions using first problem
        first_problem = problems[0]
        graph_creator = self.all_graph_creators[0]

        # Create sample graph to get dimensions
        material_field = getattr(first_problem, "material_field", None)
        neumann_vals = getattr(first_problem, "neumann_values_array", None)
        dirichlet_vals = getattr(first_problem, "dirichlet_values_array", None)
        robin_vals = getattr(first_problem, "robin_values_array", None)
        source_vals = getattr(first_problem, "source_function", None)
        k_table_ref = getattr(first_problem, "k_table_ref_values", None)
        # For temp-dependent k, evaluate k at initial T for the sample graph
        k_table = getattr(first_problem, "k_table", None)
        if k_table is not None:
            material_field = k_table.evaluate_array(first_problem.initial_condition)
        sample_data, aux = graph_creator.create_graph(
            T_current=first_problem.initial_condition,
            t_scalar=0.0,
            material_node_field=material_field,
            neumann_values=neumann_vals,
            dirichlet_values=dirichlet_vals,
            robin_values=robin_vals,
            source_values=source_vals,
            k_table_ref_values=k_table_ref,
        )

        # Use workpiece subgraph if applicable, otherwise free-node subgraph
        wp_mask = getattr(first_problem, "wp_node_mask", None)
        if wp_mask is not None:
            free_node_data, mapping, new_aux = graph_creator.create_workpiece_subgraph(
                data=sample_data, aux=aux, wp_node_mask=wp_mask
            )
        else:
            free_node_data, mapping, new_aux = graph_creator.create_free_node_subgraph(
                data=sample_data, aux=aux
            )

        input_dim_node = free_node_data.x.shape[1]
        input_dim_edge = free_node_data.edge_attr.shape[1]
        output_dim = self.time_window  # Predict multiple time steps

        print(
            f"Input dimensions - Node: {input_dim_node}, Edge: {input_dim_edge}, Output: {output_dim}"
        )
        print(f"Time bundling window: {self.time_window}")
        print(f"Training on {len(problems)} problems")

        # Create MeshGraphNet model with temporal bundling
        self.model = MeshGraphNet(
            input_dim_node=input_dim_node,
            input_dim_edge=input_dim_edge,
            hidden_dim=int(config.get("hidden_dim", 128)),
            output_dim=output_dim,
            num_layers=int(config.get("num_layers", 12)),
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
        self.last_residuals = None
        self._last_data_loss = 0.0
        self._ground_truth_tensors = {}

        # Initialize logger
        save_dir = config.get("save_dir", "results/physics_informed")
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
        if resume_from and os.path.exists(resume_from):
            print(f"Resuming training from checkpoint: {resume_from}")
            checkpoint = _load_checkpoint(resume_from, self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                # Full checkpoint with optimizer state
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                self.start_epoch = checkpoint.get("epoch", 0) + 1
                self.losses = checkpoint.get("losses", [])
                self.val_losses = checkpoint.get("val_losses", [])
                print(f"Resumed from epoch {self.start_epoch}")
            else:
                # Just model weights (backward compatibility)
                self.model.load_state_dict(checkpoint)
                print(
                    "Loaded model weights only; epoch, optimizer, scheduler, and losses "
                    "were not restored. Training will start from epoch 0."
                )
        elif resume_from:
            print(
                f"Resume checkpoint not found: {resume_from}. "
                "Training will start from epoch 0."
            )

        # GPU fast path (graph cache, batched GPU physics loss, split first Linear).
        # Exact reformulation of the reference path; verified per problem on first use.
        self.fast_path = bool(config.get("fast_path", True))
        self._fast = {}
        configure_runtime(self.model, config, self.device)

        # Generate ground truth for validation
        if config.get("generate_ground_truth_for_validation", False):
            print("Generating ground truth for validation...")
            self.all_ground_truth = []
            for i, problem in enumerate(problems):
                print(f"Solving problem {i+1}/{len(problems)} for validation...")
                ground_truth = self.all_fem_solvers[i].solve_transient_problem(problem)
                self.all_ground_truth.append(ground_truth)
        else:
            self.all_ground_truth = None

    def _ground_truth_to_tensor(self, ground_truth) -> torch.Tensor:
        """Return transient thermal ground truth as [n_steps + 1, n_nodes]."""
        if ground_truth is None:
            raise ValueError(
                "Data-driven thermal training requires ground truth tensors. "
                "Use trainer.train(...), or pass ground_truth into train_step."
            )

        if isinstance(ground_truth, dict):
            if "T" in ground_truth:
                ground_truth = ground_truth["T"]
            elif "temperature" in ground_truth:
                ground_truth = ground_truth["temperature"]
            else:
                raise KeyError("Thermal ground truth dict must contain a 'T' tensor.")

        if torch.is_tensor(ground_truth):
            return ground_truth.to(device=self.device, dtype=torch.float64)

        return torch.tensor(
            np.asarray(ground_truth, dtype=np.float64),
            dtype=torch.float64,
            device=self.device,
        )

    def _compute_data_supervision_loss(
        self,
        predictions_bundled_free: torch.Tensor,
        ground_truth,
        node_mapping: dict,
        current_time: float,
        dt: float,
    ) -> torch.Tensor:
        """Compute normalized supervised loss for bundled temperature predictions."""
        ground_truth_tensor = self._ground_truth_to_tensor(ground_truth)
        if ground_truth_tensor.ndim != 2:
            raise ValueError(
                "Thermal ground truth must have shape [n_steps + 1, n_nodes]."
            )

        free_to_original = node_mapping["free_to_original"].to(
            device=self.device, dtype=torch.long
        )
        current_step_idx = int(round(float(current_time) / float(dt)))
        last_step_idx = ground_truth_tensor.shape[0] - 1
        target_indices = [
            min(current_step_idx + t_idx + 1, last_step_idx)
            for t_idx in range(self.time_window)
        ]
        target_indices_tensor = torch.tensor(
            target_indices, dtype=torch.long, device=self.device
        )

        target_full = ground_truth_tensor.index_select(0, target_indices_tensor)
        target_free = target_full.index_select(1, free_to_original).transpose(0, 1)
        prediction_free = predictions_bundled_free.to(dtype=torch.float64)

        sq_error = (prediction_free - target_free) ** 2
        target_scale = (target_free**2).mean().clamp_min(1e-10)
        return sq_error.mean() / target_scale

    def _is_workpiece_problem(self, problem_idx: int) -> bool:
        """Check if this problem uses workpiece-only domain."""
        problem = self.problems[problem_idx]
        return getattr(problem, "wp_node_mask", None) is not None

    def _create_subgraph(self, graph_creator, data, aux, problem_idx):
        """Create the appropriate subgraph (workpiece or free-node) based on problem type."""
        problem = self.problems[problem_idx]
        wp_mask = getattr(problem, "wp_node_mask", None)
        if wp_mask is not None:
            wp_data, node_mapping, wp_aux = graph_creator.create_workpiece_subgraph(
                data=data, aux=aux, wp_node_mask=wp_mask
            )
            # Unify mapping keys so downstream code works the same way
            node_mapping["free_to_original"] = node_mapping["wp_to_original"]
            node_mapping["n_free"] = node_mapping["n_wp"]
            return wp_data, node_mapping, wp_aux
        else:
            return graph_creator.create_free_node_subgraph(data=data, aux=aux)

    # ------------------------------------------------------------------
    # GPU fast path
    # ------------------------------------------------------------------
    @property
    def last_residuals(self):
        value = self.__dict__.get("_last_residuals")
        if torch.is_tensor(value):  # converted lazily: avoids a GPU sync per step
            value = value.cpu().numpy()
            self.__dict__["_last_residuals"] = value
        return value

    @last_residuals.setter
    def last_residuals(self, value):
        self.__dict__["_last_residuals"] = value

    def _build_graph_reference(self, problem_idx, T_current, t_scalar):
        """Full graph exactly as the reference train_step builds it (CPU, NumPy input)."""
        problem = self.problems[problem_idx]
        k_table = getattr(problem, "k_table", None)
        material_field = (
            k_table.evaluate_array(T_current)
            if k_table is not None
            else getattr(problem, "material_field", None)
        )
        return self.all_graph_creators[problem_idx].create_graph(
            T_current=T_current,
            t_scalar=t_scalar,
            material_node_field=material_field,
            neumann_values=getattr(problem, "neumann_values_array", None),
            dirichlet_values=getattr(problem, "dirichlet_values_array", None),
            robin_values=getattr(problem, "robin_values_array", None),
            source_values=getattr(problem, "source_function", None),
            k_table_ref_values=getattr(problem, "k_table_ref_values", None),
        )

    def _fast_for(self, problem_idx):
        """(ThermalGraphCache, FastThermalResidual | None) for a problem, or None."""
        if not self.fast_path:
            return None
        if problem_idx not in self._fast:
            try:
                cache = ThermalGraphCache(self, problem_idx)
                loss = None
                if self.use_physics_loss:
                    loss = FastThermalResidual(
                        self.all_fem_solvers[problem_idx],
                        self.problems[problem_idx],
                        self.device,
                        norm=self.thermal_loss,
                        dense_limit=int(self.config.get("precond_dense_limit", 12000)),
                    )
                if self.config.get("verify_fast_path", True):
                    self._verify_fast_path(problem_idx, cache, loss)
                self._fast[problem_idx] = (cache, loss)
            except Exception as exc:  # fall back rather than train on a wrong path
                if (self.source_scale_range is not None or self.source_weighting
                        or self.thermal_loss != "jacobi"):
                    raise  # the reference path has none of these features
                print(
                    f"[fast path] problem {problem_idx}: disabled ({exc}); "
                    "using the reference path."
                )
                self._fast[problem_idx] = None
        return self._fast[problem_idx]

    def _verify_fast_path(self, problem_idx, cache, fast_loss, rtol=1e-6):
        """Compare graph features and loss with the reference path on a random state."""
        problem = self.problems[problem_idx]
        rng = np.random.default_rng(1234)
        k_table = getattr(problem, "k_table", None)
        T0 = np.asarray(problem.initial_condition, dtype=np.float64)
        if k_table is not None:
            lo, hi = float(k_table.args[0]), float(k_table.args[-1])
            T_test = rng.uniform(lo, hi, size=T0.shape)
        else:
            T_test = T0 + 50.0 * rng.random(T0.shape)
        T_test = T_test.astype(np.float32).astype(np.float64)

        data, aux = self._build_graph_reference(problem_idx, T_test, 0.0)
        ref, nm, _ = self._create_subgraph(
            self.all_graph_creators[problem_idx], data, aux, problem_idx
        )
        fast = cache.graph(cache.as_state(T_test))
        if not torch.equal(ref.edge_index.to(self.device), fast.edge_index):
            raise RuntimeError("cached edge_index differs from the reference graph")
        for name, a, b in (("node", ref.x, fast.x), ("edge", ref.edge_attr, fast.edge_attr)):
            a = a.to(self.device)
            if not torch.allclose(a, b, rtol=1e-5, atol=1e-5):
                raise RuntimeError(
                    f"cached {name} features differ (max {float((a - b).abs().max()):.2e})"
                )

        if fast_loss is None:
            return
        f2o = cache.f2o
        T_t = torch.tensor(T_test, dtype=torch.float64, device=self.device)
        pred = (
            T_t[f2o][:, None]
            + torch.tensor(
                rng.normal(0.0, 5.0, size=(len(f2o), self.time_window)),
                dtype=torch.float64, device=self.device,
            )
        ).float()
        with torch.no_grad():
            l_ref = self._physics_loss_reference(
                pred, T_t, problem.time_config.dt, problem_idx, aux, nm
            )
            l_fast = fast_loss.loss(pred, T_t, f2o, norm="jacobi")
        rel = float((l_fast - l_ref).abs() / l_ref.abs().clamp_min(1e-300))
        if not rel < rtol:
            raise RuntimeError(f"GPU physics loss differs from reference (rel {rel:.2e})")
        print(f"[fast path] problem {problem_idx}: verified (loss rel. diff {rel:.1e})")

    def _clip_gradients(self):
        """Clip the gradient norm (if enabled) and count the steps above the limit."""
        limit = float(self.max_grad_norm or 0.0)
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=limit if limit > 0 else float("inf")
        )
        above = (norm > (limit if limit > 0 else 1.0)).long()
        self._grad_exceeded = above if self._grad_exceeded is None else self._grad_exceeded + above
        self._grad_steps += 1

    def _draw_source_scales(self, problem_indices):
        if self.source_scale_range is None:
            return {}
        p = self.source_scale_power
        lo, hi = (v ** (1.0 / p) for v in self.source_scale_range)
        return {i: float(np.random.uniform(lo, hi) ** p) for i in problem_indices}

    def _source_weight(self, problem_idx) -> float:
        """Loss weight (reference strength / strength of this problem's scaled source)^2."""
        rms = self._source_rms.get(problem_idx, 0.0)
        if rms <= 0.0:
            return 1.0
        return (self._source_rms_ref / (self._source_scale.get(problem_idx, 1.0) * rms)) ** 2

    def compute_physics_informed_loss(
        self,
        predictions_bundled_free,
        t_current,
        dt,
        problem_idx,
        aux=None,
        node_mapping=None,
        start_time: float = 0.0,
    ):
        """Physics loss for one bundle; GPU fast path when available, else reference."""
        fast = self._fast_for(problem_idx)
        if fast is not None and fast[1] is not None:
            fast_loss = fast[1]
            t_cur = (
                t_current
                if torch.is_tensor(t_current)
                else torch.as_tensor(np.asarray(t_current), device=self.device)
            )
            loss = fast_loss.loss(
                predictions_bundled_free,
                t_cur,
                node_mapping["free_to_original"].to(self.device),
                source_scale=self._source_scale.get(problem_idx, 1.0),
            )
            self.last_residuals = fast_loss.last_residual_sq
            return loss * self._source_weight(problem_idx)
        return self._physics_loss_reference(
            predictions_bundled_free,
            t_current,
            dt,
            problem_idx,
            aux,
            node_mapping,
            start_time=start_time,
        )

    def _physics_loss_reference(
        self,
        predictions_bundled_free,
        t_current,
        dt,
        problem_idx,
        aux=None,
        node_mapping=None,
        start_time: float = 0.0,
    ):
        """
        Compute FEM loss following the paper's methodology.

        Loss = MSE over (N_TB x N_test_functions) errors
        """
        problem: MeshProblem = self.problems[problem_idx]
        fem_solver: FEMSolver = self.all_fem_solvers[problem_idx]

        t_current_tensor = (
            t_current.to(dtype=torch.float64, device=self.device)
            if isinstance(t_current, torch.Tensor)
            else torch.tensor(t_current, dtype=torch.float64, device=self.device)
        )

        free_to_original = node_mapping["free_to_original"]
        all_residuals = []  # Store all element-wise errors

        # Get Dirichlet mask and values for enforcing boundary conditions
        dirichlet_mask = aux["dirichlet_mask"].to(self.device)
        dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
        if dirichlet_vals is not None:
            dirichlet_vals_tensor = torch.tensor(
                dirichlet_vals, dtype=torch.float64, device=self.device
            )
        else:
            dirichlet_vals_tensor = None

        # Compute residual for each time step in bundle
        for t_idx in range(self.time_window):
            # Reconstruct full prediction
            prediction_free_t = predictions_bundled_free[:, t_idx]
            prediction_full_t = torch.zeros(
                problem.n_nodes, dtype=torch.float64, device=self.device
            )
            prediction_full_t[free_to_original] = prediction_free_t.to(
                dtype=torch.float64
            )
            # Enforce Dirichlet BCs on prediction
            if dirichlet_vals_tensor is not None:
                prediction_full_t[dirichlet_mask] = dirichlet_vals_tensor[
                    dirichlet_mask
                ]

            # Get previous state
            if t_idx == 0:
                t_prev = t_current_tensor.clone()
                # Ensure Dirichlet BCs are set on initial state
                if dirichlet_vals_tensor is not None:
                    t_prev[dirichlet_mask] = dirichlet_vals_tensor[dirichlet_mask]
            else:
                prev_prediction_free = predictions_bundled_free[:, t_idx - 1]
                t_prev = torch.zeros(
                    problem.n_nodes, dtype=torch.float64, device=self.device
                )
                t_prev[free_to_original] = prev_prediction_free.to(dtype=torch.float64)
                # Enforce Dirichlet BCs on previous state
                if dirichlet_vals_tensor is not None:
                    t_prev[dirichlet_mask] = dirichlet_vals_tensor[dirichlet_mask]

            # Compute FEM residual (element-wise errors)
            time_for_step = start_time + (t_idx + 1) * dt
            residual = fem_solver.compute_residual(
                t_pred_next=prediction_full_t,
                t_prev=t_prev,
                problem=problem,
                time_scalar=float(time_for_step),
            )

            all_residuals.append(residual)

        # Stack all residuals: [N_TB, N_free_dofs]
        all_residuals_stacked = torch.stack(all_residuals)  # [N_TB, N_free_dofs]

        # Compute MSE over all (N_TB × N_free_dofs) values
        # Note: N_free_dofs corresponds to N_test_functions in the paper
        fem_loss = torch.mean(all_residuals_stacked)

        self.last_residuals = all_residuals_stacked.detach().cpu().numpy()

        return fem_loss

    def train_step(
        self,
        t_current,
        current_time,
        problem_idx,
        ground_truth=None,
        data_weight: float = 0.0,
    ):
        """
        Compute configured temporal bundling loss and update the model.
        Returns the scalar loss value, next full state, and bundled predictions.
        (On the GPU fast path the state and predictions are returned as tensors.)
        """
        fast = self._fast_for(problem_idx)
        if fast is not None:
            return self._train_step_fast(
                fast[0], t_current, current_time, problem_idx, ground_truth, data_weight
            )
        problem: MeshProblem = self.problems[problem_idx]

        # Use pre-created graph creator for this problem
        graph_creator = self.all_graph_creators[problem_idx]

        # Get the Neumann values for this problem
        neumann_vals = getattr(problem, "neumann_values_array", None)
        dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
        robin_vals = getattr(problem, "robin_values_array", None)
        material_field = getattr(problem, "material_field", None)
        source_vals = getattr(problem, "source_function", None)
        k_table_ref = getattr(problem, "k_table_ref_values", None)
        k_table = getattr(problem, "k_table", None)

        self.optimizer.zero_grad()

        # Noise injection (paper Sec. 2.4): add eps ~ N(0, Isigma) to the prediction
        # to construct the input graph, while the noiseless state is used in the
        # FEM loss.  Noise is only added during training.
        t_current_graph = t_current + np.random.normal(
            0, self.noise_sigma, size=t_current.shape
        )

        # For temperature-dependent k, evaluate k at the (noisy) current temperature
        if k_table is not None:
            material_field = k_table.evaluate_array(t_current_graph)

        # Build full graph from current state
        data, aux = graph_creator.create_graph(
            T_current=t_current_graph,
            t_scalar=current_time,
            material_node_field=material_field,
            neumann_values=neumann_vals,
            dirichlet_values=dirichlet_vals,
            robin_values=robin_vals,
            source_values=source_vals,
            k_table_ref_values=k_table_ref,
        )

        # Create free node subgraph (workpiece-only or non-Dirichlet nodes)
        free_data, node_mapping, free_aux = self._create_subgraph(
            graph_creator, data, aux, problem_idx
        )
        free_data = free_data.to(self.device)

        # Forward pass - get bundled predictions for FREE nodes [N_free_nodes, time_window]
        predictions_bundled_free = self.model.forward(free_data)

        # Convert current state to tensor
        t_current_tensor = (
            torch.tensor(t_current, dtype=torch.float32, device=self.device)
            if not torch.is_tensor(t_current)
            else t_current
        )

        dt = problem.time_config.dt
        physics_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        if self.use_physics_loss:
            # Compute physics-informed loss for temporal bundling with free nodes
            physics_loss = self.compute_physics_informed_loss(
                predictions_bundled_free,  # FREE node predictions [N_free_nodes, time_window]
                t_current_tensor,
                dt,
                problem_idx,
                aux,
                node_mapping,
                start_time=float(current_time),
            )

        data_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        if self.use_data_loss:
            data_loss = self._compute_data_supervision_loss(
                predictions_bundled_free,
                ground_truth,
                node_mapping,
                current_time=float(current_time),
                dt=dt,
            )
        self._last_data_loss = data_loss.item()

        total_loss = self.physics_weight * physics_loss + data_weight * data_loss

        total_loss.backward()
        self._clip_gradients()
        self.optimizer.step()

        # Convert bundled predictions to numpy for next iteration
        # Reconstruct full state from free node predictions
        predictions_bundled_np = predictions_bundled_free.detach().cpu().numpy()
        next_state_free = predictions_bundled_np[
            :, -1
        ]  # Last time step prediction for free nodes

        # Reconstruct full state
        next_state_full = np.zeros(problem.n_nodes, dtype=np.float32)
        free_to_original = node_mapping["free_to_original"].cpu().numpy()
        next_state_full[free_to_original] = next_state_free
        if dirichlet_vals is not None:
            dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()
            next_state_full[dirichlet_mask] = dirichlet_vals[dirichlet_mask]
        # For workpiece problems, set non-workpiece nodes to initial condition (e.g. T_amb)
        wp_mask = getattr(problem, "wp_node_mask", None)
        if wp_mask is not None:
            next_state_full[~wp_mask] = problem.initial_condition[~wp_mask]

        return total_loss.item(), next_state_full, predictions_bundled_np

    def _train_step_fast(
        self, cache, t_current, current_time, problem_idx, ground_truth, data_weight
    ):
        """train_step on the GPU fast path: same loss, no CPU graph build or NGSolve."""
        problem = self.problems[problem_idx]
        self.optimizer.zero_grad()
        T = cache.as_state(t_current)
        # Noise injection (paper Sec. 2.4): only the graph input is perturbed.
        T_graph = T + self.noise_sigma * torch.randn_like(T)
        predictions_bundled_free = self.model.forward(
            cache.graph(T_graph, self._source_scale.get(problem_idx, 1.0))
        )

        dt = problem.time_config.dt
        physics_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        if self.use_physics_loss:
            physics_loss = self.compute_physics_informed_loss(
                predictions_bundled_free, T, dt, problem_idx,
                cache.aux, cache.node_mapping, start_time=float(current_time),
            )
        data_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        if self.use_data_loss:
            data_loss = self._compute_data_supervision_loss(
                predictions_bundled_free, ground_truth, cache.node_mapping,
                current_time=float(current_time), dt=dt,
            )
            self._last_data_loss = data_loss.item()
        else:
            self._last_data_loss = 0.0

        total_loss = self.physics_weight * physics_loss + data_weight * data_loss
        total_loss.backward()
        self._clip_gradients()
        self.optimizer.step()

        pred = predictions_bundled_free.detach()
        next_state = cache.full_state(pred[:, -1], reset_outside_wp=True)
        return total_loss.item(), next_state, pred

    def _train_step_batched_fast(self, problem_data, ground_truths, data_weight):
        caches = [self._fast_for(pd["problem_idx"])[0] for pd in problem_data]
        self.optimizer.zero_grad()
        graphs, states = [], []
        for pd, cache in zip(problem_data, caches):
            T = cache.as_state(pd["t_current"])
            states.append(T)
            graphs.append(cache.graph(
                T + self.noise_sigma * torch.randn_like(T),
                self._source_scale.get(pd["problem_idx"], 1.0),
            ))
        batched = Batch.from_data_list(graphs)
        batched_prediction = self.model.forward(batched)
        ptr = batched.ptr

        total_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        total_loss_data = 0.0
        next_states = {}
        for i, (pd, cache, T) in enumerate(zip(problem_data, caches, states)):
            problem_idx = pd["problem_idx"]
            current_time = pd["current_time"]
            dt = self.problems[problem_idx].time_config.dt
            pred = batched_prediction[ptr[i] : ptr[i + 1]]
            physics_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
            if self.use_physics_loss:
                physics_loss = self.compute_physics_informed_loss(
                    pred, T, dt, problem_idx, cache.aux, cache.node_mapping,
                    start_time=float(current_time),
                )
            data_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
            if self.use_data_loss:
                gt = ground_truths.get(problem_idx) if ground_truths else None
                data_loss = self._compute_data_supervision_loss(
                    pred, gt, cache.node_mapping,
                    current_time=float(current_time), dt=dt,
                )
                total_loss_data += data_loss.item()
            total_loss = total_loss + self.physics_weight * physics_loss + data_weight * data_loss
            p = pred.detach()
            next_states[problem_idx] = (cache.full_state(p[:, -1], reset_outside_wp=True), p)

        n_batch = len(problem_data)
        total_loss = total_loss / n_batch
        total_loss.backward()
        self._clip_gradients()
        self.optimizer.step()
        self._last_data_loss = total_loss_data / n_batch
        return total_loss.item(), next_states

    def train_step_batched(
        self,
        problem_data: List[dict],
        ground_truths: dict = None,
        data_weight: float = 0.0,
    ):
        """
        Batched training step: build graphs for multiple problems, run a single
        forward pass through the model, then compute configured per-problem losses.

        Args:
            problem_data: List of dicts with keys:
                - problem_idx: Index of the problem
                - t_current: Current temperature state (np.array)
                - current_time: Current time scalar (float)
            ground_truths: Dict mapping problem_idx -> transient ground truth tensor.
            data_weight: Weight for data supervision loss.

        Returns:
            Tuple of (avg_loss_value, dict of {prob_idx: (next_state_full, predictions_bundled_np)})
        """
        if all(self._fast_for(pd["problem_idx"]) is not None for pd in problem_data):
            return self._train_step_batched_fast(problem_data, ground_truths, data_weight)
        self.optimizer.zero_grad()

        # ---- Build per-problem free-node graphs ----
        free_data_list: List[Data] = []
        per_problem_meta: List[dict] = []

        for pd in problem_data:
            problem_idx = pd["problem_idx"]
            t_current = pd["t_current"]
            current_time = pd["current_time"]
            problem = self.problems[problem_idx]
            graph_creator = self.all_graph_creators[problem_idx]

            neumann_vals = getattr(problem, "neumann_values_array", None)
            dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
            robin_vals = getattr(problem, "robin_values_array", None)
            material_field = getattr(problem, "material_field", None)
            source_vals = getattr(problem, "source_function", None)
            k_table_ref = getattr(problem, "k_table_ref_values", None)
            k_table = getattr(problem, "k_table", None)

            # Noise injection
            t_current_graph = t_current + np.random.normal(
                0, self.noise_sigma, size=t_current.shape
            )

            if k_table is not None:
                material_field = k_table.evaluate_array(t_current_graph)

            data, aux = graph_creator.create_graph(
                T_current=t_current_graph,
                t_scalar=current_time,
                material_node_field=material_field,
                neumann_values=neumann_vals,
                dirichlet_values=dirichlet_vals,
                robin_values=robin_vals,
                source_values=source_vals,
                k_table_ref_values=k_table_ref,
            )

            free_data, node_mapping, free_aux = self._create_subgraph(
                graph_creator, data, aux, problem_idx
            )
            free_data_list.append(free_data)
            per_problem_meta.append({
                "problem_idx": problem_idx,
                "t_current": t_current,
                "current_time": current_time,
                "aux": aux,
                "node_mapping": node_mapping,
            })

        # ---- Batch all free-node graphs into one ----
        batched_data = Batch.from_data_list(free_data_list)
        batched_data = batched_data.to(self.device)

        # ---- Single forward pass ----
        batched_prediction = self.model.forward(batched_data)

        # ---- Split predictions back per-problem ----
        batch_tensor = batched_data.batch
        total_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        total_loss_data = 0.0
        next_states = {}

        for i, meta in enumerate(per_problem_meta):
            problem_idx = meta["problem_idx"]
            problem = self.problems[problem_idx]
            aux = meta["aux"]
            node_mapping = meta["node_mapping"]
            t_current = meta["t_current"]
            current_time = meta["current_time"]

            # Extract this problem's nodes from the batched prediction
            node_mask = batch_tensor == i
            predictions_bundled_free = batched_prediction[node_mask]

            t_current_tensor = (
                torch.tensor(t_current, dtype=torch.float32, device=self.device)
                if not torch.is_tensor(t_current)
                else t_current
            )
            dt = problem.time_config.dt
            physics_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
            if self.use_physics_loss:
                physics_loss = self.compute_physics_informed_loss(
                    predictions_bundled_free,
                    t_current_tensor,
                    dt,
                    problem_idx,
                    aux,
                    node_mapping,
                    start_time=float(current_time),
                )

            data_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
            if self.use_data_loss:
                gt = ground_truths.get(problem_idx) if ground_truths else None
                data_loss = self._compute_data_supervision_loss(
                    predictions_bundled_free,
                    gt,
                    node_mapping,
                    current_time=float(current_time),
                    dt=dt,
                )

            total_loss = (
                total_loss
                + self.physics_weight * physics_loss
                + data_weight * data_loss
            )
            total_loss_data += data_loss.item()

            # Reconstruct full state
            predictions_bundled_np = predictions_bundled_free.detach().cpu().numpy()
            next_state_free = predictions_bundled_np[:, -1]

            next_state_full = np.zeros(problem.n_nodes, dtype=np.float32)
            free_to_original = node_mapping["free_to_original"].cpu().numpy()
            next_state_full[free_to_original] = next_state_free
            dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
            if dirichlet_vals is not None:
                dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()
                next_state_full[dirichlet_mask] = dirichlet_vals[dirichlet_mask]
            wp_mask = getattr(problem, "wp_node_mask", None)
            if wp_mask is not None:
                next_state_full[~wp_mask] = problem.initial_condition[~wp_mask]

            next_states[problem_idx] = (next_state_full, predictions_bundled_np)

        # Average the loss across problems in the batch
        n_batch = len(problem_data)
        total_loss = total_loss / n_batch

        total_loss.backward()
        self._clip_gradients()
        self.optimizer.step()

        self._last_data_loss = total_loss_data / n_batch

        return total_loss.item(), next_states

    def train(self, train_problems_indices, val_problems_indices=None):
        """Main training loop following paper's methodology with multiple problems."""
        print(f"Starting PIMGN training on {self.device}")
        print(
            f"Training mode: {self.training_mode} "
            f"(physics={self.use_physics_loss}, data={self.use_data_loss})"
        )
        print(f"Training on problems: {train_problems_indices}")
        if val_problems_indices:
            print(f"Validation on problems: {val_problems_indices}")

        batch_size = self.config.get("batch_size", 1)
        eval_ground_truth = {}
        self._ground_truth_tensors = {}
        if self.use_data_loss:
            print("Generating ground truth for evaluation and data supervision...")

        if self.use_data_loss or self.all_ground_truth is not None:
            for prob_idx in train_problems_indices:
                if self.all_ground_truth is not None:
                    ground_truth = self.all_ground_truth[prob_idx]
                else:
                    print(f"  Solving problem {prob_idx} ...")
                    ground_truth = self.all_fem_solvers[
                        prob_idx
                    ].solve_transient_problem(self.problems[prob_idx])

                eval_ground_truth[prob_idx] = ground_truth
                if self.use_data_loss:
                    self._ground_truth_tensors[prob_idx] = {
                        "T": torch.tensor(
                            np.asarray(ground_truth, dtype=np.float64),
                            dtype=torch.float64,
                            device=self.device,
                        )
                    }

            if self.use_data_loss:
                print(f"Ground truth generated for {len(eval_ground_truth)} problems.")

        data_weight_init = self.data_weight_init
        data_weight_decay = self.data_weight_decay

        if self.source_weighting and self.use_physics_loss:
            self._source_rms = {
                i: self._fast_for(i)[1].source_rms() for i in train_problems_indices
            }
            # The preconditioned norms are taken relative to the source, so the loss is
            # dimensionless and equals 1 for a model that predicts no heating.
            self._source_rms_ref = 1.0 if self.thermal_loss != "jacobi" else float(
                np.sqrt(np.mean(np.square(list(self._source_rms.values()))))
            )

        for epoch in range(self.start_epoch, self.config["epochs"]):
            epoch_start = time.time()
            epoch_losses = []
            epoch_data_losses = []
            data_weight = data_weight_init * (data_weight_decay**epoch)

            # Shuffle training problems for each epoch
            shuffled_train_indices = train_problems_indices.copy()
            np.random.shuffle(shuffled_train_indices)
            self._source_scale = self._draw_source_scales(train_problems_indices)
            self._grad_exceeded, self._grad_steps = None, 0

            if batch_size > 1 and len(shuffled_train_indices) > 1:
                # Batched training: iterate temporal windows, batch across problems
                first_problem = self.problems[shuffled_train_indices[0]]
                time_steps = first_problem.time_config.time_steps
                time_steps_windowed = np.array_split(
                    time_steps, len(time_steps) // self.time_window
                )
                dt = first_problem.time_config.dt

                # Initialize states for all training problems
                problem_states = {}
                for idx in shuffled_train_indices:
                    problem_states[idx] = self.problems[idx].initial_condition.copy()

                for window_times in time_steps_windowed:
                    current_time = window_times[0] - dt

                    for b_start in range(0, len(shuffled_train_indices), batch_size):
                        batch_indices = shuffled_train_indices[
                            b_start : b_start + batch_size
                        ]

                        if len(batch_indices) > 1:
                            pdata = [
                                {
                                    "problem_idx": idx,
                                    "t_current": problem_states[idx],
                                    "current_time": current_time,
                                }
                                for idx in batch_indices
                            ]
                            loss, next_states = self.train_step_batched(
                                pdata,
                                ground_truths=self._ground_truth_tensors,
                                data_weight=data_weight,
                            )
                            for idx, (state, _) in next_states.items():
                                problem_states[idx] = state
                        else:
                            idx = batch_indices[0]
                            loss, t_next, _ = self.train_step(
                                problem_states[idx],
                                current_time,
                                idx,
                                ground_truth=self._ground_truth_tensors.get(idx),
                                data_weight=data_weight,
                            )
                            problem_states[idx] = t_next

                        epoch_losses.append(loss)
                        epoch_data_losses.append(self._last_data_loss)
            else:
                # Original sequential training (batch_size=1 or single problem)
                for problem_idx in shuffled_train_indices:
                    problem = self.problems[problem_idx]

                    t_current = problem.initial_condition.copy()
                    time_steps = problem.time_config.time_steps
                    time_steps_windowed = np.array_split(
                        time_steps, len(time_steps) // self.time_window
                    )

                    problem_losses = []
                    for window_times in time_steps_windowed:
                        current_time = window_times[0] - problem.time_config.dt
                        loss, t_next, _ = self.train_step(
                            t_current,
                            current_time,
                            problem_idx,
                            ground_truth=self._ground_truth_tensors.get(problem_idx),
                            data_weight=data_weight,
                        )
                        problem_losses.append(loss)
                        epoch_data_losses.append(self._last_data_loss)
                        t_current = t_next

                    if problem_losses:
                        avg_problem_loss = np.mean(problem_losses)
                        epoch_losses.append(avg_problem_loss)

            avg_epoch_loss = np.mean(epoch_losses) if epoch_losses else 0.0
            avg_epoch_data_loss = (
                np.mean(epoch_data_losses) if epoch_data_losses else 0.0
            )
            self.losses.append(avg_epoch_loss)
            self._source_scale = {}  # validation and rollouts use the unscaled source
            if self._grad_steps:
                self.logger.log_data["training_history"].setdefault("clip_fraction", []).append(
                    float(self._grad_exceeded) / self._grad_steps
                )

            # Validation (if validation problems are provided and ground truth is available)
            val_loss = None
            if val_problems_indices and self.all_ground_truth is not None:
                val_loss = self.validate(val_problems_indices)
                self.val_losses.append(val_loss)

            elapsed = time.time() - epoch_start
            self.logger.log_epoch(epoch, avg_epoch_loss, val_loss, elapsed)

            if epoch % 10 == 0:
                elapsed = time.time() - epoch_start
                val_str = f" | Val Loss: {val_loss:.3e}" if val_loss is not None else ""
                loss_detail_str = ""
                if self.use_data_loss:
                    loss_detail_str = (
                        f" | L_data: {avg_epoch_data_loss:.3e} "
                        f"(w={data_weight:.2e})"
                    )
                print(
                    f"Epoch {epoch+1:4d} | Train Loss: {avg_epoch_loss:.3e}"
                    f"{loss_detail_str}{val_str} | Time: {elapsed:.2f}s"
                )
            if (epoch + 1) % 100 == 0:
                self.model.eval()
                prob_idx = train_problems_indices[0]
                predictions = self.rollout(problem_idx=prob_idx)

                # If we have ground truth, compute errors
                ground_truth = eval_ground_truth.get(prob_idx)
                if ground_truth is not None:

                    # Compute errors
                    problem = self.problems[prob_idx]
                    wp_mask = getattr(problem, "wp_node_mask", None)
                    errors = []
                    for i, (pred, true) in enumerate(zip(predictions, ground_truth)):
                        if wp_mask is not None:
                            pred_wp = pred[wp_mask]
                            true_wp = true[wp_mask]
                            norm_true = np.linalg.norm(true_wp)
                            l2_error = np.linalg.norm(pred_wp - true_wp) / norm_true if norm_true > 0 else 0.0
                        else:
                            l2_error = np.linalg.norm(pred - true) / np.linalg.norm(true)
                        errors.append(l2_error)
                    mean_l2_error = np.mean(errors)
                    print(f"Epoch {epoch+1:4d} | Rollout L2 Error: {mean_l2_error:.3e}")
                self.model.train()
            checkpoint_epoch_interval = self.config.get(
                "save_epoch_interval", self.config.get("save_interval", 100)
            )
            if (
                checkpoint_epoch_interval
                and (epoch + 1) % checkpoint_epoch_interval == 0
            ):
                path_to_checkpoint = self.config.get(
                    "save_dir", "results/physics_informed_em"
                )
                model_path = f"{path_to_checkpoint}/pimgn_trained_model.pth"
                self.save_checkpoint(model_path, epoch)

            self.scheduler.step()

        print(
            f"MeshGraphNet {self.training_mode} training with multiple problems completed!"
        )

    def validate(self, val_problems_indices):
        """Validate model on held-out problems using physics-informed loss."""
        if self.all_ground_truth is None:
            print(
                "Warning: No ground truth available for validation. Skipping validation."
            )
            return None

        self.model.eval()
        total_loss = 0.0
        num_validations = 0

        with torch.no_grad():
            for problem_idx in val_problems_indices:
                problem: MeshProblem = self.problems[problem_idx]

                # Use a few time steps from the ground truth for validation
                ground_truth = self.all_ground_truth[problem_idx]
                validation_steps = min(
                    5, len(ground_truth) - self.time_window
                )  # Validate on first few steps

                for step_idx in range(0, validation_steps, self.time_window):
                    t_current = ground_truth[step_idx]
                    # ground_truth[i] is at time i*dt; use export grid for correct alignment
                    current_time = problem.time_config.time_steps_export[step_idx]

                    # Use pre-created graph creator
                    graph_creator = self.all_graph_creators[problem_idx]

                    # Build graph and make prediction
                    data, aux = graph_creator.create_graph(
                        T_current=t_current,
                        t_scalar=current_time,
                        material_node_field=(
                            k_table.evaluate_array(t_current)
                            if (k_table := getattr(problem, "k_table", None)) is not None
                            else getattr(problem, "material_field", None)
                        ),
                        neumann_values=getattr(problem, "neumann_values_array", None),
                        dirichlet_values=getattr(
                            problem, "dirichlet_values_array", None
                        ),
                        robin_values=getattr(problem, "robin_values_array", None),
                        source_values=getattr(problem, "source_function", None),
                        k_table_ref_values=getattr(problem, "k_table_ref_values", None),
                    )

                    free_data, node_mapping, free_aux = (
                        self._create_subgraph(graph_creator, data, aux, problem_idx)
                    )
                    free_data = free_data.to(self.device)

                    predictions_bundled_free = self.model.forward(free_data)
                    t_current_tensor = torch.tensor(
                        t_current, dtype=torch.float32, device=self.device
                    )

                    # Compute physics loss for validation
                    dt = problem.time_config.dt
                    physics_loss = self.compute_physics_informed_loss(
                        predictions_bundled_free,
                        t_current_tensor,
                        dt,
                        problem_idx,
                        aux,
                        node_mapping,
                        start_time=float(current_time),
                    )

                    total_loss += physics_loss.item()
                    num_validations += 1

        self.model.train()
        return total_loss / num_validations if num_validations > 0 else 0.0

    def rollout(self, problem_idx=0, n_steps=None):
        """Perform rollout prediction with temporal bundling for a specific problem."""
        self.model.eval()

        problem = self.problems[problem_idx]

        if n_steps is None:
            n_steps = len(problem.time_config.time_steps_export)

        fast = self._fast_for(problem_idx)
        if fast is not None:
            return self._rollout_fast(fast[0], problem, n_steps)

        time_steps = problem.time_config.time_steps
        time_steps_bundled = np.array_split(
            time_steps, len(time_steps) // self.time_window
        )

        # Start with initial condition
        T_current = problem.initial_condition.copy()
        predictions = [T_current]

        graph_creator = self.all_graph_creators[problem_idx]

        # Get the Neumann values for this problem
        neumann_vals = getattr(problem, "neumann_values_array", None)
        dirichlet_vals = getattr(problem, "dirichlet_values_array", None)
        robin_vals = getattr(problem, "robin_values_array", None)
        material_field = getattr(problem, "material_field", None)
        source_vals = getattr(problem, "source_function", None)
        k_table_ref = getattr(problem, "k_table_ref_values", None)
        k_table = getattr(problem, "k_table", None)

        with torch.no_grad():
            step_idx = 0
            for batch_idx, batch_times in enumerate(time_steps_bundled):
                # batch_times are target times; current state is one dt earlier
                starting_time_step = batch_times[0] - problem.time_config.dt
                # For temperature-dependent k, evaluate k at current T
                mat_field_dynamic = (
                    k_table.evaluate_array(T_current)
                    if k_table is not None
                    else material_field
                )
                # Build graph
                data, aux = graph_creator.create_graph(
                    T_current=T_current,
                    t_scalar=starting_time_step,
                    material_node_field=mat_field_dynamic,
                    neumann_values=neumann_vals,
                    dirichlet_values=dirichlet_vals,
                    robin_values=robin_vals,
                    source_values=source_vals,
                    k_table_ref_values=k_table_ref,
                )
                free_graph, node_mapping, free_aux = (
                    self._create_subgraph(graph_creator, data, aux, problem_idx)
                )
                free_data = free_graph.to(self.device)

                # Predict next n time steps
                predictions_bundled = self.model.forward(free_data)
                # Shape: (n_free_nodes, time_window)

                # Extract predictions for each time step
                free_idx = node_mapping["free_to_original"].detach().cpu().numpy()
                dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()
                # Add each predicted time step
                for time_idx, current_time in enumerate(batch_times):

                    next_full = np.zeros(problem.n_nodes, dtype=np.float32)
                    pred_t = (
                        predictions_bundled[:, time_idx]
                        .squeeze()
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    next_full[free_idx] = pred_t
                    next_full[dirichlet_mask] = dirichlet_vals[dirichlet_mask]

                    predictions.append(next_full)

                # For next iteration, use the last predicted state
                if len(predictions) > 1:
                    T_to_use = predictions[-1]
                    # enforce Dirichlet BCs
                    if dirichlet_vals is not None:
                        dirichlet_mask = aux["dirichlet_mask"].cpu().numpy()
                        T_to_use[dirichlet_mask] = dirichlet_vals[dirichlet_mask]
                    T_current = T_to_use

                # Move forward to the next batch
                step_idx += 1

        return predictions[:n_steps]

    @torch.no_grad()
    def _rollout_fast(self, cache, problem, n_steps):
        """Rollout with the state kept on the GPU; one device-to-host copy at the end."""
        time_steps = problem.time_config.time_steps
        bundles = np.array_split(time_steps, len(time_steps) // self.time_window)
        T = cache.as_state(problem.initial_condition)
        chunks = []
        for batch_times in bundles:
            pred = self.model.forward(cache.graph(T))  # [n_free, w]
            full = cache.full_state(pred[:, : len(batch_times)], reset_outside_wp=False)
            chunks.append(full.T)  # [w, n_nodes]
            T = full[:, -1]
        states = torch.cat(chunks, dim=0).cpu().numpy() if chunks else []
        predictions = [problem.initial_condition.copy()] + list(states)
        return predictions[:n_steps]

    def evaluate_with_ground_truth(self, problem_indices=None):
        """
        Evaluate the trained model against ground truth FEM solution.

        This generates ground truth data and compares with PIMGN predictions.
        """
        if problem_indices is None:
            problem_indices = range(len(self.problems))

        print("Evaluating PIMGN on multiple problems...")

        all_errors = []
        all_predictions = []
        all_ground_truth = []

        for i, problem_idx in enumerate(problem_indices):
            print(f"Evaluating problem {problem_idx + 1}...")

            problem = self.problems[problem_idx]
            fem_solver = self.all_fem_solvers[problem_idx]

            # Generate ground truth using FEM
            ground_truth = fem_solver.solve_transient_problem(problem)

            # Get predictions from trained model
            predictions = self.rollout(problem_idx=problem_idx)

            # Compute errors
            errors = []
            wp_mask = getattr(problem, "wp_node_mask", None)
            for j, (pred, true) in enumerate(zip(predictions, ground_truth)):
                if len(pred) == len(true):
                    if wp_mask is not None:
                        # Only evaluate on workpiece nodes
                        pred_wp = pred[wp_mask]
                        true_wp = true[wp_mask]
                        norm_true = np.linalg.norm(true_wp)
                        l2_error = np.linalg.norm(pred_wp - true_wp) / norm_true if norm_true > 0 else 0.0
                    else:
                        l2_error = np.linalg.norm(pred - true) / np.linalg.norm(true)
                    errors.append(l2_error)
                else:
                    print(
                        f"Warning: Size mismatch at step {j}: pred={len(pred)}, true={len(true)}"
                    )

            if errors:
                print(
                    f"Problem {problem_idx + 1} - Average L2 error: {np.mean(errors):.6f}, Final L2 error: {errors[-1]:.6f}"
                )
                all_errors.append(errors)
                all_predictions.append(predictions)
                all_ground_truth.append(ground_truth)
            else:
                print(f"Problem {problem_idx + 1} - No valid errors computed")

        # Overall statistics
        if all_errors:
            avg_errors = np.mean([np.mean(errors) for errors in all_errors])
            final_errors = np.mean([errors[-1] for errors in all_errors])
            print(
                f"\nOverall - Average L2 error: {avg_errors:.6f}, Final L2 error: {final_errors:.6f}"
            )

            self.logger.log_evaluation(all_errors, "l2_errors_per_problem")
            self.logger.log_evaluation(avg_errors, "mean_l2_error")
            self.logger.log_evaluation(final_errors, "mean_final_l2_error")

        return all_predictions, all_ground_truth, all_errors

    def evaluate(self, problem_indices=None):
        """Evaluate the trained model on specified problems."""
        if problem_indices is None:
            problem_indices = range(len(self.problems))

        print("Evaluating model...")

        all_errors = []
        for prob_idx in problem_indices:
            print(f"Evaluating problem {prob_idx + 1}...")

            # Get predictions for this problem
            predictions = self.rollout(problem_idx=prob_idx)

            # If we have ground truth, compute errors
            if self.all_ground_truth is not None:
                ground_truth = self.all_ground_truth[prob_idx]

                # Compute errors
                problem = self.problems[prob_idx]
                wp_mask = getattr(problem, "wp_node_mask", None)
                errors = []
                for i, (pred, true) in enumerate(zip(predictions, ground_truth)):
                    if wp_mask is not None:
                        pred_wp = pred[wp_mask]
                        true_wp = true[wp_mask]
                        norm_true = np.linalg.norm(true_wp)
                        l2_error = np.linalg.norm(pred_wp - true_wp) / norm_true if norm_true > 0 else 0.0
                    else:
                        l2_error = np.linalg.norm(pred - true) / np.linalg.norm(true)
                    errors.append(l2_error)

                all_errors.append(errors)
                print(
                    f"Problem {prob_idx + 1} - Average L2 error: {np.mean(errors):.6f}, Final L2 error: {errors[-1]:.6f}"
                )
            else:
                print(
                    f"Problem {prob_idx + 1} - Rollout completed (no ground truth for comparison)"
                )

        # Overall statistics
        if all_errors:
            avg_errors = np.mean([np.mean(errors) for errors in all_errors])
            final_errors = np.mean([errors[-1] for errors in all_errors])
            print(
                f"\nOverall - Average L2 error: {avg_errors:.6f}, Final L2 error: {final_errors:.6f}"
            )

            self.logger.log_evaluation(all_errors, "l2_errors_per_problem")
            self.logger.log_evaluation(avg_errors, "mean_l2_error")
            self.logger.log_evaluation(final_errors, "mean_final_l2_error")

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
            "time_window": self.time_window,
        }
        _atomic_torch_save(checkpoint, path)
        print(f"Checkpoint saved to: {path}")
