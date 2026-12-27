# Optimisation prototypes (COMPEL revision)

Standalone prototypes. They read the existing problems and checkpoints and do not modify the
trainers. Run from the repository root, for example `python optimisation/compare_thermal_loss.py`.
Outputs go to `optimisation/out/`.

| File | What it does | Measured on RTX 3050 laptop |
| --- | --- | --- |
| `fast_mgn.py` | Exact rewrite of `MeshGraphNet` inference. The first edge `Linear(concat[x_s, x_r, e, g])` is split into per-node projections plus a gather. The graph is static on the GPU, with optional CUDA-graph capture. Same weights, no retraining. | EM forward 55 → 40 ms, output difference 7e-7 |
| `gpu_assembly.py` | Differentiable GPU assembly of the axisymmetric K(T) for a k(T) table (P1 triangles with centroid rule, bilinear quads with 2×2 Gauss, as NGSolve does). | Matches NGSolve K(T) to 4e-15 |
| `fast_thermal_residual.py` | Batched drop-in for `PIMGNTrainer.compute_physics_informed_loss`: mass, K(T), Robin, source, radiation and Jacobi scaling for all bundle steps at once, all on the GPU. | Loss 1168 → 6 ms per window, value matches to 9e-8 |
| `compare_thermal_loss.py` | Checks the value, gradient and timing of the fast thermal loss against the trainer's loss. | |
| `em_loss_experiment.py` | Trains the TEAM 36 EM model from scratch with `--loss mass` (paper) or `--loss precond` (r^T P r, P = (K_re + K_im)^-1) and logs the error against an exact sparse solve. | see revision page |
| `bench_train_step.py` | Forward+backward timing: original vs exact split, fp32 / TF32 / bf16 / torch.compile. `python optimisation/bench_train_step.py thermal` or `em`. | |
| `scaling_fem.py` | EM FEM time against mesh size on the TEAM geometry (full solve and factorisation alone). | 2.6k → 33k nodes: 0.17 → 1.39 s (factorisation 7 → 85 ms) |

## Integrated into the trainers (branch `revisions`)

The speed-ups now live in `new_pignn/` and are switched by the trainer config:

| Config key | Default | Effect |
| --- | --- | --- |
| `fast_path` | `True` | Thermal: graph built once and only T, k(T) and edge ΔT updated on the GPU; batched GPU physics loss (`new_pignn/fast_physics.py`); state kept on the GPU in training and rollout. EM: free-node graph cached on the GPU (rebuilt if the problem's inputs change). Both: exact split of the first edge/node Linear. `False` restores the original code path. |
| `verify_fast_path` | `True` | On first use of each problem, compares the cached graph features and the GPU loss with the reference implementation; falls back to the reference path with a message if they disagree. |
| `compile` | `False` | `torch.compile` of the tensor forward pass (`dynamic=True`). First steps are slow while it compiles. |
| `tf32` | `False` | TF32 matmuls on Ampere or newer GPUs. The setting applies to the whole process; each trainer sets it from its own config. Over the 250-step TEAM rollout it moves T by up to 2.6 °C (0.2 %), so leave it off for evaluation and timing tables. |
| `em_loss` | `"mass"` | `"precond"` uses the preconditioned loss r^T P r with P = (K_re + K_im)_ff^-1 (complex A only). This changes the method, so it is opt-in. |
| `precond_dense_limit` | `12000` | Above this many free DOFs, P is applied with a sparse CPU factorisation in place of a dense GPU inverse. |

Not identical to the old path:
- the noise for the graph input now comes from `torch.randn`, not `np.random`;
- the thermal loss gradient includes the dK/dT term (gradient cosine 0.99998 against the old gradient);
- `train_step` returns the next state and the predictions as GPU tensors when the fast path is active.

`python optimisation/verify_integration.py [thermal|em] [--compile] [--tf32]` checks the fast path against
the reference path on the TEAM 36 checkpoints and times both. RTX 3050 laptop results:

| | Reference | Fast path | Fast path + compile |
| --- | --- | --- | --- |
| Thermal training window (10 steps) | 610–630 ms | 92–93 ms | 71 ms |
| Thermal rollout (250 steps) | 1.19–1.22 s | 0.82–0.85 s | 0.51 s |
| EM training step | 420–436 ms | 105–107 ms | 90 ms (precond) |
| EM prediction | 165–177 ms | 39–41 ms | 24 ms |
| Aluminium thermal training window | 176 ms | 79 ms | |

Agreement with the reference path:
- **Thermal loss:** matches to 2.5e-15.
- **Thermal rollout:** 250 steps agree to 0.05–0.08 °C (peak 1160 °C). Two runs of the reference path differ from each other by 0.01 °C (non-deterministic GPU atomics).
- **EM prediction:** matches to 5e-7 relative.
- **EM gradients:** cosine 1.000000.

## Revision runs (`run_revision.py`, `revision_queue.sh`)

New trainer config keys (both trainers; defaults reproduce the paper):

| Config key | Default | Effect |
| --- | --- | --- |
| `seed` | `None` | Seeds Python, NumPy and torch before the model is built: same initialisation, shuffling and noise. GPU atomics still make runs drift slightly apart. |
| `hidden_dim`, `num_layers` | `128`, `12` | MeshGraphNet width and number of message-passing layers. |
| `schedule` | `"exp"` | `"exp"`: `max(min_lr/lr, lr_decay**epoch)` (paper). `"cosine"`: lr → `min_lr` over `schedule_epochs` (default `epochs`), optional `warmup_epochs`. `"constant"`. |

`run_revision.py` holds the experiments as named, resumable job lists. Outputs go to
`results/revision/<experiment>/<job>/` (`log.txt`, `training_log.json`, checkpoint,
`summary.json`); set `REVISION_OUT` to write elsewhere.

| Experiment | Jobs | Answers | What it does |
| --- | --- | --- | --- |
| `gate` | 24 | R1.3, R2.2 | {aluminium, TEAM} × {mass, precond} loss × {exp, cosine} × 3 seeds, 10k epochs |
| `param_em` | 1 | R1.6 | Parametric EM on the 4×4 (I, f) grid at μr = 100. The published (I, f) EM model is μr = 1 on different meshes, so it cannot drive the parametric thermal model. |
| `heldout` | 8 | R1.6 | EM surrogate → nodal Q → thermal surrogate vs the FEM chain at 1 training, 5 interior and 2 extrapolated (I, f) points; also the thermal surrogate driven by FEM Q |
| `scaling` | 14 | R2.3 | Epoch time, prediction time, peak GPU memory and FEM time, EM and thermal TEAM, mesh scale 1.0 → 0.13; OOM is recorded, not fatal; always one job at a time |
| `coarse2fine` | 8 | R2.4 | Paper TEAM checkpoints (or `--em-ckpt` / `--thermal-ckpt`) on meshes refined by 0.7, 0.5, 0.35 |
| `ablation` | 8 | R1.3 | Aluminium EM, layers {4, 8, 12, 16} × width {64, 128} |
| `thermal_team` | 3 | R2.2 | TEAM thermal from scratch on the fast path (paper run: 72.5 h), seeds 0–2 |
| `multires` | 13 | R2.4 | TEAM EM trained on mesh scales {1.0}, {1.0, 0.5} and {1.4, 1.0} (the last is coarse only) × 3 seeds, thermal on {1.0} and {1.0, 0.5}; each evaluated on scales 1.0 → 0.25 without retraining. `1.0` reuses the gate / thermal_team checkpoints. `fem_interp_from{1.0,1.4}`: coarse FEM interpolated (P1) onto the finer mesh, the baseline to beat |
| `precond_var` | 24 | R2.2 | Cheaper P in the preconditioned loss: `kre` (K_re⁻¹, independent of f and σ), `a4` (P at 4× ωσ), `jacobi`, `ilu`; aluminium and TEAM × 3 seeds. Records `precond_build_s` and `fem_factor_s` (one sparse LU of the complex matrix). `--cases param --variants kre`: the parametric model |
| `param_thermal` | 2 | R1.6 | Parametric (I, f) thermal model on the fast path with a cosine schedule, on the paper 4×4 grid and on a 4×6 grid with f ∈ {2, 2.6, 3.2, 3.8, 4.4, 5} kHz (no held-out frequency), then the held-out chain with it |
| `team_chain` | 3 | R2.2 | TEAM four-case chain (A FEM+FEM, B learned source + FEM, C FEM source + learned, D learned + learned), published models and revised seeds 0–2. Evaluation only |

```bash
python optimisation/run_revision.py list [experiment]
python optimisation/run_revision.py run gate --workers 4 [--only team_precond] [--epochs N] [--dry-run]
python optimisation/run_revision.py summary gate       # mean ± std over seeds, epochs to 3 %
bash optimisation/revision_queue.sh 1                  # night 1; then stage 2 after reading the gate
bash optimisation/revision_queue.sh 3                  # 22 Dec plan: experiments 1-4
```

Training runs use `torch.compile` by default (`--no-compile`); TF32 is off unless `--tf32`.

## Final reruns for the paper (`final_runs.py`)

Experiments E1-E10 of `Padua_paper/paper_structure.md`, with one recipe for every thermal model.
Runs from PowerShell, cmd or bash; results go to `results/final/<job>/`.

```bash
python optimisation/final_runs.py smoke      # every kind of job for 3 epochs, in results/final_smoke
python optimisation/final_runs.py all        # E1 gate, then the rest; same command resumes
python optimisation/final_runs.py status     # done / epoch reached
python optimisation/final_runs.py summary    # results/final/tables.md
```

E9 and E10 follow up on the parametric models, which could read the frequency off the mesh: `onemesh`
trains both models on one mesh for all frequencies, `mixed` on random meshes. `swap_*` puts the source
of one frequency on the mesh of another, `points_*` maps the errors over 2-5.5 kA and kHz.

E11 repeats the `scaling` study of `run_revision.py` (time and memory against mesh size) with the losses
of the final recipe. Above 12,000 unknowns (`precond_dense_limit`) both preconditioned losses replace
the dense inverse on the GPU by a sparse factorisation on the CPU: same loss, same gradient. The thermal
jobs time 20 epochs. Below about 6,000 nodes the times still differ between sessions (up to 1.7 times).

Paper figures and tables: `verification_plots/final_source_response.py`, `final_figures.py` and
`final_tables.py` read the summaries of these runs; `final_extra_eval.py` evaluates the saved models once
for the skin-layer figure and the Joule-source errors of the loss comparison, and compares FEM on the
meshes of the current-frequency study with a finer mesh (`results/final/extra`).

`all` stops after E1 if the thermal model does not follow its source (`--ignore-gate` continues).
Needs `results/revision/gate/{aluminium,team}_precond_cosine_s{0,1,2}` and
`results/revision/param_em/param_em_precond_cosine_s0`, which are reused.

New config keys of the thermal trainer (defaults keep the old behaviour):

| Config key | Default | Effect |
| --- | --- | --- |
| `thermal_loss` | `"jacobi"` | `"energy"`: r^T P r with P = (M/dt + K(T0))^-1, the thermal counterpart of the preconditioned EM loss. `"l2"`: mean squared error of each implicit step. Same residual and same minimum as `"jacobi"`, which barely sees smooth errors: on aluminium, 0.01 K of mesh-scale noise costs 12 times more than a source that is 20 % too weak. |
| `source_scale_range` | `None` | `[low, high]`: each epoch multiplies every problem's source by a random factor, in the graph input and the loss, for the whole trajectory. Label-free; needs the fast path and `source_feature="linear"`. |
| `source_scale_power` | `1` | Factor uniform in s^(1/power); 2 makes it uniform in the coil current. |
| `source_feature` | `"log10"` | `"linear"`: the source features are q / `source_ref` and max q / `source_ref`. The old features hide the strength in one log10 column. `source_ref` defaults to the largest nodal source and is saved in `run_config.json`. |
| `source_weighting` | `False` | Divides each problem's loss by the squared strength of its scaled source; with `"energy"` or `"l2"` the loss is then dimensionless and equals 1 for no heating. |
| `max_grad_norm` | `1.0` | Gradient clipping; `None` switches it off. `training_history["clip_fraction"]` logs the share of steps above the norm. |

`em_loss="precond"` now also works for the real-valued magnetostatic problems, and electromagnetic
summaries include the error of the Joule source (`source_l2_pct`).

## Original integration notes (now implemented)

1. **Graph caching:** build `free_data` once per problem in `PIMGNTrainerEM.__init__`. In the thermal
   trainer, update only the temperature column (`x[:, 4]`), the k(T) columns and the edge ΔT column on the GPU.
2. **Thermal loss:** construct `FastThermalResidual(fem, problem)` once per problem. Call
   `.loss(pred_free, T_current_full, free_to_original, n_nodes)` in place of
   `compute_physics_informed_loss`, and keep the rollout state as a GPU tensor between windows.
3. **EM loss:** precompute `P` (dense Cholesky inverse in 2D; an AMG V-cycle in 3D) from a reference
   operator, then use `(r_re @ P @ r_re + r_im @ P @ r_im) / n_free`.
4. **Schedule:** the decay of 0.9995 is per epoch and reaches the 1e-5 floor at epoch 9,208.
   Fit the schedule to the epoch budget, or decay on loss plateau.

New trainer config keys of the preconditioned EM loss (defaults reproduce the gate runs):
`precond_kind` (`exact` / `jacobi` / `ilu`), `precond_im_scale` (α in P = (K_re + α K_im)⁻¹; 0 drops the
eddy-current term), `precond_ilu_drop_tol` (1e-3), `precond_ilu_fill` (2).
