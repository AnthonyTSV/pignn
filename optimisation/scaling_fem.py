"""EM FEM solve time vs mesh size on the TEAM 36 geometry (CPU). Saves meshes for later GNN timing."""
from pathlib import Path as _P
import sys as _s
_HERE = _P(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_ROOT, _ROOT / 'verification_plots', _HERE):
    _s.path.insert(0, str(_p))
OUT = _HERE / 'out'
OUT.mkdir(exist_ok=True)
import sys, time, contextlib, io, json, pickle
import numpy as np, ngsolve as ng, torch
from new_pignn.ih_geometry_and_mesh import IHGeometryAndMesh, BilletParams, RectangularInductorParams
from new_pignn.em_eddy_problems import em_team_36_problem
from new_pignn.fem_em import FEMSolverEM
mm = 1e-3
th = [0.04899417051926398, 0.06859183872696957, 0.09602857421775739, 0.13444000390486033, 0.18821600546680448, 0.2635024076535262]
res = []
for s in [1.0, 0.7, 0.5, 0.35, 0.25, 0.18]:
    with contextlib.redirect_stdout(io.StringIO()):
        b = IHGeometryAndMesh(BilletParams(diameter=60*mm, height=500*mm),
            RectangularInductorParams(coil_inner_diameter=96*mm, coil_height=500*mm, winding_count=10,
                profile_width=20*mm, profile_height=40*mm, is_hollow=True, wall_thickness=3*mm),
            h_workpiece=5*mm*s, h_coil=8*mm*s, h_air=100*mm*s, air_width=300*mm, air_height_factor=2.0,
            workpiece_boundary_layer_thicknesses=[t*mm for t in th])
        mesh = b.generate()
        prob = em_team_36_problem(mesh=mesh)
    ts = []
    for _ in range(4):
        with contextlib.redirect_stdout(io.StringIO()):
            t = time.perf_counter(); FEMSolverEM(prob.mesh, order=1, problem=prob, device=torch.device('cpu')).solve(prob); ts.append(time.perf_counter()-t)
    # bare sparse solve only (assembly excluded), to separate assembly from solve
    fes = ng.H1(prob.mesh, order=1, complex=True, dirichlet=prob.mesh_config.dirichlet_pipe)
    u, v = fes.TnT(); a = ng.BilinearForm(fes); a += ng.grad(u)*ng.grad(v)*ng.dx + 1j*u*v*ng.dx; a.Assemble()
    t = time.perf_counter(); inv = a.mat.Inverse(fes.FreeDofs()); t_fact = time.perf_counter()-t
    r = dict(scale=s, nodes=prob.mesh.nv, elements=prob.mesh.ne, fem_full_s=float(np.median(ts[1:])), factor_only_s=t_fact)
    print(r, flush=True); res.append(r)
    prob.mesh.ngmesh.Save(fstr(OUT) + '/team_mesh_{s}.vol')
json.dump(res, open(OUT / 'scaling_fem.json','w'), indent=1)
