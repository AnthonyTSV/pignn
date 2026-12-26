"""LaTeX tables of the revised paper, written from the summary files of optimisation/final_runs.py
and run_revision.py. No result is typed here; only the case definitions (cases, S6) are text.
Captions are notes for the author ("To write: ...").

    python verification_plots/final_tables.py [out_dir]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FINAL, REV = ROOT / "results" / "final", ROOT / "results" / "revision"
PAPER = Path("/mnt/c/Users/mrant/Documents/university/Masters/Padua_paper")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER / "tables"
SEEDS = (0, 1, 2)
CASES = (("aluminium", "Aluminium"), ("team", "TEAM~36"))


def S(name, base=FINAL):
    return json.loads((base / name / "summary.json").read_text())


def seeds(prefix, base=FINAL):
    return [S(f"{prefix}_s{s}", base) for s in SEEDS]


def pm(v, d=2, sign=False):
    """Mean +- sample standard deviation; a single value has no deviation."""
    v = np.asarray(v, float)
    m = f"{v.mean():+.{d}f}" if sign else f"{v.mean():.{d}f}"
    return f"${m}$" if len(v) == 1 else rf"${m}\pm{v.std(ddof=1):.{d}f}$"


def tabular(cols, head, blocks):
    """blocks: lists of rows (or ready lines), separated by rules."""
    line = lambda r: r if isinstance(r, str) else " & ".join(map(str, r)) + r"\\"
    body = "\n    \\midrule\n".join("\n".join("    " + line(r) for r in b) for b in blocks)
    return "\n".join([rf"  \begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"    \toprule",
                      "\n".join("    " + line(h) for h in head), r"    \midrule", body, r"    \bottomrule",
                      r"  \end{tabular}"])


def write(name, body, note, label, small="", source=True, place="tbp", setup=""):
    """body: the arguments of ``tabular``, or ready LaTeX."""
    text = "\n".join(filter(None, [
        "% Written by verification_plots/final_tables.py: change the numbers there, not here.",
        rf"\begin{{table}}[{place}]", r"  \centering\small", rf"  \caption{{[To write: {note}]}}",
        rf"  \label{{tab:{label}}}", setup and "  " + setup,
        body if isinstance(body, str) else tabular(*body), small and rf"  \par\smallskip\raggedright\footnotesize {small}",
        r"  \ownwork" if source else "", r"\end{table}", ""]))
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8")
    print(f"  {name}.tex")


# --------------------------------------------------------------------------- main paper
def subsystems():
    th = [("diffusion", "Transient diffusion"), ("boundaries", "Mixed boundary conditions"),
          ("source", "Localised source"), ("kT", "Temperature-dependent $k(T)$")]
    em = [("magnetostatic1", "Magnetostatic, 1 turn"), ("magnetostatic2", "Magnetostatic, 2 turns"),
          ("harmonic1", "Harmonic, 1 turn"), ("harmonic2", "Harmonic, 2 turns")]
    em += [(f"skin{m}", rf"Skin layer, $\mu_r={m}$") for m in (1, 10, 50, 100)]
    a, b = [], []
    for k, (c, label) in enumerate(th):
        r = seeds(f"controlled_{c}")
        a.append(["Thermal" if k == 0 else "", label, "--", "--", pm([x["spacetime_T_l2_pct"] for x in r]),
                  pm([x["final_T_l2_pct"] for x in r])])
    for k, (c, label) in enumerate(em):
        r = seeds(f"controlled_{c}")
        q = "--" if c.startswith("magneto") else pm([x["source_l2_pct"] for x in r])
        b.append(["Electromagnetic" if k == 0 else "", label, pm([100 * x["final_l2"] for x in r]), q, "--", "--"])
    write("table2_subsystems", ("llrrrr",
          [r"& & \multicolumn{2}{c}{Electromagnetic error [\%]} & \multicolumn{2}{c}{Temperature error [\%]}\\",
           r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
           ["Surrogate", "Test", "$A$", "$Q$", "Space--time", "Final"]], [a, b]),
          "controlled tests; relative nodal errors against FEM, mean and standard deviation over three seeds; "
          "$A$ is the complex potential; definitions in Supplement S6", "subsystems",
          setup=r"\setlength{\tabcolsep}{5pt}")


def four_cases():
    blocks, notes = [], []
    for case, name in CASES:
        r = seeds(f"chain_{case}")
        loss = lambda x, k: sum(x["boundary_loss"][k].values())
        rows = [[name, "A", "FEM", "FEM", "--", "--", rf"({r[0]['Tmax_A']:.1f}\,\unit{{\celsius}})", "--"]]
        for c, q, t in (("B", "Learned", "FEM"), ("C", "FEM", "Learned"), ("D", "Learned", "Learned")):
            rows.append(["", c, q, t, pm([x[c]["final_T_l2_pct"] for x in r]),
                         pm([x[c]["spacetime_T_l2_pct"] for x in r]), pm([x[c]["dTmax_K"] for x in r], 2, True),
                         pm([100 * (loss(x, c) / loss(x, "A") - 1) for x in r], 2, True)])
        blocks.append(rows)
        d = 3 if case == "aluminium" else 2
        P = [x["power"]["sur"]["integral_kw"] for x in r]
        notes.append(rf"{name}, learned source: error {pm([x['em_A_l2_pct'] for x in r])}\% in $A$ and "
                     rf"{pm([x['source_l2_pct'] for x in r])}\% in $Q$; deposited power {pm(P, d)}\,kW against "
                     rf"{r[0]['power']['fem']['integral_kw']:.{d}f}\,kW.")
    write("table3_four_cases", ("lcllrrrr",
          [r"& & & & \multicolumn{2}{c}{Temperature error [\%]} & $\Delta T_\mathrm{max}$ & Boundary heat\\",
           r"\cmidrule(lr){5-6}",
           ["", "Case", "Source", "Thermal", "Final", "Space--time", "[K]", r"loss [\%]"]], blocks),
          "source substitution for both cases against case A; three seeds; $\\Delta T_\\mathrm{max}$ is the final peak "
          "minus that of case A; the boundary heat loss is relative to case A at the final time", "fourcases",
          small=r"\\ ".join(notes), setup=r"\setlength{\tabcolsep}{4.5pt}")


def generalisation():
    one, own = [S(f"points_onemesh_s{s}") for s in SEEDS], seeds("param")
    kind = {"train": "trained", "interior": "between", "extrapolation": "outside"}
    groups = {}
    chain = lambda rows: pm([x["chain"]["spacetime_T_l2_pct"] for x in rows])
    for k, h in enumerate(one[0]["heldout"]):
        a, b = [x["heldout"][k] for x in one], [x["heldout"][k] for x in own]
        assert (b[0]["current"], b[0]["frequency"]) == (h["current"], h["frequency"])
        groups.setdefault(h["kind"], []).append(
            [f"{h['current'] / 1e3:.1f}", f"{h['frequency'] / 1e3:.1f}", kind[h["kind"]],
             chain(b), pm([x["em_A_l2_pct"] for x in a]), pm([x["source_l2_pct"] for x in a]),
             pm([x["thermal_with_fem_source"]["spacetime_T_l2_pct"] for x in a]), chain(a)])
    # averages over the map: currents 2 to 5 kA, by frequency
    rows = []
    for label, on in (("training frequencies", lambda f: f <= 5000 and f % 1000 == 0),
                      ("frequencies between", lambda f: f <= 5000 and f % 1000),
                      (r"\qty{5.5}{kHz}", lambda f: f > 5000)):
        sel = [[r for r in x["map"] if r["current"] <= 5000 and on(r["frequency"])] for x in one]
        mean = lambda g: pm([np.mean([g(r) for r in m]) for m in sel])
        rows.append([rf"\multicolumn{{3}}{{@{{}}l}}{{2--5\,kA, {label}}}", "", mean(lambda r: r["em_A_l2_pct"]),
                     mean(lambda r: r["source_l2_pct"]),
                     mean(lambda r: r["thermal_with_fem_source"]["spacetime_T_l2_pct"]),
                     mean(lambda r: r["chain"]["spacetime_T_l2_pct"])])
    a = tabular("rrlrrrrr",
                [r"& & & \multicolumn{1}{c}{Mesh per frequency} & \multicolumn{4}{c}{One mesh for all frequencies}\\",
                 r"\cmidrule(lr){4-4}\cmidrule(l){5-8}",
                 ["$I$ [kA]", "$f$ [kHz]", "Setting", "Chain", "$A$", "$Q$", "Thermal", "Chain"]],
                [groups["train"], groups["interior"], groups["extrapolation"], rows])

    scales = ("1.0", "0.7", "0.5", "0.35", "0.25")
    em1, em2 = [[S(f"em_{t}_s{s}", REV / "multires") for s in SEEDS] for t in ("1.0", "1.0+0.5")]
    interp = [S("fem_interp_from1.0", REV / "multires")["eval"], {}]  # from scale 1.0, from 0.5
    for f in sorted((FINAL / "extra" / "fem_interp_from0.5").glob("s*.json")):
        interp[1].update(json.loads(f.read_text())["eval"])
    th1, th8 = seeds("transfer_team"), seeds("team_multimesh")
    ev = lambda r: r.get("eval") or r
    bold = lambda s, on: s.replace("$", r"$\mathbf{", 1)[:-1] + "}$" if on else s
    rows = []
    for c in scales:
        k, st = f"s{c}", "spacetime_T_l2_pct"
        few = lambda v: pm(v, 2 if np.mean(v) < 0.95 else 1)
        A = lambda R: few([ev(x)[k]["l2_A_pct"] for x in R])
        T = lambda R: few([ev(x)[k][st] for x in R])
        # the coarse solution on finer meshes only: from 0.5, that is 0.35 and 0.25
        fem = lambda q: " / ".join(f"{i[k][q]:.1f}" if k in i and (n == 0 or float(c) < 0.5) else "--"
                                   for n, i in enumerate(interp))
        rows.append([c, rf"\num{{{ev(th1[0])[k]['nodes']}}}", bold(A(em1), c == "1.0"), bold(A(em2), c in ("1.0", "0.5")),
                     fem("l2_A_pct"), bold(T(th1), c == "1.0"), bold(T(th8), c in ("1.0", "0.5")), fem(st)])
    b = tabular("rrrrrrrr",
                [r"& & \multicolumn{3}{c}{Error in $A$ [\%]} & \multicolumn{3}{c}{Space--time temperature error [\%]}\\",
                 r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
                 ["Scale", "Nodes", "One mesh", "Two meshes", "FEM$^a$", "One mesh", "Eight meshes", "FEM$^a$"]], [rows])
    write("table4_generalisation",
          "  (a) Current and frequency\\par\\smallskip\n" + a
          + "\n  \\par\\medskip\n  (b) TEAM~36 models on other meshes\\par\\smallskip\n" + b,
          "errors [\\%], three seeds. (a) Settings outside the training grid $I,f\\in\\{2,3,4,5\\}$; temperature errors are "
          "space--time; `Thermal': FEM source; mesh per frequency: one electromagnetic model, three thermal seeds; FEM is "
          "solved on the same mesh as the surrogate; the last three rows are means over currents. (b) No retraining; the scale multiplies all element sizes; bold: meshes "
          "used in training; two meshes: scales 1.0 and 0.5; eight meshes: 1.0 to 0.5; thermal model with FEM source",
          "generalisation", setup=r"\setlength{\tabcolsep}{3.6pt}",
          small="$^a$FEM solution of a training mesh interpolated to the finer mesh: from scale 1.0 / from scale 0.5.")


def cost():
    T = {**S("timing_training")["models"], **S("timing_followup")["models"]}
    blocks, text = [], []
    for case, name in CASES:
        t = S(f"timing_{case}")
        a = t["surrogate_accuracy"]
        d = 3 if case == "aluminium" else 2
        time = lambda v: rf"${v[0]:.{d}f}\pm{v[1]:.{d}f}$"
        up = lambda v: f"{v[0] / t['surrogate_chain_s'][0]:.1f}"
        rows = [[name, "Surrogate", "0.1", time(t["surrogate_chain_s"]), "1", f"{a['spacetime_T_l2_pct']:.2f}",
                 f"{a['final_T_l2_pct']:.2f}"],
                ["", "FEM", "0.1", time(t["fem_chain_s"]), up(t["fem_chain_s"]), "--", "--"]]
        for r in t["fem_larger_dt"]:
            if case == "team" or r["dt"] == 5.0:
                rows.append(["", "FEM", f"{r['dt']:.1f}", time(r["chain_s"]), up(r["chain_s"]),
                             f"{r['spacetime_T_l2_pct']:.2f}", f"{r['final_T_l2_pct']:.2f}"])
        blocks.append(rows)
        hours = T[f"em_{case}"]["hours"] + T[f"thermal_{case}"]["hours"]
        line = (rf"{name}: training {T[f'em_{case}']['hours']:.2f}\,h (electromagnetic) and "
                rf"{T[f'thermal_{case}']['hours']:.2f}\,h (thermal)")
        if case == "team":
            runs = lambda s: 3600 * hours / (s - t["surrogate_chain_s"][0])
            dt = {round(r["dt"], 3): r["chain_s"][0] for r in t["fem_larger_dt"]}
            line += (rf", recovered after \num{{{runs(t['fem_chain_s'][0]):.0f}}} runs against FEM with "
                     rf"\qty{{0.1}}{{s}} steps, \num{{{runs(dt[0.5]):.0f}}} with \qty{{0.5}}{{s}} and "
                     rf"\num{{{runs(dt[2.5]):.0f}}} with \qty{{2.5}}{{s}}")
        text.append(line + ".")
    text.append(rf"Parametric models: {T['em_param_onemesh']['hours']:.2f}\,h and "
                rf"{T['thermal_param_onemesh']['hours']:.2f}\,h.")
    write("table5_cost", ("llrrrrr",
          [["", "Chain", r"$\Delta t$ [s]", "Time [s]", "Relative time", r"Space--time [\%]", r"Final [\%]"]], blocks),
          "measured end-to-end time of the whole chain, mean and standard deviation of five repeats; errors are against "
          "the FEM chain with 0.1\\,s steps; surrogate on an NVIDIA RTX~5070~Ti, FEM on the CPU of the same machine; "
          "one trained model (seed 0); name the CPU", "cost", small=r"\\ ".join(text))


# --------------------------------------------------------------------------- supplement
def swap():
    axis = np.log([2000.0 + 500 * k for k in range(8)])
    rows = []
    p = seeds("swap_param")
    for label, k in (("Same frequency", "own"), ("Different frequencies", "swapped")):
        rows.append([label, *(pm([x[f"{q}_{k}_pct"] for x in (p if q == "T" else p[:1])]) for q in "AQT")])
    fit = lambda y: np.polyfit(axis, np.log(np.asarray(y) - 22.0), 1)[0]
    one = []
    for x in [S(f"points_onemesh_s{s}")["map"] for s in SEEDS]:
        r = sorted((r for r in x if r["current"] == 3000), key=lambda r: r["frequency"])
        one.append([fit([q["thermal_with_fem_source"][k] for q in r]) for k in ("Tmax_fem", "Tmax_sur")])
    e = [[np.mean([q[k] for q in x["exponents"]]) for k in ("fem", "sur")] for x in p]
    small = (rf"Growth of the peak temperature rise with frequency, $f^n$: FEM $n={np.mean([v[0] for v in e]):.2f}$; "
             rf"models with a mesh per frequency {pm([v[1] for v in e])}; models with one shared mesh "
             rf"{pm([v[1] for v in one])} (FEM there {one[0][0]:.2f}).")
    write("tableS1_swap", ("lrrr", [["Training mesh and source", "$A$", "$Q$", "$T$, FEM source"]], [rows]),
          "models trained with a mesh per frequency: a mesh made for one training frequency gets the source of the same or "
          "of another training frequency; \\qty{3}{kA}; errors [\\%]; one electromagnetic model, three thermal seeds",
          "S-swap", small=small, source=False, place="H")


def rollout():
    blocks = []
    for case, name in CASES:
        r, rows = seeds(f"rollout_{case}"), []
        peak = np.load(FINAL / f"rollout_{case}_s0" / "fields.npz")["Tmax_fem"]
        base = (len(peak) - 1) // 10
        for k in (1, 2, 5, 10) if case == "aluminium" else (1, 2):
            h = [x["horizons"][f"x{k}"] for x in r]
            rows.append([name if k == 1 else "", rf"${k}\times$", f"{peak[k * base]:.0f}",
                         *(pm([x[q] for x in h]) for q in ("final_T_l2_pct", "spacetime_T_l2_pct", "max_step_pct"))])
        blocks.append(rows)
    write("tableS4_rollout", ("lrrrrr",
          [["Case", "Horizon", r"FEM peak [\unit{\celsius}]", "Final", "Space--time", "Largest step"]], blocks),
          "temperature errors [\\%] beyond the training horizon, FEM source, three seeds; TEAM~36 at $2\\times$ is already "
          "above the melting point of steel, so it tests the model and not a real process", "S-rollout",
          source=False, place="H")


def em_loss():
    data = json.loads((FINAL / "extra" / "em_loss.json").read_text())
    blocks = []
    for case, name in CASES:
        rows = []
        for loss, l1 in (("mass", "Lumped mass"), ("precond", "Preconditioned")):
            for sched, l2 in (("exp", "Exponential"), ("cosine", "Cosine")):
                r = [d for d in data if (d["case"], d["loss"], d["schedule"]) == (case, loss, sched)]
                assert len(r) == 3
                to = [str(d["epochs_to"].get("3pct") or "--") for d in r]
                rows.append([name if not rows else "", l1 if sched == "exp" else "", l2, pm([d["A_pct"] for d in r]),
                             pm([d["Q_pct"] for d in r]), " / ".join(to)])
        blocks.append(rows)
    write("tableS7a_em_loss", ("lllrrr", [["Case", "Loss", "Schedule", r"$A$ [\%]", r"$Q$ [\%]", r"Epochs to 3\% in $A$"]],
          blocks),
          "electromagnetic losses and learning-rate schedules, \\num{10000} epochs, three seeds; the last column "
          "gives each seed, checked every 100 epochs; a dash means not reached", "S-emloss", source=False, place="H")


def preconditioners():
    blocks = []
    for case, name in CASES:
        rows = []
        for key, label in (("exact", "Exact"), ("a4", r"Built at $4\,\omega\sigma$"),
                           ("kre", r"$\mathbf K_\mathrm{re}$ only"), ("ilu", "Incomplete LU"), ("jacobi", "Diagonal")):
            r = seeds(f"{case}_precond_cosine", REV / "gate") if key == "exact" else \
                seeds(f"{case}_{key}_cosine", REV / "precond_var")
            v = [100 * x["final_l2"] for x in r]
            rows.append([name if not rows else "", label, *(f"{x:.2f}" for x in v), pm(v)])
        blocks.append(rows)
    write("tableS7b_preconditioners", ("llrrrr", [["Case", "Preconditioner", "Seed 0", "Seed 1", "Seed 2", "Mean"]], blocks),
          "error in $A$ [\\%] for different preconditioners, cosine schedule, \\num{10000} epochs", "S-precond",
          source=False, place="H")


def network_size():
    rows = []
    for L in (4, 8, 12, 16):
        for W in (64, 128):
            r = seeds(f"aluminium_L{L}_W{W}_precond_cosine", REV / "ablation")
            rows.append([L, W, rf"\num{{{r[0]['model']['params']}}}", pm([100 * x["final_l2"] for x in r]),
                         " / ".join(str(x["epochs_to"].get("3pct") or "--") for x in r)])
    write("tableS7c_network_size", ("rrrrr", [["Layers", "Width", "Parameters", r"$A$ [\%]", r"Epochs to 3\%"]], [rows]),
          "size of the electromagnetic network, aluminium case, preconditioned loss, cosine schedule, three seeds",
          "S-size", source=False, place="H")


def thermal_training():
    names = {"full": "Final recipe", "noscale": "Fixed source", "oldloss": "Diagonal scaling",
             "nonoise": "No input noise", "noclip": "No gradient clipping"}
    blocks = []
    for case, name in CASES:
        rows = []
        for v in names if case == "aluminium" else ("full", "noscale", "oldloss"):
            r = seeds(f"{case}_{v}")
            fin, st, sl = ([x[k] for x in r] for k in ("final_T_l2_pct", "spacetime_T_l2_pct", "seed"))
            sl = [x["response"]["slope_Tmax"] for x in r]
            if np.std(fin, ddof=1) > np.mean(fin):  # seeds that disagree completely: list them
                show = lambda x: " / ".join(f"{q:.2f}" if q < 10 else f"{q:.0f}" for q in x)
                cells = [show(st), show(fin), show(sl)]
            else:
                cells = [pm(st), pm(fin), pm(sl)]
            clip = pm([100 * x["clip_fraction"] for x in r], 1) if v != "noclip" else "--"
            rows.append([name if not rows else "", names[v], *cells, clip])
        blocks.append(rows)
    write("tableS7d_thermal_training", ("llrrrr",
          [["Case", "Variant", r"Space--time [\%]", r"Final [\%]", "Response", r"Clipped [\%]"]], blocks),
          "thermal training, one change at a time from the final recipe, \\num{10000} epochs, three seeds (listed one by one "
          "where they disagree); the response is the change of the final peak temperature relative to FEM when the source is "
          "scaled by 0.8 to 1.2 (1: as FEM, 0: ignores the source)", "S-thermal", source=False, place="H",
          setup=r"\setlength{\tabcolsep}{4pt}")


def definitions():
    rows = [["Diffusion", "Unit square, 0.1", "$k=0.1$", r"$T=0$ on all sides", r"$100\sin\pi x\,\sin\pi y$ at $t=0$"],
            ["Mixed boundaries", r"$2\times1$, 0.1", "$k=1$",
             r"\qty{100}{\celsius} left and right; bottom insulated; top $h=10$, $\varepsilon=0.8$, \qty{20}{\celsius}",
             r"\qty{20}{\celsius} at $t=0$"],
            ["Localised source", "Unit square, 0.1", "$k=3$", r"Left insulated; others $h=10$, \qty{20}{\celsius}",
             r"$5\cdot10^4\,e^{-(1-x)/0.2}\,e^{-(y-0.5)^2/0.02}$; \qty{20}{\celsius} at $t=0$"],
            ["$k(T)$", "Unit square, 0.1", r"$k=3,2,1$ at 0, 100, \qty{300}{\celsius}", "As above", "As above"]]
    em = [["Magnetostatic", r"Billet $30\times70$, 1 or 2 turns", r"$\mu_r=100$", "$A=0$ on axis and outer air", r"\qty{3}{kA}"],
          ["Harmonic", "As above", r"$\mu_r=1$, \qty{6.29}{MS/m}", "As above", r"\qty{3}{kA}, \qty{3}{kHz}"],
          ["Skin layer", "As above, 3 turns, layered mesh", r"$\mu_r=1,10,50,100$; \qty{6.29}{MS/m}", "As above",
           r"\qty{3}{kA}, \qty{3}{kHz}"]]
    R = r">{\raggedright\arraybackslash}"
    write("tableS6_definitions", (f"l{R}p{{2.4cm}}{R}p{{2.3cm}}{R}p{{3.1cm}}{R}p{{4.6cm}}",
          [["Test", "Domain, element size", "Material", "Boundaries", "Source, initial state"]], [rows, em]),
          "definitions of the controlled tests; thermal tests have $\\rho=c_p=1$, $\\Delta t=0.01$ and 100 steps; lengths of "
          "the electromagnetic tests in mm, turns $7\\times7$, inner coil diameter 50", "S-definitions", source=False,
          place="H", setup=r"\setlength{\tabcolsep}{4pt}\footnotesize")


def cases():
    """Table 1 is the one of main_revised.tex, unchanged except for the caption."""
    t = (PAPER / "main_revised.tex").read_text(encoding="utf-8")
    end = t.index(r"\end{table}", t.index(r"\label{tab:cases}")) + len(r"\end{table}")
    start = t.rindex(r"\begin{table}", 0, end)
    lines = t[start:end].split("\n")
    lines = [r"  \caption{[To write: definition of both cases; axisymmetric $(r,z)$ domain; $I$ is the peak coil current]}"
             if "\\caption{" in x else x for x in lines]
    (OUT / "table1_cases.tex").write_text("% Body copied from main_revised.tex\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("  table1_cases.tex")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (cases, subsystems, four_cases, generalisation, cost, swap, rollout, definitions, em_loss,
              preconditioners, network_size, thermal_training):
        f()
