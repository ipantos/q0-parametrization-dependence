"""Independent recomputation (numpy, raw chain files, first 30% of rows dropped) of the no-BAO results; compared with results_nobao.json."""
import json, numpy as np, camb
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")
N = json.load(open(REPO / "analysis" / "results_nobao.json"))
def load(n):
    f = open(chain_root(n) + ".1.txt"); h = f.readline().lstrip("#").split(); d = np.loadtxt(f); d = d[int(0.3 * len(d)):]
    return {k: d[:, i] for i, k in enumerate(h)}
def ms(x, w): m = np.sum(w * x) / np.sum(w); return m, np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w))
def q0n(H0, ob, oc, w0, wa):
    p = camb.CAMBparams(); p.set_cosmology(H0=H0, ombh2=ob, omch2=oc, mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
    if w0 is not None: p.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    p.WantCls = False; p.WantTransfer = False; r = camb.get_background(p)
    Om = (ob + oc) / (H0 / 100) ** 2
    return 0.5 * (Om + r.get_Omega("nu", z=0)) + r.get_Omega("photon", z=0) + r.get_Omega("neutrino", z=0) + 0.5 * (1 + 3 * (-1.0 if w0 is None else w0)) * r.get_Omega("de", z=0)
mx = 0
for m in ["LCDM", "wCDM", "CPL", "BA", "JBP", "LOG"]:
    d = load(f"{m}_P_PP"); w = d["weight"]; E = N[f"fit_{m}_P_PP"]
    if m in ["LCDM", "wCDM", "CPL"]:
        W = d.get("w"); A = d.get("wa")
        q = np.array([q0n(d["H0"][i], d["ombh2"][i], d["omch2"][i], None if W is None else W[i], 0.0 if A is None else A[i]) for i in range(len(w))])
        cols = {"q0": q, "Om": d["Om"], "H0": d["H0"]}
        if W is not None: cols["w0"] = W
        if A is not None: cols["w1"] = A
    else:
        cols = {"q0": d["q0"], "w0": d["w0p"], "w1": d["w1p"], "Om": d["Om"], "H0": d["H0"]}
    for k, x in cols.items():
        a, s = ms(x, w); mx = max(mx, abs(a - E[k]["mean"]), abs(s - E[k]["sd"]))
for m in ["LCDM", "wCDM", "CPL", "BA", "JBP", "LOG"]:
    d = load(f"GP_{m}mean_l1.2_s0.6_P_PP"); w = d["weight"]; E = N[f"gp_{m}_l1.2_s0.6_P_PP"]
    for k, c in [("q0", "q0"), ("w0", "w_z0"), ("Om", "Om"), ("H0", "H0")]:
        a, s = ms(d[c], w); mx = max(mx, abs(a - E[k]["mean"]), abs(s - E[k]["sd"]))
print("largest difference between results_nobao.json and the independent recomputation (all means and sds):", mx)
