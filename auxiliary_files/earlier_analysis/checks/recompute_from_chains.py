"""Independent recomputation (numpy only, no getdist, no other script of this repository) of posterior
mean and sd of w0, w1, q0, Om for the 36 chains with BAO: burn-in = first 30% of rows, weights from
column 0. For native-CAMB fits q0 is computed for every kept row from
q0 = 0.5*(Om0 + Onu0) + Or0 + 0.5*(1 + 3*w0)*ODE0 with CAMB densities; for the other chains the stored
q0 column is used and checked against the same formula on 150 random rows."""
import json, numpy as np, camb
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")
def load(name):
    f = chain_root(name) + ".1.txt"; h = open(f).readline().split()[1:]
    d = np.loadtxt(f); d = d[int(0.3 * len(d)):]
    return {k: d[:, i] for i, k in enumerate(h)}
def q0_formula(H0, ob, oc, w0):
    cp = camb.CAMBparams(); cp.set_cosmology(H0=H0, ombh2=ob, omch2=oc, mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
    cp.WantCls = False; cp.WantTransfer = False; r = camb.get_background(cp)
    Om = r.get_Omega("baryon") + r.get_Omega("cdm"); On = r.get_Omega("nu"); Or = r.get_Omega("photon") + r.get_Omega("neutrino"); Ode = r.get_Omega("de")
    return 0.5 * (Om + On) + Or + 0.5 * (1 + 3 * w0) * Ode
def st(x, w):
    m = np.average(x, weights=w); return m, np.sqrt(np.average((x - m) ** 2, weights=w))
out = {}; rng = np.random.default_rng(7)
for c in ["DESI", "SDSS"]:
    for m in ["LCDM", "wCDM", "CPL", "BA", "JBP", "LOG"]:
        d = load(f"{m}_P_{c}_PP"); w = d["weight"]; e = {}
        if m in ("LCDM", "wCDM", "CPL"):
            w0 = -np.ones(len(w)) if m == "LCDM" else d["w"]
            q = np.array([q0_formula(d["H0"][i], d["ombh2"][i], d["omch2"][i], w0[i]) for i in range(len(w))])
            if m == "CPL": e["w1"] = st(d["wa"], w)
        else:
            w0 = d["w0p"]; q = d["q0"]; e["w1"] = st(d["w1p"], w)
            idx = rng.choice(len(w), 150, replace=False)
            e["q0col_maxdev"] = float(max(abs(q[i] - q0_formula(d["H0"][i], d["ombh2"][i], d["omch2"][i], w0[i])) for i in idx))
        if m != "LCDM": e["w0"] = st(w0, w)
        e["q0"] = st(q, w); e["Om"] = st(d["Om"], w); out[f"fit_{m}_P_{c}_PP"] = e; print(f"fit_{m}_P_{c}_PP done", flush=True)
        for t in ["l0.3_s0.9", "l1.2_s0.6", "l5_s0.3"]:
            n = f"GP_{m}mean_{t}_P_{c}_PP"
            try: d = load(n)
            except OSError: continue
            w = d["weight"]; q = d["q0"]; w0 = d["w_z0"]; e = {}
            idx = rng.choice(len(w), 150, replace=False)
            e["q0col_maxdev"] = float(max(abs(q[i] - q0_formula(d["H0"][i], d["ombh2"][i], d["omch2"][i], w0[i])) for i in idx))
            e["w0node_maxdev"] = float(np.max(abs(d["w_z0"] - d["w0"])))
            e["w0"] = st(w0, w); e["q0"] = st(q, w); e["Om"] = st(d["Om"], w)
            e["P(q0>0)"] = float(w[q > 0].sum() / w.sum()); e["q0max"] = float(q.max())
            out[f"gp_{m}_{t}_P_{c}_PP"] = e
print(len(out), "chains"); json.dump(out, open("recomputed.json", "w"), indent=1)
