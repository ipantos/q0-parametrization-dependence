"""Collect w0 and q0 from all converged chains (burn-in 30%), with one uniform definition:
central value = weighted posterior mean, sigma = weighted posterior standard deviation;
the median and 68% interval are also stored. q0 for the native-CAMB fits (LCDM, wCDM, CPL)
is computed for every sample from q0 = 0.5*(Om0 + Onu0) + Or0 + 0.5*(1 + 3*w0)*ODE0 with CAMB's
present-day density parameters; for the bg_theory / bg_theory_param chains it is the derived
parameter q0 (same formula).
Distances: |a-b| / sqrt(sa^2 + sb^2). Output: results.json"""
import json, numpy as np, camb
from getdist import loadMCSamples
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")

def stats(x, w):
    m = np.average(x, weights=w); sd = np.sqrt(np.average((x - m) ** 2, weights=w))
    i = np.argsort(x); c = np.cumsum(w[i]) / w.sum()
    med, lo, hi = np.interp([0.5, 0.15865, 0.84135], c, x[i])
    return dict(mean=float(m), sd=float(sd), med=float(med), lo=float(lo), hi=float(hi))

def q0_native(H0, ob, oc, w0, wa):
    p = camb.CAMBparams(); p.set_cosmology(H0=H0, ombh2=ob, omch2=oc, mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
    if w0 is not None: p.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    p.WantCls = False; p.WantTransfer = False
    r = camb.get_background(p)
    Om = (ob + oc) / (H0 / 100) ** 2
    Onu = r.get_Omega("nu", z=0); Or = r.get_Omega("photon", z=0) + r.get_Omega("neutrino", z=0)
    Ode = r.get_Omega("de", z=0)
    return 0.5 * (Om + Onu) + Or + 0.5 * (1 + 3 * (-1.0 if w0 is None else w0)) * Ode

out = {}
for combo in ["P_DESI_PP", "P_SDSS_PP"]:
    for m in ["LCDM", "wCDM", "CPL"]:
        s = loadMCSamples(chain_root(f"{m}_{combo}"), settings={"ignore_rows": 0.3}); P = s.getParams(); w = s.weights
        W0 = getattr(P, "w", None); WA = getattr(P, "wa", None)
        q = np.array([q0_native(P.H0[i], P.ombh2[i], P.omch2[i], None if W0 is None else W0[i],
                                0.0 if WA is None else WA[i]) for i in range(len(w))])
        d = {"q0": stats(q, w), "Om": stats(P.Om, w)}
        if W0 is not None: d["w0"] = stats(W0, w)
        if WA is not None: d["w1"] = stats(WA, w)
        out[f"fit_{m}_{combo}"] = d; print(f"fit_{m}_{combo}", d["q0"]["mean"], d["q0"]["sd"], flush=True)
for m in ["BA", "JBP", "LOG"]:
    s = loadMCSamples(chain_root(f"{m}_P_DESI_PP"), settings={"ignore_rows": 0.3}); P = s.getParams(); w = s.weights
    out[f"fit_{m}_P_DESI_PP"] = {"q0": stats(P.q0, w), "w0": stats(P.w0p, w), "w1": stats(P.w1p, w), "Om": stats(P.Om, w)}
gps = [(m, t, c) for c in ["P_DESI_PP", "P_SDSS_PP"] for m in ["LCDM", "wCDM", "CPL"] for t in ["l0.3_s0.9", "l1.2_s0.6", "l5_s0.3"]]
gps += [(m, "l1.2_s0.6", "P_DESI_PP") for m in ["BA", "JBP", "LOG"]]
for m, t, c in gps:
    s = loadMCSamples(chain_root(f"GP_{m}mean_{t}_{c}"), settings={"ignore_rows": 0.3}); P = s.getParams(); w = s.weights
    out[f"gp_{m}_{t}_{c}"] = {"q0": stats(P.q0, w), "w0": stats(P.w_z0, w), "Om": stats(P.Om, w)}
json.dump(out, open(REPO / "analysis" / "results.json", "w"), indent=1)
print("written", len(out))
