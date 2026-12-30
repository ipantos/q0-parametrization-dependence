"""Adds to results.json the Planck+SDSS+Pantheon+ fits of BA, JBP, LOG and their GPs with
(l, sigma_f) = (1.2, 0.6); same definitions as collect_results.py (burn-in 30%, weighted
mean and sd, median and 68% interval). Existing entries are left unchanged."""
import json, numpy as np
from getdist import loadMCSamples
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")
F = REPO / "analysis" / "results.json"
def stats(x, w):
    m = np.average(x, weights=w); sd = np.sqrt(np.average((x - m) ** 2, weights=w))
    i = np.argsort(x); c = np.cumsum(w[i]) / w.sum()
    med, lo, hi = np.interp([0.5, 0.15865, 0.84135], c, x[i])
    return dict(mean=float(m), sd=float(sd), med=float(med), lo=float(lo), hi=float(hi))
out = json.load(open(F)); n0 = len(out)
for m in ["BA", "JBP", "LOG"]:
    s = loadMCSamples(chain_root(f"{m}_P_SDSS_PP"), settings={"ignore_rows": 0.3}); P = s.getParams(); w = s.weights
    out[f"fit_{m}_P_SDSS_PP"] = {"q0": stats(P.q0, w), "w0": stats(P.w0p, w), "w1": stats(P.w1p, w), "Om": stats(P.Om, w)}
    s = loadMCSamples(chain_root(f"GP_{m}mean_l1.2_s0.6_P_SDSS_PP"), settings={"ignore_rows": 0.3}); P = s.getParams(); w = s.weights
    out[f"gp_{m}_l1.2_s0.6_P_SDSS_PP"] = {"q0": stats(P.q0, w), "w0": stats(P.w_z0, w), "Om": stats(P.Om, w)}
json.dump(out, open(F, "w"), indent=1); print("entries", n0, "->", len(out))
