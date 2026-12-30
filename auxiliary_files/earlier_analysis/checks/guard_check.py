"""Logarithmic form, runs with BAO: the condition that dark energy stays below 1% of the total
density between z = 1090 and z = 1e5, checked on the chains."""
import sys, numpy as np
from scipy.optimize import brentq
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")
sys.path.insert(0, str(REPO / "common"))
from bg_theory_param import de_fraction_log, ZGUARD
def load(n):
    f = open(chain_root(n) + ".1.txt"); h = f.readline().lstrip("#").split(); d = np.loadtxt(f)
    d = d[int(0.3 * len(d)):]; return {k: d[:, i] for i, k in enumerate(h)}
def fmax(w0, w1, H0, ob, oc): return np.max(de_fraction_log(ZGUARD, w0, w1, H0, ob, oc))
for n in ["LOG_P_DESI_PP", "LOG_P_SDSS_PP"]:
    d = load(n); w = d["weight"]; mu = lambda x: np.sum(w * x) / np.sum(w)
    H0, ob, Om = mu(d["H0"]), mu(d["ombh2"]), mu(d["Om"]); oc = Om * (H0 / 100) ** 2 - ob
    b = brentq(lambda x: fmax(-0.86, x, H0, ob, oc) - 0.01, 0.0, 1.0)
    i = np.argmax(d["w1p"]); fr = fmax(d["w0p"][i], d["w1p"][i], d["H0"][i], d["ombh2"][i], d["omch2"][i])
    bi = brentq(lambda x: fmax(d["w0p"][i], x, d["H0"][i], d["ombh2"][i], d["omch2"][i]) - 0.01, 0.0, 1.0)
    fall = max(fmax(d["w0p"][j], d["w1p"][j], d["H0"][j], d["ombh2"][j], d["omch2"][j]) for j in np.where(d["w1p"] > 0)[0])
    print(f"{n}: boundary at w0=-0.86 (mean H0, ombh2, Om of this chain): w1 = {b:.4f}")
    print(f"   largest w1 in kept chain {d['w1p'][i]:.4f} at w0 {d['w0p'][i]:.4f}; its DE fraction max {100*fr:.4f}%; its own boundary w1 = {bi:.4f}")
    print(f"   largest DE fraction (z 1090..1e5) over all samples with w1>0: {100*fall:.3e}%; posterior w1 = {mu(d['w1p']):.3f} +- {np.sqrt(mu((d['w1p']-mu(d['w1p']))**2)):.3f}")
    # Gaussian approximation
    keys = ["H0", "ombh2", "Om", "w0p", "w1p", "q0"]; X = np.column_stack([d[k] for k in keys]); m = np.average(X, axis=0, weights=w)
    C = np.cov(X.T, aweights=w); rng = np.random.default_rng(1); S = rng.multivariate_normal(m, C, 2_000_000)
    ok = (S[:, 3] + S[:, 4] < 0) & (S[:, 2] > 0.05) & (S[:, 2] < 0.7)
    S = S[ok]; cand = np.where(S[:, 4] > 0.05)[0]; ex = np.zeros(len(S), bool)
    hh = (S[cand, 0] / 100) ** 2; oc_c = S[cand, 2] * hh - S[cand, 1]
    for j, k in enumerate(cand): ex[k] = fmax(S[k, 3], S[k, 4], S[k, 0], S[k, 1], oc_c[j]) > 0.01
    sd = S.std(axis=0)
    print(f"   Gaussian approx: fraction beyond the guard {100*ex.mean():.3f}% ; shift of mean w0 {(S[~ex,3].mean()-S[:,3].mean())/sd[3]:+.4f} sigma, q0 {(S[~ex,5].mean()-S[:,5].mean())/sd[5]:+.4f} sigma")
