"""q0 and summary for a BA / JBP / LOG fit made with bg_theory_param,
plus the numerical minimum of chi^2 (start: best sample) and q0 there from
q0 = 0.5*(Om0 + Onu0) + Or0 + 0.5*(1 + 3*w0)*ODE0 and from a numerical derivative of H(z).
Usage, from the model folder (the paths in the yaml are relative to it):
python3 -I ../analysis/analyse_param_fit.py <yaml> <chain_root>, e.g.
cd BA; python3 -I ../analysis/analyse_param_fit.py BA_P_DESI_PP.yaml chains/BA_P_DESI_PP/chain"""
import sys, yaml, numpy as np, camb
from scipy.optimize import minimize
from getdist import loadMCSamples
from cobaya.model import get_model
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bg_theory_param as B

yml, root = sys.argv[1], sys.argv[2]
info = yaml.safe_load(open(yml)); info.pop("sampler"); info.pop("output")
model = info["theory"]["bg"]["model"]
s = loadMCSamples(root, settings={"ignore_rows": 0.3})
wt = s.weights; P = s.getParams()

def wq(x, q):
    i = np.argsort(x); c = np.cumsum(wt[i]) / wt.sum()
    return np.interp(q, c, x[i])

for lab, x in [("q0", P.q0), ("w0", P.w0p), ("w1", P.w1p), ("Om", P.Om), ("H0", P.H0)]:
    m, lo, hi = wq(x, [0.5, 0.15865, 0.84135])
    print(f"{lab:3s} median {m:.4f} +{hi-m:.4f} -{m-lo:.4f}  mean {np.average(x, weights=wt):.4f} sd {np.sqrt(np.cov(x, aweights=wt)):.4f}")

mod = get_model(info)
pn = ["H0", "ombh2", "Om", "w0p", "w1p"]
ib = np.argmin(s.loglikes)
x0 = np.array([getattr(P, k)[ib] for k in pn])
def f(x):
    lp = mod.logposterior(dict(zip(pn, x)))
    return -2 * lp.loglike if np.isfinite(lp.loglike) else 1e30
print("best sample chi2", f(x0))
res = minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-4, "maxiter": 6000})
print("minimum chi2", res.fun, dict(zip(pn, np.round(res.x, 5))))
H0, ob, Om, w0, w1 = res.x; oc = Om * (H0 / 100) ** 2 - ob
lp = mod.logposterior(dict(zip(pn, res.x)))
d = dict(zip(mod.parameterization.derived_params(), lp.derived))
cp = camb.CAMBparams(); cp.set_cosmology(H0=H0, ombh2=ob, omch2=oc, mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
cp.WantCls = False; cp.WantTransfer = False
a, w = B.model_table(w0, w1, model); cp.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
r = camb.get_background(cp); dz = 1e-4
H = r.hubble_parameter(np.array([0, dz, 2 * dz]))
qnum = -1 + (-3 * H[0] + 4 * H[1] - H[2]) / (2 * dz) / H[0]
print("at minimum: q0 formula", d["q0"], " numeric", qnum)
print("P(q0<0) =", wt[P.q0 < 0].sum() / wt.sum())
