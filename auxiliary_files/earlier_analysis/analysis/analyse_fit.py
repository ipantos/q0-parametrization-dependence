"""q0 and summary for a native-CAMB fit (LCDM, wCDM or CPL), plus numerical minimum of chi^2.
q0 = 0.5*(Om0 + Onu0) + Or0 + 0.5*(1 + 3*w0)*ODE0, with CAMB density parameters.
Usage, from the model folder (the paths in the yaml are relative to it):
python3 ../analysis/analyse_fit.py <yaml> <chain_root>, e.g.
cd CPL; python3 ../analysis/analyse_fit.py CPL_P_DESI_PP.yaml chains/CPL_P_DESI_PP/chain"""
import sys, yaml, numpy as np, camb
from scipy.optimize import minimize
from getdist import loadMCSamples
from cobaya.model import get_model
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
yml, root = sys.argv[1], sys.argv[2]
def bg(H0, ob, oc, w=None, wa=0.0):
    p = camb.CAMBparams(); p.set_cosmology(H0=H0, ombh2=ob, omch2=oc, mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
    p.WantCls = False; p.WantTransfer = False
    if w is not None: p.set_dark_energy(w=w, wa=wa, dark_energy_model="ppf")
    return camb.get_background(p, no_thermo=True)
def q0_formula(H0, ob, oc, w, wa=0.0):
    r = bg(H0, ob, oc, w, wa); Om = (ob+oc)/(H0/100)**2
    return 0.5*(Om + r.get_Omega("nu")) + r.get_Omega("photon") + r.get_Omega("neutrino") + 0.5*(1+3*w)*r.get_Omega("de")
def q0_num(H0, ob, oc, w, wa=0.0, dz=1e-4):
    H = bg(H0, ob, oc, w, wa).hubble_parameter(np.array([0, dz, 2*dz]))
    return -1 + (-3*H[0]+4*H[1]-H[2])/(2*dz)/H[0]
def wq(x, wt, q):
    i = np.argsort(x); c = np.cumsum(wt[i]); c /= c[-1]; return np.interp(q, c, x[i])
s = loadMCSamples(root, settings={"ignore_rows": 0.3}); wt = s.weights
names = [n.name for n in s.paramNames.names]
hasw = "w" in names
W = s["w"] if hasw else -np.ones(len(wt))
haswa = "wa" in names
WA = s["wa"] if haswa else np.zeros(len(wt))
q = np.array([q0_formula(a, b, c, d, e) for a, b, c, d, e in zip(s["H0"], s["ombh2"], s["omch2"], W, WA)])
for lab, x in [("q0", q), ("w", W), ("wa", WA), ("Om", s["Om"]), ("H0", s["H0"])]:
    lo, m, hi = wq(x, wt, [0.16, 0.5, 0.84]); print(f"{lab:3s} median {m:.4f} +{hi-m:.4f} -{m-lo:.4f}")
# numerical minimum of chi^2 from best sample
info = yaml.safe_load(open(yml)); info.pop("sampler"); info.pop("output")
mod = get_model(info)
pn = ["H0", "ombh2", "Om"] + (["w"] if hasw else []) + (["wa"] if haswa else [])
k = np.argmin(s.loglikes); x0 = np.array([s[n][k] for n in pn])
f = lambda x: -2*mod.loglike(dict(zip(pn, x)), return_derived=False)
res = minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-4, "maxiter": 4000})
print("best sample chi2", f(x0), "-> minimum chi2", res.fun, dict(zip(pn, np.round(res.x, 5))))
H0, ob, Om = res.x[:3]; oc = Om*(H0/100)**2 - ob; wb = res.x[3] if hasw else -1.0; wab = res.x[4] if haswa else 0.0
print("at minimum: q0 formula", q0_formula(H0, ob, oc, wb, wab), " numeric", q0_num(H0, ob, oc, wb, wab))
print("P(q0<0) =", wt[q < 0].sum() / wt.sum())
