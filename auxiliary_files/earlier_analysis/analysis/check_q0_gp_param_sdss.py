"""Planck+SDSS+Pantheon+ GPs of BA, JBP and LOG: at the best sample,
q0 = 0.5*(Om0 + Onu0) + Or0 + 0.5*(1 + 3*w0)*ODE0 (derived parameter in the chain) versus a numerical
derivative of H(z) (same method as check_q0_gp.py)."""
import sys, numpy as np, camb, yaml
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")
sys.path.insert(0, str(REPO / "common"))
import bg_theory_param as BP
from getdist import loadMCSamples
for m in ["BA", "JBP", "LOG"]:
    root = chain_root(f"GP_{m}mean_l1.2_s0.6_P_SDSS_PP")
    info = yaml.safe_load(open(root + ".updated.yaml")); pr = info["params"]
    g = lambda k: pr[k]["value"] if isinstance(pr[k], dict) else pr[k]
    s = loadMCSamples(root, settings={"ignore_rows": 0.3}); P = s.getParams(); i = np.argmin(s.loglikes)
    u = np.array([getattr(P, f"u{k}")[i] for k in range(11)])
    mod = {"BA": "ba", "JBP": "jbp", "LOG": "log"}[m]
    wn = BP.gp_w_nodes(u, g("sigf"), g("ell"), g("w0m"), g("w1m"), mod); a, w = BP.gp_table(wn, g("w0m"), g("w1m"), mod)
    cp = camb.CAMBparams(); cp.set_cosmology(H0=P.H0[i], ombh2=P.ombh2[i], omch2=P.omch2[i], mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
    cp.WantCls = False; cp.WantTransfer = False; cp.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
    r = camb.get_background(cp); dz = 1e-4; Hz = r.hubble_parameter(np.array([0, dz, 2 * dz]))
    qn = -1 + (-3 * Hz[0] + 4 * Hz[1] - Hz[2]) / (2 * dz) / Hz[0]
    sd = np.sqrt(np.cov(P.q0, aweights=s.weights))
    print(f"{m}: chain q0 {P.q0[i]:.5f} numeric {qn:.5f} diff {P.q0[i]-qn:+.5f} ({abs(P.q0[i]-qn)/sd:.3f} sigma); w0 node {wn[0]:.4f} chain {P.w_z0[i]:.4f}")
