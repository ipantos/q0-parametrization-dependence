"""For each GP chain with BAO (except the Planck+SDSS+Pantheon+ GPs of BA, JBP and LOG, see
check_q0_gp_param_sdss.py): at the best sample, q0 = 0.5*(Om0 + Onu0) + Or0 + 0.5*(1 + 3*w0)*ODE0
(derived parameter in the chain)
versus q0 = -1 + (dH/dz)/H at z=0 from CAMB with the same w(z) table."""
import sys, numpy as np, camb, yaml
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
def chain_root(run):
    """Root name of the chain files of a run, in <model folder>/chains/<run>/."""
    model = run[3:].split("mean")[0] if run.startswith("GP_") else run.split("_")[0]
    return str(REPO / model / "chains" / run / "chain")
sys.path.insert(0, str(REPO / "common"))
import bg_theory as B0, bg_theory_param as BP
from getdist import loadMCSamples
runs = [(m, t, c) for c in ["P_DESI_PP", "P_SDSS_PP"] for m in ["LCDM", "wCDM", "CPL"] for t in ["l0.3_s0.9", "l1.2_s0.6", "l5_s0.3"]]
runs += [(m, "l1.2_s0.6", "P_DESI_PP") for m in ["BA", "JBP", "LOG"]]
for m, t, c in runs:
    root = chain_root(f"GP_{m}mean_{t}_{c}")
    info = yaml.safe_load(open(root + ".updated.yaml"))
    s = loadMCSamples(root, settings={"ignore_rows": 0.3}); P = s.getParams(); i = np.argmin(s.loglikes)
    u = np.array([getattr(P, f"u{k}")[i] for k in range(11)])
    pr = info["params"]; sigf, ell = pr["sigf"]["value"] if isinstance(pr["sigf"], dict) else pr["sigf"], pr["ell"]["value"] if isinstance(pr["ell"], dict) else pr["ell"]
    if m in ["BA", "JBP", "LOG"]:
        mod = {"BA": "ba", "JBP": "jbp", "LOG": "log"}[m]
        g = lambda k: pr[k]["value"] if isinstance(pr[k], dict) else pr[k]
        w0m, w1m = g("w0m"), g("w1m")
        wn = BP.gp_w_nodes(u, sigf, ell, w0m, w1m, mod); a, w = BP.gp_table(wn, w0m, w1m, mod)
    else:
        g = lambda k, d: (pr[k]["value"] if isinstance(pr[k], dict) else pr[k]) if k in pr else d
        w0m, wam = g("w0m", -1.0), g("wam", 0.0)
        wn = B0.gp_w_nodes(u, sigf, ell, w0m, wam); a, w = B0.w_table(wn, w0m, wam)
    H0, ob, oc = P.H0[i], P.ombh2[i], P.omch2[i]
    cp = camb.CAMBparams(); cp.set_cosmology(H0=H0, ombh2=ob, omch2=oc, mnu=0.06, num_massive_neutrinos=1, nnu=3.044)
    cp.WantCls = False; cp.WantTransfer = False; cp.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
    r = camb.get_background(cp); dz = 1e-4; Hz = r.hubble_parameter(np.array([0, dz, 2 * dz]))
    qn = -1 + (-3 * Hz[0] + 4 * Hz[1] - Hz[2]) / (2 * dz) / Hz[0]
    print(f"{m:4s} {t:10s} {c}: chain q0 {P.q0[i]:.5f}  numeric {qn:.5f}  diff {P.q0[i]-qn:+.5f}  w0 node {wn[0]:.4f} chain {P.w_z0[i]:.4f}", flush=True)
