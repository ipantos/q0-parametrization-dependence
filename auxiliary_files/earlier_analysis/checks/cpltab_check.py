"""chi2 of each likelihood, native CPL vs tabulated CPL, at two test points."""
import yaml, sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]   # repository folder
sys.path.insert(0, str(REPO / "common"))
from cobaya.model import get_model
os.chdir(REPO / "CPL")   # the paths in the yaml files are relative to the model folder
def mk(f):
    d = yaml.safe_load(open(f"{f}.yaml")); d.pop("sampler", None); d.pop("output", None)
    return get_model(d)
nat, tab = mk("CPL_P_DESI_PP"), mk("CPLtab_P_DESI_PP")
pts = [dict(H0=67.5, ombh2=0.02231, Om=0.3095, w0=-0.853, wa=-0.522, Mb=-19.4),
       dict(H0=66.0, ombh2=0.0224, Om=0.325, w0=-0.70, wa=-1.00, Mb=-19.45)]
print("native sampled:", list(nat.parameterization.sampled_params()), " tab sampled:", list(tab.parameterization.sampled_params()))
for p in pts:
    pn = {"H0": p["H0"], "ombh2": p["ombh2"], "Om": p["Om"], "w": p["w0"], "wa": p["wa"]}
    pt = {"H0": p["H0"], "ombh2": p["ombh2"], "Om": p["Om"], "w0p": p["w0"], "w1p": p["wa"]}
    for mdl, pp in [(nat, pn), (tab, pt)]:
        for k in mdl.parameterization.sampled_params():
            if k not in pp: pp[k] = p["Mb"]
    rn = nat.logposterior(pn, as_dict=True); rt = tab.logposterior(pt, as_dict=True)
    print("point", p)
    for k in rn["loglikes"]:
        a, b = -2 * rn["loglikes"][k], -2 * rt["loglikes"][k]; print(f"   {k:30s} native chi2 {a:.6f}  tabulated {b:.6f}  diff {a-b:+.2e}")
    print("   derived q0 tab:", rt["derived"].get("q0"), " w_z0:", rt["derived"].get("w_z0"))
