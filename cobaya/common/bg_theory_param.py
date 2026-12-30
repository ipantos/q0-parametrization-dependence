"""Background-only CAMB theory for Cobaya, for parametrized w(z) models passed to CAMB
as a table w(a) (PPF), and for a GP on w(z) whose mean function is such a model.

Models (w0, w1 are the two parameters of each form):
  cpl : w0 + w1 z/(1+z)                 (validation against CAMB's native w0-wa)
  ba  : w0 + w1 z(1+z)/(1+z^2)
  jbp : w0 + w1 z/(1+z)^2
  log : w0 + w1 ln(1+z)
GP: same nodes, kernel, non-centred sampling and tails as bg_theory.py, with the mean
function W(z; w0m, w1m, model)."""
import numpy as np, camb
from scipy.interpolate import CubicSpline
from cobaya.theory import Theory

ZN = np.linspace(0.0, 2.5, 11)
NN = len(ZN)
JITTER = 1e-6

def W(z, w0, w1, model):
    z = np.asarray(z, dtype=float)
    if model == "cpl":
        return w0 + w1 * z / (1 + z)
    if model == "ba":
        return w0 + w1 * z * (1 + z) / (1 + z**2)
    if model == "jbp":
        return w0 + w1 * z / (1 + z) ** 2
    if model == "log":
        return w0 + w1 * np.log1p(z)
    raise ValueError(model)

ZTAB = np.concatenate([np.linspace(0, 2.6, 261)[:-1], np.geomspace(2.6, 1e5, 400)])

def model_table(w0, w1, model):
    a = 1 / (1 + ZTAB)
    return a[::-1], W(ZTAB, w0, w1, model)[::-1]

def gp_w_nodes(u, sigf, ell, w0m, w1m, model):
    dz = ZN[:, None] - ZN[None, :]
    C = np.exp(-dz**2 / (2 * ell**2)) + JITTER * np.eye(NN)
    L = np.linalg.cholesky(C)
    return W(ZN, w0m, w1m, model) + sigf * (L @ u)

def gp_table(wn, w0m, w1m, model):
    sp = CubicSpline(ZN, wn)
    z1 = np.linspace(0, 2.5, 251)
    z2 = np.linspace(2.51, 2.6, 10)
    m26 = float(W(2.6, w0m, w1m, model))
    w2 = wn[-1] + (m26 - wn[-1]) * (z2 - 2.5) / 0.1
    z3 = np.geomspace(2.65, 1e5, 200)
    z = np.concatenate([z1, z2, z3]); w = np.concatenate([sp(z1), w2, W(z3, w0m, w1m, model)])
    a = 1 / (1 + z)
    return a[::-1], w[::-1]

ZGUARD = np.geomspace(1090.0, 1e5, 400)

def de_fraction_log(z, w0, w1, H0, ombh2, omch2):
    """Omega_DE(z) for w = w0 + w1 ln(1+z): f_DE = (1+z)^{3(1+w0)} exp(1.5 w1 ln^2(1+z));
    radiation Omega_g h^2 = 2.469e-5 times (1 + 0.2271 N_eff), N_eff = 3.044;
    matter = (ombh2+omch2)/h^2 (the 0.06 eV neutrino is relativistic at z = 1090)."""
    h2 = (H0 / 100.0) ** 2
    Om = (ombh2 + omch2) / h2
    Or = 2.469e-5 * (1 + 0.2271 * 3.044) / h2
    Ode = 1.0 - Om - Or
    L = np.log1p(z)
    rde = Ode * np.exp(3 * (1 + w0) * L + 1.5 * w1 * L * L)
    rtot = Om * (1 + z) ** 3 + Or * (1 + z) ** 4 + rde
    return rde / rtot

class BackgroundCAMBParam(Theory):
    mode = "fit"      # "fit" or "gp"
    model = "cpl"     # cpl, ba, jbp, log
    params = {}

    def initialize(self):
        self._z = {}

    def get_requirements(self):
        return {}

    def get_can_support_params(self):
        base = ["H0", "ombh2", "omch2"]
        if self.mode == "fit":
            base += ["w0p", "w1p"]
        else:
            base += ["sigf", "ell", "w0m", "w1m"] + [f"u{k}" for k in range(NN)]
        return base

    def get_can_provide_params(self):
        out = ["thetastar", "rdrag", "q0", "w_z0"]
        if self.mode == "gp":
            out += [f"w{k}" for k in range(NN)]
        return out

    def must_provide(self, **requirements):
        for k, v in requirements.items():
            if k in ("angular_diameter_distance", "Hubble"):
                z = np.atleast_1d(v["z"])
                self._z[k] = np.unique(np.concatenate([self._z.get(k, np.array([])), z]))
        return {}

    def calculate(self, state, want_derived=True, **p):
        cp = camb.CAMBparams()
        try:
            cp.set_cosmology(H0=p["H0"], ombh2=p["ombh2"], omch2=p["omch2"], mnu=0.06,
                             num_massive_neutrinos=1, nnu=3.044)
        except Exception as e:
            self.log.error(repr(e)); return False
        cp.WantCls = False; cp.WantTransfer = False
        wn = None
        # Logarithmic model only: reject before calling CAMB if dark energy exceeds 1% of
        # the total density at any z between 1090 and 1e5 (analytic f_DE; CAMB crashes there).
        if self.model == "log":
            a0, a1 = (p["w0p"], p["w1p"]) if self.mode == "fit" else (p["w0m"], p["w1m"])
            if np.max(de_fraction_log(ZGUARD, a0, a1, p["H0"], p["ombh2"], p["omch2"])) > 0.01:
                return False
        if self.mode == "fit":
            a, w = model_table(p["w0p"], p["w1p"], self.model)
            w0 = float(W(0.0, p["w0p"], p["w1p"], self.model))
        else:
            u = np.array([p[f"u{k}"] for k in range(NN)])
            wn = gp_w_nodes(u, p["sigf"], p["ell"], p["w0m"], p["w1m"], self.model)
            a, w = gp_table(wn, p["w0m"], p["w1m"], self.model)
            w0 = wn[0]
        try:
            cp.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
            r = camb.get_background(cp)
        except Exception as e:
            self.log.error(repr(e)); return False
        d = r.get_derived_params()
        state["results"] = r
        Om = (p["ombh2"] + p["omch2"]) / (p["H0"] / 100) ** 2
        Onu = r.get_Omega("nu", z=0); Or = r.get_Omega("photon", z=0) + r.get_Omega("neutrino", z=0)
        Ode = r.get_Omega("de", z=0)
        der = {"thetastar": d["thetastar"], "rdrag": d["rdrag"], "w_z0": w0,
               "q0": 0.5 * (Om + Onu) + Or + 0.5 * (1 + 3 * w0) * Ode}
        if wn is not None:
            der.update({f"w{k}": wn[k] for k in range(NN)})
        state["derived"] = der

    def get_angular_diameter_distance(self, z):
        return self.current_state["results"].angular_diameter_distance(np.atleast_1d(z))

    def get_Hubble(self, z, units="km/s/Mpc"):
        H = self.current_state["results"].hubble_parameter(np.atleast_1d(z))
        return H if units == "km/s/Mpc" else H / 299792.458
