"""Background-only CAMB theory for Cobaya, used for the GP reconstructions of w(z) with the
LCDM, wCDM and CPL mean functions (mode "gp").
GP: nodes z_k = 0, 0.25, ..., 2.5. Prior w ~ N(mean, sigma_f^2 C(ell)), sampled non-centred:
w = mean + sigma_f * L(ell) u, with u_k ~ N(0,1) (prior set in the yaml).
Between nodes: cubic spline in z. Above z=2.5: linear to the mean function at z=2.6, then the mean function."""
import numpy as np, camb
from scipy.interpolate import CubicSpline
from cobaya.theory import Theory

ZN = np.linspace(0.0, 2.5, 11)
NN = len(ZN)
JITTER = 1e-6   # added to the diagonal of the correlation matrix C (relative to sigma_f^2)

def mean_w(z, w0m=-1.0, wam=0.0):
    """Mean function of the GP: CPL form (LCDM: -1,0; wCDM: w,0; CPL: w0,wa)."""
    z = np.asarray(z, dtype=float)
    return w0m + wam * z / (1 + z)

def gp_w_nodes(u, sigf, ell, w0m=-1.0, wam=0.0):
    dz = ZN[:, None] - ZN[None, :]
    C = np.exp(-dz**2 / (2 * ell**2)) + JITTER * np.eye(NN)
    L = np.linalg.cholesky(C)
    return mean_w(ZN, w0m, wam) + sigf * (L @ u)

def w_table(wn, w0m=-1.0, wam=0.0):
    """Cubic spline through the nodes up to z=2.5; linear from w(2.5) to the mean
    function at z=2.6; the mean function above z=2.6."""
    sp = CubicSpline(ZN, wn)
    z1 = np.linspace(0, 2.5, 251)
    z2 = np.linspace(2.51, 2.6, 10)
    m26 = float(mean_w(2.6, w0m, wam))
    w2 = wn[-1] + (m26 - wn[-1]) * (z2 - 2.5) / 0.1
    z3 = np.geomspace(2.65, 1e5, 200)
    z = np.concatenate([z1, z2, z3]); w = np.concatenate([sp(z1), w2, mean_w(z3, w0m, wam)])
    a = 1 / (1 + z)
    return a[::-1], w[::-1]

class BackgroundCAMB(Theory):
    mode = "lcdm"          # "lcdm" or "gp"
    params = {}

    def initialize(self):
        self._z = {}

    def get_requirements(self):
        return {}

    def get_can_support_params(self):
        base = ["H0", "ombh2", "omch2"]
        if self.mode == "gp":
            base += ["sigf", "ell", "w0m", "wam"] + [f"u{k}" for k in range(NN)]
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
        if self.mode == "gp":
            u = np.array([p[f"u{k}"] for k in range(NN)])
            w0m, wam = p.get("w0m", -1.0), p.get("wam", 0.0)
            wn = gp_w_nodes(u, p["sigf"], p["ell"], w0m, wam)
            a, w = w_table(wn, w0m, wam)
            cp.set_dark_energy_w_a(a, w, dark_energy_model="ppf")
        try:
            r = camb.get_background(cp)
        except Exception as e:
            self.log.error(repr(e)); return False
        d = r.get_derived_params()
        state["results"] = r
        w0 = -1.0 if wn is None else wn[0]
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
