"""Early-time restrictions of the revised manuscript (Appendix A.1), applied as priors:
positive cold dark matter density, and Omega_DE(z = 1090) < 0.01, where
rho_DE(z)/rho_DE(0) = exp( integral_0^z 3 (1 + w(z')) / (1 + z') dz' ),
radiation Omega_r h^2 = 2.469e-5 (1 + 0.2271 * 3.044) (neutrino counted as relativistic),
matter Omega_m = (omega_b + omega_c) / h^2."""
import numpy as np
from scipy.integrate import quad

def w_of_z(z, w0, w1, model):
    if model == "lcdm": return -1.0
    if model == "wcdm": return w0
    if model == "cpl": return w0 + w1 * z / (1 + z)
    if model == "ba": return w0 + w1 * z * (1 + z) / (1 + z**2)
    if model == "jbp": return w0 + w1 * z / (1 + z) ** 2
    if model == "log": return w0 + w1 * np.log1p(z)
    raise ValueError(model)

def ln_fde(z, w0, w1, model):
    if model == "lcdm": return 0.0
    if model == "wcdm": return 3 * (1 + w0) * np.log1p(z)
    if model == "cpl": return 3 * (1 + w0 + w1) * np.log1p(z) - 3 * w1 * z / (1 + z)
    if model == "log":
        L = np.log1p(z); return 3 * (1 + w0) * L + 1.5 * w1 * L * L
    # BA and JBP: numerical integral in ln(1+z)
    f = lambda x: 3 * (1 + w_of_z(np.expm1(x), w0, w1, model))
    return quad(f, 0.0, np.log1p(z), limit=200)[0]

def omega_de(z, w0, w1, model, H0, ombh2, omch2):
    h2 = (H0 / 100.0) ** 2
    Om = (ombh2 + omch2) / h2
    Or = 2.469e-5 * (1 + 0.2271 * 3.044) / h2
    Ode = 1.0 - Om - Or
    l = ln_fde(z, w0, w1, model)
    if l > 700: return 1.0
    rde = Ode * np.exp(l)
    return rde / (rde + Om * (1 + z) ** 3 + Or * (1 + z) ** 4)

def logprior(model, H0, ombh2, omch2, w0=-1.0, w1=0.0):
    if omch2 <= 0: return -np.inf
    if model in ("cpl", "log") and w0 + w1 >= 0: return -np.inf
    return 0.0 if omega_de(1090.0, w0, w1, model, H0, ombh2, omch2) < 0.01 else -np.inf
