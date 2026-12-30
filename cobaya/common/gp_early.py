"""Early-time restrictions for the GP: positive cold dark matter density
and Omega_DE(z = 1090) < 0.01. w(z) is built exactly as in bg_theory.py (nodes, cubic spline,
linear join at 2.5-2.6, mean above 2.6); rho_DE(1090)/rho_DE(0) = exp( integral 3 (1 + w) dln(1+z) )."""
import numpy as np
from bg_theory import gp_w_nodes, w_table

def logprior(u, sigf, ell, w0m, H0, ombh2, Om):
    h2 = (H0 / 100.0) ** 2
    omch2 = Om * h2 - ombh2
    if omch2 <= 0: return -np.inf
    wn = gp_w_nodes(np.asarray(u), sigf, ell, w0m, 0.0)
    a, w = w_table(wn, w0m, 0.0)
    x = -np.log(a)                           # ln(1+z), increasing
    o = np.argsort(x); x, w = x[o], w[o]
    m = x <= np.log(1091.0)
    xs = np.append(x[m], np.log(1091.0)); ws = np.append(w[m], w0m)
    lnf = np.trapezoid(3 * (1 + ws), xs)
    if lnf > 700: return -np.inf
    Or = 2.469e-5 * (1 + 0.2271 * 3.044) / h2
    Ode = 1.0 - Om - Or
    z = 1090.0
    rde = Ode * np.exp(lnf)
    return 0.0 if rde / (rde + Om * (1 + z) ** 3 + Or * (1 + z) ** 4) < 0.01 else -np.inf
