"""Same GP prior as in bg_theory.py, w ~ N(m, sigf^2 [exp(-dz^2/2ell^2) + 1e-6 I]) at z = 0, 0.25, ..., 2.5,
written with other variables: wa = w(0.25), wb = w(1), and nine unit normals v for the remaining nodes given wa, wb."""
import numpy as np
from bg_theory import ZN, NN, JITTER
import gp_early
ORDER = np.array([1, 4, 0, 2, 3, 5, 6, 7, 8, 9, 10])
def corr(z, ell): return np.exp(-(z[:, None] - z)**2 / (2 * ell**2)) + JITTER * np.eye(NN)
def solve(wa, wb, v, sigf, ell, m):
    """Returns u of bg_theory (w = m + sigf L u) and the log density of (wa, wb)."""
    c = np.linalg.cholesky(corr(ZN[ORDER], ell))
    a0 = (wa - m) / sigf / c[0, 0]
    a1 = ((wb - m) / sigf - c[1, 0] * a0) / c[1, 1]
    e = c @ np.concatenate([[a0, a1], v])
    y = np.empty(NN); y[ORDER] = e
    u = np.linalg.solve(np.linalg.cholesky(corr(ZN, ell)), y)
    return u, -0.5 * (a0**2 + a1**2) - 2 * np.log(sigf) - np.log(c[0, 0] * c[1, 1]) - np.log(2 * np.pi)
_last = [None, None]
def u(k, *p):
    if _last[0] != p: _last[:] = [p, solve(p[0], p[1], p[2:11], p[11], np.exp(p[12]), p[13])[0]]
    return _last[1][k]
def logprior(wa, wb, v, sigf, lnell, m, H0, ombh2, Om):
    uu, lp = solve(wa, wb, v, sigf, np.exp(lnell), m)
    return lp + gp_early.logprior(uu, sigf, np.exp(lnell), m, H0, ombh2, Om)
