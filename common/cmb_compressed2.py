import numpy as np
from cobaya.likelihood import Likelihood
class CMBCompressedDESI(Likelihood):
    """Same data vector and covariance as cmb_compressed.py; used with bg_theory.py and bg_theory_param.py."""
    params = {}
    def initialize(self):
        self.vobs = np.array([0.01041027, 0.02223208, 0.14207901])
        C = 1e-9*np.array([[0.0066209942, 0.124442058, -1.19287532],
                           [0.124442058, 21.3441666, -94.0008323],
                           [-1.19287532, -94.0008323, 1488.41714]])
        self.invC = np.linalg.inv(C)
    def get_requirements(self):
        return {"thetastar": None, "ombh2": None, "omch2": None}
    def logp(self, **kw):
        th = self.provider.get_param("thetastar") / 100.0
        ob = self.provider.get_param("ombh2"); obc = ob + self.provider.get_param("omch2")
        d = np.array([th, ob, obc]) - self.vobs
        return -0.5 * d @ self.invC @ d
