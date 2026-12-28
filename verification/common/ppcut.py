"""Pantheon+ (Cobaya likelihood, release v1.8) with a minimum supernova redshift: only zHD > zcut is kept.
The covariance submatrix is selected before inversion; the magnitude offset is marginalized as in Cobaya."""
from cobaya.likelihoods.sn.pantheonplus import PantheonPlus

class PantheonPlusCut(PantheonPlus):
    zcut: float = 0.01
    def configure(self):
        self._apply_mask(zmask=self.zcmb > self.zcut)
        self.pre_vars = 0.0
