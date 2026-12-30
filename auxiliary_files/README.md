# Auxiliary files

## fixed_mean_analysis

Importance sampling written by L. Perivolaropoulos, code and results unchanged. It contains the six parametric models and nine GPs
with the mean fixed at w = −1.

The paper takes from here everything that concerns the parametric models. The GP results of this folder are
replaced by those with a free mean in `../importance_sampling`.

- `results/posteriors.csv`: the main fits. `results/convergence.csv`: their convergence tests.
- `results/redshift.csv`: supernova redshift cuts and SDSS without MGS. `results/qz.csv`: q(z).
- `results/prior_test.csv`, `results/stress.csv`: fits with a common prior range for the change of w, for different choices of
  the redshift where the range is matched, and a stricter limit on the slope of the logarithmic form.
- `results/mean_sensitivity.csv`: GPs with the mean moved by ±0.2.
- `results/mock_final.csv`: fits to mock DESI data. `results/mock_recovery.csv`: the same before the repeated fits.
- `results/archive_posteriors.csv`: the 48 chains of `earlier_analysis`.
- `results/accuracy.csv`, `results/likelihood_checks.csv`, `results/sn_projection.csv`: numerical checks of the likelihoods.

To run it, copy the folder under the name `submission` and give, from the folder that contains it,
`python submission/reproduce.py all`. `python submission/reproduce.py verify` checks the stored results. It was run with
Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and CAMB 2.0.5.

## earlier_analysis

48 Cobaya chains with compressed CMB and Pantheon+, with DESI, with SDSS and without BAO: the six parametric models, and GPs whose
mean function is one of these models with its parameters at the minimum of χ². See the README of the folder.
