# q0-parametrization-dependence

Configuration files, code and MCMC chains for a study of how the present-day
deceleration parameter q0, and the present value of the dark-energy equation of
state w0 = w(z=0), depend on the functional form assumed for w(z). The same data
are analysed with six parametric models and with Gaussian-process (GP)
reconstructions of w(z). Paper in preparation.

## Data combinations

All chains use a compressed CMB likelihood (the DESI DR2 compression: a Gaussian
in θ*, ω_b and ω_bc), labelled "P" in the run names. The same likelihood is in two files:
`common/cmb_compressed.py`, used with native CAMB, and `common/cmb_compressed2.py`, used with
the background theories `common/bg_theory.py` and `common/bg_theory_param.py`.
Three combinations are used:

- `P_DESI_PP`: compressed CMB + DESI DR2 BAO (z = 0.295, 0.510, 0.706, 0.934,
  1.321, 1.484, 2.330) + Pantheon+.
- `P_SDSS_PP`: compressed CMB + SDSS BAO (DR7 MGS z = 0.15; DR12 LRG z = 0.38, 0.51;
  DR16 eBOSS LRG z = 0.698, ELG z = 0.845, QSO z = 1.48, Lyα auto and cross z = 2.334)
  + Pantheon+.
- `P_PP`: compressed CMB + Pantheon+, without BAO.

Pantheon+ is used through the Cobaya likelihood `sn.pantheonplus`
(light curves with z > 0.01, full covariance), with the absolute magnitude
marginalized analytically. The BAO likelihoods are the Cobaya BAO-only
likelihoods of DESI DR2 and SDSS.

## Models

- ΛCDM (w = −1), wCDM (constant w) and CPL, w(z) = w0 + w1 z/(1+z): native CAMB.
- BA, w(z) = w0 + w1 z(1+z)/(1+z²); JBP, w(z) = w0 + w1 z/(1+z)²;
  logarithmic, w(z) = w0 + w1 ln(1+z): w(a) passed to CAMB as a table
  (`common/bg_theory_param.py`).

Dark-energy perturbations are treated with the PPF method. One massive neutrino
with 0.06 eV, N_eff = 3.044. Flat priors: H0 ∈ [40, 100], ω_b ∈ [0.005, 0.1],
Ω_m0 ∈ [0.05, 0.7] (baryons and cold dark matter), w0 ∈ [−3, 1], w1 ∈ [−3, 2].
For the logarithmic form, two further conditions apply: w0 + w1 < 0, and any point
whose dark-energy fraction exceeds 1% at some redshift between z = 1090 and z = 10⁵
is rejected (otherwise CAMB stops with an error).

## Gaussian processes

The values of w at 11 nodes, z = 0, 0.25, ..., 2.5, are free parameters of the chain.
Their prior is Gaussian with a squared-exponential covariance of amplitude σ_f and
correlation length ℓ, around a mean function. The mean function is one of the six
models, with the parameter values at its χ² minimum on the same data. The chains
sample u_k ~ N(0,1), with w = mean + σ_f L u, where L is the Cholesky factor of the
correlation matrix. Between the nodes w(z) is a cubic spline. Between z = 2.5 and 2.6
it goes linearly to the mean function, which it follows above z = 2.6.
The hyperparameters are fixed: (ℓ, σ_f) = (0.3, 0.9), (1.2, 0.6) and (5, 0.3).
`common/bg_theory.py` is used for the ΛCDM, wCDM and CPL mean functions and
`common/bg_theory_param.py` for the BA, JBP and logarithmic ones.

## Runs and file names

- Fits: `<MODEL>_P_<DATA>_PP`, e.g. `CPL_P_DESI_PP`; without BAO: `<MODEL>_P_PP`.
- GPs: `GP_<MODEL>mean_l<ℓ>_s<σ_f>_P_<DATA>_PP`, e.g. `GP_BAmean_l1.2_s0.6_P_SDSS_PP`;
  without BAO: `GP_<MODEL>mean_l1.2_s0.6_P_PP`.

Each model folder (`LCDM`, `wCDM`, `CPL`, `BA`, `JBP`, `LOG`) holds the Cobaya
configuration files (`*.yaml`) and, in `chains/<run>/`, the chain (`chain.1.txt`),
its convergence history (`chain.progress`) and the full configuration as run
(`chain.updated.yaml`).

Contents:

- ΛCDM, wCDM, CPL: fits and GPs with all three (ℓ, σ_f) pairs, for `P_DESI_PP` and `P_SDSS_PP`.
- BA, JBP, logarithmic: fits and GPs with (ℓ, σ_f) = (1.2, 0.6), for `P_DESI_PP` and `P_SDSS_PP`.
- All six models: fit and GP with (ℓ, σ_f) = (1.2, 0.6), for `P_PP`.
- `CPL/CPLtab_P_DESI_PP.yaml`: CPL passed to CAMB as a table, used only to validate
  the tabulated implementation against native CAMB (`checks/cpltab_check.py`).

All chains in this repository satisfy the Gelman–Rubin criterion R − 1 < 0.01.

## Analysis

In the analysis the first 30% of each chain is discarded. Central values are
weighted posterior means and uncertainties weighted standard deviations.
The deceleration parameter is computed as

q0 = ½(Ω_m0 + Ω_ν0) + Ω_r0 + ½(1 + 3w0) Ω_DE0,

with the present-day density parameters given by CAMB (Ω_ν0 for the massive neutrino,
Ω_r0 for photons and massless neutrinos).

- `analysis/analyse_fit.py`: summary and numerical χ² minimum of a native-CAMB fit
  (ΛCDM, wCDM, CPL), with q0 at the minimum from the formula above and from a numerical
  derivative of H(z).
- `analysis/analyse_param_fit.py`: the same for BA, JBP and the logarithmic form.
  The χ² minima of the fits give the GP mean functions.
- `analysis/collect_results.py`, `collect_results_add_sdss.py` → `analysis/results.json`
  (runs with BAO); `analysis/collect_results_nobao.py` → `analysis/results_nobao.json`.
  For the native-CAMB fits q0 is computed for every sample from the formula above with
  the CAMB densities; for the other chains it is a derived parameter of the chain,
  computed with the same formula.
- `analysis/check_q0_gp.py`, `check_q0_gp_param_sdss.py`, `check_q0_gp_nobao.py`: q0 of
  each GP at its best sample against a numerical derivative of H(z).
- `analysis/make_table_rows.py`, `analysis/make_fig_fit_vs_gp.py`: LaTeX table rows and
  figures for the runs with BAO, from `results.json`.
- `checks/`: independent recomputation of the posterior means and standard deviations
  from the raw chain files (`recompute_from_chains.py`, `recompute_nobao.py`), the
  validation of the tabulated implementation (`cpltab_check.py`) and the condition on the
  logarithmic form (`guard_check.py`, `guard_check_nobao.py`).

## Running

Software used: Python 3.13, Cobaya 3.6.2, CAMB 2.0.5, GetDist 1.7.7, NumPy 2.5.3,
SciPy 1.18.1. The data files are those installed by `cobaya-install` for the
likelihoods above.

The paths in the configuration files are relative to the model folder (code in
`../common`, chain in `chains/<run>/`), so a chain is run from that folder, e.g.

    cd CPL
    cobaya-run -p <folder of the Cobaya packages> CPL_P_DESI_PP.yaml

where the folder of the Cobaya packages is the one used by `cobaya-install`. Since the
chains of this repository are already in `chains/<run>/`, Cobaya asks for the option
`--force` to run a chain again from the start, which overwrites them.
`analysis/analyse_fit.py` and `analysis/analyse_param_fit.py` are also run from the model
folder (see the usage at the top of each); the other scripts find the chains and the
results files from their own location in the repository and can be run from any folder.

The `chain.updated.yaml` files were written by Cobaya during each run and are kept as
they were: they record the run as it was made, including the absolute paths of the
machine on which it was made (code in `/home/claude/q0/scripts`, chains in
`/home/claude/q0/chains`, Cobaya packages in `/home/claude/q0/packages`).
