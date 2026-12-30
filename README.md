# q0-parametrization-dependence

Code, samples and results for a study of the present-day deceleration parameter q0 inferred from
DESI and SDSS baryon acoustic oscillations (BAO) with a compressed CMB likelihood, without and with
Pantheon+ supernovae. The same data are analysed with six parametric models of the dark-energy
equation of state w(z) and with ten Gaussian processes (GPs), to see how much the sign of q0 depends
on the assumed form of w(z). A positive q0 means that the expansion decelerates today. Paper in
preparation.

## Folders

- `importance_sampling/`: the ten GPs of the paper, in which the mean of w(z) is a free parameter.
  Code, weighted draws and results. It also holds Table I of the paper (`results/table_I.csv`).
- `cobaya/`: Markov chains run with Cobaya, an independent check of the importance sampling. They cover
  the six parametric models, the supernova redshift cuts, SDSS without its lowest-redshift point, and
  the GP in which the mean, the correlation length and the amplitude are all free.
- `auxiliary_files/fixed_mean_analysis/`: importance sampling for the six parametric models, whose values
  are the ones quoted in the paper, and for GPs with the mean fixed at w = −1.
- `auxiliary_files/earlier_analysis/`: 48 earlier Cobaya chains, among them GPs whose mean function is a
  fitted parametric model, and fits without BAO.

Each folder has its own README with the names of the files and the commands.

## Data

- Compressed CMB: a Gaussian in θ*, ω_b and ω_bc (baryons and cold dark matter), the compression of DESI DR2.
- DESI DR2 BAO: 13 measurements at effective redshifts from 0.295 to 2.330.
- SDSS BAO: DR7 MGS z = 0.15; DR12 LRG z = 0.38, 0.51; DR16 LRG z = 0.698, ELG z = 0.845,
  QSO z = 1.48, Lyα auto and cross z = 2.334. BAO only, without redshift-space distortions.
- Pantheon+: 1590 light curves with z > 0.01, full covariance, absolute magnitude free.

The BAO and supernova files are the public Cobaya releases `bao_data` v2.6 and `sn_data` v1.8.

## Models

- ΛCDM, w = −1; wCDM, constant w.
- CPL, w(z) = w0 + w1 z/(1+z).
- BA, w(z) = w0 + w1 z(1+z)/(1+z²).
- JBP, w(z) = w0 + w1 z/(1+z)².
- Log, w(z) = w0 + w1 ln(1+z).
- GP: the values of w at z = 0, 0.25, ..., 2.5 have a Gaussian prior with constant mean m, amplitude σ_f and
  correlation length ℓ (squared-exponential covariance). A cubic spline connects them. Between
  z = 2.5 and 2.6 w goes linearly to m, and it stays equal to m at higher redshift.

| Name | ℓ | σ_f | m |
|---|---|---|---|
| GP-S | 0.3 | 0.9 | free |
| GP-M | 1.2 | 0.6 | free |
| GP-L | 5 | 0.3 | free |
| GP-F | free | free | free |

GP-S, GP-M and GP-L are three of the nine combinations of ℓ = 0.3, 1.2, 5 and σ_f = 0.3, 0.6, 0.9, all of
which are here.

Flat priors: H0 from 40 to 100 km/s/Mpc, ω_b from 0.005 to 0.1, Ω_m0 (baryons and cold dark matter) from 0.05 to 0.7,
w0 and m from −3 to 1, w1 from −3 to 2. In GP-F the prior is flat in ln ℓ for ℓ from 0.3 to 5 and flat in σ_f from
0.3 to 0.9. The dark-energy fraction must be below 1% at z = 1090 (for Log also at z = 10⁵), and w0 + w1 < 0 for CPL and Log.
One massive neutrino of 0.06 eV, N_eff = 3.044, spatially flat universe.

## Software

Python 3.13, NumPy 2.5.3, SciPy 1.18.1, CAMB 2.0.5, Cobaya 3.6.2. Differences for the folder
`fixed_mean_analysis` are given in `auxiliary_files/README.md`.
