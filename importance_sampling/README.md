# Gaussian processes with a free mean

Importance sampling for the ten GPs of the paper. The code is that of
`../auxiliary_files/fixed_mean_analysis`, with two changes: the mean m of the GP is a free parameter with a flat
prior from −3 to 1, and in a tenth GP the correlation length ℓ and the amplitude σ_f are free as well.
The physical predictions come from CAMB for every draw. The same draws are weighted for each data set.

## Names

`GP_<ℓ>_<σ_f>` in the files, so GP-S is `GP_0.3_0.9`, GP-M is `GP_1.2_0.6` and GP-L is `GP_5_0.3`. GP-F is `GP_free`.
`no` means without supernovae and `PP` with Pantheon+. `SDSS-MGS` is SDSS without the point at z = 0.15.

## Results

- `results/table_I.csv`: Table I of the paper. The rows of the parametric models are read from
  `../auxiliary_files/fixed_mean_analysis/results/posteriors.csv`.
- `results/posteriors.csv`: the 40 GP fits (ten GPs, two BAO samples, without and with supernovae). q0 with 68% and 95%
  intervals, probability of q0 > 0, means and standard deviations of w0, m, ℓ, σ_f and H0, effective number of draws
  and convergence tests.
- `results/redshift.csv`: q0 when only supernovae above a minimum redshift are kept, and for SDSS without MGS.
- `results/qz.csv`: q(z) at 31 redshifts from 0 to 1.5 for GP-S, GP-M, GP-L and GP-F.
- `results/mock_final.csv`: GP-S fitted to 200 mock realizations of the DESI BAO, generated from a ΛCDM model with the CMB
  data fixed. Row 0 is the data set without noise.

A mock fit is repeated with new draws when its effective number of draws is below 200 or its largest weight
is above 0.04. This was done for 32 of the 200 mocks (`targeted` = 1), and a second time for four of them. Mock 182
still does not meet the criterion: its effective number is 163 and its largest weight 0.066.

## Draws

`draws/<GP>__<seed>.npz`: four independent sets for each GP, of 9216 draws each, and of 18432 each for GP-F. Each file has the
sampled coordinates (`x`; m is column 3), h (`h`), w + 1 at the 11 redshifts followed by m + 1 (`param`), q0 (`q`), the
χ² of each BAO sample (`bc`) and of the supernovae for the six redshift cuts (`sn`), and the logarithm of the weight before the
BAO and the supernovae are included (`base`). `mock-*`, `refine_*` and `refine2_*` are the draws of the mock fits.

## Running

    cd code
    python diagnostics.py       # posteriors.csv, redshift.csv, qz.csv from the stored draws
    python table_I.py           # table_I.csv
    python mocks.py --report && python refine.py && python refine_second.py    # mock_final.csv

These commands need the public BAO and supernova files:

    git clone --branch v2.6 https://github.com/CobayaSampler/bao_data importance_sampling/data/bao
    git clone --branch v1.8 https://github.com/CobayaSampler/sn_data importance_sampling/data/sn

`python sample.py` and `python sample_gpf.py` make the draws again. Files that already exist in `draws/` are kept, so
they have to be moved first. The seeds are fixed, and the same software versions give the same draws.
`inputs/` holds tables prepared by `python physics.py`, and the noiseless mock data prepared by `mocks.py`.
