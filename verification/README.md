# Independent verification with Cobaya

Metropolis–Hastings chains run in December 2026 to check the importance-sampling results of the
revised manuscript.
The compressed CMB likelihood, the priors and the background theories are those of the main repository.
The early-time conditions of the manuscript are imposed in every chain (`common/earlytime.py`):
positive cold-dark-matter density, a dark-energy fraction below 1% at z = 1090, and
w0 + w1 < 0 for CPL and the logarithmic form.

## Folders, in the order in which the runs were made

1. `1_CMB_DESI`: compressed CMB + DESI DR2 BAO, six models.
2. `2_CMB_SDSS`: compressed CMB + SDSS BAO, six models.
3. `3_CMB_DESI_SNcuts`: compressed CMB + DESI DR2 BAO + Pantheon+, keeping only supernovae with
   z above 0.05, 0.10, 0.15, 0.20 or 0.295, for CPL, BA, JBP and the logarithmic form.
4. `4_CMB_DESI_SNcut_wide_wa_prior`: CPL with supernovae at z > 0.295, with the lower limit of
   w1 moved from −3 to −10.
5. `5_CMB_SDSS_SNcuts`: as folder 3, with SDSS BAO.
6. `6_CMB_SDSS_noMGS`: compressed CMB + SDSS BAO without the MGS point at z = 0.15, for CPL, BA, JBP
   and the logarithmic form, without supernovae and with all Pantheon+ supernovae at z > 0.01 (`_PP`).

`<MODEL>_P_<DATA>` names a run, and `_PPz<value>` gives the minimum supernova redshift. For each run
there is a configuration file (`*.yaml`) and, in `chains/<run>/`, two chains (`chain.1.txt`,
`chain.2.txt`), the convergence history (`chain.progress`) and the full configuration
(`chain.updated.yaml`). All chains satisfy R − 1 < 0.01.

`common/ppcut.py` is the Pantheon+ likelihood of Cobaya with a minimum redshift. The covariance
submatrix is selected before inversion.

## Results

`python results.py` recomputes q0 for all chains and writes `results.csv` (mean, standard deviation
and percentage of the posterior with q0 > 0). The first 30% of each chain is removed.

In the JBP runs with supernovae at z > 0.295 a sizeable part of the posterior lies against the
lower limit w1 = −3, so q0 and its uncertainty there depend on that limit.

## Running a chain

Install the Cobaya data with `cobaya-install` and run from the folder that holds the configuration file:

    PYTHONPATH=../common OMP_NUM_THREADS=1 mpiexec -n 2 cobaya-run -p <packages> <run>.yaml

Software: Cobaya 3.6.2, CAMB 2.0.5, BAO data v2.6, supernova data v1.8.
