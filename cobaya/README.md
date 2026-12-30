# Independent check with Cobaya

Metropolis–Hastings chains with the same data, priors and early-time conditions as the importance
sampling, but with no samples in common with it.

## Folders

- `CMB_DESI`, `CMB_SDSS`: compressed CMB + BAO, six parametric models.
- `CMB_DESI_allSNe`, `CMB_SDSS_allSNe`: the same with all Pantheon+ supernovae.
- `CMB_DESI_SNcuts`, `CMB_SDSS_SNcuts`: only supernovae with z above 0.05, 0.10, 0.15, 0.20 or 0.295, for CPL, BA, JBP and Log.
- `CMB_SDSS_noMGS`: SDSS without the MGS point at z = 0.15, for CPL, BA, JBP and Log, without supernovae and with all
  of them (`_PP`).
- `CMB_DESI_allSNe_GPF`: GP-F, the GP with free m, ℓ and σ_f, with compressed CMB + DESI + all supernovae.
- `CMB_DESI_SNcut_wide_prior`: CPL with supernovae at z > 0.295 and the lower limit of w1 moved from −3 to −10.
- `common`: compressed CMB likelihood, background theories, early-time conditions, supernova cut and the variables
  used to sample GP-F.

`<MODEL>_P_<DATA>` names a run. `P` is the compressed CMB, `_PP` all supernovae, and `_PPz<value>` the minimum
supernova redshift. Each run has a configuration file (`*.yaml`) and, in `chains/<run>/`, the chains (`chain.*.txt`), the
convergence history (`chain.progress`) and the full configuration (`chain.updated.yaml`). There are two chains per run,
and one in `CMB_DESI_allSNe` and `CMB_SDSS_allSNe`. All runs satisfy R − 1 < 0.01.

The runs in `CMB_DESI_allSNe` and `CMB_SDSS_allSNe` come from `../auxiliary_files/earlier_analysis`. The early-time conditions
were not imposed while they ran, but every sample satisfies them.

The chains of GP-F are compressed (`chain.*.txt.gz`) because of their size. GetDist needs them uncompressed (`gunzip`).

## Results

`python results.py` recomputes q0 for all runs, sets it next to the importance-sampling value for the same model and
data, and writes `results.csv`. The first 30% of each chain is removed. The last column is the difference of the two
means divided by the standard deviation of the importance sampling. In the 72 parametric cases its largest absolute value is 0.15.
There is no importance-sampling value for the run with the wider prior.

In the JBP runs with supernovae at z > 0.295 a sizeable part of the posterior lies against the lower limit w1 = −3, so q0 and
its uncertainty there depend on that limit.

## Running a chain

Install the data with `cobaya-install`, and run from the folder that holds the configuration file:

    PYTHONPATH=../common OMP_NUM_THREADS=1 mpiexec -n 2 cobaya-run -p <packages> <run>.yaml

where `<packages>` is the folder used by `cobaya-install`. Cobaya asks for `--force` when the chains already exist, and
then overwrites them.
