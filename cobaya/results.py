"""q0 for every chain of this folder. The first 30% of each chain is removed; the values are weighted
means and standard deviations, and p_positive is the weighted fraction of samples with q0 > 0.
q0 = (Omega_m0 + Omega_nu0)/2 + Omega_r0 + (1 + 3 w0) Omega_DE0 / 2, with Omega_m0 = baryons + cold
dark matter; the present densities of radiation and massive neutrinos are taken from CAMB.
Each value is set next to the one of the importance sampling for the same model and data:
from auxiliary_files/fixed_mean_analysis for the parametric models, from importance_sampling for GP-F.
Run from this folder: python results.py. Writes results.csv."""
import csv, glob, gzip, os
import numpy as np
import camb

p = camb.CAMBparams()
p.set_cosmology(H0=68, ombh2=0.02223208, omch2=0.11984693, mnu=0.06, nnu=3.044, num_massive_neutrinos=1)
b = camb.get_background(p)
onuh2 = b.get_Omega('nu') * 0.68**2
orh2 = (b.get_Omega('photon') + b.get_Omega('neutrino')) * 0.68**2

def table(f, last): return {(r['model'], r['bao'], r[last]): r for r in csv.DictReader(open(f))}
A = '../auxiliary_files/fixed_mean_analysis/results/'
fits = table(A + 'posteriors.csv', 'sn') | table('../importance_sampling/results/posteriors.csv', 'sn')
cuts = {(m, s, c if c == 'no' else float(c)): r for (m, s, c), r in table(A + 'redshift.csv', 'cut').items()}

def reference(name):
    """Importance-sampling result for the same model and data; None for the run with the wider prior."""
    if name.endswith('_wa10'): return None
    model, data = name.split('_P_')
    model = 'GP_free' if model == 'GPF' else model
    if 'noMGS' in data: return cuts[model, 'SDSS-MGS', 0.01 if data.endswith('_PP') else 'no']
    if '_PPz' in data: return cuts[model, data[:4], float(data.split('_PPz')[1])]
    return fits[model, data[:4], 'PP' if data.endswith('_PP') else 'no']

rows = []
for run in sorted(glob.glob('CMB_*/chains/*')):
    parts = []
    for f in sorted(glob.glob(run + '/chain.[0-9].txt*')):
        d = np.loadtxt(f)
        parts.append(d[int(0.3 * len(d)):])
        with (gzip.open(f, 'rt') if f.endswith('.gz') else open(f)) as h: names = h.readline()[1:].split()
    d = dict(zip(names, np.vstack(parts).T))
    w = d['weight']; h2 = (d['H0'] / 100)**2
    w0 = next((d[k] for k in ('w_z0', 'w0p', 'w') if k in d), -np.ones(len(w)))
    om = (d['ombh2'] + d['omch2']) / h2; onu = onuh2 / h2; orad = orh2 / h2
    q = 0.5 * (om + onu) + orad + 0.5 * (1 + 3 * w0) * (1 - om - onu - orad)
    if 'q0' in d: assert np.abs(q - d['q0']).max() < 1e-4
    m = np.average(q, weights=w); s = np.sqrt(np.average((q - m)**2, weights=w)); pp = 100 * w[q > 0].sum() / w.sum()
    folder, _, name = run.split(os.sep)
    r = reference(name)
    ref = ['', '', '', ''] if r is None else [f"{float(r['mean']):.4f}", f"{float(r['sd']):.4f}", f"{100 * float(r['p_positive']):.2f}",
                                              f"{(m - float(r['mean'])) / float(r['sd']):.3f}"]
    rows.append([folder, name, f'{m:.4f}', f'{s:.4f}', f'{pp:.2f}'] + ref)
    print(*rows[-1])
with open('results.csv', 'w', newline='') as f:
    csv.writer(f).writerows([['folder', 'run', 'q0_mean', 'q0_sd', 'p_positive_percent', 'q0_mean_importance', 'q0_sd_importance',
                              'p_positive_percent_importance', 'difference_in_sd']] + rows)
d = [(abs(float(r[8])), r[1]) for r in rows if r[8]]
print(len(rows), 'runs,', len(d), 'compared, largest difference of the mean', max(d))
