"""q0 for every verification chain. The first 30% of each chain is removed; the values are weighted
means and standard deviations, and p_positive is the weighted fraction of samples with q0 > 0.
q0 = (Omega_m0 + Omega_nu0)/2 + Omega_r0 + (1 + 3 w0) Omega_DE0 / 2, with Omega_m0 = baryons + cold
dark matter; the present densities of radiation and massive neutrinos are taken from CAMB.
Run from this folder: python results.py. Writes results.csv."""
import csv, glob, os
import numpy as np
import camb

p = camb.CAMBparams()
p.set_cosmology(H0=68, ombh2=0.02223208, omch2=0.11984693, mnu=0.06, nnu=3.044, num_massive_neutrinos=1)
b = camb.get_background(p)
onuh2 = b.get_Omega('nu') * 0.68**2
orh2 = (b.get_Omega('photon') + b.get_Omega('neutrino')) * 0.68**2

rows = []
for run in sorted(glob.glob('[1-6]_*/chains/*')):
    parts = []
    for f in sorted(glob.glob(run + '/chain.[0-9].txt')):
        names = open(f).readline()[1:].split()
        d = np.loadtxt(f)
        parts.append(d[int(0.3 * len(d)):])
    d = dict(zip(names, np.vstack(parts).T))
    w = d['weight']; h2 = (d['H0'] / 100)**2
    w0 = d['w0p'] if 'w0p' in d else d.get('w', -np.ones(len(w)))
    om = (d['ombh2'] + d['omch2']) / h2; onu = onuh2 / h2; orad = orh2 / h2
    q = 0.5 * (om + onu) + orad + 0.5 * (1 + 3 * w0) * (1 - om - onu - orad)
    if 'q0' in d: assert np.abs(q - d['q0']).max() < 1e-4
    m = np.average(q, weights=w); s = np.sqrt(np.average((q - m)**2, weights=w))
    step, _, name = run.split(os.sep)
    rows.append([step, name, f'{m:.4f}', f'{s:.4f}', f'{100 * w[q > 0].sum() / w.sum():.2f}'])
    print(*rows[-1])
with open('results.csv', 'w', newline='') as f:
    csv.writer(f).writerows([['step', 'run', 'q0_mean', 'q0_sd', 'p_positive_percent']] + rows)
