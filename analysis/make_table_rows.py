"""LaTeX rows of the table of fits and the table of GPs (runs with BAO) from results.json
(posterior mean +- sd; D in units of sigma)."""
import json, numpy as np
from pathlib import Path
R = json.load(open(Path(__file__).resolve().parent / "results.json"))
D = lambda a, b: abs(a[0] - b[0]) / np.hypot(a[1], b[1])
v = lambda k, p: (R[k][p]["mean"], R[k][p]["sd"])
pm = lambda x: f"${x[0]:.3f}\\pm{x[1]:.3f}$"
sg = lambda d: f"${d:.2f}\\sigma$"
names = {"LCDM": r"$\Lambda$CDM", "wCDM": r"$w$CDM", "CPL": "CPL", "BA": "BA", "JBP": "JBP", "LOG": "Logarithmic"}
ms = ["LCDM", "wCDM", "CPL", "BA", "JBP", "LOG"]
lab = {"DESI": "Planck+DESI+PP", "SDSS": "Planck+SDSS+PP"}
rows_fits = []
for c in ["DESI", "SDSS"]:
    for i, m in enumerate(ms):
        k = f"fit_{m}_P_{c}_PP"; q = v(k, "q0"); first = lab[c] if i == 0 else ""
        if m == "LCDM":
            rows_fits.append(f"{first} & {names[m]} & $-1$ & --- & {pm(q)} & --- & --- \\\\")
        else:
            w = v(k, "w0"); w1 = pm(v(k, "w1")) if "w1" in R[k] else "---"
            rows_fits.append(f"{first} & {names[m]} & {pm(w)} & {w1} & {pm(q)} & {sg(D(q, v(f'fit_LCDM_P_{c}_PP', 'q0')))} & {sg(abs(w[0] + 1) / w[1])} \\\\")
    if c == "DESI": rows_fits.append(r"\midrule")
rows_gp = []
pairs = [("l0.3_s0.9", "$(0.3,0.9)$"), ("l1.2_s0.6", "$(1.2,0.6)$"), ("l5_s0.3", "$(5,0.3)$")]
for c in ["DESI", "SDSS"]:
    first = True
    for m in ms:
        for j, (t, tl) in enumerate(pairs):
            k = f"gp_{m}_{t}_P_{c}_PP"
            if k not in R: continue
            w = v(k, "w0"); q = v(k, "q0"); f = f"fit_{m}_P_{c}_PP"
            dw = abs(w[0] + 1) / w[1] if m == "LCDM" else D(w, v(f, "w0"))
            mname = names[m] if (j == 0 or m in ("BA", "JBP", "LOG")) else ""
            rows_gp.append(f"{lab[c] if first else ''} & {mname} & {tl} & {pm(w)} & {pm(q)} & {sg(dw)} & {sg(D(q, v(f, 'q0')))} \\\\")
            first = False
    if c == "DESI": rows_gp.append(r"\midrule")
open("table_fits_rows.tex", "w").write("\n".join(rows_fits) + "\n")
open("table_gp_rows.tex", "w").write("\n".join(rows_gp) + "\n")
print("\n".join(rows_fits)); print("----"); print("\n".join(rows_gp))
