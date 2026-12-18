"""Two figures (q0 and w0), each with two panels side by side: Planck+DESI+Pantheon+ (left) and
Planck+SDSS+Pantheon+ (right). Parametric fits (blue squares) and GPs with (l, sigma_f) = (1.2, 0.6)
(orange circles); posterior mean +- sd from results.json. For the LCDM fit w0 = -1 is fixed."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("/home/claude/q0/results.json"))
OUT = ""   # output folder
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8, "font.family": "serif", "mathtext.fontset": "cm"})
names = {"LCDM": r"$\Lambda$CDM", "wCDM": r"$w$CDM", "CPL": "CPL", "BA": "BA", "JBP": "JBP", "LOG": "Logarithmic"}
ms = ["LCDM", "wCDM", "CPL", "BA", "JBP", "LOG"]
combos = [("P_DESI_PP", "Planck+DESI+Pantheon+"), ("P_SDSS_PP", "Planck+SDSS+Pantheon+")]
def val(key, par):
    if par == "w0" and key.startswith("fit_LCDM"): return -1.0, 0.0
    d = R[key][par]; return d["mean"], d["sd"]
TITLES = {"q0": r"$\mathbfit{q}_\mathbf{0}$: parametric fits vs GP reconstructions for the six models",
          "w0": r"$\mathbfit{w}_\mathbf{0}\mathbf{=}\mathbfit{w}\mathbf{(0)}$: parametric fits vs GP reconstructions for the six models"}
for par, lab in [("q0", r"$q_0$"), ("w0", r"$w_0=w(0)$")]:
    keys = [f"{k}_{m}{t}_{c}" for c, _ in combos for m in ms for k, t in [("fit", ""), ("gp", "_l1.2_s0.6")]]
    lo = min(val(k, par)[0] - val(k, par)[1] for k in keys); hi = max(val(k, par)[0] + val(k, par)[1] for k in keys)
    pad = 0.05 * (hi - lo)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    for ax, (c, title) in zip(axes, combos):
        if par == "w0": ax.axvline(-1, color="0.55", lw=0.8, ls="--")
        for i, m in enumerate(ms):
            y = len(ms) - 1 - i
            fm, fs = val(f"fit_{m}_{c}", par); gm, gs = val(f"gp_{m}_l1.2_s0.6_{c}", par)
            ax.errorbar(fm, y + 0.15, xerr=fs if fs > 0 else None, fmt="s", ms=5.5, color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=3)
            ax.errorbar(gm, y - 0.15, xerr=gs, fmt="o", ms=5.5, color=ORANGE, ecolor=ORANGE, elinewidth=1.5, capsize=3)
        ax.axhline(3.5, color="0.6", lw=0.7, ls=":")
        ax.set_xlim(lo - pad, hi + pad); ax.set_xlabel(lab); ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", color="0.88", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(ms))); axes[0].set_yticklabels([names[m] for m in ms][::-1]); axes[0].set_ylim(-0.6, len(ms) - 0.4)
    h1 = plt.Line2D([], [], color=BLUE, marker="s", ls="", ms=6, label="parametric fit")
    h2 = plt.Line2D([], [], color=ORANGE, marker="o", ls="", ms=6, label=r"GP, $(\ell,\sigma_f)=(1.2,0.6)$")
    fig.suptitle(TITLES[par], fontsize=13, fontweight="bold", color="black", y=0.985)
    fig.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(); fig.subplots_adjust(top=0.80)
    fig.savefig(OUT + f"fig_{par}_fit_vs_gp.pdf"); fig.savefig(OUT + f"fig_{par}_fit_vs_gp.png", dpi=150); plt.close(fig)
print("ok")
