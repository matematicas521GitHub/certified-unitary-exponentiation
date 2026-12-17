#!/usr/bin/env python3
"""Supplementary figures for the released benchmark data (E1-E5 CSVs).

Regenerates the four repository figures from data/results_*_raw.csv.
Run from the repository root:  python figures/make_figures.py
Outputs: figures/*.pdf and figures/*.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
C = {"pege": "#1f6f8b", "polar": "#529286", "log": "#8B7E5A", "ref": "#b0433a",
     "gen": "#1f6f8b", "herm": "#529286"}
plt.rcParams.update({
    "font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"))
    plt.close(fig)
    print("guardado:", name + ".pdf/.png")

# ------------------------------------------------------------------ E1
def fig_e1():
    df = pd.read_csv(os.path.join(DATA, "results_E1_raw.csv"))
    gen = df[df["family"] == "general"].copy()
    herm = df[df["family"] == "hermitian"].copy()
    cs = sorted(gen["norm_S"].unique())
    ds = sorted(gen["d"].unique())
    colors = {8: "#1f6f8b", 16: "#529286", 32: "#8B7E5A"}

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), constrained_layout=True)
    ax = axes[0]
    data, labels, pos = [], [], []
    x = 0
    ticks, centers = [], []
    for c in cs:
        start = x + 0.8
        for d in ds:
            sub = gen[(gen["norm_S"] == c) & (gen["d"] == d)]["tightness"].values
            data.append(sub)
            pos.append(x)
            labels.append(d)
            x += 1
        x += 1.2
    bp = ax.boxplot(data, positions=pos, widths=0.62, patch_artist=True,
                    showfliers=False, medianprops=dict(color="black", lw=1.2))
    for patch, d in zip(bp["boxes"], [lab for _ in cs for lab in labels]):
        patch.set_facecolor(colors[d]); patch.set_alpha(0.75)
    ax.axhline(1.0, color=C["ref"], ls="--", lw=1)
    ax.text(0.99, 1.02, r"certificate bound ($=1$)", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", color=C["ref"], fontsize=8)
    step = len(ds) + 1.2
    group_centers = [i * step + (len(ds) - 1) / 2 for i in range(len(cs))]
    ax.set_xticks(group_centers)
    ax.set_xticklabels([f"$\\|S\\|_2={c:g}$" for c in cs])
    handles = [Line2D([0], [0], marker="s", ls="", color=colors[d], label=f"$d={d}$") for d in ds]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower left",
              bbox_to_anchor=(0.0, 1.02))
    ax.set_ylabel(r"tightness  $E_{\mathrm{op}}/B_{\mathrm{total}}$")
    ax.set_xlabel("structural size $\\|S\\|_2$ (20 trials per box)")
    ax.set_title("(a) Certificate tightness, E1 sweep", fontsize=9.5, loc="left")

    ax = axes[1]
    for fam, col, lab in (("general", C["gen"], "general family"),
                          ("hermitian", C["herm"], "Hermitian control")):
        sub = df[df["family"] == fam]
        grouped = sub.groupby(["d", "norm_S"])["struct_tightness"].median()
        ax.scatter(range(len(grouped)), grouped.values, s=14, color=col, label=lab)
    ax.axhline(1.0, color=C["ref"], ls="--", lw=1)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([f"{d}/{c:g}" for (d, c) in grouped.index], rotation=90, fontsize=6)
    ax.set_ylabel(r"$\mathrm{err}_{\mathrm{direct}}/(e^{\|S\|_2}-1)$")
    ax.set_xlabel("configuration $d/\\|S\\|_2$")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2)
    ax.set_title("(b) Structural bound vs. direct-exponentiation error", fontsize=9.5, loc="left")
    fig.text(0.01, -0.04,
             "(b) In the general family the diagnostic compares the direct exponentiation error "
             "(input error included) against the structural bound, so values $>1$ are expected;\n"
             "the structural claim is validated on the Hermitian control ($100\\%$).",
             fontsize=7, color="0.35")
    save(fig, "fig_E1_tightness")

# ------------------------------------------------------------------ E2
def fig_e2():
    df = pd.read_csv(os.path.join(DATA, "results_E2_raw.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), constrained_layout=True, sharey=True)
    for ax, q in zip(axes, sorted(df["n_qubits"].unique())):
        sub = df[(df["n_qubits"] == q) & (np.isclose(df["t"], 1.0))]
        ks = sorted(sub["k1_k2"].unique(), key=lambda s: int(s.strip("()").split(",")[1]))
        errs = [sub[sub["k1_k2"] == k]["err_mpf"].median() for k in ks]
        k2 = [int(k.strip("()").split(",")[1]) for k in ks]
        ax.loglog(k2, errs, "o-", color=C["pege"], lw=1.4, label="MPF (order 4)")
        ref = errs[0] * np.array(k2, dtype=float) ** (-4) * k2[0] ** 4
        ax.loglog(k2, ref, ":", color=C["ref"], lw=1.2, label=r"slope $-4$ guide")
        for kk, e in zip(k2, errs):
            ax.annotate(f"{e:.1e}", (kk, e), textcoords="offset points",
                        xytext=(0, 6), fontsize=6.5, ha="center")
        ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
        ax.text(0.04, 0.92, "per-doubling ratios: " + ", ".join(f"{r:.1f}" for r in ratios),
                transform=ax.transAxes, fontsize=7.5)
        ax.set_title(f"$q={q}$, $t=1$", loc="left", fontsize=9.5)
        ax.set_xlabel(r"Richardson doubling $k_2$")
        ax.set_xticks(k2); ax.set_xticklabels([str(k) for k in ks], fontsize=7)
    axes[0].set_ylabel(r"$\|\log U_{2,m}\|_F$ error vs. $50$-digit reference")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=2)
    save(fig, "fig_E2_mpf_order4")

# ------------------------------------------------------------------ E3
def fig_e3():
    df = pd.read_csv(os.path.join(DATA, "results_E3_raw.csv"))
    ds = sorted(df["d"].unique())
    cols = {"time_polar_ms": ("polar correction", C["polar"], "o"),
            "time_pege_gen_ms": ("PEGE (generator mode)", C["pege"], "s"),
            "time_pege_e2e_ms": ("PEGE (log mode, end-to-end)", C["log"], "^")}
    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    for col, (lab, color, mk) in cols.items():
        med = [np.median(df[df["d"] == d][col]) for d in ds]
        ax.loglog(ds, med, mk + "-", color=color, label=lab, lw=1.4)
    d2 = [np.median(df[df["d"] == 16]["time_pege_gen_ms"]) * (d / 16) ** 2 for d in ds]
    ax.loglog(ds, d2, ":", color="0.5", lw=1.1, label=r"$\mathcal{O}(d^2)$ guide")
    r = [np.median(df[df["d"] == dd]["time_pege_gen_ms"]) /
         np.median(df[df["d"] == dd]["time_polar_ms"]) for dd in ds]
    ax.text(0.04, 0.06, "PEGE/polar ratio: " + ", ".join(f"{x:.2f}" for x in r),
            transform=ax.transAxes, fontsize=7.5)
    ax.set_xticks(ds)
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel("median time per call (ms)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.04), ncol=2)
    save(fig, "fig_E3_cost_scaling")

# ------------------------------------------------------------------ E5
def fig_e5():
    df = pd.read_csv(os.path.join(DATA, "results_E5_raw.csv"))
    r = df["trotter_steps_r"].values.astype(float)
    err = df["err_commutation"].values.astype(float)
    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    ax.loglog(r, err, "o-", color=C["gen"], lw=1.4, label="Trotter $S_2$ (negative control)")
    guide = err[0] * (r / r[0]) ** (-2)
    ax.loglog(r, guide, ":", color=C["ref"], lw=1.2, label=r"slope $-2$ guide ($r^{-2}$)")
    ratios = [err[i] / err[i + 1] for i in range(len(err) - 1)]
    ax.text(0.04, 0.92, "per-doubling ratios: " + ", ".join(f"{x:.2f}" for x in ratios),
            transform=ax.transAxes, fontsize=7.5)
    ax.set_xlabel(r"number of Trotter steps $r$")
    ax.set_ylabel(r"$\|P_+(\log S_2(t/r)^{\otimes r})\|_F$ effective $\|S\|_2$")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.04), ncol=2)
    save(fig, "fig_E5_trotter_convergence")

if __name__ == "__main__":
    fig_e1(); fig_e2(); fig_e3(); fig_e5()
    print("OK figuras")
