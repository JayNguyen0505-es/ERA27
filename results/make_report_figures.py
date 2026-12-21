"""Figures for the group project report (PNG, 300 dpi).

    python results/make_report_figures.py --phase3 ~/ERA27-work/phase3 \
        --shaking ~/era-paper/511/outputs/calibration_final/AQ2009GM_gauss --out ~/Downloads/ERA/figures

Inputs: results/phase2/*.csv (this repository), the phase-3 output folder (local-data curves) and the
BSSA14 exceedance summaries of the phase-1 calibration runs.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
C = {"naive": "#c0392b", "const_mondrian_bc": "#1f77b4", "shared_conf": "#2ca02c", "static": "#7f7f7f",
     "online": "#1f77b4", "AQ2009GM_gauss": "#1f77b4", "InstanceGM_gauss": "#d62728"}
LABEL = {"naive": "Independent stations", "const_mondrian_bc": "Bias shift + width per k",
         "shared_conf": "Shared event error + conformal"}
REGION = {"central_italy": "C. Italy 2016", "central_italy_hn": "C. Italy 2016 (HN)", "ridgecrest": "Ridgecrest 2019",
          "marche_2022": "Marche 2022", "marradi_2023": "Marradi 2023", "calipatria_2021": "Calipatria 2021",
          "kawerau_2023": "Kawerau 2023"}
ORDER = list(REGION)
MODEL = {"AQ2009GM_gauss": "AQ2009GM model", "InstanceGM_gauss": "InstanceGM model"}
KORDER = ["2", "3", "5", "10", "all"]


def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")
    steps = [("Continuous\nwaveforms", "FDSN, 20 stations"), ("Phase\npicking", "PhaseNet"),
             ("Association\n+ location", "grid + Nelder-Mead"), ("Station\nmagnitudes", "ML (W-A) and DL"),
             ("Event\nmagnitude\n+ interval", "k stations kept"), ("Calibration", "static / online"),
             ("PGA\nexceedance", "BSSA14")]
    w, gap = 12.0, 2.3
    for i, (name, sub) in enumerate(steps):
        x = 1 + i * (w + gap)
        hi = i in (4, 5)
        ax.add_patch(FancyBboxPatch((x, 7), w, 11, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="#dbe8f4" if hi else "#f2f2f2", ec="#1f4e79" if hi else "#666666", lw=0.9))
        ax.text(x + w / 2, 12.5, name, ha="center", va="center", fontsize=6.9, fontweight="bold", linespacing=1.05)
        ax.text(x + w / 2, 3.6, sub, ha="center", va="center", fontsize=6.6, color="#444444")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.2, 12.5), xytext=(x + w + 0.4, 12.5),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
    ax.text(1 + 4 * (w + gap) + w + gap / 2, 20.8, "focus of this project", ha="center", fontsize=7, color="#1f4e79",
            style="italic")
    fig.savefig(out / "fig1_pipeline.png")
    plt.close(fig)


def fig_coverage_k(cal, out):
    d = cal[(cal.kind == "indomain") & cal["mode"].isin(["random", "all"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, m in zip(axes, ["AQ2009GM_gauss", "InstanceGM_gauss"]):
        for meth in ["naive", "const_mondrian_bc", "shared_conf"]:
            s = d[(d.model == m) & (d.method == meth)].set_index("k").reindex(KORDER)
            ax.plot(range(5), s["coverage"], marker="o", ms=3.5, lw=1.4, color=C[meth], label=LABEL[meth])
        ax.axhline(0.95, ls="--", lw=0.8, color="black")
        ax.text(4.05, 0.955, "nominal 95%", fontsize=7, ha="right", va="bottom")
        ax.set_xticks(range(5), ["2", "3", "5", "10", "all"])
        ax.set_xlabel("stations kept per event (k)")
        ax.set_title(f"({'ab'[axes.tolist().index(ax)]}) {MODEL[m]}, test set of the training region")
        ax.set_ylim(0.4, 1.0)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    axes[0].set_ylabel("coverage of the 95% interval")
    axes[0].legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_coverage_vs_k.png")
    plt.close(fig)


def fig_bias(cal, out):
    d = cal[(cal.kind == "transfer") & (cal.method == "naive") & (cal.k == "all")]
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    x = np.arange(len(ORDER))
    for j, m in enumerate(["AQ2009GM_gauss", "InstanceGM_gauss"]):
        s = d[d.model == m].set_index("region").reindex(ORDER)["bias"]
        bars = ax.bar(x + (j - 0.5) * 0.36, s, width=0.34, color=C[m], label=MODEL[m])
        for xi, v in zip(x + (j - 0.5) * 0.36, s):
            if np.isfinite(v):
                ax.text(xi, v + (0.02 if v > 0 else -0.02), f"{v:+.2f}", ha="center",
                        va="bottom" if v > 0 else "top", fontsize=6.5)
            else:
                ax.text(xi, 0.02, "n/a", ha="center", va="bottom", fontsize=6.5, color="#666666")
        del bars
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x, [REGION[r] for r in ORDER], rotation=0, fontsize=7.2)
    ax.set_ylabel("mean event error (magnitude units)")
    ax.set_ylim(-0.78, 0.5)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out / "fig3_regional_bias.png")
    plt.close(fig)


def fig_local_curve(phase3, out):
    rows = []
    for r in ORDER:
        f = phase3 / "AQ2009GM_gauss" / r / "curve" / "curve.csv"
        if f.exists():
            c = pd.read_csv(f, dtype={"k": str})
            rows.append(c.assign(region=r))
    c = pd.concat(rows)
    c = c[c.scheme.isin(["source_only", "target_only"]) & c["mode"].isin(["random", "all"]) & (c.k == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    cmap = plt.get_cmap("tab10")
    s = c[c.method == "const_mondrian_bc"]
    for i, r in enumerate(ORDER):
        g = s[s.region == r].sort_values("n")
        axes[0].plot(g["n"], g["coverage_mean"], marker="o", ms=2.8, lw=1.1, color=cmap(i), label=REGION[r])
    axes[0].axhline(0.95, ls="--", lw=0.8, color="black")
    axes[0].set_xlabel("local events used for calibration (N)")
    axes[0].set_ylabel("coverage (all stations)")
    axes[0].set_title("(a) bias shift + width per k, AQ2009GM model")
    axes[0].set_xscale("symlog", linthresh=10)
    axes[0].set_xticks([0, 10, 20, 30, 50, 100, 200], ["0", "10", "20", "30", "50", "100", "200"])
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="lower right")
    axes[0].grid(axis="y", lw=0.3, alpha=0.6)
    for meth in ["const_mondrian_bc", "shared_conf"]:
        g = c[c.method == meth].groupby("n")["interval_score_mean"].median()
        axes[1].plot(g.index, g.values, marker="o", ms=3, lw=1.3, color=C[meth], label=LABEL[meth])
    axes[1].set_xscale("symlog", linthresh=10)
    axes[1].set_xticks([0, 10, 20, 30, 50, 100, 200], ["0", "10", "20", "30", "50", "100", "200"])
    axes[1].set_xlabel("local events used for calibration (N)")
    axes[1].set_ylabel("interval score (median of regions)")
    axes[1].set_title("(b) interval score, lower is better")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out / "fig4_local_data_curve.png")
    plt.close(fig)


def fig_online(onl, out):
    d = onl[(onl.k == "all") & onl.method.isin(["static_static", "ewma_aci"])]
    cfg = [(m, r) for m in ["AQ2009GM_gauss", "InstanceGM_gauss"] for r in ORDER
           if not d[(d.model == m) & (d.region == r)].empty]
    lab = [f"{REGION[r]} ({'AQ' if m.startswith('AQ') else 'Inst.'})" for m, r in cfg]
    x = np.arange(len(cfg))
    get = lambda meth, col: [float(d[(d.model == m) & (d.region == r) & (d.method == meth)][col].iloc[0])  # noqa: E731
                             for m, r in cfg]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.0), sharex=True)
    for j, (meth, name) in enumerate([("static_static", "static, first 30 events"), ("ewma_aci", "online EWMA + ACI")]):
        col = C["static"] if j == 0 else C["online"]
        axes[0].bar(x + (j - 0.5) * 0.38, get(meth, "last_half_coverage"), width=0.36, color=col, label=name)
        axes[1].bar(x + (j - 0.5) * 0.38, get(meth, "mean_width"), width=0.36, color=col)
    axes[0].axhline(0.95, ls="--", lw=0.8, color="black")
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_ylabel("coverage,\nlast half of sequence")
    axes[0].legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[1].set_ylabel("mean interval width\n(magnitude units)")
    axes[1].set_xticks(x, lab, fontsize=6.6, rotation=35, ha="right", rotation_mode="anchor")
    for ax in axes:
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out / "fig5_online_vs_static.png")
    plt.close(fig)


def fig_shaking(shaking, out):
    rows = []
    for r in ["central_italy", "central_italy_hn", "ridgecrest", "marche_2022"]:
        for kind in ["transfer", "fewshot30"]:
            f = shaking / f"{kind}_{r}" / "shaking" / "exceedance_summary.csv"
            if f.exists():
                t = pd.read_csv(f)
                t = t[(t.threshold == 0.1) & (t.Ms == 5.0) & (t.k.astype(str) == "all")]
                rows.append(t.assign(region=r, kind=kind))
    d = pd.concat(rows)
    regs = [r for r in ["central_italy", "central_italy_hn", "ridgecrest", "marche_2022"] if r in set(d.region)]
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    x = np.arange(len(regs))
    for j, (kind, meth, name, col) in enumerate([("transfer", "naive", "no local data, independent stations", C["naive"]),
                                                 ("transfer", "const_mondrian_bc", "no local data, calibrated width",
                                                  "#f0a35e"),
                                                 ("fewshot30", "const_mondrian_bc", "30 local events, calibrated",
                                                  C["const_mondrian_bc"])]):
        v = [100 * float(d[(d.region == r) & (d.kind == kind) & (d.method == meth)]["missed_hazard"].iloc[0])
             for r in regs]
        ax.bar(x + (j - 1) * 0.27, v, width=0.25, color=col, label=name)
    ax.set_xticks(x, [REGION[r] for r in regs], fontsize=7.2)
    ax.set_ylabel("missed hazard (% of cases)")
    ax.legend(frameon=False, fontsize=6.5)
    ax.grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out / "fig6_missed_hazard.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase3", type=Path, required=True)
    p.add_argument("--shaking", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cal = pd.read_csv(HERE / "phase2" / "calibration_by_k.csv", dtype={"k": str})
    onl = pd.read_csv(HERE / "phase2" / "online.csv", dtype={"k": str})
    fig_pipeline(a.out)
    fig_coverage_k(cal, a.out)
    fig_bias(cal, a.out)
    fig_local_curve(a.phase3, a.out)
    fig_online(onl, a.out)
    fig_shaking(a.shaking, a.out)
    print("\n".join(sorted(p.name for p in a.out.glob("*.png"))))


if __name__ == "__main__":
    main()
