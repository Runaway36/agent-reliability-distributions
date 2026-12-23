# -*- coding: utf-8 -*-
"""
make_tmlr_polished_panels.py
Generates clean, cross-viewer-safe TMLR figure panels (without overwriting earlier v1-v4 assets):
  - figures/fig_tmlr_flips.{pdf,png}       (wider A-B spacing, clean pure-DejaVu rotated labels)
  - figures/fig_tmlr_bb_cv.{pdf,png}       (pure-DejaVu rotated labels, generous padding)
  - figures/fig_tmlr_mtmm.{pdf,png}        (pure-DejaVu rotated labels, generous padding)
  - figures/fig_tmlr_diagnostics.{pdf,png} (Spearman r_s notation fix, pure-DejaVu rotated labels, no top clip)
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P1   = Path(__file__).resolve().parent.parent
ROOT = P1.parent
MTMM = ROOT / "mtmm_lab"
OUT  = P1 / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY   = "#1B4F72"
C_BLUE   = "#2E86C1"
C_TEAL   = "#1B9E77"
C_ORANGE = "#D95F02"
C_RED    = "#C0392B"
C_PURPLE = "#7D3C98"
C_GRAY   = "#7F8C8D"
C_LGRAY  = "#BDC3C7"

m7   = json.load(open(MTMM / "m7_exgentic_noncoding_results.json", encoding="utf-8"))
m14b = json.load(open(MTMM / "m14b_betabinomial_stability_results.json", encoding="utf-8"))
m16b = json.load(open(MTMM / "m16b_v2b_latest_snapshot_audit.json", encoding="utf-8"))
m19  = json.load(open(MTMM / "m19_paper1_p2_final_stats.json", encoding="utf-8"))
v3x  = json.load(open(P1   / "v3_tight_extras.json", encoding="utf-8"))


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")


def make_fig_tmlr_flips():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.05))
    plt.subplots_adjust(wspace=0.52)

    # Panel A: Bridge Removal
    ax = axes[0]
    curve = m19["P2_3_Design_Condition_Number_and_Bridge_Curve"]["TB2_Bridge_Removal_Curve"]
    fin = sorted([r for r in curve if r["b_bridges_kept"] >= 1], key=lambda r: r["b_bridges_kept"])
    bs   = [r["b_bridges_kept"] for r in fin]
    lams = [r["lambda2_fiedler"] for r in fin]
    ses  = [r["mean_SE_gamma_logit"] for r in fin]

    ax_r = ax.twinx()
    l1 = ax.plot(bs, ses, "-o", color=C_RED, lw=2.2, ms=6.0, label="Mean SE(γ̂_s) [logits]")
    l2 = ax_r.plot(bs, lams, "--s", color=C_NAVY, lw=1.9, ms=5.5, label="Bipartite Fiedler λ₂")

    ax.annotate("b=18 (Full Open-4)\nSE=0.059, λ₂=0.938\nRank 120/120",
                xy=(18, 0.0588), xytext=(9.8, 0.088),
                fontsize=7.3, color="#222",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9F9", ec="#999", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#444", lw=0.9))
    ax.annotate("b=1: SE=0.191\n(3.25× inflation!)",
                xy=(1, 0.1910), xytext=(4.0, 0.183),
                fontsize=7.5, fontweight="bold", color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))
    ax.axvline(0.0, color="#666", linestyle=":", lw=1.2)
    ax.annotate("b=0 (No bridges)\nλ₂=0, Rank 117/120\nSE = ∞\n(Same as SWE-Py/Multi)",
                xy=(0.0, 0.142), xytext=(2.8, 0.145),
                fontsize=6.9, color="#333", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FDEDEC", ec=C_RED, lw=0.7, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))

    ax.set_xlabel("Number of Cross-Harness Bridge Models (b)")
    ax.set_ylabel("Scaffold Bias SE [logits]", color=C_RED, labelpad=5)
    ax_r.set_ylabel("Bipartite Fiedler λ₂", color=C_NAVY, labelpad=6)
    ax.set_xlim(-0.8, 19.5)
    ax.set_ylim(0.03, 0.228)
    ax_r.set_ylim(0.0, 1.12)
    ax.set_xticks([0, 1, 2, 4, 8, 12, 18])
    ax.spines["top"].set_visible(False)
    ax_r.spines["top"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.2, frameon=True)
    ax.set_title("A. Common-Task Identifiability & Bridge Removal", loc="left", fontsize=9.5)

    # Panel B
    ax = axes[1]
    flips = m19["P2_2_TB2_Net_Harness_Flip_Decomposition"]
    rmss  = v3x["tb2_rms_shifts"]
    pairs = [
        ("terminus-2_vs_mini-swe-agent", "Terminus-2\nvs Mini-SWE\n(mean Δ=+0.3 pp)"),
        ("terminus-2_vs_openhands",      "Terminus-2\nvs OpenHands\n(mean Δ=+1.5 pp)"),
        ("mini-swe-agent_vs_openhands",  "Mini-SWE\nvs OpenHands\n(mean Δ=+0.3 pp)"),
    ]
    x = np.arange(len(pairs))
    within = np.array([flips[k]["within_harness_1trial_disagree_pct"] for k, _ in pairs])
    net    = np.array([flips[k]["net_excess_harness_flip_pct"] for k, _ in pairs])
    net_lo = np.array([flips[k]["net_boot95_pct"][0] for k, _ in pairs])
    net_hi = np.array([flips[k]["net_boot95_pct"][1] for k, _ in pairs])
    rms_v  = [rmss[k]["rms_item_shift_pp"] for k, _ in pairs]
    tot    = within + net

    ax.bar(x, within, width=0.52, color=C_BLUE, alpha=0.80, edgecolor="#222", lw=0.6,
           label="Within-Harness Noise (77–83% share)")
    ax.bar(x, net, bottom=within, width=0.52, color=C_ORANGE, alpha=0.92, edgecolor="#222", lw=0.6,
           label="Excess Flip E[(p_A−p_B)²] (+3.3–5.1%; 18–23% share)")
    ax.errorbar(x, tot, yerr=[net - net_lo, net_hi - net], fmt="none", ecolor="#222", elinewidth=1.3, capsize=4)

    for i in range(len(pairs)):
        ax.text(x[i], within[i]/2, f"{within[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=8.4, fontweight="bold")
        ax.text(x[i], within[i] + net[i]/2, f"+{net[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=7.9, fontweight="bold")
        ax.text(x[i], tot[i] + (net_hi[i] - net[i]) + 0.65,
                f"Total {tot[i]:.1f}%\nRMS {rms_v[i]:.1f} pp***",
                ha="center", va="bottom", fontsize=7.4, color="#222")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pairs], fontsize=7.8)
    ax.set_ylabel("Single-Trial Disagreement Probability (%)", labelpad=5)
    ax.set_ylim(0, 33.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True)
    ax.set_title("B. TB2 5-Trial Flip Decomposition & RMS Divergence", loc="left", fontsize=9.5)

    # Panel C
    ax = axes[2]
    b_order = [
        ("swebench",       "SWE-bench\n(Coding, 5m)"),
        ("browsecompplus", "BrowseComp+\n(Web, 5m)"),
        ("tau2_airline",   "TAU2-Airline\n(Tool, 4m)"),
        ("tau2_retail",    "TAU2-Retail\n(Tool, 4m)"),
        ("tau2_telecom",   "TAU2-Telecom\n(Tool, 4m)"),
        ("appworld",       "AppWorld*\n(API, 2m)"),
    ]
    vpc = m7["vpc_by_benchmark"]
    h_tot   = [vpc[k]["metrics"]["score_f"]["pct_Harness"] for k, _ in b_order]
    mxh_tot = [vpc[k]["metrics"]["score_f"]["pct_Model_x_Harness"] for k, _ in b_order]
    m_tot   = [vpc[k]["metrics"]["score_f"]["pct_Model"] for k, _ in b_order]
    btw_hm  = [vpc[k]["metrics"]["score_f"]["between_Harness_share"] + vpc[k]["metrics"]["score_f"]["between_MxH_share"]
               for k, _ in b_order]
    y = np.arange(len(b_order))[::-1]
    ax.barh(y, m_tot, height=0.58, color=C_NAVY, alpha=0.85, edgecolor="#222", lw=0.5, label="Model Main Effect")
    ax.barh(y, h_tot, left=m_tot, height=0.58, color=C_ORANGE, alpha=0.90, edgecolor="#222", lw=0.5, label="Harness Main Effect")
    ax.barh(y, mxh_tot, left=np.array(m_tot)+np.array(h_tot), height=0.58, color=C_RED, alpha=0.80, edgecolor="#222", lw=0.5,
            label="Model × Harness Interaction")
    for yi, mt, ht, mxt, bhm in zip(y, m_tot, h_tot, mxh_tot, btw_hm):
        tot_b = mt + ht + mxt
        ax.text(tot_b + 0.7, yi, f"H+M×H: {ht+mxt:.1f}% total\n({bhm:.0f}% non-task)",
                va="center", ha="left", fontsize=7.2, color="#222")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in b_order], fontsize=7.9)
    ax.set_xlabel("Share of Total Outcome Variance (%)")
    ax.set_xlim(0, 46.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.text(0.98, 0.03, "*AppWorld has only M=2\nshared frontier models.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0, color="#555", style="italic")
    ax.set_title("C. Domain Divergence in Harness Variance (Exgentic v2)", loc="left", fontsize=9.5)

    save_fig(fig, "fig_tmlr_flips")


def make_fig_tmlr_bb_cv():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    plt.subplots_adjust(wspace=0.34)
    prim = m14b["analysis1_betabinomial_cv"]["primary_exact5_benchmarks"]
    p2bb = m19["P2_1_BB_Clustered_SEs_AIC_BIC_and_CIs"]

    # Panel A
    ax = axes[0]
    tb2 = prim["tb2_terminus2"]
    ks = np.arange(6)
    obs_h = np.array(tb2["observed"]["k_histogram_0_to_5"]) * 100
    bin_h = np.array(tb2["models"]["Binomial_1D_Rasch"]["hist_pred_0_to_5"]) * 100
    bbg_h = np.array(tb2["models"]["BB_Global_Joint"]["hist_pred_0_to_5"]) * 100
    w = 0.27
    ax.bar(ks - w, obs_h, w, color="#2C3E50", alpha=0.88, edgecolor="#111", lw=0.5, label="Observed (TB2, N=2,660)")
    ax.bar(ks,     bin_h, w, color=C_RED,     alpha=0.78, edgecolor="#111", lw=0.5, label="Binomial 1D Rasch (TVD=10.4%)")
    ax.bar(ks + w, bbg_h, w, color=C_TEAL,    alpha=0.90, edgecolor="#111", lw=0.5, label="BB_Global, ρ=0.223 (TVD=1.4%)")
    ax.annotate("U-shaped endpoints:\n64.7% are 0/5 or 5/5",
                xy=(5 - w, obs_h[5]), xytext=(2.1, 30.5),
                fontsize=7.6, fontweight="bold", color="#222",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9F9", ec="#999", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#222", lw=0.9))
    ax.annotate("Binomial over-populates\nmixed {1..4} cells!",
                xy=(1, bin_h[1]), xytext=(1.2, 21.0),
                fontsize=7.4, color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax.set_xticks(ks)
    ax.set_xticklabels([f"{k}/5" for k in ks], fontsize=8.4)
    ax.set_xlabel("Passes Out of 5 Independent Rollouts (k)")
    ax.set_ylabel("Share of (Model, Task) Cells (%)", labelpad=5)
    ax.set_ylim(0, 52)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.set_title("A. U-Shaped 5-Trial Cells vs Model Predictions", loc="left", fontsize=9.6)

    # Panel B
    ax = axes[1]
    benches = [("tb2_terminus2", "TB2\n(N=2,660)"), ("swe_py", "SWE-Py\n(N=2,181)"), ("swe_multi", "SWE-Multi\n(N=1,554)")]
    x = np.arange(len(benches))
    w = 0.20
    bin_pa5 = [prim[k]["models"]["Binomial_1D_Rasch"]["bias_pass_at_5"] * 100 for k, _ in benches]
    bbg_pa5 = [prim[k]["models"]["BB_Global_Joint"]["bias_pass_at_5"] * 100 for k, _ in benches]
    bin_pp5 = [prim[k]["models"]["Binomial_1D_Rasch"]["bias_pass_pow_5"] * 100 for k, _ in benches]
    bbg_pp5 = [prim[k]["models"]["BB_Global_Joint"]["bias_pass_pow_5"] * 100 for k, _ in benches]
    ax.axhline(0, color="#222", lw=1.0)
    ax.bar(x - 1.5*w, bin_pa5, w, color=C_RED,    alpha=0.85, edgecolor="#222", lw=0.5, label="Binomial: pass@5 bias")
    ax.bar(x - 0.5*w, bbg_pa5, w, color=C_TEAL,   alpha=0.90, edgecolor="#222", lw=0.5, label="BB_Global: pass@5 bias")
    ax.bar(x + 0.5*w, bin_pp5, w, color=C_ORANGE, alpha=0.85, edgecolor="#222", lw=0.5, hatch="//", label="Binomial: pass^5 bias")
    ax.bar(x + 1.5*w, bbg_pp5, w, color=C_NAVY,   alpha=0.90, edgecolor="#222", lw=0.5, hatch="//", label="BB_Global: pass^5 bias")
    for i in range(len(benches)):
        ax.text(x[i] - 1.5*w, bin_pa5[i] + 0.25, f"+{bin_pa5[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color=C_RED, fontweight="bold")
        ax.text(x[i] - 0.5*w, bbg_pa5[i] + 0.25, f"{bbg_pa5[i]:+.1f}", ha="center", va="bottom", fontsize=7.1, color=C_TEAL, fontweight="bold")
        ax.text(x[i] + 0.5*w, bin_pp5[i] - 0.25, f"{bin_pp5[i]:.1f}", ha="center", va="top", fontsize=7.3, color=C_ORANGE, fontweight="bold")
        ax.text(x[i] + 1.5*w, bbg_pp5[i] - 0.25, f"{bbg_pp5[i]:+.1f}", ha="center", va="top", fontsize=7.1, color=C_NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in benches], fontsize=8.2)
    ax.set_ylabel("Out-of-Fold Prediction Bias (pp)", labelpad=5)
    ax.set_ylim(-10.8, 9.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="lower center", ncol=2, fontsize=6.9, frameon=True)
    ax.text(0.50, 0.96, "Jensen's Inequality Bias Cut by 90–99%",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_TEAL)
    ax.set_title("B. 5-Fold CV Bias: Binomial vs Single-Scalar BB", loc="left", fontsize=9.6)

    # Panel C (Pure Unicode DejaVu Sans Y-label: zero mixed mathtext font glitch!)
    ax = axes[2]
    b_keys = [("TB2_terminus2", "TB2"), ("SWE_Py", "SWE-Py"), ("SWE_Multi", "SWE-Multi")]
    x = np.arange(len(b_keys))
    w = 0.24
    g_dll = [p2bb[k]["oof_BB_Global_vs_Binomial"]["total_delta_ll"] for k, _ in b_keys]
    m_inc = [p2bb[k]["oof_BB_Model_vs_BB_Global"]["total_delta_ll"] for k, _ in b_keys]
    t_inc = [p2bb[k]["oof_BB_Task_vs_BB_Global"]["total_delta_ll"] for k, _ in b_keys]
    cgm_t = [p2bb[k]["oof_BB_Global_vs_Binomial"]["t_two_way_cgm"] for k, _ in b_keys]
    dbics = [p2bb[k]["full_aic_bic"]["delta_BIC"] for k, _ in b_keys]

    ax.bar(x - w, g_dll, w, color=C_TEAL,   edgecolor="#222", lw=0.6, label="BB_Global (1 scalar ρ)")
    ax.bar(x,     [g+t for g, t in zip(g_dll, t_inc)], w, color=C_PURPLE, edgecolor="#222", lw=0.6, label="BB_Task (task ρ_j)")
    ax.bar(x + w, [g+m for g, m in zip(g_dll, m_inc)], w, color=C_NAVY,   edgecolor="#222", lw=0.6, label="BB_Model (model ρ_m)")
    for i in range(len(b_keys)):
        top_y = max(g_dll[i], g_dll[i]+t_inc[i], g_dll[i]+m_inc[i])
        dom = f"Task +{t_inc[i]:.0f}" if t_inc[i] > m_inc[i] else f"Model +{m_inc[i]:.0f}"
        ax.text(x[i], top_y + 12, f"+{g_dll[i]:.0f} nats\nCGM t={cgm_t[i]:.1f}***\n({dom} ns)",
                ha="center", va="bottom", fontsize=7.1, color="#222")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(ΔBIC={db:.0f})" for (_, lbl), db in zip(b_keys, dbics)], fontsize=8.0)
    ax.set_ylabel("5-Fold OOF Δ Log-Likelihood vs Binomial (nats)", labelpad=5)
    ax.set_ylim(0, 760)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=6.7, frameon=True, columnspacing=0.7, handletextpad=0.4)
    ax.set_title("C. Parsimony vs Hierarchical ρ (2-Way CGM)", loc="left", fontsize=9.6)

    save_fig(fig, "fig_tmlr_bb_cv")


def make_fig_tmlr_mtmm():
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.0))
    mt = m16b["v2b_clean_mtmm"]
    lbls = [
        "AA Verticals\nWithin-Org\n(6 benchmarks)",
        "AA Verticals\nvs Epoch Apex\n(Cross-Org)",
        "Vals Verticals\nWithin-Org\n(3 benchmarks)",
        "AA Verticals\nvs Vals Verticals\n(Same Domains!)",
    ]
    vals = [
        mt["aa_verticals_within_mean_r"],
        mt["aa_verticals_vs_epoch_apex_mean_r"],
        mt["vals_verticals_within_mean_r"],
        mt["aa_vs_vals_verticals_mean_r"],
    ]
    cols = [C_ORANGE, C_BLUE, C_GRAY, C_RED]
    x = np.arange(len(lbls))
    ax.axhline(0, color="#222", lw=0.9)
    bars = ax.bar(x, vals, width=0.52, color=cols, alpha=0.88, edgecolor="#222", lw=0.6)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.02 if v >= 0 else -0.02
        ax.text(b.get_x() + b.get_width()/2, v + off, f"{v:+.3f}",
                ha="center", va=va, fontsize=8.8, fontweight="bold", color="#222")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylabel("Mean Residual Pairwise Correlation (r)", labelpad=6)
    ax.set_ylim(-0.18, 0.80)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_title("Passive Cross-Org MTMM Negative Control (Clean v2b_latest)", loc="left", fontsize=9.8)
    save_fig(fig, "fig_tmlr_mtmm")


def make_fig_tmlr_diagnostics():
    import scripts.m14b_betabinomial_stability_rasch as m14b_mod

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))
    plt.subplots_adjust(wspace=0.54)

    # Panel A
    ax = axes[0]
    swe_mods = pd.DataFrame(m14b["analysis2_model_reliability"]["swe_py_models"]["all_models_sorted_reliable_to_volatile"])
    p_grid = np.linspace(0.15, 0.75, 100)
    ax.plot(p_grid * 100, (p_grid ** 5) * 100, ":", color=C_RED, lw=1.4, label="Binomial p⁵ (zero dispersion)")
    sc = ax.scatter(swe_mods["pass1"] * 100, swe_mods["pass_pow_5"] * 100,
                    c=swe_mods["bb_u_m"], cmap="coolwarm_r", vmin=-1.2, vmax=1.2,
                    s=56, edgecolor="#222", lw=0.7, zorder=4)
    ax.axvspan(50.0, 57.2, color="#FEF9E7", alpha=0.70, zorder=1, label="Matched pass@1 (~51–57%)")
    ann_pts = {
        "gpt-5.6-sol":     (42.0, 50.5, "right", C_NAVY, "gpt-5.6-sol\n(55.8% → 48.4%)"),
        "glm-5.2":         (62.5, 29.0, "left",  C_RED,  "glm-5.2\n(56.4% → 34.7%)"),
        "minimax-m3":      (60.5, 16.5, "left",  C_RED,  "minimax-m3\n(50.7% → 25.3%)"),
        "gpt-5.5":         (75.5, 64.5, "center","#222", "gpt-5.5"),
        "deepseek-v4-pro": (36.5, 31.5, "right", "#444", "deepseek-v4-pro"),
    }
    for _, r in swe_mods.iterrows():
        if r["model"] in ann_pts:
            tx, ty, ha, col, lbl = ann_pts[r["model"]]
            ax.annotate(lbl, xy=(r["pass1"]*100, r["pass_pow_5"]*100),
                        xytext=(tx, ty),
                        fontsize=7.1, fontweight="bold" if r["model"] in ("gpt-5.6-sol", "glm-5.2", "minimax-m3") else "normal",
                        color=col, ha=ha, va="center",
                        arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
    cbar = fig.colorbar(sc, ax=ax, fraction=0.040, pad=0.03)
    cbar.set_label("Model u_m (+ = steadier)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.2)
    ax.set_xlabel("Average Single-Trial Pass Rate: pass@1 (%)")
    ax.set_ylabel("5-of-5 Consistency: pass^5 (%)", labelpad=5)
    ax.set_xlim(15, 82)
    ax.set_ylim(0, 69)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True)
    ax.set_title("A. Same pass@1, Divergent pass^5 (SWE-Py)", loc="left", fontsize=9.6)

    # Panel B (Fix Spearman ρ -> Spearman r_s!)
    ax = axes[1]
    _, _, swe_multi, _ = m14b_mod.load_datasets()
    py_ts = swe_multi[swe_multi["programming_language"].isin(["python", "typescript"])].copy()
    go_rs = swe_multi[swe_multi["programming_language"].isin(["go", "rust", "java"])].copy()
    t_a, _ = m14b_mod.compute_model_reliability_table(py_ts, "canonical_model", "instance_id")
    t_b, _ = m14b_mod.compute_model_reliability_table(go_rs, "canonical_model", "instance_id")
    mg = t_a.merge(t_b, on="model", suffixes=("_A", "_B"))
    x_u, y_u = mg["bb_u_m_A"].values, mg["bb_u_m_B"].values
    slope, intercept = np.polyfit(x_u, y_u, 1)
    xs = np.linspace(x_u.min() - 0.12, x_u.max() + 0.12, 50)
    ax.plot(xs, slope * xs + intercept, "--", color=C_NAVY, lw=1.6, alpha=0.85)
    ax.axhline(0, color="#AAA", lw=0.7, ls=":")
    ax.axvline(0, color="#AAA", lw=0.7, ls=":")
    ax.scatter(x_u, y_u, s=60, color=C_TEAL, edgecolor="#222", lw=0.8, zorder=4)
    label_pos = {
        "claude-opus-5":   ( 0.85,  0.90, "right"),
        "composer-2.5":    ( 0.72,  0.48, "left"),
        "gpt-5.6-sol":     ( 0.65, -0.64, "left"),
        "deepseek-v4-pro": (-0.34, -0.78, "center"),
        "glm-5.2":         (-0.90, -0.79, "center"),
        "qwen3.6-27b":     (-1.04, -0.18, "left"),
    }
    for _, r in mg.iterrows():
        if r["model"] in label_pos:
            tx, ty, ha = label_pos[r["model"]]
            ax.annotate(r["model"], xy=(r["bb_u_m_A"], r["bb_u_m_B"]),
                        xytext=(tx, ty), fontsize=7.2, color="#222", ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color="#777", lw=0.6))
    rel_ci = m19["P2_1b_SWE_Multi_CrossLang_Reliability_CI"]
    stat_txt = (
        f"n = {rel_ci['n_models']} models (disjoint tasks)\n"
        f"Pearson r = +{rel_ci['pearson_r']:.3f} (p = 0.0049)\n"
        f"Boot 95% CI: [{rel_ci['boot95_pearson_r'][0]:+.2f}, {rel_ci['boot95_pearson_r'][1]:+.2f}]\n"
        f"LOMO Jackknife: [{rel_ci['jackknife_pearson_minmax'][0]:+.2f}, {rel_ci['jackknife_pearson_minmax'][1]:+.2f}]\n"
        f"Spearman r_s = +{rel_ci['spearman_rho']:.3f}"
    )
    ax.text(0.03, 0.97, stat_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_TEAL, lw=0.8))
    ax.set_xlabel("Concentration u_m on Python / TypeScript")
    ax.set_ylabel("Concentration u_m on Go / Rust / Java", labelpad=5)
    ax.set_xlim(-1.22, 1.25)
    ax.set_ylim(-0.90, 1.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle=":", alpha=0.4)
    ax.set_title("B. Cross-Language Transfer (SWE-Multi)", loc="left", fontsize=9.6)

    # Panel C (Pure Unicode DejaVu Sans Y-label: zero clipping/font glitch!)
    ax = axes[2]
    a3_cross = m14b["analysis3_task_flakiness"]["tb2_cross_scaffold_replication"]
    ceil = m14b["analysis3_task_flakiness"]["tb2_within_scaffold_split_half_ceiling"]
    pair_specs = [
        ("terminus-2 vs openhands",      "t2 ↔ OpenHands\n(12 shared)", "12_vs_12_models"),
        ("terminus-2 vs mini-swe-agent", "t2 ↔ Mini-SWE\n(13 shared)",  "13_vs_13_models"),
        ("mini-swe-agent vs openhands",  "Mini ↔ OpenHands\n(9 shared)","9_vs_9_models"),
    ]
    cross_r, cross_p, ceil_r, ceil_sd = [], [], [], []
    for pname, _, ck in pair_specs:
        hit = [it for it in a3_cross if it["pair"] == pname][0]
        fc = hit["full_scaffold_cohorts"]["all_non_degenerate"]["flakiness_index_1_minus_icc"]
        cross_r.append(fc["pearson_r"])
        cross_p.append(fc["pearson_p"])
        ceil_r.append(ceil[ck]["all_non_deg_mean_r"])
        ceil_sd.append(ceil[ck]["all_non_deg_sd_r"])
    x = np.arange(len(pair_specs))
    w = 0.34
    ax.bar(x - w/2, cross_r, w, color=C_NAVY, alpha=0.90, edgecolor="#222", lw=0.6,
           label="Cross-Harness Task Flakiness r (1 − ICC)")
    ax.bar(x + w/2, ceil_r, w, yerr=ceil_sd, capsize=3.5, color=C_LGRAY, edgecolor="#333", lw=0.7,
           hatch="//", label="Matched-Cohort Split-Half Ceiling (±1 SD)")
    for i in range(len(pair_specs)):
        sig = "***" if cross_p[i] < 0.001 else ("**" if cross_p[i] < 0.01 else " (ns)")
        ax.text(x[i] - w/2, cross_r[i] + 0.015, f"{cross_r[i]:.3f}{sig}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=C_NAVY)
        ax.text(x[i] + w/2, ceil_r[i] + ceil_sd[i] + 0.015, f"{ceil_r[i]:.3f}", ha="center", va="bottom",
                fontsize=7.3, color="#444")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in pair_specs], fontsize=7.8)
    ax.set_ylabel("Cross-Harness Flakiness r (1 − ICC)", labelpad=5)
    ax.set_ylim(0, 0.78)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.text(0.03, 0.80, "1 − ICC strips p(1−p) artifact:\nraw mixed-rate r=+0.65 → 0.010",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.9, color="#222",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9F9", ec="#888", lw=0.7))
    ax.set_title("C. Task Flakiness (1 − ICC) Conservation", loc="left", fontsize=9.6)

    save_fig(fig, "fig_tmlr_diagnostics")


if __name__ == "__main__":
    make_fig_tmlr_flips()
    make_fig_tmlr_bb_cv()
    make_fig_tmlr_mtmm()
    make_fig_tmlr_diagnostics()
    print("ALL TMLR POLISHED PANELS GENERATED.")
