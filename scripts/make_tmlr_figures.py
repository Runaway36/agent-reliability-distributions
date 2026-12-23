# -*- coding: utf-8 -*-
"""
make_tmlr_figures.py
Generates clean, publication-grade TMLR figures without overwriting any prior v1-v4 figures:
  1. figures/fig_tmlr_hero.{pdf,png}:
     3-panel hero figure capturing the unified "Distributions, Not Points" thesis:
       (A) Matched pass@1 (~56%), divergent pass^5 (-13.7 pp) & minimax-m3 48.4 pp swing
       (B) Why Not Binomial: U-shaped 5-trial cell histogram (TB2: 64.7% at 0/5 or 5/5; TVD 10.4% -> 1.4%; held-out k3 TVD 0.47-0.57%)
       (C) Three payoffs of one Beta-Binomial scalar: n=2->5 MAE (-70%), Adaptive n=2.9 Brier (-45% vs Random), Bug Precision (+30-35pp)
  2. figures/fig_tmlr_invariants.{pdf,png}:
     Clean 2-panel Section 2 figure (TB2 multiplicity dedup + EEE 15.13x snapshot bloat, matching the invariant framing)
  3. figures/fig_tmlr_m24_m25.{pdf,png}:
     3-panel killer results figure for Adaptive Retesting (m24) & Telemetry-Free Bug Calibration (m25):
       (A) Adaptive Retesting Pareto Curve on pass@5/pass^5 Avg Brier (n_avg = 2.0 -> 3.5 across TB2, showing BB_Joint crushing Random, Split-Only, and 1-ICC!)
       (B) Adaptive Retesting Pareto Curve on pass@1 Cell MSE (BB_Joint simultaneously beating Random, 1-ICC, and Split-Only!)
       (C) Telemetry-Free Bug Calibration (m25): Archive Clean FPR (100% vs 1.1%) + Up/Down TPR (97-100%), and Cell p<0.01 Precision (41-51% -> 70-85%)
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ART  = BASE / "artifacts"
OUT  = BASE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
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

m14b = json.load(open(ART / "m14b_betabinomial_stability_results.json", encoding="utf-8"))
m16b = json.load(open(ART / "m16b_v2b_latest_snapshot_audit.json", encoding="utf-8"))
m20  = json.load(open(ART / "m20_v4_validation_trilogy.json", encoding="utf-8"))
m24  = json.load(open(ART / "m24_adaptive_retesting_pareto.json", encoding="utf-8"))
m25  = json.load(open(ART / "m25_bb_vs_binomial_bug_detection.json", encoding="utf-8"))


def save_fig(fig, stem):
    fig.savefig(os.path.join(OUT, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")


def make_fig_tmlr_hero():
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))
    plt.subplots_adjust(wspace=0.28)

    # --- Panel A: Same pass@1, Divergent pass^5 ---
    ax = axes[0]
    models = ["gpt-5.6-sol\n(Deterministic)", "glm-5.2\n(High-Variance)", "minimax-m3\n(Volatile)"]
    p1 = [55.8, 56.4, 50.7]
    p5 = [61.1, 76.8, 73.7]
    pp5 = [48.4, 34.7, 25.3]
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, p5,  w, color=C_BLUE, alpha=0.88, edgecolor="#222", lw=0.6, label="pass@5 (Best-of-5)")
    ax.bar(x,     p1,  w, color=C_GRAY, alpha=0.85, edgecolor="#222", lw=0.6, label="pass@1 (Mean)")
    ax.bar(x + w, pp5, w, color=C_RED,  alpha=0.88, edgecolor="#222", lw=0.6, label="pass^5 (All-5)")
    for i in range(3):
        ax.text(x[i] - w, p5[i] + 1.3,  f"{p5[i]:.1f}",  ha="center", va="bottom", fontsize=7.5, color=C_NAVY, fontweight="bold")
        ax.text(x[i],     p1[i] + 1.3,  f"{p1[i]:.1f}",  ha="center", va="bottom", fontsize=7.5, color="#333", fontweight="bold")
        ax.text(x[i] + w, pp5[i] + 1.3, f"{pp5[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_RED, fontweight="bold")
    # Bracket ONLY over first two models (tied on pass@1)
    ax.plot([0.0, 0.0, 1.0, 1.0], [82.0, 84.5, 84.5, 82.0], color=C_RED, lw=1.2)
    ax.text(0.5, 86.2, "Tied pass@1 (~56%)\n−13.7 pp on pass^5", ha="center", va="bottom",
            fontsize=7.6, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FDEDEC", ec=C_RED, lw=0.7))
    ax.annotate("48.4 pp\nswing", xy=(2 + w, 30.0), xytext=(2.28, 63.0),
                ha="center", fontsize=7.2, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_NAVY, lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.0)
    ax.set_ylabel("Task Resolve Rate (%)")
    ax.set_ylim(0, 102)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.set_title("A. Point Scores Hide Reliability (SWE-Py)", loc="left", fontsize=9.6)

    # --- Panel B: Why Not Binomial — U-Shaped 5-Trial Cell Distribution ---
    ax = axes[1]
    prim = m14b["analysis1_betabinomial_cv"]["primary_exact5_benchmarks"]["tb2_terminus2"]
    ks = np.arange(6)
    obs_h = np.array(prim["observed"]["k_histogram_0_to_5"]) * 100
    bin_h = np.array(prim["models"]["Binomial_1D_Rasch"]["hist_pred_0_to_5"]) * 100
    bbg_h = np.array(prim["models"]["BB_Global_Joint"]["hist_pred_0_to_5"]) * 100
    w = 0.27
    ax.bar(ks - w, obs_h, w, color="#2C3E50", alpha=0.88, edgecolor="#111", lw=0.5, label="Observed (TB2, N=2,660)")
    ax.bar(ks,     bin_h, w, color=C_RED,     alpha=0.78, edgecolor="#111", lw=0.5, label="Binomial IRT (TVD=10.4%)")
    ax.bar(ks + w, bbg_h, w, color=C_TEAL,    alpha=0.90, edgecolor="#111", lw=0.5, label="BB_Global, ρ=0.223 (TVD=1.4%)")
    ax.text(0.50, 0.72, "64.7% sit at 0/5 or 5/5\nHeld-out k=3 TVD:\nBinomial 7.7–10.1% → BB 0.47–0.57%",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color="#1B4F72",
            bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB", ec=C_NAVY, lw=0.75))
    ax.set_xticks(ks)
    ax.set_xticklabels([f"{k}/5" for k in ks], fontsize=8.3)
    ax.set_xlabel("Passes Out of 5 Independent Rollouts (k)")
    ax.set_ylabel("Share of (Model, Task) Cells (%)")
    ax.set_ylim(0, 54)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.set_title("B. Real Agent Cells Are U-Shaped, Not Binomial", loc="left", fontsize=9.6)

    # --- Panel C: 60% Compute Savings From n=2 Across 3 Benchmarks ---
    ax = axes[2]
    b_keys = [("TB2_terminus2", "TB2"), ("SWE_Py", "SWE-Py"), ("SWE_Multi", "SWE-Multi")]
    plug_v, bin_v, bb_v = [], [], []
    for bk, _ in b_keys:
        m = m20["Validation1_LowN_Extrapolation_n2_to_k5_and_HeldOut"][bk]["target_full5_from_n2"]
        plug_v.append(50.0 * (m["Empirical_Plugin"]["mae_pa5"] + m["Empirical_Plugin"]["mae_pp5"]))
        bin_v.append(50.0 * (m["Binomial_IRT"]["mae_pa5"] + m["Binomial_IRT"]["mae_pp5"]))
        bb_v.append(50.0 * (m["BB_Conjugate_Post"]["mae_pa5"] + m["BB_Conjugate_Post"]["mae_pp5"]))
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, plug_v, w, color=C_GRAY, alpha=0.85, edgecolor="#222", lw=0.6, label="Empirical Plug-in (n=2)")
    ax.bar(x,     bin_v,  w, color=C_RED,  alpha=0.82, edgecolor="#222", lw=0.6, label="Binomial IRT (n=2)")
    ax.bar(x + w, bb_v,   w, color=C_TEAL, alpha=0.92, edgecolor="#222", lw=0.6, label="Conjugate BB IRT (n=2)")
    for i in range(3):
        ax.text(x[i] - w, plug_v[i] + 0.22, f"{plug_v[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color="#444", fontweight="bold")
        ax.text(x[i],     bin_v[i] + 0.22,  f"{bin_v[i]:.1f}",  ha="center", va="bottom", fontsize=7.5, color=C_RED, fontweight="bold")
        ax.text(x[i] + w, bb_v[i] + 0.22,   f"{bb_v[i]:.1f}",   ha="center", va="bottom", fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax.text(0.52, 0.97, "60% Savings (n=2 → 5)\n−69% to −74% MAE vs. Plug-in",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec=C_TEAL, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in b_keys], fontsize=8.3)
    ax.set_ylabel("Full-5 Leaderboard MAE (pp, avg @5/^5)")
    ax.set_ylim(0, 15.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 0.81), ncol=2, fontsize=6.9, frameon=True)
    ax.set_title("C. Direct Payoff: 5-Trial Reliability From n=2", loc="left", fontsize=9.6)

    save_fig(fig, "fig_tmlr_hero")


def make_fig_tmlr_invariants():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.2))
    plt.subplots_adjust(wspace=0.42)

    # Panel A: TB2 Physical Multiplicity Dedup
    ax1 = axes[0]
    t2_raw_dist = m14b["trial_integrity_audit"]["tb2"]["scaffolds"]["terminus-2"]["raw_trial_count_dist"]
    t2_ded_dist = m14b["trial_integrity_audit"]["tb2"]["scaffolds"]["terminus-2"]["dedup_trial_count_dist"]
    bins_lbl = ["n ≤ 4", "n = 5\n(Intended)", "n = 6", "n = 8–9", "n = 10\n(2× Dup)", "n = 12\n(2× Dup)"]
    def bucket(d):
        return [sum(v for k, v in d.items() if int(k) <= 4), d.get("5", 0), d.get("6", 0),
                sum(v for k, v in d.items() if int(k) in (8, 9)), d.get("10", 0), d.get("12", 0)]
    raw_v, ded_v = bucket(t2_raw_dist), bucket(t2_ded_dist)
    x, w = np.arange(len(bins_lbl)), 0.38
    b1 = ax1.bar(x - w/2, raw_v, w, color=C_RED, alpha=0.82, edgecolor="#222", lw=0.6,
                 label="Raw TB2 terminus-2 (52,104 total TB2 rows)")
    b2 = ax1.bar(x + w/2, ded_v, w, color=C_NAVY, alpha=0.90, edgecolor="#222", lw=0.6,
                 label="Physically Deduplicated (47,152 rows; −4,952 dup)")
    for rect in b1:
        hv = rect.get_height()
        if hv > 0:
            ax1.text(rect.get_x() + rect.get_width()/2, hv + 45, f"{int(hv)}",
                     ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold")
    for rect in b2:
        hv = rect.get_height()
        if hv > 0:
            ax1.text(rect.get_x() + rect.get_width()/2, hv + 45, f"{int(hv)}",
                     ha="center", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(bins_lbl, fontsize=8.0)
    ax1.set_ylabel("Number of (Model, Task) Cells")
    ax1.set_ylim(0, 3580)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CCC", loc="upper right", fontsize=7.5)
    ax1.set_title("A. Invariant 1 Alarm: 4,952 Physical Duplicate Trials in TB2", loc="left", fontsize=9.8)

    # Panel B: EEE Snapshot Idempotence
    ax2 = axes[1]
    top_cols = sorted(m16b["affected_columns_top15"], key=lambda r: -r["max_abs_diff"])[:7]
    col_names = [r["col"].replace("LB_", "LiveBench ").replace("AA_", "AA ") for r in top_cols]
    max_diffs = [r["max_abs_diff"] for r in top_cols]
    pct_chgs  = [r["pct_changed"] for r in top_cols]
    y_pos = np.arange(len(col_names))[::-1]
    bars = ax2.barh(y_pos, max_diffs, height=0.62, color=C_ORANGE, alpha=0.86, edgecolor="#222", lw=0.6)
    for bar, md, pc in zip(bars, max_diffs, pct_chgs):
        ax2.text(md + 0.008, bar.get_y() + bar.get_height()/2,
                 f"+{md:.3f}  ({pc:.0f}% cells shifted)", va="center", ha="left", fontsize=7.8, color="#222")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(col_names, fontsize=8.2)
    ax2.set_xlabel("Max Score Inflation: max(snapshots) − latest(snapshot)")
    ax2.set_xlim(0, 0.56)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.set_title("B. Invariant 3 Alarm: EEE 15.13× Snapshot .max() Inflation", loc="left", fontsize=9.8)
    ax2.text(0.97, 0.10, "1,178,889 → 77,924 rows\n19.3% cells altered (1,497/7,748)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor=C_ORANGE, lw=0.8))

    save_fig(fig, "fig_tmlr_invariants")


def make_fig_tmlr_m24_m25():
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.65))
    plt.subplots_adjust(wspace=0.29)

    qs = [0.0, 0.1, 0.2, 0.3, 0.5]
    ns = [2.0 + 3.0 * q for q in qs]
    tb2_p = m24["TB2_terminus2"]["policies"]

    # --- Panel A: Adaptive Retesting on pass@5 / pass^5 Avg Brier (TB2) ---
    ax = axes[0]
    curves = [
        ("Naive_Split_k2eq1",   "Naive Split (k₂=1) — Worse!", C_RED,    "--^"),
        ("Task_Flakiness_1mICC","Flaky Tasks (1−ICC) — Worse!",C_ORANGE, ":s"),
        ("Random",              "Equal-Budget Random",         C_GRAY,   "-o"),
        ("BB_Joint_Uncert",     "BB Posterior Joint (Ours)",   C_TEAL,   "-D"),
    ]
    for pol, lbl, col, fmt in curves:
        vals = [0.5 * (tb2_p[pol][str(q)]["brier_pa5"] + tb2_p[pol][str(q)]["brier_pp5"]) for q in qs]
        lw = 2.4 if pol == "BB_Joint_Uncert" else 1.7
        ms = 6.0 if pol == "BB_Joint_Uncert" else 5.0
        ax.plot(ns, vals, fmt, color=col, lw=lw, ms=ms, label=lbl)

    # Annotate -48% drop at n=2.9 (q=30%)
    y_rand = 0.5 * (tb2_p["Random"]["0.3"]["brier_pa5"] + tb2_p["Random"]["0.3"]["brier_pp5"])
    y_bb   = 0.5 * (tb2_p["BB_Joint_Uncert"]["0.3"]["brier_pa5"] + tb2_p["BB_Joint_Uncert"]["0.3"]["brier_pp5"])
    ax.annotate("", xy=(2.9, y_bb + 0.001), xytext=(2.9, y_rand - 0.001),
                arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.4))
    ax.text(2.85, 0.5 * (y_rand + y_bb) - 0.004, "−48% Brier\n(n=2.9, −42% cost)", fontsize=7.0,
            fontweight="bold", color=C_TEAL, va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.6, alpha=0.95))
    ax.set_xlabel("Average Rollouts per Cell (n_avg = 2 + 3q)")
    ax.set_ylabel("Avg Cell Brier (pass@5 & pass^5)")
    ax.set_xticks(ns)
    ax.set_xlim(1.9, 3.65)
    ax.set_ylim(0.0, 0.064)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.set_title("A. Adaptive Retesting: Reliability Brier (TB2)", loc="left", fontsize=9.6)

    # --- Panel B: Adaptive Retesting on pass@1 Cell MSE (TB2) ---
    ax = axes[1]
    curves_b = [
        ("Task_Flakiness_1mICC","Flaky Tasks (1−ICC)",        C_ORANGE, ":s"),
        ("Random",              "Equal-Budget Random",        C_GRAY,   "-o"),
        ("Naive_Split_k2eq1",   "Naive Split (k₂=1)",         C_RED,    "--^"),
        ("BB_Joint_Uncert",     "BB Posterior Joint (Ours)",  C_TEAL,   "-D"),
    ]
    for pol, lbl, col, fmt in curves_b:
        vals = [tb2_p[pol][str(q)]["mse_pa1"] for q in qs]
        lw = 2.4 if pol == "BB_Joint_Uncert" else 1.7
        ms = 6.0 if pol == "BB_Joint_Uncert" else 5.0
        ax.plot(ns, vals, fmt, color=col, lw=lw, ms=ms, label=lbl)

    ax.text(0.97, 0.95, "Also beats Split-Only &\nRandom on pass@1 MSE\nacross all 3 benchmarks",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3, color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec=C_NAVY, lw=0.7))
    ax.set_xlabel("Average Rollouts per Cell (n_avg = 2 + 3q)")
    ax.set_ylabel("Full-5 Cell pass@1 MSE")
    ax.set_xticks(ns)
    ax.set_xlim(1.9, 3.65)
    ax.set_ylim(0.0015, 0.0205)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.set_title("B. Simultaneous Win on pass@1 MSE (TB2)", loc="left", fontsize=9.6)

    # --- Panel C: Telemetry-Free Bug Detection Calibration (m25) ---
    ax = axes[2]
    ea = m25["ExpA_Archive_TelemetryFree"]
    eb = m25["ExpB_Cell_Localization"]
    cats = [
        "Clean Archive\nFPR (↓ better)",
        "Clean Cell\np<.01 FPR (↓)",
        "5%-Bug Cell\np<.01 Prec (↑)",
        "Silent Dup/Noise\nArch TPR (↑)",
    ]
    bin_arch_fpr = 100.0 * np.mean([ea[b]["regimes"]["A0_Clean"]["binomial_gof_alarm_rate"] for b in ea])
    bb_arch_fpr  = 100.0 * np.mean([ea[b]["regimes"]["A0_Clean"]["bb_twosided_alarm_rate"] for b in ea])
    bin_cell_fpr = 100.0 * np.mean([eb[b]["B1_Clean_Nominal_FPR"]["Binomial_FPR_at_p01"] for b in eb])
    bb_cell_fpr  = 100.0 * np.mean([eb[b]["B1_Clean_Nominal_FPR"]["BB_FPR_at_p01"] for b in eb])
    bin_prec     = 100.0 * np.mean([eb[b]["B2_5pct_FlippedCell_Bug"]["Binomial"]["nominal_p01_precision"] for b in eb])
    bb_prec      = 100.0 * np.mean([eb[b]["B2_5pct_FlippedCell_Bug"]["BetaBinomial"]["nominal_p01_precision"] for b in eb])
    # For Binomial on Dup/Noise, note it flags 100% indiscriminately (0 discrimination); show BB 99.4% vs Binomial N/A or 100% w/ note
    bb_arch_tpr  = 100.0 * np.mean([
        0.5 * (ea[b]["regimes"]["A1_SilentDup35pct"]["bb_twosided_alarm_rate"]
               + ea[b]["regimes"]["A2_SilentRandNoise50pct"]["bb_twosided_alarm_rate"]) for b in ea
    ])

    x = np.arange(4)
    w = 0.34
    bin_vals = [bin_arch_fpr, bin_cell_fpr, bin_prec, 0.0]  # 0 placeholder for "unusable (100% FP)"
    bb_vals  = [bb_arch_fpr,  bb_cell_fpr,  bb_prec,  bb_arch_tpr]

    ax.bar(x[:3] - w/2, bin_vals[:3], w, color=C_RED,  alpha=0.84, edgecolor="#222", lw=0.6, label="Binomial Null")
    ax.bar(x + w/2,     bb_vals,      w, color=C_TEAL, alpha=0.92, edgecolor="#222", lw=0.6, label="Beta-Binomial (Ours)")
    # Special hatched bar for Binomial's 0-discrimination on A1/A2
    ax.bar(x[3] - w/2, 100.0, w, color="#F5B7B1", alpha=0.55, edgecolor=C_RED, lw=0.8, hatch="///")
    ax.text(x[3] - w/2, 50.0, "0% disc.\n(100% FP)", ha="center", va="center", fontsize=6.6, color=C_RED, fontweight="bold", rotation=90)

    for i in range(3):
        ax.text(x[i] - w/2, bin_vals[i] + 1.8, f"{bin_vals[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, color=C_RED, fontweight="bold")
    for i in range(4):
        ax.text(x[i] + w/2, bb_vals[i] + 1.8, f"{bb_vals[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, color=C_TEAL, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylabel("Rate (%, 3-Benchmark Avg)")
    ax.set_ylim(0, 118)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)
    ax.set_title("C. Telemetry-Free Bug Calibration (3-Bench Avg)", loc="left", fontsize=9.6)

    save_fig(fig, "fig_tmlr_m24_m25")


if __name__ == "__main__":
    make_fig_tmlr_hero()
    make_fig_tmlr_invariants()
    make_fig_tmlr_m24_m25()
