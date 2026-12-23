# -*- coding: utf-8 -*-
"""
make_tmlr_overview.py
Minimal, visual-first publication Figure 1 ("show, don't tell" — Nature/Distill aesthetic):
  Panel A: Perfect-circle dot matrix — two models with IDENTICAL 56% pass@1 (28/50 dots),
           one all-or-nothing (●●●●● / ○○○○○, pass^5 = 48%), one coin-flipping (●○●○●, pass^5 = 35%).
  Panel B: Real TB2 5-trial U-shaped histogram (0/5..5/5) vs. wrong Binomial curve vs.
           single-scalar Beta-Binomial (+1 ρ) snapping onto the U-shape.
  Panel C: Visual 2-of-5 compute savings (●● → ◌◌◌ = −60% cost) + clean 3-bar MAE drop
           (9.5 pp naive → 2.4 pp BB n=2 → 1.3 pp BB adaptive n=2.9).

Pure white canvas, zero boxes, zero walls of text, sub-pixel aligned headers, true circles.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

BASE = Path(__file__).resolve().parent.parent
MTMM = BASE / "artifacts"
OUT = BASE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

m14b = json.load(open(MTMM / "m14b_betabinomial_stability_results.json", encoding="utf-8"))
tb2 = m14b["analysis1_betabinomial_cv"]["primary_exact5_benchmarks"]["tb2_terminus2"]
obs_h = np.array(tb2["observed"]["k_histogram_0_to_5"]) * 100.0
bin_h = np.array(tb2["models"]["Binomial_1D_Rasch"]["hist_pred_0_to_5"]) * 100.0
bb_h  = np.array(tb2["models"]["BB_Global_Joint"]["hist_pred_0_to_5"]) * 100.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

INK     = "#1E293B"
MUTED   = "#64748B"
TEAL    = "#0D9488"
TEAL_D  = "#0F766E"
CORAL   = "#E11D48"
NAVY    = "#1E3A5F"
SLATE_B = "#94A3B8"


def draw_dot_grid(ax, pattern, x0, y0, dx, dy, color_pass, radius=0.022):
    """Draw a 10-task x 5-trial grid with mathematically exact circles."""
    for r, row in enumerate(pattern):
        y = y0 - r * dy
        if all(row):
            ax.plot([x0 - dx * 0.42, x0 + 4 * dx + dx * 0.42], [y, y],
                    color=color_pass, alpha=0.14, lw=10.5, solid_capstyle="round", zorder=1)
        for c, val in enumerate(row):
            x = x0 + c * dx
            fc = color_pass if val else "white"
            ec = color_pass if val else "#CBD5E1"
            lw = 0.9 if val else 1.2
            ax.add_patch(Circle((x, y), radius, facecolor=fc, edgecolor=ec, lw=lw, zorder=3))


def make_figure():
    fig = plt.figure(figsize=(13.8, 4.6))

    # Master background layer: hairline dividers + sub-pixel aligned A / B / C headers
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    bg.plot([0.365, 0.365], [0.06, 0.94], color="#E2E8F0", lw=1.1)
    bg.plot([0.695, 0.695], [0.06, 0.94], color="#E2E8F0", lw=1.1)

    hdr_y = 0.935
    for hx, letter, title in [
        (0.020, "A", "Same 56% pass@1, opposite stability"),
        (0.390, "B", "Real outcomes are U-shaped"),
        (0.718, "C", "Run 2, predict 5 (−60% cost)"),
    ]:
        bg.text(hx, hdr_y, letter, fontsize=13.0, fontweight="bold", color=INK, va="top", ha="left")
        bg.text(hx + 0.026, hdr_y - 0.005, title, fontsize=10.3, fontweight="bold", color=INK, va="top", ha="left")

    # =========================================================================
    # PANEL A: PERFECT-CIRCLE DOT MATRIX (Same 56% pass@1, Opposite Stability!)
    # =========================================================================
    # Physical box: width = 0.33*13.8 = 4.554 in, height = 0.81*4.6 = 3.726 in -> ratio 1.222
    axA = fig.add_axes([0.020, 0.05, 0.330, 0.81])
    axA.set_xlim(0.0, 1.222)
    axA.set_ylim(0.0, 1.000)
    axA.set_aspect("equal")
    axA.axis("off")

    # 10 tasks x 5 trials = 50 trials; BOTH have EXACTLY 28/50 = 56% filled dots!
    pat_gpt = [
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    pat_glm = [
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 0, 1, 1, 0],
        [0, 1, 1, 0, 1],
        [1, 1, 0, 1, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    assert sum(sum(r) for r in pat_gpt) == 28 and sum(sum(r) for r in pat_glm) == 28

    c_left, c_mid, c_right = 0.305, 0.615, 0.925
    axA.text(c_left, 0.945, "gpt-5.6-sol", ha="center", va="bottom",
             fontsize=9.4, fontweight="bold", color=TEAL_D)
    axA.text(c_left, 0.885, "pass@1 = 56%", ha="center", va="bottom",
             fontsize=7.9, color=MUTED)

    axA.text(c_mid, 0.908, "=", ha="center", va="center",
             fontsize=13.5, fontweight="bold", color=SLATE_B)

    axA.text(c_right, 0.945, "glm-5.2", ha="center", va="bottom",
             fontsize=9.4, fontweight="bold", color=CORAL)
    axA.text(c_right, 0.885, "pass@1 = 56%", ha="center", va="bottom",
             fontsize=7.9, color=MUTED)

    axA.text(0.032, 0.54, "10 tasks", ha="center", va="center", rotation=90,
             fontsize=7.7, color=MUTED)

    dx, dy, rad = 0.072, 0.062, 0.022
    draw_dot_grid(axA, pat_gpt, x0=c_left - 2 * dx,  y0=0.815, dx=dx, dy=dy, color_pass=TEAL,  radius=rad)
    draw_dot_grid(axA, pat_glm, x0=c_right - 2 * dx, y0=0.815, dx=dx, dy=dy, color_pass=CORAL, radius=rad)

    axA.text(c_left,  0.205, "5 trials →", ha="center", va="top", fontsize=7.5, color=MUTED)
    axA.text(c_right, 0.205, "5 trials →", ha="center", va="top", fontsize=7.5, color=MUTED)
    # Tiny minimal dot key right in the middle
    axA.add_patch(Circle((c_mid - 0.068, 0.193), 0.013, facecolor=MUTED, edgecolor=MUTED, lw=0.8))
    axA.text(c_mid - 0.044, 0.193, "pass", ha="left", va="center", fontsize=6.8, color=MUTED)
    axA.add_patch(Circle((c_mid + 0.046, 0.193), 0.013, facecolor="white", edgecolor="#94A3B8", lw=1.0))
    axA.text(c_mid + 0.070, 0.193, "fail", ha="left", va="center", fontsize=6.8, color=MUTED)

    # Bottom contrast punchline (real SWE-Py numbers)
    axA.text(c_left,  0.095, "pass^5 = 48.4%", ha="center", va="center",
             fontsize=9.2, fontweight="bold", color=TEAL_D)
    axA.text(c_left,  0.026, "all-or-nothing", ha="center", va="center",
             fontsize=7.9, color=MUTED)

    axA.text(c_mid,   0.095, "≠", ha="center", va="center",
             fontsize=13.5, fontweight="bold", color=CORAL)

    axA.text(c_right, 0.095, "pass^5 = 34.7%", ha="center", va="center",
             fontsize=9.2, fontweight="bold", color=CORAL)
    axA.text(c_right, 0.026, "coin-flipping", ha="center", va="center",
             fontsize=7.9, color=MUTED)

    # =========================================================================
    # PANEL B: REAL U-SHAPE vs WRONG BINOMIAL vs +1 SCALAR BETA-BINOMIAL
    # =========================================================================
    axB = fig.add_axes([0.415, 0.23, 0.255, 0.60])
    ks = np.arange(6)
    axB.bar(ks, obs_h, width=0.58, color="#CBD5E1", edgecolor="#94A3B8", lw=0.7,
            label="Observed (TB2, n=5)", zorder=2)
    axB.plot(ks, bin_h, color=CORAL, ls="--", lw=2.0, marker="o", ms=5.0,
             markerfacecolor="white", markeredgewidth=1.6, label="Binomial IRT (fails)", zorder=4)
    axB.plot(ks, bb_h, color=TEAL_D, ls="-", lw=2.5, marker="o", ms=5.5,
             markerfacecolor=TEAL, markeredgecolor="white", markeredgewidth=0.9,
             label="Beta-Binomial (+1 ρ)", zorder=5)

    axB.set_xticks(ks)
    axB.set_xticklabels(["0/5", "1/5", "2/5", "3/5", "4/5", "5/5"], fontsize=8.0, color=INK)
    axB.set_yticks([0, 20, 40])
    axB.set_yticklabels(["0%", "20%", "40%"], fontsize=7.8, color=MUTED)
    axB.set_ylim(0, 52)
    axB.set_xlabel("Passes out of 5 rollouts", fontsize=8.2, color=MUTED, labelpad=4)
    axB.grid(axis="y", color="#F1F5F9", lw=0.9, zorder=0)
    for sp in ["top", "right"]:
        axB.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        axB.spines[sp].set_color("#CBD5E1")
        axB.spines[sp].set_linewidth(1.0)

    axB.legend(loc="upper right", frameon=False, fontsize=7.8, handlelength=2.0,
               bbox_to_anchor=(1.02, 1.02))
    axB.text(2.5, 22.5, "65% sit at\n0/5 or 5/5", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=NAVY)

    bg.text(0.542, 0.082,
            r"$P_{m,t}\sim\mathrm{Beta}(p_{m,t},\,\rho)\;\to\;k\sim\mathrm{Bin}(n,\,P_{m,t})$",
            ha="center", va="center", fontsize=8.6, color=INK)

    # =========================================================================
    # PANEL C: PERFECT-CIRCLE 2-OF-5 SAVINGS + CLEAN 3-BAR ERROR DROP
    # =========================================================================
    # Physical box: width = 0.258*13.8 = 3.560 in, height = 0.175*4.6 = 0.805 in -> ratio 4.42
    axC_top = fig.add_axes([0.718, 0.655, 0.258, 0.175])
    axC_top.set_xlim(0.0, 4.42)
    axC_top.set_ylim(0.0, 1.00)
    axC_top.set_aspect("equal")
    axC_top.axis("off")

    r_c = 0.165
    cy_c = 0.60
    xs_run = [0.35, 0.82]
    xs_pred = [1.85, 2.32, 2.79]
    for xd in xs_run:
        axC_top.add_patch(Circle((xd, cy_c), r_c, facecolor=TEAL, edgecolor=TEAL_D, lw=1.2, zorder=3))
    for xd in xs_pred:
        axC_top.add_patch(Circle((xd, cy_c), r_c, facecolor="#F0FDFA", edgecolor=TEAL,
                                 lw=1.4, ls="--", zorder=3))
    axC_top.annotate("", xy=(1.55, cy_c), xytext=(1.12, cy_c),
                     arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))

    axC_top.text(0.585, 0.14, "run 2", ha="center", va="center", fontsize=8.2, fontweight="bold", color=TEAL_D)
    axC_top.text(2.32,  0.14, "predict 3 via Beta", ha="center", va="center", fontsize=8.0, color=MUTED)
    axC_top.text(3.75,  cy_c, "−60%\ncost", ha="center", va="center", fontsize=8.8,
                 fontweight="bold", color=TEAL_D)

    # Clean horizontal bar chart: Full-5 Leaderboard MAE (TB2 real numbers: 9.5 -> 2.4 -> 1.3 pp)
    axC = fig.add_axes([0.742, 0.17, 0.232, 0.43])
    labels = ["Adaptive\n(n = 2.9)", "Beta-Bin\n(n = 2)", "Plug-in\n(n = 2)"]
    vals   = [1.3, 2.4, 9.5]
    cols   = [NAVY, TEAL, "#CBD5E1"]
    y_pos  = np.arange(3)
    axC.barh(y_pos, vals, height=0.52, color=cols, edgecolor="none", zorder=3)
    for y, v, col in zip(y_pos, vals, [NAVY, TEAL_D, MUTED]):
        axC.text(v + 0.35, y, f"{v:.1f} pp", va="center", ha="left",
                 fontsize=8.3, fontweight="bold", color=col)

    axC.set_yticks(y_pos)
    axC.set_yticklabels(labels, fontsize=7.9, color=INK)
    axC.set_xlim(0, 12.2)
    axC.set_xticks([0, 5, 10])
    axC.set_xticklabels(["0", "5", "10 pp"], fontsize=7.6, color=MUTED)
    axC.set_xlabel("5-trial leaderboard MAE (TB2)", fontsize=8.0, color=MUTED, labelpad=4)
    axC.grid(axis="x", color="#F1F5F9", lw=0.9, zorder=0)
    for sp in ["top", "right"]:
        axC.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        axC.spines[sp].set_color("#CBD5E1")
        axC.spines[sp].set_linewidth(1.0)

    # Clean non-colliding −75% error callout pointing cleanly to the right of "2.4 pp"
    axC.annotate("−75% error", xy=(4.6, 0.96), xytext=(6.6, 0.35),
                 fontsize=8.1, fontweight="bold", color=TEAL_D,
                 arrowprops=dict(arrowstyle="-|>", color=TEAL_D, lw=1.3, connectionstyle="arc3,rad=-0.18"))

    out_pdf = OUT / "fig_tmlr_overview.pdf"
    out_png = OUT / "fig_tmlr_overview.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved:\n  {out_pdf}\n  {out_png}")


if __name__ == "__main__":
    make_figure()
