# -*- coding: utf-8 -*-
"""
m26_tail_calibration_curves.py
Computes 5-fold zero-trial held-out tail calibration curves (Reliability Diagrams,
10-bin ECE, Brier, and Binary Log-Loss / BCE) for both extreme 5-trial events:
  - Panel A: P(k = 5/5)  [five-trial consistency, pass^5]
  - Panel B: P(k = 0/5)  [five-trial all-fail rate, 1 - pass@5]
across all three exact-n=5 benchmarks (TB2 terminus-2, SWE-Py, SWE-Multi; N = 6,395 OOF cells).

Outputs:
  - paper1_agent_reliability/m26_tail_calibration_curves.json
  - paper1_agent_reliability/figures/fig_tmlr_tail_cal.{pdf,png}
"""
import os, sys, json, warnings
from pathlib import Path
import numpy as np
from scipy.special import expit, gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

P1 = Path(__file__).resolve().parent.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

import scripts.m14b_betabinomial_stability_rasch as m14b


def bb_tail_probs(p, rho, n=5):
    """Exact Beta-Binomial P(k=n) and P(k=0) given Rasch mean p and scalar rho."""
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    rho = np.clip(rho, 1e-6, 1.0 - 1e-6)
    M = (1.0 - rho) / rho
    a, b = p * M, (1.0 - p) * M
    log_b0 = gammaln(a) + gammaln(b) - gammaln(a + b)
    p_all = np.exp(np.clip(gammaln(a + n) + gammaln(b) - gammaln(a + b + n) - log_b0, -60.0, 0.0))
    p_zero = np.exp(np.clip(gammaln(a) + gammaln(b + n) - gammaln(a + b + n) - log_b0, -60.0, 0.0))
    return p_all, p_zero


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    denom = 1.0 + z * z / n
    center = (ph + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((ph * (1.0 - ph) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def reliability_stats(y_true, p_pred, n_bins=10):
    """Equal-frequency 10-bin reliability curve + exact ECE, Brier, BCE."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-7, 1.0 - 1e-7)
    N = len(y)
    order = np.argsort(p)
    splits = np.array_split(order, n_bins)
    bins = []
    ece = 0.0
    for idx in splits:
        nb = len(idx)
        pm = float(np.mean(p[idx]))
        ym = float(np.mean(y[idx]))
        lo, hi = wilson_ci(float(np.sum(y[idx])), nb)
        ece += (nb / N) * abs(ym - pm)
        bins.append({
            "n": int(nb), "pred_mean": round(pm, 5), "obs_mean": round(ym, 5),
            "ci_lo": round(lo, 5), "ci_hi": round(hi, 5),
        })
    brier = float(np.mean((p - y) ** 2))
    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return {
        "N": int(N),
        "ece": round(ece, 5),
        "brier": round(brier, 5),
        "bce": round(bce, 5),
        "bias_pp": round(100.0 * float(np.mean(p - y)), 3),
        "bins": bins,
    }


def run_benchmark_oof(df, mcol, tcol, name):
    g_cnt = df.groupby([mcol, tcol])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub = df.set_index([mcol, tcol]).loc[valid_keys].reset_index()

    models = sorted(sub[mcol].unique())
    tasks = sorted(sub[tcol].unique())
    m_map = {m: i for i, m in enumerate(models)}
    t_map = {t: i for i, t in enumerate(tasks)}
    M, T = len(models), len(tasks)

    grouped = sub.groupby([mcol, tcol])["resolved"].apply(list).reset_index()
    m_idx = grouped[mcol].map(m_map).values
    t_idx = grouped[tcol].map(t_map).values
    k5 = np.array([sum(x) for x in grouped["resolved"]], dtype=float)
    n5 = np.full(len(k5), 5.0)
    N = len(k5)

    folds = m14b.make_balanced_folds(m_idx, t_idx, M, T, n_folds=5, seed=42)
    p_bin = np.zeros(N)
    p_bb = np.zeros(N)
    rho_oof = np.zeros(N)
    for f in range(5):
        tr, va = folds != f, folds == f
        th_b, b_b = m14b.fit_binomial_rasch(m_idx[tr], t_idx[tr], k5[tr], n5[tr], M, T)
        p_bin[va] = expit(th_b[m_idx[va]] - b_b[t_idx[va]])
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
            m_idx[tr], t_idx[tr], k5[tr], n5[tr], M, T, mode="global", init_th=th_b, init_b=b_b
        )
        p_bb[va] = expit(th_g[m_idx[va]] - b_g[t_idx[va]])
        rho_oof[va] = float(expit(np.clip(a0_g, -8.0, 8.0)))

    y_all5 = (k5 == 5).astype(float)
    y_zero5 = (k5 == 0).astype(float)
    q_bin_all5 = p_bin ** 5
    q_bin_zero5 = (1.0 - p_bin) ** 5
    q_bb_all5, q_bb_zero5 = bb_tail_probs(p_bb, rho_oof, n=5)

    return {
        "y_all5": y_all5, "y_zero5": y_zero5,
        "q_bin_all5": q_bin_all5, "q_bin_zero5": q_bin_zero5,
        "q_bb_all5": q_bb_all5, "q_bb_zero5": q_bb_zero5,
        "stats": {
            "N": int(N),
            "all5_Binomial": reliability_stats(y_all5, q_bin_all5, n_bins=10),
            "all5_BB":       reliability_stats(y_all5, q_bb_all5, n_bins=10),
            "zero5_Binomial": reliability_stats(y_zero5, q_bin_zero5, n_bins=10),
            "zero5_BB":       reliability_stats(y_zero5, q_bb_zero5, n_bins=10),
        },
    }


def plot_tail_calibration(res_json, out_dir):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    INK   = "#1E293B"
    MUTED = "#64748B"
    TEAL  = "#0D9488"
    TEAL_D = "#0F766E"
    CORAL = "#E11D48"

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35))
    plt.subplots_adjust(wspace=0.26)

    panels = [
        (axes[0], "all5",  "A. Upper Tail Calibration: P(k = 5/5)  [pass^5]",
         "Predicted P(k = 5/5)", "Observed 5/5 Rate"),
        (axes[1], "zero5", "B. Lower Tail Calibration: P(k = 0/5)  [1 − pass@5]",
         "Predicted P(k = 0/5)", "Observed 0/5 Rate"),
    ]

    pooled = res_json["Pooled_3Bench"]
    benches = [("TB2", "TB2_terminus2"), ("SWE-Py", "SWE_Py"), ("SWE-Multi", "SWE_Multi")]

    for ax, key, title, xlab, ylab in panels:
        ax.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.3, label="Perfect calibration (y = x)", zorder=1)

        s_bin = pooled[f"{key}_Binomial"]
        s_bb  = pooled[f"{key}_BB"]

        for s, col, ls, mk, mfc, lab, zo in [
            (s_bin, CORAL, "--", "o", "white",
             f"Binomial IRT  (ECE {s_bin['ece']*100:.1f}%, BCE {s_bin['bce']:.3f})", 3),
            (s_bb,  TEAL_D, "-", "o", TEAL,
             f"Beta-Binomial (ECE {s_bb['ece']*100:.1f}%, BCE {s_bb['bce']:.3f})", 4),
        ]:
            px = np.array([b["pred_mean"] for b in s["bins"]])
            py = np.array([b["obs_mean"] for b in s["bins"]])
            lo = np.array([b["ci_lo"] for b in s["bins"]])
            hi = np.array([b["ci_hi"] for b in s["bins"]])
            ax.errorbar(
                px, py, yerr=[py - lo, hi - py],
                color=col, ls=ls, lw=2.1, marker=mk, ms=5.5,
                markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.4,
                ecolor=col, elinewidth=1.0, capsize=2.5, alpha=0.95,
                label=lab, zorder=zo,
            )

        # Clean summary box in bottom-right showing per-benchmark ECE drop (Bin -> BB)
        lines = ["Per-Benchmark Tail ECE (Bin → BB):"]
        for lbl, bk in benches:
            eb = res_json[bk][f"{key}_Binomial"]["ece"] * 100.0
            eg = res_json[bk][f"{key}_BB"]["ece"] * 100.0
            lines.append(f"  {lbl:9s}:  {eb:4.1f}%  →  {eg:3.1f}%")
        ax.text(
            0.97, 0.04, "\n".join(lines),
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.3, family="monospace", color=INK,
            bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
            zorder=5,
        )

        ax.set_title(title, fontsize=9.8, fontweight="bold", color=INK, pad=8)
        ax.set_xlabel(xlab, fontsize=8.8, color=INK)
        ax.set_ylabel(ylab, fontsize=8.8, color=INK)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.tick_params(labelsize=8.0, colors=MUTED)
        ax.grid(color="#F1F5F9", lw=0.9, zorder=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    out_pdf = out_dir / "fig_tmlr_tail_cal.pdf"
    out_png = out_dir / "fig_tmlr_tail_cal.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved:\n  {out_pdf}\n  {out_png}")


def main():
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()

    raw = {}
    out_json = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_benchmark_oof(df_b, mc, tc, bname)
        raw[bname] = r
        out_json[bname] = r["stats"]

    # Pool all 6,395 held-out exact-n=5 cells across the 3 benchmarks
    y_all5_p  = np.concatenate([raw[k]["y_all5"] for k in raw])
    y_zero5_p = np.concatenate([raw[k]["y_zero5"] for k in raw])
    q_ba_p    = np.concatenate([raw[k]["q_bin_all5"] for k in raw])
    q_bz_p    = np.concatenate([raw[k]["q_bin_zero5"] for k in raw])
    q_ga_p    = np.concatenate([raw[k]["q_bb_all5"] for k in raw])
    q_gz_p    = np.concatenate([raw[k]["q_bb_zero5"] for k in raw])

    out_json["Pooled_3Bench"] = {
        "N": int(len(y_all5_p)),
        "all5_Binomial":  reliability_stats(y_all5_p, q_ba_p, n_bins=10),
        "all5_BB":        reliability_stats(y_all5_p, q_ga_p, n_bins=10),
        "zero5_Binomial": reliability_stats(y_zero5_p, q_bz_p, n_bins=10),
        "zero5_BB":       reliability_stats(y_zero5_p, q_gz_p, n_bins=10),
    }

    json_path = P1 / "m26_tail_calibration_curves.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print(f"Saved JSON -> {json_path}")

    for k, v in out_json.items():
        print(
            f"[{k:14s} N={v['N']}] "
            f"all5 ECE: Bin {v['all5_Binomial']['ece']*100:.2f}% -> BB {v['all5_BB']['ece']*100:.2f}% "
            f"(BCE {v['all5_Binomial']['bce']:.3f} -> {v['all5_BB']['bce']:.3f}) | "
            f"zero5 ECE: Bin {v['zero5_Binomial']['ece']*100:.2f}% -> BB {v['zero5_BB']['ece']*100:.2f}% "
            f"(BCE {v['zero5_Binomial']['bce']:.3f} -> {v['zero5_BB']['bce']:.3f})"
        )

    plot_tail_calibration(out_json, P1 / "figures")


if __name__ == "__main__":
    main()
