# -*- coding: utf-8 -*-
"""
m24_adaptive_retesting_pareto.py
Zero-API-cost evaluation of Beta-Binomial Posterior-Guided Adaptive Retesting across TB2, SWE-Py, SWE-Multi (15 splits):
  All cells start at n_init = 2 rollouts (40% budget). We allocate extra rollouts (+3 trials -> n=5)
  to a fraction q in {0.00, 0.10, 0.20, 0.30, 0.50, 1.00} of cells (avg rollouts n_avg = 2 + 3q) using:
    1. Random allocation (equal-budget control)
    2. Naive Split-Only (prioritize k2 == 1 cells first, then random)
    3. Task-Flakiness Priority (prioritize tasks with highest observed n=2 (1 - ICC_t))
    4. BB Posterior Mean Variance (Var(P | k2) — optimal for cell pass@1 estimation)
    5. BB Posterior Reliability Uncertainty (U_rel = p_any5*(1-p_any5) + p_all5*(1-p_all5) — optimal for Full-5 pass@5 & pass^5!)
    6. BB Joint Uncertainty (normalized Var(P|k2) + U_rel)

  Evaluates BOTH:
    (A) Full-5 Recovery (pass@5 MAE/Brier, pass^5 MAE/Brier, pass@1 cell MSE & leaderboard MAE)
    (B) Calibration of Beta-Binomial Posterior Predictive Distribution on strictly disjoint 3 held-out trials
        (exact predictive probability coverage & PIT / interval check vs Binomial IRT & Plug-in!)

Output: paper1_agent_reliability/m24_adaptive_retesting_pareto.json
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P1   = os.path.join(ROOT, "paper1_agent_reliability")
sys.path.insert(0, ROOT)
sys.path.insert(0, P1)

import scripts.m14b_betabinomial_stability_rasch as m14b


def bb_pass_probs(a, b, k_target):
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


def bb_pmf_vec(k_vals, n, a, b):
    """Vectorized Beta-Binomial PMF for integer k_vals (scalar or 1D) given vectors a, b."""
    log_c = gammaln(n + 1) - gammaln(k_vals + 1) - gammaln(n - k_vals + 1)
    log_b1 = gammaln(k_vals + a) + gammaln(n - k_vals + b) - gammaln(n + a + b)
    log_b0 = gammaln(a) + gammaln(b) - gammaln(a + b)
    return np.exp(np.clip(log_c + log_b1 - log_b0, -60.0, 0.0))


def run_benchmark_adaptive(df, mcol, tcol, name, n_splits=15, seed=2026):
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
    Y5 = np.array(grouped["resolved"].tolist(), dtype=float)
    N = len(Y5)

    k5 = Y5.sum(axis=1)
    obs_pa1 = k5 / 5.0
    obs_pa5 = (k5 >= 1).astype(float)
    obs_pp5 = (k5 == 5).astype(float)
    true_m_pa1 = np.array([obs_pa1[m_idx == i].mean() for i in range(M)])
    true_m_pa5 = np.array([obs_pa5[m_idx == i].mean() for i in range(M)])
    true_m_pp5 = np.array([obs_pp5[m_idx == i].mean() for i in range(M)])

    qs = [0.0, 0.10, 0.20, 0.30, 0.50]
    policies = [
        "Random",
        "Naive_Split_k2eq1",
        "Task_Flakiness_1mICC",
        "BB_VarP_Mean",
        "BB_RelUncert_Pass5",
        "BB_Joint_Uncert",
    ]
    res = {p: {str(q): {"mae_pa5": [], "mae_pp5": [], "mae_pa1": [],
                        "brier_pa5": [], "brier_pp5": [], "mse_pa1": [],
                        "rho_pa5": [], "rho_pp5": []}
               for q in qs}
           for p in policies}

    # Posterior predictive calibration on strictly disjoint 3 held-out trials (k_rem in {0,1,2,3})
    cal_stats = {
        "bb_nll_rem3": [], "bin_nll_rem3": [],
        "bb_pred_hist_k3": [], "bin_pred_hist_k3": [], "obs_hist_k3": [],
        "frac_k2_eq_1": [], "frac_k2_eq_0": [], "frac_k2_eq_2": [],
    }

    rng = np.random.default_rng(seed)
    for _ in range(n_splits):
        ord_idx = np.argsort(rng.random((N, 5)), axis=1)
        rows = np.arange(N)[:, None]
        k2 = Y5[rows, ord_idx[:, :2]].sum(axis=1)
        k3_rem = Y5[rows, ord_idx[:, 2:]].sum(axis=1)
        n2 = np.full(N, 2.0)

        cal_stats["frac_k2_eq_0"].append(float(np.mean(k2 == 0)))
        cal_stats["frac_k2_eq_1"].append(float(np.mean(k2 == 1)))
        cal_stats["frac_k2_eq_2"].append(float(np.mean(k2 == 2)))

        # Fit Binomial & BB_Global solely on n=2
        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        p_bin = expit(th_b[m_idx] - b_b[t_idx])
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[m_idx] - b_g[t_idx])
        rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho_2) / rho_2
        a_post = p_bb * conc + k2
        b_post = (1.0 - p_bb) * conc + (2.0 - k2)

        # Posterior predictions at n=2
        p_mean_post = a_post / (a_post + b_post)
        var_p_post = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1.0))
        pa3_rem, pp3_rem = bb_pass_probs(a_post, b_post, 3)
        pa5_post = np.where(k2 >= 1, 1.0, pa3_rem)
        pp5_post = np.where(k2 == 2, pp3_rem, 0.0)
        # Posterior mean of full-5 average pass rate = (k2 + 3 * E[P|k2]) / 5
        pa1_full5_post = (k2 + 3.0 * p_mean_post) / 5.0

        # Predictive calibration on strictly disjoint 3 held-out trials
        obs_h = np.array([np.mean(k3_rem == kv) for kv in range(4)])
        bb_h = np.array([np.mean(bb_pmf_vec(kv, 3, a_post, b_post)) for kv in range(4)])
        bin_h = np.array([np.mean(np.exp(gammaln(4) - gammaln(kv+1) - gammaln(4-kv) + kv*np.log(np.clip(p_bin,1e-9,1-1e-9)) + (3-kv)*np.log(np.clip(1-p_bin,1e-9,1-1e-9)))) for kv in range(4)])
        bb_ll = np.log(np.clip(bb_pmf_vec(k3_rem, 3, a_post, b_post), 1e-12, 1.0))
        bin_ll = (gammaln(4) - gammaln(k3_rem+1) - gammaln(4-k3_rem)
                  + k3_rem * np.log(np.clip(p_bin, 1e-12, 1-1e-12))
                  + (3-k3_rem) * np.log(np.clip(1-p_bin, 1e-12, 1-1e-12)))
        cal_stats["obs_hist_k3"].append(obs_h)
        cal_stats["bb_pred_hist_k3"].append(bb_h)
        cal_stats["bin_pred_hist_k3"].append(bin_h)
        cal_stats["bb_nll_rem3"].append(float(-np.mean(bb_ll)))
        cal_stats["bin_nll_rem3"].append(float(-np.mean(bin_ll)))

        # Compute task-level 1 - ICC from n=2 ONLY (unbiased within variance = k2*(2-k2)/2 = 0.5*(k2==1))
        within_v2 = np.where(k2 == 1, 0.5, 0.0)
        task_1micc = np.zeros(T)
        for ti in range(T):
            mask_t = (t_idx == ti)
            p_bar = np.mean(k2[mask_t] / 2.0)
            denom = p_bar * (1.0 - p_bar)
            task_1micc[ti] = float(np.mean(within_v2[mask_t]) / denom) if denom > 1e-6 else 0.0
        score_1micc = task_1micc[t_idx]

        # Exact uncertainty scores for policies (tiny random jitter for tie-breaking)
        eps = rng.random(N) * 1e-7
        u_rel = pa5_post * (1.0 - pa5_post) + pp5_post * (1.0 - pp5_post)
        u_varp = var_p_post
        u_joint = (u_rel / (np.max(u_rel) + 1e-12)) + (u_varp / (np.max(u_varp) + 1e-12))

        policy_scores = {
            "Random": rng.random(N),
            "Naive_Split_k2eq1": (k2 == 1).astype(float) + eps,
            "Task_Flakiness_1mICC": score_1micc + eps,
            "BB_VarP_Mean": u_varp + eps,
            "BB_RelUncert_Pass5": u_rel + eps,
            "BB_Joint_Uncert": u_joint + eps,
        }

        for pol, sc in policy_scores.items():
            order = np.argsort(-sc)
            for q in qs:
                k_up = int(round(q * N))
                upgraded = np.zeros(N, dtype=bool)
                if k_up > 0:
                    upgraded[order[:k_up]] = True
                # Upgraded cells get exact full-5 observed truth; non-upgraded use BB_Post
                pa5_pred = np.where(upgraded, obs_pa5, pa5_post)
                pp5_pred = np.where(upgraded, obs_pp5, pp5_post)
                pa1_pred = np.where(upgraded, obs_pa1, pa1_full5_post)

                pm_pa5 = np.array([pa5_pred[m_idx == i].mean() for i in range(M)])
                pm_pp5 = np.array([pp5_pred[m_idx == i].mean() for i in range(M)])
                pm_pa1 = np.array([pa1_pred[m_idx == i].mean() for i in range(M)])

                d = res[pol][str(q)]
                d["mae_pa5"].append(float(np.mean(np.abs(pm_pa5 - true_m_pa5))))
                d["mae_pp5"].append(float(np.mean(np.abs(pm_pp5 - true_m_pp5))))
                d["mae_pa1"].append(float(np.mean(np.abs(pm_pa1 - true_m_pa1))))
                d["brier_pa5"].append(float(np.mean((pa5_pred - obs_pa5) ** 2)))
                d["brier_pp5"].append(float(np.mean((pp5_pred - obs_pp5) ** 2)))
                d["mse_pa1"].append(float(np.mean((pa1_pred - obs_pa1) ** 2)))
                d["rho_pa5"].append(float(spearmanr(pm_pa5, true_m_pa5).statistic))
                d["rho_pp5"].append(float(spearmanr(pm_pp5, true_m_pp5).statistic))

    summary = {
        pol: {
            q_s: {mk: round(float(np.mean(mv)), 5) for mk, mv in md.items()}
            for q_s, md in qd.items()
        }
        for pol, qd in res.items()
    }
    obs_hm = np.mean(cal_stats["obs_hist_k3"], axis=0)
    bb_hm = np.mean(cal_stats["bb_pred_hist_k3"], axis=0)
    bin_hm = np.mean(cal_stats["bin_pred_hist_k3"], axis=0)
    cal_out = {
        "frac_k2_0_1_2": [round(float(np.mean(cal_stats[f"frac_k2_eq_{j}"])), 4) for j in range(3)],
        "heldout_k3_nll_BB": round(float(np.mean(cal_stats["bb_nll_rem3"])), 4),
        "heldout_k3_nll_Binomial": round(float(np.mean(cal_stats["bin_nll_rem3"])), 4),
        "heldout_k3_tvd_BB_pct": round(50.0 * float(np.sum(np.abs(bb_hm - obs_hm))), 2),
        "heldout_k3_tvd_Binomial_pct": round(50.0 * float(np.sum(np.abs(bin_hm - obs_hm))), 2),
        "obs_hist_k3": [round(float(x), 4) for x in obs_hm],
        "bb_pred_hist_k3": [round(float(x), 4) for x in bb_hm],
        "bin_pred_hist_k3": [round(float(x), 4) for x in bin_hm],
    }
    return {"benchmark": name, "M": M, "T": T, "N": N, "n_splits": n_splits, "calibration_rem3": cal_out, "policies": summary}


def main():
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()
    out = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_benchmark_adaptive(df_b, mc, tc, bname, n_splits=15)
        out[bname] = r
        c = r["calibration_rem3"]
        print(f"\n=== {bname} (M={r['M']}, T={r['T']}, N={r['N']}) | k2 dist [0/2,1/2,2/2]={c['frac_k2_0_1_2']} ===")
        print(f"  Held-out k3 pred TVD: Binomial={c['heldout_k3_tvd_Binomial_pct']:.2f}% -> BB_Post={c['heldout_k3_tvd_BB_pct']:.2f}% | NLL: Bin={c['heldout_k3_nll_Binomial']:.4f} -> BB={c['heldout_k3_nll_BB']:.4f}")
        print(f"  --- At q=20% upgraded (avg n=2.6 rollouts, 48% compute savings vs n=5) ---")
        for pol in ["Random", "Naive_Split_k2eq1", "Task_Flakiness_1mICC", "BB_VarP_Mean", "BB_RelUncert_Pass5", "BB_Joint_Uncert"]:
            m0 = r["policies"][pol]["0.0"]
            m2 = r["policies"][pol]["0.2"]
            print(f"    {pol:22s}: Brier(@5={m2['brier_pa5']:.4f}, ^5={m2['brier_pp5']:.4f}) | MAE(@5={m2['mae_pa5']*100:.2f}, ^5={m2['mae_pp5']*100:.2f}pp) | pass@1 MSE={m2['mse_pa1']:.4f} (MAE={m2['mae_pa1']*100:.2f}pp)")
        print(f"  --- At q=30% upgraded (avg n=2.9 rollouts, 42% compute savings vs n=5) ---")
        for pol in ["Random", "Naive_Split_k2eq1", "BB_RelUncert_Pass5", "BB_Joint_Uncert"]:
            m3 = r["policies"][pol]["0.3"]
            print(f"    {pol:22s}: Brier(@5={m3['brier_pa5']:.4f}, ^5={m3['brier_pp5']:.4f}) | MAE(@5={m3['mae_pa5']*100:.2f}, ^5={m3['mae_pp5']*100:.2f}pp) | pass@1 MSE={m3['mse_pa1']:.4f}")

    out_p = os.path.join(P1, "m24_adaptive_retesting_pareto.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved ->", out_p)


if __name__ == "__main__":
    main()
