# -*- coding: utf-8 -*-
"""
m27_final_tmlr_polish.py
Three focused checks closing the final TMLR reviewer questions:
  1. Independent Future-5 Adaptive Retesting (calibrated Beta-Binomial simulation matching
     TB2 rho=0.223 and SWE-Py rho=0.274, 20 replicates): contrasts Full-5 completion vs.
     strictly independent future 5-trial deployment reliability E[pass@5 | P] & E[pass^5 | P]
     (plus freshly sampled disjoint future 5-trial outcomes).
  2. Real SWE-Py n=2 -> 5 recovery for the three Table 4 headline models (gpt-5.6-sol,
     glm-5.2, minimax-m3) across 30 random 2-vs-3 splits comparing:
       - Empirical Plug-in (n=2)
       - Single-scalar IRT BB_Post (global rho)
       - Model-Only BB_Post (per-model Beta, no IRT)
       - Hierarchical IRT BB_Model_Post (per-model ridge u_m fitted on n=2)
  3. Exact Exgentic v2 per-(model, harness) sample sizes and per-(model, harness, task)
     trial multiplicity n across all 6 benchmarks in Table 10.

Output: paper1_agent_reliability/m27_final_tmlr_polish.json
"""
import os, sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

P1 = Path(__file__).resolve().parent.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

import scripts.m14b_betabinomial_stability_rasch as m14b


def beta_ratio(a, b, da, db):
    """B(a + da, b + db) / B(a, b)."""
    return np.exp(
        gammaln(a + da) + gammaln(b + db) - gammaln(a + b + da + db)
        - (gammaln(a) + gammaln(b) - gammaln(a + b))
    )


def bb_future5_moments(a, b):
    """Exact posterior mean and variance of future 5-trial reliability:
         X = 1 - (1 - P)^5  (future pass@5),  Y = P^5 (future pass^5)
       under P ~ Beta(a, b).
    """
    e_q5 = beta_ratio(a, b, 0.0, 5.0)
    e_q10 = beta_ratio(a, b, 0.0, 10.0)
    e_p5 = beta_ratio(a, b, 5.0, 0.0)
    e_p10 = beta_ratio(a, b, 10.0, 0.0)

    mean_pa5 = 1.0 - e_q5
    var_pa5 = np.clip(e_q10 - e_q5 ** 2, 0.0, 1.0)
    mean_pp5 = e_p5
    var_pp5 = np.clip(e_p10 - e_p5 ** 2, 0.0, 1.0)
    var_p = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
    return mean_pa5, mean_pp5, var_pa5, var_pp5, var_p


def run_exp1_independent_future5(n_reps=20, seed=2026):
    rng = np.random.default_rng(seed)
    configs = [
        ("TB2_cal_sim",    32, 89, 0.223),
        ("SWE_Py_cal_sim", 23, 95, 0.274),
    ]
    qs = [0.0, 0.2, 0.3]
    policies = [
        "Random",
        "Task_Flaky_1mICC",
        "Naive_Split_k2eq1",
        "BB_Full5_Score",
        "BB_FutureRel_Var",
        "BB_Joint_Future",
    ]
    out = {}
    for cname, M, T, rho_true in configs:
        m_idx = np.repeat(np.arange(M), T)
        t_idx = np.tile(np.arange(T), M)
        N = M * T
        M_conc = (1.0 - rho_true) / rho_true

        acc = {pol: {str(q): {"mse_lat_pa5": [], "mse_lat_pp5": [], "brier_fut_pa5": [], "brier_fut_pp5": [],
                              "mae_lat_pa5": [], "mae_lat_pp5": [], "mse_lat_p": []}
                     for q in qs} for pol in policies}

        for rep in range(n_reps):
            th = rng.normal(0.0, 1.1, M)
            bt = rng.normal(0.0, 1.5, T)
            p_mean = expit(th[m_idx] - bt[t_idx])
            a_true = np.clip(p_mean * M_conc, 1e-3, 1e4)
            b_true = np.clip((1.0 - p_mean) * M_conc, 1e-3, 1e4)
            P_true = rng.beta(a_true, b_true)

            # Ground-truth INDEPENDENT future 5-trial deployment reliability
            lat_pa5 = 1.0 - (1.0 - P_true) ** 5
            lat_pp5 = P_true ** 5
            true_m_pa5 = np.array([lat_pa5[m_idx == m].mean() for m in range(M)])
            true_m_pp5 = np.array([lat_pp5[m_idx == m].mean() for m in range(M)])

            k_fut5 = rng.binomial(5, P_true)
            obs_fut_pa5 = (k_fut5 >= 1).astype(float)
            obs_fut_pp5 = (k_fut5 == 5).astype(float)

            # Observed initial n=2 + optional 3 upgrade trials
            k2 = rng.binomial(2, P_true).astype(float)
            k3_up = rng.binomial(3, P_true).astype(float)
            k5_obs = k2 + k3_up

            # Fit single-scalar BB IRT strictly on n=2
            n2 = np.full(N, 2.0)
            th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
                m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b
            )
            rho_hat = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
            M_hat = (1.0 - rho_hat) / rho_hat
            p_hat = expit(th_g[m_idx] - b_g[t_idx])
            a0 = p_hat * M_hat
            b0 = (1.0 - p_hat) * M_hat

            # Posterior from n=2 vs from upgraded n=5
            a2, b2 = a0 + k2, b0 + (2.0 - k2)
            a5, b5 = a0 + k5_obs, b0 + (5.0 - k5_obs)

            f_pa5_2, f_pp5_2, v_pa5_2, v_pp5_2, vp_2 = bb_future5_moments(a2, b2)
            f_pa5_5, f_pp5_5, _, _, _ = bb_future5_moments(a5, b5)
            p_post_2 = a2 / (a2 + b2)
            p_post_5 = a5 / (a5 + b5)

            # Full-5 completion score (from m24) for comparison
            c_pa5 = np.where(k2 >= 1, 1.0, 1.0 - beta_ratio(a2, b2, 0.0, 3.0))
            c_pp5 = np.where(k2 == 2, beta_ratio(a2, b2, 3.0, 0.0), 0.0)
            u_full5 = c_pa5 * (1.0 - c_pa5) + c_pp5 * (1.0 - c_pp5)

            # Task flakiness 1 - ICC from n=2
            within_v2 = np.where(k2 == 1, 0.5, 0.0)
            t_1micc = np.zeros(T)
            for ti in range(T):
                mt = (t_idx == ti)
                pb = float(np.mean(k2[mt] / 2.0))
                den = pb * (1.0 - pb)
                t_1micc[ti] = float(np.mean(within_v2[mt]) / den) if den > 1e-6 else 0.0

            u_fut_rel = v_pa5_2 + v_pp5_2
            u_joint_fut = (u_fut_rel / (np.max(u_fut_rel) + 1e-12)) + (vp_2 / (np.max(vp_2) + 1e-12))
            eps = rng.random(N) * 1e-7

            scores = {
                "Random": rng.random(N),
                "Task_Flaky_1mICC": t_1micc[t_idx] + eps,
                "Naive_Split_k2eq1": (k2 == 1).astype(float) + eps,
                "BB_Full5_Score": u_full5 + eps,
                "BB_FutureRel_Var": u_fut_rel + eps,
                "BB_Joint_Future": u_joint_fut + eps,
            }

            for pol, sc in scores.items():
                order = np.argsort(-sc)
                for q in qs:
                    k_up = int(round(q * N))
                    up = np.zeros(N, dtype=bool)
                    if k_up > 0:
                        up[order[:k_up]] = True
                    pred_pa5 = np.where(up, f_pa5_5, f_pa5_2)
                    pred_pp5 = np.where(up, f_pp5_5, f_pp5_2)
                    pred_p   = np.where(up, p_post_5, p_post_2)

                    pm_pa5 = np.array([pred_pa5[m_idx == m].mean() for m in range(M)])
                    pm_pp5 = np.array([pred_pp5[m_idx == m].mean() for m in range(M)])

                    d = acc[pol][str(q)]
                    d["mse_lat_pa5"].append(float(np.mean((pred_pa5 - lat_pa5) ** 2)))
                    d["mse_lat_pp5"].append(float(np.mean((pred_pp5 - lat_pp5) ** 2)))
                    d["brier_fut_pa5"].append(float(np.mean((pred_pa5 - obs_fut_pa5) ** 2)))
                    d["brier_fut_pp5"].append(float(np.mean((pred_pp5 - obs_fut_pp5) ** 2)))
                    d["mae_lat_pa5"].append(float(np.mean(np.abs(pm_pa5 - true_m_pa5))) * 100.0)
                    d["mae_lat_pp5"].append(float(np.mean(np.abs(pm_pp5 - true_m_pp5))) * 100.0)
                    d["mse_lat_p"].append(float(np.mean((pred_p - P_true) ** 2)))

        out[cname] = {
            pol: {
                q: {mk: round(float(np.mean(mv)), 5) for mk, mv in acc[pol][q].items()}
                for q in [str(x) for x in qs]
            }
            for pol in policies
        }
    return out


def fit_model_only_beta(k_m, n_m):
    """Per-model Beta(alpha_m, beta_m) MLE (identical to m22)."""
    k_m = np.asarray(k_m, dtype=float)
    n_m = np.asarray(n_m, dtype=float)
    def nll(x):
        a, b = np.exp(np.clip(x[0], -6, 6)), np.exp(np.clip(x[1], -6, 6))
        ll = np.sum(gammaln(k_m + a) + gammaln(n_m - k_m + b) - gammaln(n_m + a + b)
                    - gammaln(a) - gammaln(b) + gammaln(a + b))
        return -float(ll) + 1e-4 * (x[0] ** 2 + x[1] ** 2)
    res = minimize(nll, [0.0, 0.0], method="Nelder-Mead")
    return float(np.exp(np.clip(res.x[0], -6, 6))), float(np.exp(np.clip(res.x[1], -6, 6)))


def run_exp2_headline_models_n2(n_splits=30, seed=2026):
    _, swe_py, _, _ = m14b.load_datasets()
    mc, tc = "canonical_model", "instance_id"
    g_cnt = swe_py.groupby([mc, tc])["resolved"].size()
    sub = swe_py.set_index([mc, tc]).loc[g_cnt[g_cnt == 5].index].reset_index()

    models = sorted(sub[mc].unique())
    tasks = sorted(sub[tc].unique())
    m_map = {m: i for i, m in enumerate(models)}
    t_map = {t: i for i, t in enumerate(tasks)}
    M, T = len(models), len(tasks)

    grouped = sub.groupby([mc, tc])["resolved"].apply(list).reset_index()
    m_idx = grouped[mc].map(m_map).values
    t_idx = grouped[tc].map(t_map).values
    trials = np.array(grouped["resolved"].tolist(), dtype=float)  # (N, 5)
    N = len(trials)

    targets = ["gpt-5.6-sol", "glm-5.2", "minimax-m3"]
    truth = {}
    for tm in targets:
        mm = (m_idx == m_map[tm])
        k5 = trials[mm].sum(axis=1)
        truth[tm] = {
            "pass1": round(float(trials[mm].mean()) * 100, 2),
            "pass5": round(float((k5 >= 1).mean()) * 100, 2),
            "pass_pow5": round(float((k5 == 5).mean()) * 100, 2),
        }

    rng = np.random.default_rng(seed)
    methods = ["PlugIn_n2", "ModelOnly_BB_Post", "IRT_BB_Global_Post", "IRT_BB_Model_Post"]
    rec = {tm: {meth: {"pa5": [], "pp5": []} for meth in methods} for tm in targets}
    gap_rec = {meth: [] for meth in methods}

    for sp in range(n_splits):
        # Random 2-of-5 per cell
        idx2 = np.array([rng.choice(5, size=2, replace=False) for _ in range(N)])
        k2 = np.array([trials[i, idx2[i]].sum() for i in range(N)], dtype=float)
        n2 = np.full(N, 2.0)

        # 1. Plug-in
        p2 = k2 / 2.0
        pi_pa5 = 1.0 - (1.0 - p2) ** 5
        pi_pp5 = p2 ** 5

        # 2. Model-Only BB_Post
        mo_pa5 = np.zeros(N)
        mo_pp5 = np.zeros(N)
        for m in range(M):
            mm = (m_idx == m)
            am, bm = fit_model_only_beta(k2[mm], n2[mm])
            a_p, b_p = am + k2[mm], bm + (2.0 - k2[mm])
            mo_pa5[mm] = np.where(k2[mm] >= 1, 1.0, 1.0 - beta_ratio(a_p, b_p, 0.0, 3.0))
            mo_pp5[mm] = np.where(k2[mm] == 2, beta_ratio(a_p, b_p, 3.0, 0.0), 0.0)

        # 3. Single-scalar IRT BB_Global_Post
        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
            m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b
        )
        rho_g = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
        Mg = (1.0 - rho_g) / rho_g
        pg = expit(th_g[m_idx] - b_g[t_idx])
        ag, bg = pg * Mg + k2, (1.0 - pg) * Mg + (2.0 - k2)
        g_pa5 = np.where(k2 >= 1, 1.0, 1.0 - beta_ratio(ag, bg, 0.0, 3.0))
        g_pp5 = np.where(k2 == 2, beta_ratio(ag, bg, 3.0, 0.0), 0.0)

        # 4. Hierarchical IRT BB_Model_Post (ridge lam_u=2.0 on n=2)
        th_m, b_m, a0_m, um_m, _, _ = m14b.fit_bb_rasch(
            m_idx, t_idx, k2, n2, M, T, mode="model", lam_u=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g
        )
        rho_m = np.clip(expit(np.clip(a0_m + um_m[m_idx], -8.0, 8.0)), 1e-4, 0.99)
        Mm = (1.0 - rho_m) / rho_m
        pm = expit(th_m[m_idx] - b_m[t_idx])
        am_p, bm_p = pm * Mm + k2, (1.0 - pm) * Mm + (2.0 - k2)
        m_pa5 = np.where(k2 >= 1, 1.0, 1.0 - beta_ratio(am_p, bm_p, 0.0, 3.0))
        m_pp5 = np.where(k2 == 2, beta_ratio(am_p, bm_p, 3.0, 0.0), 0.0)

        preds = {
            "PlugIn_n2": (pi_pa5, pi_pp5),
            "ModelOnly_BB_Post": (mo_pa5, mo_pp5),
            "IRT_BB_Global_Post": (g_pa5, g_pp5),
            "IRT_BB_Model_Post": (m_pa5, m_pp5),
        }
        for meth, (pa, pp) in preds.items():
            for tm in targets:
                mm = (m_idx == m_map[tm])
                rec[tm][meth]["pa5"].append(float(pa[mm].mean()) * 100.0)
                rec[tm][meth]["pp5"].append(float(pp[mm].mean()) * 100.0)
            g_diff = rec["gpt-5.6-sol"][meth]["pp5"][-1] - rec["glm-5.2"][meth]["pp5"][-1]
            gap_rec[meth].append(g_diff)

    summary = {"truth_n5": truth, "n_splits": n_splits, "recovered_n2": {}, "gpt_minus_glm_pass_pow5_gap_pp": {}}
    for tm in targets:
        summary["recovered_n2"][tm] = {
            meth: {
                "pa5_mean": round(float(np.mean(rec[tm][meth]["pa5"])), 1),
                "pa5_sd":   round(float(np.std(rec[tm][meth]["pa5"])), 1),
                "pp5_mean": round(float(np.mean(rec[tm][meth]["pp5"])), 1),
                "pp5_sd":   round(float(np.std(rec[tm][meth]["pp5"])), 1),
            }
            for meth in methods
        }
    for meth in methods:
        arr = np.array(gap_rec[meth])
        summary["gpt_minus_glm_pass_pow5_gap_pp"][meth] = {
            "mean_pp": round(float(arr.mean()), 1),
            "sd_pp": round(float(arr.std()), 1),
            "frac_correct_sign": round(float((arr > 0).mean()), 3),
        }
    return summary


def run_exp3_exgentic_n_audit():
    df = pd.read_parquet(ROOT / "mtmm_lab" / "exgentic_v2_meta.parquet")
    df["model"] = df["models"].apply(lambda x: x[0] if isinstance(x, (list, tuple, np.ndarray)) and len(x) else str(x).strip("[]'\""))
    core4 = ["tool_calling", "openai_solo", "smolagents_code", "claude_code"]
    dfc = df[df["harness"].isin(core4)].copy()
    task_col = "task_id" if "task_id" in dfc.columns else ("instance_id" if "instance_id" in dfc.columns else None)

    out = {"task_col_detected": task_col, "columns": list(dfc.columns), "benchmarks": {}}
    for b in ["swebench", "browsecompplus", "tau2_airline", "tau2_retail", "tau2_telecom", "appworld"]:
        sub = dfc[dfc["benchmark"] == b]
        m_cnt = sub.groupby("model")["harness"].nunique()
        keep_m = sorted(m_cnt[m_cnt >= 3].index.tolist())
        sub_b = sub[sub["model"].isin(keep_m)]
        mh_sizes = sub_b.groupby(["model", "harness"]).size()
        info = {
            "M": int(len(keep_m)), "S": int(sub_b["harness"].nunique()), "N_rows": int(len(sub_b)),
            "runs_per_model_harness_min": int(mh_sizes.min()),
            "runs_per_model_harness_median": float(mh_sizes.median()),
            "runs_per_model_harness_max": int(mh_sizes.max()),
        }
        if task_col:
            t_sizes = sub_b.groupby(["model", "harness", task_col]).size()
            info["n_unique_tasks"] = int(sub_b[task_col].nunique())
            info["trials_per_task_min_med_max"] = [int(t_sizes.min()), float(t_sizes.median()), int(t_sizes.max())]
            info["trials_per_task_value_counts"] = {str(k): int(v) for k, v in t_sizes.value_counts().sort_index().items()}
        out["benchmarks"][b] = info
    return out


def main():
    print("=== [1/3] Independent Future-5 Adaptive Retesting (Calibrated Sim, 20 reps) ===")
    exp1 = run_exp1_independent_future5(n_reps=20)
    for cname, d in exp1.items():
        print(f"\n  [{cname}] q=0.30 (n_avg=2.9) — Target = True Independent Future-5:")
        for pol, qd in d.items():
            r = qd["0.3"]
            print(f"    {pol:20s}: LatMSE(@5/^5)={r['mse_lat_pa5']:.5f}/{r['mse_lat_pp5']:.5f} | FutBrier(@5/^5)={r['brier_fut_pa5']:.4f}/{r['brier_fut_pp5']:.4f} | LatMAE={r['mae_lat_pa5']:.2f}/{r['mae_lat_pp5']:.2f} pp | LatMSE(p)={r['mse_lat_p']:.5f}")

    print("\n=== [2/3] SWE-Py Table 4 Headline Models Recovery at n=2 (30 splits) ===")
    exp2 = run_exp2_headline_models_n2(n_splits=30)
    print(json.dumps(exp2, indent=2))

    print("\n=== [3/3] Exgentic v2 Per-Cell Sample Size & Multiplicity Audit ===")
    exp3 = run_exp3_exgentic_n_audit()
    print(json.dumps(exp3, indent=2))

    out = {
        "Exp1_Independent_Future5_Adaptive": exp1,
        "Exp2_Headline_Models_n2_Recovery": exp2,
        "Exp3_Exgentic_Cell_Multiplicity": exp3,
    }
    out_p = P1 / "m27_final_tmlr_polish.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved ->", out_p)


if __name__ == "__main__":
    main()
