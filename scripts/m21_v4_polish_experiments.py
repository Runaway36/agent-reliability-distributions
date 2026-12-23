# -*- coding: utf-8 -*-
"""
m21_v4_polish_experiments.py
Surgical zero-API-cost validation additions addressing the final review points on Paper 1 v4:
  1. Equal-Budget Showdown (40% total rollout budget) across TB2, SWE-Py, SWE-Multi (30 splits):
     - Strategy A: 100% tasks x n=2 rollouts + Conjugate Beta-Binomial IRT (BB_Conjugate_Post)
     - Strategy B: Random 40% tasks x n=5 rollouts (Empirical Unbiased on sampled tasks)
     Compares Full-Benchmark Leaderboard MAE (pass@5, pass^5), Ranking Spearman rho, and Cell Coverage!
  2. Small-Cohort Boundary (M in {3, 5, 8, 12} models, 20 random subsets each on TB2 & SWE-Py):
     Tests where n=2 Conjugate BB_Post beats Empirical Plug-in & Binomial IRT as M shrinks!
  3. Exact Same-Harness Null Baseline for |delta p_hat| >= 40 pp at n=5 (TB2 harness pairs):
     Computes exact analytical P(|K_A - K_B| >= 2) under calibrated same-harness Beta-Binomial
     and empirical plug-in reference, comparing directly against observed 15.7% / 20.1% / 17.5%!
  4. Near-Miss Negative Controls & Sensitivity Curve for paper1_audit_protocol.py:
     - Gate 1 near-miss A: Legitimate retries (same model/task/pass, different duration/tokens) -> 0 FP?
     - Gate 1 near-miss B: Legitimate partial-credit float scores varying across trials -> 0 FP?
     - Gate 1 near-miss C: All-extreme deterministic binary cells (0/5 or 5/5 only) -> 0 FP?
     - Gate 2 near-miss: Weak single-bridge connected (b=1) vs disconnected (b=0) -> exact separation?
     - Gate 2 disjoint-task counterexample (Remark 1: G_MS & G_MT connected, G_ST disconnected) -> caught by Fisher rank!
     - Gate 4 sensitivity curve: rho in {0.00, 0.05, 0.10, 0.22} (10 synthetic logs each).

Output: paper1_agent_reliability/m21_v4_polish_experiments.json
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, comb
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P1   = os.path.join(ROOT, "paper1_agent_reliability")
sys.path.insert(0, ROOT)
sys.path.insert(0, P1)

import scripts.m14b_betabinomial_stability_rasch as m14b
import paper1_audit_protocol as audit_cli


def bb_pass_probs(a, b, k_target):
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


def run_equal_budget_showdown(df, mcol, tcol, name, n_reps=30, seed=2026):
    """
    Both strategies spend EXACTLY 40% of full 5-trial rollout compute:
      - FullTasks_n2_BB_Post: 100% tasks x 2 rollouts -> Conjugate BB_Post predicting full-benchmark pass@5 & pass^5
      - SubTasks40_n5_Empirical: Random 40% tasks x 5 rollouts -> Empirical pass@5 & pass^5 mean over sampled tasks
      - SubTasks40_n5_BB_Impute: Random 40% tasks x 5 rollouts + BB_Global imputing the missing 60% tasks!
    """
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
    obs_pa5 = (k5 >= 1).astype(float)
    obs_pp5 = (k5 == 5).astype(float)

    true_m_pa5 = np.array([obs_pa5[m_idx == i].mean() for i in range(M)])
    true_m_pp5 = np.array([obs_pp5[m_idx == i].mean() for i in range(M)])

    rng = np.random.default_rng(seed)
    n_sub_t = int(round(0.40 * T))

    res = {
        "FullTasks_n2_BB_Post":     {"mae_pa5": [], "mae_pp5": [], "bias_pa5": [], "bias_pp5": [], "rho_pa5": [], "rho_pp5": [], "cell_brier_pa5": [], "cell_brier_pp5": []},
        "SubTasks40_n5_Empirical":  {"mae_pa5": [], "mae_pp5": [], "bias_pa5": [], "bias_pp5": [], "rho_pa5": [], "rho_pp5": [], "cell_brier_pa5": [], "cell_brier_pp5": []},
        "FullTasks_n2_Emp_Plugin":  {"mae_pa5": [], "mae_pp5": [], "bias_pa5": [], "bias_pp5": [], "rho_pa5": [], "rho_pp5": [], "cell_brier_pa5": [], "cell_brier_pp5": []},
    }

    for _ in range(n_reps):
        # --- Strategy A: 100% tasks x n=2 ---
        rand_mat = rng.random((N, 5))
        ord_idx = np.argsort(rand_mat, axis=1)
        rows = np.arange(N)[:, None]
        k2 = Y5[rows, ord_idx[:, :2]].sum(axis=1)
        n2 = np.full(N, 2.0)

        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[m_idx] - b_g[t_idx])
        rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho_2) / rho_2
        a_post, b_post = p_bb * conc + k2, (1.0 - p_bb) * conc + (2.0 - k2)
        pa3_rem, pp3_rem = bb_pass_probs(a_post, b_post, 3)
        pa5_post = np.where(k2 >= 1, 1.0, pa3_rem)
        pp5_post = np.where(k2 == 2, pp3_rem, 0.0)

        p_emp = k2 / 2.0
        pa5_plug, pp5_plug = 1.0 - (1.0 - p_emp) ** 5, p_emp ** 5

        for key, pa_c, pp_c in [("FullTasks_n2_BB_Post", pa5_post, pp5_post), ("FullTasks_n2_Emp_Plugin", pa5_plug, pp5_plug)]:
            pred_m_pa5 = np.array([pa_c[m_idx == i].mean() for i in range(M)])
            pred_m_pp5 = np.array([pp_c[m_idx == i].mean() for i in range(M)])
            res[key]["mae_pa5"].append(float(np.mean(np.abs(pred_m_pa5 - true_m_pa5))))
            res[key]["mae_pp5"].append(float(np.mean(np.abs(pred_m_pp5 - true_m_pp5))))
            res[key]["bias_pa5"].append(float(np.mean(pred_m_pa5 - true_m_pa5)))
            res[key]["bias_pp5"].append(float(np.mean(pred_m_pp5 - true_m_pp5)))
            res[key]["rho_pa5"].append(float(spearmanr(pred_m_pa5, true_m_pa5).statistic))
            res[key]["rho_pp5"].append(float(spearmanr(pred_m_pp5, true_m_pp5).statistic))
            res[key]["cell_brier_pa5"].append(float(np.mean((pa_c - obs_pa5) ** 2)))
            res[key]["cell_brier_pp5"].append(float(np.mean((pp_c - obs_pp5) ** 2)))

        # --- Strategy B: Random 40% tasks x n=5 ---
        chosen_t = set(rng.choice(T, size=n_sub_t, replace=False).tolist())
        in_sub = np.array([t in chosen_t for t in t_idx])
        pred_m_pa5_sub = np.array([obs_pa5[(m_idx == i) & in_sub].mean() for i in range(M)])
        pred_m_pp5_sub = np.array([obs_pp5[(m_idx == i) & in_sub].mean() for i in range(M)])
        # For cell-level Brier on unseen 60% tasks, a task-subsample without IRT can only predict model mean
        pa_cell_sub = np.where(in_sub, obs_pa5, pred_m_pa5_sub[m_idx])
        pp_cell_sub = np.where(in_sub, obs_pp5, pred_m_pp5_sub[m_idx])

        res["SubTasks40_n5_Empirical"]["mae_pa5"].append(float(np.mean(np.abs(pred_m_pa5_sub - true_m_pa5))))
        res["SubTasks40_n5_Empirical"]["mae_pp5"].append(float(np.mean(np.abs(pred_m_pp5_sub - true_m_pp5))))
        res["SubTasks40_n5_Empirical"]["bias_pa5"].append(float(np.mean(pred_m_pa5_sub - true_m_pa5)))
        res["SubTasks40_n5_Empirical"]["bias_pp5"].append(float(np.mean(pred_m_pp5_sub - true_m_pp5)))
        res["SubTasks40_n5_Empirical"]["rho_pa5"].append(float(spearmanr(pred_m_pa5_sub, true_m_pa5).statistic))
        res["SubTasks40_n5_Empirical"]["rho_pp5"].append(float(spearmanr(pred_m_pp5_sub, true_m_pp5).statistic))
        res["SubTasks40_n5_Empirical"]["cell_brier_pa5"].append(float(np.mean((pa_cell_sub - obs_pa5) ** 2)))
        res["SubTasks40_n5_Empirical"]["cell_brier_pp5"].append(float(np.mean((pp_cell_sub - obs_pp5) ** 2)))

    summary = {k: {mk: round(float(np.mean(mv)), 5) for mk, mv in kd.items()} for k, kd in res.items()}
    return {"benchmark": name, "M": M, "T": T, "n_sub_tasks_40pct": n_sub_t, "n_reps": n_reps, "results": summary}


def run_small_m_boundary(df, mcol, tcol, name, m_sizes=(3, 5, 8, 12), n_reps=20, seed=2026):
    """Test how Full-5 recovery from n=2 behaves as cohort size M shrinks from 12 down to 3 models."""
    g_cnt = df.groupby([mcol, tcol])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub_all = df.set_index([mcol, tcol]).loc[valid_keys].reset_index()
    all_models = sorted(sub_all[mcol].unique())
    rng = np.random.default_rng(seed)

    out = {}
    for m_sz in m_sizes:
        acc = {k: {"mae_pa5": [], "mae_pp5": [], "bias_pa5": [], "bias_pp5": [], "brier_pa5": [], "brier_pp5": []}
               for k in ["Empirical_Plugin", "Binomial_IRT", "BB_Conjugate_Post"]}
        rhos = []
        for _ in range(n_reps):
            chosen_m = rng.choice(all_models, size=m_sz, replace=False)
            sub = sub_all[sub_all[mcol].isin(chosen_m)].copy()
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
            obs_pa5, obs_pp5 = (k5 >= 1).astype(float), (k5 == 5).astype(float)

            rand_mat = rng.random((N, 5))
            ord_idx = np.argsort(rand_mat, axis=1)
            k2 = Y5[np.arange(N)[:, None], ord_idx[:, :2]].sum(axis=1)
            n2 = np.full(N, 2.0)

            th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            p_bin = expit(th_b[m_idx] - b_b[t_idx])
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
            p_bb = expit(th_g[m_idx] - b_g[t_idx])
            rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
            rhos.append(rho_2)
            conc = (1.0 - rho_2) / rho_2
            a_post, b_post = p_bb * conc + k2, (1.0 - p_bb) * conc + (2.0 - k2)
            pa3_rem, pp3_rem = bb_pass_probs(a_post, b_post, 3)

            preds = {
                "Empirical_Plugin":  (1.0 - (1.0 - k2/2.0)**5, (k2/2.0)**5),
                "Binomial_IRT":      (1.0 - (1.0 - p_bin)**5, p_bin**5),
                "BB_Conjugate_Post": (np.where(k2 >= 1, 1.0, pa3_rem), np.where(k2 == 2, pp3_rem, 0.0)),
            }
            for mn, (pa, pp) in preds.items():
                mae_a = float(np.mean([abs(pa[m_idx == i].mean() - obs_pa5[m_idx == i].mean()) for i in range(M)]))
                mae_p = float(np.mean([abs(pp[m_idx == i].mean() - obs_pp5[m_idx == i].mean()) for i in range(M)]))
                acc[mn]["mae_pa5"].append(mae_a)
                acc[mn]["mae_pp5"].append(mae_p)
                acc[mn]["bias_pa5"].append(float((pa - obs_pa5).mean()))
                acc[mn]["bias_pp5"].append(float((pp - obs_pp5).mean()))
                acc[mn]["brier_pa5"].append(float(np.mean((pa - obs_pa5)**2)))
                acc[mn]["brier_pp5"].append(float(np.mean((pp - obs_pp5)**2)))
        out[f"M={m_sz}"] = {
            "rho_hat_mean": round(float(np.mean(rhos)), 4),
            "rho_hat_sd": round(float(np.std(rhos, ddof=1)), 4),
            "methods": {mn: {k: round(float(np.mean(v)), 5) for k, v in md.items()} for mn, md in acc.items()},
        }
    return {"benchmark": name, "n_reps": n_reps, "by_M": out}


def prob_diff_ge40_given_p(p, nA, nB):
    """Exact analytical P(|K_A/n_A - K_B/n_B| >= 0.40 - 1e-9) for K_A~Bin(nA,p), K_B~Bin(nB,p)."""
    out = np.zeros(len(p), dtype=float)
    # Group by unique (nA, nB) pairs for fast exact vectorization
    pairs_u = set(zip(nA.tolist(), nB.tolist()))
    for na, nb in pairs_u:
        mask = (nA == na) & (nB == nb)
        pm = p[mask]
        ka = np.arange(na + 1)
        kb = np.arange(nb + 1)
        pmf_a = comb(na, ka)[:, None] * (pm[None, :] ** ka[:, None]) * ((1.0 - pm[None, :]) ** (na - ka[:, None]))
        pmf_b = comb(nb, kb)[:, None] * (pm[None, :] ** kb[:, None]) * ((1.0 - pm[None, :]) ** (nb - kb[:, None]))
        ge40 = (np.abs(ka[:, None] / float(na) - kb[None, :] / float(nb)) >= 0.40 - 1e-9).astype(float)
        # Sum over (ka, kb) pairs with ge40 == 1
        out[mask] = np.einsum("in,ij,jn->n", pmf_a, ge40, pmf_b)
    return out


def run_ge40pp_null_baseline(tb2_dedup, seed=2026):
    """
    Compute exact same-harness null rate for |p_hat_A - p_hat_B| >= 40 pp (IEEE-754 safe: >= 0.40 - 1e-9)
    on the EXACT same (nA >= 4, nB >= 4) shared cells as Table 4 (1,156 / 1,066 / 801 cells)!
    """
    rng = np.random.default_rng(seed)
    sc_cells = {}
    for sc in ["terminus-2", "mini-swe-agent", "openhands"]:
        sub = tb2_dedup[tb2_dedup["scaffold"] == sc].copy()
        g = sub.groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).reset_index()
        g = g[g["size"] >= 4].copy()
        models = sorted(g["model_norm"].unique())
        tasks = sorted(g["task_name"].unique())
        mm = {m: i for i, m in enumerate(models)}
        tm = {t: i for i, t in enumerate(tasks)}
        mi, ti = g["model_norm"].map(mm).values, g["task_name"].map(tm).values
        kv, nv = g["sum"].values.astype(float), g["size"].values.astype(float)
        th_b, b_b = m14b.fit_binomial_rasch(mi, ti, kv, nv, len(models), len(tasks))
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(mi, ti, kv, nv, len(models), len(tasks), mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[mi] - b_g[ti])
        rho = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho) / rho
        g["a_post"] = p_bb * conc + kv
        g["b_post"] = (1.0 - p_bb) * conc + (nv - kv)
        g["a_prior"] = p_bb * conc
        g["b_prior"] = (1.0 - p_bb) * conc
        sc_cells[sc] = g.set_index(["model_norm", "task_name"])

    pairs = [
        ("terminus-2", "mini-swe-agent"),
        ("terminus-2", "openhands"),
        ("mini-swe-agent", "openhands"),
    ]
    out = {}
    for sA, sB in pairs:
        gA, gB = sc_cells[sA], sc_cells[sB]
        shared = gA.index.intersection(gB.index)
        dA, dB = gA.loc[shared], gB.loc[shared]
        nA_v, nB_v = dA["size"].values.astype(int), dB["size"].values.astype(int)
        pA_v, pB_v = dA["sum"].values / nA_v, dB["sum"].values / nB_v
        obs_ge40 = float(np.mean(np.abs(pA_v - pB_v) >= 0.40 - 1e-9))

        null_post_vals, null_prior_vals = [], []
        for dH in (dA, dB):
            P_post = rng.beta(dH["a_post"].values[None, :], dH["b_post"].values[None, :], size=(300, len(shared)))
            P_prior = rng.beta(dH["a_prior"].values[None, :], dH["b_prior"].values[None, :], size=(300, len(shared)))
            null_post_vals.append(float(np.mean([prob_diff_ge40_given_p(P_post[r], nA_v, nB_v).mean() for r in range(300)])))
            null_prior_vals.append(float(np.mean([prob_diff_ge40_given_p(P_prior[r], nA_v, nB_v).mean() for r in range(300)])))

        emp_plug_null = 0.5 * (
            float(prob_diff_ge40_given_p(pA_v, nA_v, nB_v).mean()) +
            float(prob_diff_ge40_given_p(pB_v, nA_v, nB_v).mean())
        )
        null_bb_post = 0.5 * sum(null_post_vals)
        null_bb_prior = 0.5 * sum(null_prior_vals)

        out[f"{sA}_vs_{sB}"] = {
            "n_shared_cells": int(len(shared)),
            "observed_ge40pp_pct": round(100.0 * obs_ge40, 2),
            "same_harness_null_bb_posterior_pct": round(100.0 * null_bb_post, 2),
            "same_harness_null_bb_prior_pct": round(100.0 * null_bb_prior, 2),
            "same_harness_null_emp_plugin_lower_pct": round(100.0 * emp_plug_null, 2),
            "ratio_obs_to_bb_null": round(obs_ge40 / null_bb_post, 2),
        }
    return out


def run_cli_nearmiss_stress(tb2_dedup, seed=2026):
    """Non-tautological near-miss negative controls & sensitivity curve for paper1_audit_protocol.py."""
    rng = np.random.default_rng(seed)
    base_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()
    open4_df = tb2_dedup[(tb2_dedup["scaffold"].isin(["terminus-2", "mini-swe-agent", "openhands", "claude-code"])) & (tb2_dedup["has_trace"] == 1)].copy()
    extra_cols = ["duration_seconds", "n_input_tokens", "n_output_tokens"]

    # 1. Near-miss Gate 1A: Legitimate independent retries (same scaffold/model/task/resolved, DIFFERENT duration/tokens!)
    fp_retries = 0
    for i in range(10):
        ms = rng.choice(base_t2["model_norm"].unique(), size=15, replace=False)
        clean_df = base_t2[base_t2["model_norm"].isin(ms)].copy()
        retries = clean_df.sample(frac=0.10, random_state=seed + i).copy()
        retries["duration_seconds"] = retries["duration_seconds"] + rng.uniform(1.5, 15.0, size=len(retries))
        retries["n_output_tokens"] = retries["n_output_tokens"] + rng.integers(5, 50, size=len(retries))
        comb_df = pd.concat([clean_df, retries], ignore_index=True)
        _, g1 = audit_cli.gate1_variance_preservation(comb_df, "model_norm", "task_name", "scaffold", "resolved", extra_cols)
        if g1["physical_duplicates_removed"] > 0:
            fp_retries += 1

    # 2. Near-miss Gate 1B: Legitimate partial-credit float scores (0.0, 0.25, 0.5, 0.75, 1.0) varying across rollouts!
    fp_partial_credit = 0
    for i in range(10):
        ms = rng.choice(base_t2["model_norm"].unique(), size=15, replace=False)
        pc_df = base_t2[base_t2["model_norm"].isin(ms)].copy()
        # Replace binary outcomes with realistic stochastic partial-credit grades in {0, 0.25, 0.5, 0.75, 1.0}
        pc_df["resolved"] = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=len(pc_df))
        _, g1 = audit_cli.gate1_variance_preservation(pc_df, "model_norm", "task_name", "scaffold", "resolved", extra_cols)
        if g1["epoch_mean_overwrite_warning"]:
            fp_partial_credit += 1

    # 3. Near-miss Gate 1C: Naturally deterministic binary cells (all cells are 0/5 or 5/5, zero variance but strictly {0,1}!)
    fp_det_binary = 0
    for i in range(10):
        ms = rng.choice(base_t2["model_norm"].unique(), size=15, replace=False)
        det_df = base_t2[base_t2["model_norm"].isin(ms)].copy()
        cell_pass = (det_df.groupby(["scaffold", "model_norm", "task_name"])["resolved"].transform("mean") >= 0.5).astype(float)
        det_df["resolved"] = cell_pass
        _, g1 = audit_cli.gate1_variance_preservation(det_df, "model_norm", "task_name", "scaffold", "resolved", extra_cols)
        if g1["epoch_mean_overwrite_warning"]:
            fp_det_binary += 1

    # 4. Near-miss Gate 2A: Weak single-bridge connected (b=1, full rank!) vs disconnected (b=0)
    ok_weak_bridge = 0
    ts_all = open4_df["task_name"].unique()
    # Models present in all 4 scaffolds in open4_df
    m_sc_cnt = open4_df.groupby("model_norm")["scaffold"].nunique()
    full_bridges = sorted(m_sc_cnt[m_sc_cnt == 4].index.tolist())
    for i in range(10):
        b_keep = full_bridges[i % len(full_bridges)]
        ts_sub = rng.choice(ts_all, size=30, replace=False)
        sub4 = open4_df[open4_df["task_name"].isin(ts_sub)].copy()
        # Assign every non-bridge model to ONLY 1 scaffold (rotating across the 4 scaffolds), keep b_keep in all 4!
        sc_list = sorted(sub4["scaffold"].unique())
        non_b = sorted([m for m in sub4["model_norm"].unique() if m != b_keep])
        keep_mask = []
        m_assign = {}
        for idx_m, m in enumerate(non_b):
            avail = sorted(sub4[sub4["model_norm"] == m]["scaffold"].unique())
            m_assign[m] = avail[idx_m % len(avail)]
        for _, r in sub4.iterrows():
            keep_mask.append(r["model_norm"] == b_keep or r["scaffold"] == m_assign[r["model_norm"]])
        wb_df = sub4[keep_mask].copy()
        g2 = audit_cli.gate2_additive_identifiability(wb_df, "model_norm", "task_name", "scaffold", "resolved")
        if g2["full_rank_identifiable"] and g2["n_bridge_models"] == 1:
            ok_weak_bridge += 1

    # 5. Near-miss Gate 2B: Remark 1 counterexample (G_MS & G_MT connected, G_ST disjoint!) -> Fisher rank catches deficiency!
    rows_ce = []
    for mi in range(4):
        for sc, tset in [("A", [0, 1]), ("B", [2, 3])]:
            for ti in tset:
                for y in [0, 1, 1, 0, 1]:
                    rows_ce.append((f"m{mi}", sc, f"t{ti}", y))
    ce_df = pd.DataFrame(rows_ce, columns=["m", "s", "t", "r"])
    g2_ce = audit_cli.gate2_additive_identifiability(ce_df, "m", "t", "s", "r")

    # 6. Gate 4 Sensitivity Curve across rho in {0.00, 0.05, 0.10, 0.22} (10 synthetic 20x60 logs each)
    sens = {}
    M_s, T_s = 20, 60
    for rho_true in [0.00, 0.05, 0.10, 0.22]:
        det_cnt = 0
        est_rhos = []
        for i in range(10):
            th_s = rng.normal(0.0, 1.0, size=M_s)
            b_s = rng.normal(0.0, 1.2, size=T_s)
            rows_s = []
            for mi_s in range(M_s):
                for ti_s in range(T_s):
                    p = float(expit(th_s[mi_s] - b_s[ti_s]))
                    if rho_true > 0:
                        conc = (1.0 - rho_true) / rho_true
                        p_cell = float(rng.beta(max(p * conc, 1e-4), max((1.0 - p) * conc, 1e-4)))
                    else:
                        p_cell = p
                    for y in rng.binomial(1, p_cell, size=5):
                        rows_s.append((f"m{mi_s}", f"t{ti_s}", int(y)))
            sdf = pd.DataFrame(rows_s, columns=["m", "t", "r"])
            g4 = audit_cli.gate4_betabinomial_and_flakiness(sdf, "m", "t", "r", min_trials=5)
            det_cnt += int(bool(g4["overdispersion_detected"]))
            est_rhos.append(float(g4["rho_hat_global"]))
        sens[f"rho={rho_true:.2f}"] = {
            "detection_rate": round(det_cnt / 10.0, 2),
            "detected_of_10": det_cnt,
            "mean_rho_hat": round(float(np.mean(est_rhos)), 4),
        }

    return {
        "Gate1_NearMiss_LegitimateRetries_FP_of_10": fp_retries,
        "Gate1_NearMiss_StochasticPartialCredit_FP_of_10": fp_partial_credit,
        "Gate1_NearMiss_DeterministicBinaryCells_FP_of_10": fp_det_binary,
        "Gate2_NearMiss_WeakSingleBridge_b1_Correct_of_10": ok_weak_bridge,
        "Gate2_Remark1_DisjointST_Counterexample": {
            "lambda2_G_MS": g2_ce["fiedler_lambda2"],
            "additive_fisher_rank": g2_ce["additive_fisher_rank"],
            "full_rank_identifiable": g2_ce["full_rank_identifiable"],
        },
        "Gate4_Sensitivity_Curve": sens,
    }


def main():
    print("[1/4] Loading deduplicated datasets...")
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()

    print("\n[2/4] Equal-Budget Showdown (40% total rollouts: 100% tasks x n=2 BB_Post vs 40% tasks x n=5 Empirical)...")
    eq_budget = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_equal_budget_showdown(df_b, mc, tc, bname, n_reps=30)
        eq_budget[bname] = r
        print(f"  === {bname} (M={r['M']}, T={r['T']}, 40%={r['n_sub_tasks_40pct']} tasks) ===")
        for mn, mv in r["results"].items():
            print(f"    {mn:25s}: MAE(pa5={mv['mae_pa5']:.4f}, pp5={mv['mae_pp5']:.4f}) | rho(pa5={mv['rho_pa5']:.3f}, pp5={mv['rho_pp5']:.3f}) | CellBrier(pa5={mv['cell_brier_pa5']:.4f}, pp5={mv['cell_brier_pp5']:.4f})")

    print("\n[3/4] Small-Cohort Boundary (M in {3, 5, 8, 12})...")
    small_m = {}
    for bname, df_b, mc, tc in [("TB2_terminus2", tb2_t2, "model_norm", "task_name"), ("SWE_Py", swe_py, "canonical_model", "instance_id")]:
        sm = run_small_m_boundary(df_b, mc, tc, bname, m_sizes=(3, 5, 8, 12), n_reps=20)
        small_m[bname] = sm
        print(f"  === {bname} ===")
        for mk, mv in sm["by_M"].items():
            plug = mv["methods"]["Empirical_Plugin"]
            birt = mv["methods"]["Binomial_IRT"]
            bbp  = mv["methods"]["BB_Conjugate_Post"]
            print(f"    {mk:5s} (rho={mv['rho_hat_mean']:.3f}+-{mv['rho_hat_sd']:.3f}): MAE_avg Plug={50*(plug['mae_pa5']+plug['mae_pp5']):.2f}pp | Bin={50*(birt['mae_pa5']+birt['mae_pp5']):.2f}pp | BB_Post={50*(bbp['mae_pa5']+bbp['mae_pp5']):.2f}pp | Bias(pa5={bbp['bias_pa5']*100:+.2f}, pp5={bbp['bias_pp5']*100:+.2f})")

    print("\n[4/4] Exact |delta p| >= 40pp Same-Harness Null Baseline & CLI Near-Miss Stress Test...")
    ge40_null = run_ge40pp_null_baseline(tb2_dedup)
    for pk, pv in ge40_null.items():
        print(f"  [>=40pp {pk:28s}] Obs={pv['observed_ge40pp_pct']:5.2f}% vs BB_PostNull={pv['same_harness_null_bb_posterior_pct']:5.2f}% (BB_Prior={pv['same_harness_null_bb_prior_pct']:5.2f}%, EmpLower={pv['same_harness_null_emp_plugin_lower_pct']:5.2f}%, ratio={pv['ratio_obs_to_bb_null']:.2f}x)")

    cli_nm = run_cli_nearmiss_stress(tb2_dedup)
    print("  [CLI Near-Miss Stress]", json.dumps(cli_nm, indent=2))

    out = {
        "Exp1_Equal_Budget_40pct_Showdown": eq_budget,
        "Exp2_Small_M_Boundary": small_m,
        "Exp3_Ge40pp_SameHarness_Null_Baseline": ge40_null,
        "Exp4_CLI_NearMiss_Stress_Test": cli_nm,
    }
    out_p = os.path.join(P1, "m21_v4_polish_experiments.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved ->", out_p)


if __name__ == "__main__":
    main()
