# -*- coding: utf-8 -*-
"""
m23_v4_reviewer_lock.py
Four zero-API-cost verification checks closing the final reviewer audit on Paper 1 v4:
  1. Strongest Equal-Budget (40% rollouts) Baseline:
     Adds Staggered 40% cells x n=5 + IRT BB_Prior zero-trial imputation for the remaining 60% cells
     alongside Shared 40% tasks x n=5 (Empirical) and 100% tasks x n=2 (IRT BB_Post) across TB2, SWE-Py, SWE-Multi (30 splits).
  2. Table 4 Two-Way CGM (Model + Task Clustered) Inference for TB2 Excess Harness Flips:
     Computes one-way model-clustered, one-way task-clustered, and two-way CGM t/p-values (df = min(M,T)-1)
     plus per-model positivity counts across all 3 TB2 harness pairs.
  3. SWE-Py & SWE-Multi Config-Selection Sensitivity Audit:
     Verifies exact single- vs multi-config counts, confirms zero config choice on flagship 13.7pp models,
     and re-runs rho MLE + 15-split n=2->5 extrapolation under (a) Best config, (b) Worst/Alternative config,
     and (c) Strictly single-config models only (zero selection).
  4. Exgentic v2 Domain Variance Partition Exact M/S/N and 500x Bootstrap 95% CIs across all 6 benchmarks.

Output: paper1_agent_reliability/m23_v4_reviewer_lock.json
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln
from scipy.stats import spearmanr, t as t_dist

warnings.filterwarnings("ignore")

ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P1   = os.path.join(ROOT, "paper1_agent_reliability")
sys.path.insert(0, ROOT)
sys.path.insert(0, P1)

import scripts.m14b_betabinomial_stability_rasch as m14b
import scripts.m19_p2_paper1_final_stats_lock as m19
import scripts.m7_exgentic_noncoding_generalization as m7


def bb_pass_probs(a, b, k_target):
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


# =============================================================================
# 1. Strongest Equal-Budget (40% Rollouts) Showdown
# =============================================================================
def run_equal_budget_with_staggered_irt(df, mcol, tcol, name, n_reps=30, seed=2026):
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

    keys = [
        "FullTasks_n2_BB_Post",
        "Shared40_n5_Empirical",
        "Staggered40_n5_Empirical",
        "Staggered40_n5_IRT_BB_Impute",
    ]
    res = {k: {"mae_pa5": [], "mae_pp5": [], "bias_pa5": [], "bias_pp5": [],
               "rho_pa5": [], "rho_pp5": [], "cell_brier_pa5": [], "cell_brier_pp5": []}
           for k in keys}

    for _ in range(n_reps):
        # --- Strategy A: 100% tasks x n=2 (IRT BB_Post) ---
        rand_mat = rng.random((N, 5))
        ord_idx = np.argsort(rand_mat, axis=1)
        k2 = Y5[np.arange(N)[:, None], ord_idx[:, :2]].sum(axis=1)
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

        # --- Strategy B: Shared 40% tasks x n=5 (all models run SAME 40% tasks) ---
        chosen_t = set(rng.choice(T, size=n_sub_t, replace=False).tolist())
        in_shared = np.array([t in chosen_t for t in t_idx])
        pred_m_pa5_sh = np.array([obs_pa5[(m_idx == i) & in_shared].mean() for i in range(M)])
        pred_m_pp5_sh = np.array([obs_pp5[(m_idx == i) & in_shared].mean() for i in range(M)])
        pa_cell_sh = np.where(in_shared, obs_pa5, pred_m_pa5_sh[m_idx])
        pp_cell_sh = np.where(in_shared, obs_pp5, pred_m_pp5_sh[m_idx])

        # --- Strategy C: Staggered 40% cells x n=5 (each model runs a DIFFERENT random 40% of tasks) ---
        # Ensures every task is covered by >=1 model (reject-sample if any task unhit)
        while True:
            in_stag = np.zeros(N, dtype=bool)
            for mi in range(M):
                rows_m = np.where(m_idx == mi)[0]
                k_take = max(1, int(round(0.40 * len(rows_m))))
                sel = rng.choice(rows_m, size=k_take, replace=False)
                in_stag[sel] = True
            if len(np.unique(t_idx[in_stag])) == T:
                break

        # C1: Staggered empirical mean
        pred_m_pa5_se = np.array([obs_pa5[(m_idx == i) & in_stag].mean() for i in range(M)])
        pred_m_pp5_se = np.array([obs_pp5[(m_idx == i) & in_stag].mean() for i in range(M)])
        pa_cell_se = np.where(in_stag, obs_pa5, pred_m_pa5_se[m_idx])
        pp_cell_se = np.where(in_stag, obs_pp5, pred_m_pp5_se[m_idx])

        # C2: Staggered 40% x n=5 + IRT BB_Prior zero-trial imputation for missing 60% cells!
        n5_obs = np.full(in_stag.sum(), 5.0)
        th_sb, b_sb = m14b.fit_binomial_rasch(m_idx[in_stag], t_idx[in_stag], k5[in_stag], n5_obs, M, T)
        th_sg, b_sg, a0_sg, _, _, _ = m14b.fit_bb_rasch(
            m_idx[in_stag], t_idx[in_stag], k5[in_stag], n5_obs, M, T, mode="global", init_th=th_sb, init_b=b_sb
        )
        p_sg = expit(th_sg[m_idx] - b_sg[t_idx])
        rho_sg = float(expit(np.clip(a0_sg, -8.0, 8.0)))
        conc_sg = (1.0 - rho_sg) / rho_sg
        pa5_imp, pp5_imp = bb_pass_probs(p_sg * conc_sg, (1.0 - p_sg) * conc_sg, 5)
        pa_cell_si = np.where(in_stag, obs_pa5, pa5_imp)
        pp_cell_si = np.where(in_stag, obs_pp5, pp5_imp)

        for key, pa_c, pp_c, m_pa_override, m_pp_override in [
            ("FullTasks_n2_BB_Post", pa5_post, pp5_post, None, None),
            ("Shared40_n5_Empirical", pa_cell_sh, pp_cell_sh, pred_m_pa5_sh, pred_m_pp5_sh),
            ("Staggered40_n5_Empirical", pa_cell_se, pp_cell_se, pred_m_pa5_se, pred_m_pp5_se),
            ("Staggered40_n5_IRT_BB_Impute", pa_cell_si, pp_cell_si, None, None),
        ]:
            pred_m_pa5 = m_pa_override if m_pa_override is not None else np.array([pa_c[m_idx == i].mean() for i in range(M)])
            pred_m_pp5 = m_pp_override if m_pp_override is not None else np.array([pp_c[m_idx == i].mean() for i in range(M)])
            res[key]["mae_pa5"].append(float(np.mean(np.abs(pred_m_pa5 - true_m_pa5))))
            res[key]["mae_pp5"].append(float(np.mean(np.abs(pred_m_pp5 - true_m_pp5))))
            res[key]["bias_pa5"].append(float(np.mean(pred_m_pa5 - true_m_pa5)))
            res[key]["bias_pp5"].append(float(np.mean(pred_m_pp5 - true_m_pp5)))
            res[key]["rho_pa5"].append(float(spearmanr(pred_m_pa5, true_m_pa5).statistic))
            res[key]["rho_pp5"].append(float(spearmanr(pred_m_pp5, true_m_pp5).statistic))
            res[key]["cell_brier_pa5"].append(float(np.mean((pa_c - obs_pa5) ** 2)))
            res[key]["cell_brier_pp5"].append(float(np.mean((pp_c - obs_pp5) ** 2)))

    summary = {k: {mk: round(float(np.mean(mv)), 5) for mk, mv in kd.items()} for k, kd in res.items()}
    return {"benchmark": name, "M": M, "T": T, "n_reps": n_reps, "results": summary}


# =============================================================================
# 2. Table 4 Two-Way CGM (Model + Task Clustered) Inference for TB2 Excess Flips
# =============================================================================
def run_tb2_flip_twoway_cgm(tb2_dedup):
    pairs = [("terminus-2", "mini-swe-agent"), ("terminus-2", "openhands"), ("mini-swe-agent", "openhands")]
    out = {}
    for scA, scB in pairs:
        cA = tb2_dedup[tb2_dedup["scaffold"] == scA].groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).reset_index()
        cB = tb2_dedup[tb2_dedup["scaffold"] == scB].groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).reset_index()
        cA.columns = ["model", "task", "nA", "kA"]
        cB.columns = ["model", "task", "nB", "kB"]
        mg = cA.merge(cB, on=["model", "task"])
        mg = mg[(mg["nA"] >= 4) & (mg["nB"] >= 4)].reset_index(drop=True)

        models = sorted(mg["model"].unique())
        tasks = sorted(mg["task"].unique())
        M, T = len(models), len(tasks)
        m_idx = mg["model"].map({m: i for i, m in enumerate(models)}).values
        t_idx = mg["task"].map({t: i for i, t in enumerate(tasks)}).values

        pA = mg["kA"].values / mg["nA"].values
        pB = mg["kB"].values / mg["nB"].values
        nA, nB = mg["nA"].values, mg["nB"].values
        kA, kB = mg["kA"].values, mg["kB"].values
        within_avg = 0.5 * (2.0 * kA * (nA - kA) / (nA * (nA - 1.0)) + 2.0 * kB * (nB - kB) / (nB * (nB - 1.0)))
        cross_dis = pA * (1.0 - pB) + (1.0 - pA) * pB
        net_excess = cross_dis - within_avg

        # Per-model summary (exact m19 test)
        m_net = np.array([float(np.mean(net_excess[m_idx == i])) for i in range(M)])
        t_m_equal = float(np.mean(m_net) / (np.std(m_net, ddof=1) / np.sqrt(M)))
        p_m_1side = float(t_dist.sf(t_m_equal, df=M - 1))
        p_m_2side = float(2.0 * t_dist.sf(abs(t_m_equal), df=M - 1))

        # Two-way CGM (model + task clustered) using exact m19 helper
        cgm = m19.two_way_clustered_mean_test(net_excess, m_idx, t_idx, M, T)
        p_2way_1side = float(t_dist.sf(cgm["t_two_way_cgm"], df=cgm["df_conserv"]))

        out[f"{scA}_vs_{scB}"] = {
            "M": M, "T": T, "N_cells": len(mg),
            "mean_net_excess_pct": round(100.0 * float(np.mean(net_excess)), 2),
            "models_positive": f"{int(np.sum(m_net > 0))}/{M}",
            "per_model_net_range_pct": [round(100.0 * float(m_net.min()), 2), round(100.0 * float(m_net.max()), 2)],
            "oneway_model_t": round(t_m_equal, 2),
            "oneway_model_df": M - 1,
            "oneway_model_p_1sided": float(f"{p_m_1side:.3e}"),
            "oneway_model_p_2sided": float(f"{p_m_2side:.3e}"),
            "twoway_cgm_se_pct": round(100.0 * cgm["se_two_way_cgm"], 3),
            "twoway_cgm_t": cgm["t_two_way_cgm"],
            "twoway_cgm_df": cgm["df_conserv"],
            "twoway_cgm_p_1sided": float(f"{p_2way_1side:.3e}"),
            "twoway_cgm_p_2sided": cgm["p_two_way_cgm"],
            "task_cluster_t": cgm["t_task_cluster"],
            "task_cluster_p_2sided": cgm["p_task_cluster"],
        }
    return out


# =============================================================================
# 3. SWE-Py & SWE-Multi Config-Selection Sensitivity Audit
# =============================================================================
def eval_lown_subset(df, mcol, tcol, n_splits=15, seed=2026):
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
    n5 = np.full(N, 5.0)
    obs_pa5 = (k5 >= 1).astype(float)
    obs_pp5 = (k5 == 5).astype(float)
    true_m_pa5 = np.array([obs_pa5[m_idx == i].mean() for i in range(M)])
    true_m_pp5 = np.array([obs_pp5[m_idx == i].mean() for i in range(M)])

    # Full-5 MLE rho
    th_b5, b_b5 = m14b.fit_binomial_rasch(m_idx, t_idx, k5, n5, M, T)
    _, _, a0_5, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k5, n5, M, T, mode="global", init_th=th_b5, init_b=b_b5)
    rho_full = float(expit(np.clip(a0_5, -8.0, 8.0)))

    # 15-split n=2 -> Full-5 recovery
    rng = np.random.default_rng(seed)
    metrics = {k: {"mae_pa5": [], "mae_pp5": [], "brier_pa5": [], "brier_pp5": []}
               for k in ["Plug_in", "Binomial_IRT", "IRT_BB_Post"]}
    for _ in range(n_splits):
        ord_idx = np.argsort(rng.random((N, 5)), axis=1)
        k2 = Y5[np.arange(N)[:, None], ord_idx[:, :2]].sum(axis=1)
        n2 = np.full(N, 2.0)

        p_emp = k2 / 2.0
        pa_pl, pp_pl = 1.0 - (1.0 - p_emp) ** 5, p_emp ** 5

        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        p_b = expit(th_b[m_idx] - b_b[t_idx])
        pa_bn, pp_bn = 1.0 - (1.0 - p_b) ** 5, p_b ** 5

        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[m_idx] - b_g[t_idx])
        rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho_2) / rho_2
        pa3_r, pp3_r = bb_pass_probs(p_bb * conc + k2, (1.0 - p_bb) * conc + (2.0 - k2), 3)
        pa_bb = np.where(k2 >= 1, 1.0, pa3_r)
        pp_bb = np.where(k2 == 2, pp3_r, 0.0)

        for k_m, pa_c, pp_c in [("Plug_in", pa_pl, pp_pl), ("Binomial_IRT", pa_bn, pp_bn), ("IRT_BB_Post", pa_bb, pp_bb)]:
            pm_pa = np.array([pa_c[m_idx == i].mean() for i in range(M)])
            pm_pp = np.array([pp_c[m_idx == i].mean() for i in range(M)])
            metrics[k_m]["mae_pa5"].append(float(np.mean(np.abs(pm_pa - true_m_pa5))))
            metrics[k_m]["mae_pp5"].append(float(np.mean(np.abs(pm_pp - true_m_pp5))))
            metrics[k_m]["brier_pa5"].append(float(np.mean((pa_c - obs_pa5) ** 2)))
            metrics[k_m]["brier_pp5"].append(float(np.mean((pp_c - obs_pp5) ** 2)))

    return {
        "M": M, "T": T, "N_cells": N,
        "rho_full_mle": round(rho_full, 4),
        "n2_to_5_results": {k: {mk: round(float(np.mean(mv)), 4) for mk, mv in v.items()} for k, v in metrics.items()},
    }


def run_config_sensitivity_audit():
    with open(os.path.join(ROOT, "agent_lab", "prompt_enrichment_leak_audit.json"), "r", encoding="utf-8") as f:
        leak_ids = set(json.load(f)["asymmetric_leak_task_ids"])
    swe_raw = pd.read_parquet(os.path.join(ROOT, "agent_lab", "trial_metrics.parquet"))
    swe_py_pool = swe_raw[
        (swe_raw["scaffold"] == "swelike-py")
        & (~swe_raw["instance_id"].isin(leak_ids))
        & (~swe_raw["agent_config_id"].str.contains("deepseek-v32", na=False))
    ].copy()

    cfg_cnt_py = swe_py_pool.groupby("canonical_model")["agent_config_id"].nunique()
    multi_models_py = sorted(cfg_cnt_py[cfg_cnt_py > 1].index.tolist())
    single_models_py = sorted(cfg_cnt_py[cfg_cnt_py == 1].index.tolist())

    # (a) Best config per model (main)
    best_py = (swe_py_pool.groupby(["canonical_model", "agent_config_id"])["resolved"].mean().reset_index()
               .sort_values(["canonical_model", "resolved"], ascending=[True, False]).drop_duplicates("canonical_model"))
    df_py_best = swe_py_pool.merge(best_py[["canonical_model", "agent_config_id"]], on=["canonical_model", "agent_config_id"])

    # (b) Worst/Alternative config per model (reverse of winner's curse!)
    worst_py = (swe_py_pool.groupby(["canonical_model", "agent_config_id"])["resolved"].mean().reset_index()
                .sort_values(["canonical_model", "resolved"], ascending=[True, True]).drop_duplicates("canonical_model"))
    df_py_worst = swe_py_pool.merge(worst_py[["canonical_model", "agent_config_id"]], on=["canonical_model", "agent_config_id"])

    # (c) Strictly single-config models only (zero selection!)
    df_py_single = swe_py_pool[swe_py_pool["canonical_model"].isin(single_models_py)].copy()

    # Check flagship 13.7pp models
    flagships = {}
    for m in ["gpt-5.6-sol", "glm-5.2", "minimax-m3", "claude-opus-5"]:
        sub_m = swe_py_pool[swe_py_pool["canonical_model"] == m]
        flagships[m] = {"n_configs_in_swelike_py": int(sub_m["agent_config_id"].nunique()),
                        "configs": sorted(sub_m["agent_config_id"].unique().tolist())}

    # SWE-Multi: best (M=14) vs strictly swelike-only (M=13, zero config choice!)
    ml_raw = pd.read_parquet(os.path.join(ROOT, "mtmm_lab", "multilingual_trial_metrics.parquet"))
    cfg_cnt_ml_all = ml_raw.groupby("canonical_model")["agent_config_id"].nunique()
    ml_swelike = ml_raw[ml_raw["scaffold"] == "swelike"].copy()
    cfg_cnt_ml_swe = ml_swelike.groupby("canonical_model")["agent_config_id"].nunique()

    best_ml = (ml_raw.groupby(["canonical_model", "agent_config_id"])["resolved"].mean().reset_index()
               .sort_values(["canonical_model", "resolved"], ascending=[True, False]).drop_duplicates("canonical_model"))
    df_ml_best = ml_raw.merge(best_ml[["canonical_model", "agent_config_id"]], on=["canonical_model", "agent_config_id"])

    return {
        "SWE_Py": {
            "total_models_swelike_py": int(len(cfg_cnt_py)),
            "single_config_models": int(len(single_models_py)),
            "multi_config_models": multi_models_py,
            "flagship_models_config_check": flagships,
            "variant_best_M23": eval_lown_subset(df_py_best, "canonical_model", "instance_id"),
            "variant_worst_alt_M23": eval_lown_subset(df_py_worst, "canonical_model", "instance_id"),
            "variant_single_only_M19": eval_lown_subset(df_py_single, "canonical_model", "instance_id"),
        },
        "SWE_Multi": {
            "total_models_all_scaffolds": int(len(cfg_cnt_ml_all)),
            "multi_config_models_all_scaffolds": sorted(cfg_cnt_ml_all[cfg_cnt_ml_all > 1].index.tolist()),
            "total_models_swelike_only": int(len(cfg_cnt_ml_swe)),
            "multi_config_models_swelike_only": sorted(cfg_cnt_ml_swe[cfg_cnt_ml_swe > 1].index.tolist()),
            "variant_best_M14": eval_lown_subset(df_ml_best, "canonical_model", "instance_id"),
            "variant_swelike_only_M13_zero_selection": eval_lown_subset(ml_swelike, "canonical_model", "instance_id"),
        },
    }


# =============================================================================
# 4. Exgentic v2 Domain Variance Partition Exact M/S/N + 500x Bootstrap 95% CIs
# =============================================================================
def run_exgentic_bootstrap_cis(n_boot=500, seed=2026):
    df = pd.read_parquet(os.path.join(ROOT, "mtmm_lab", "exgentic_v2_meta.parquet"))
    df["model"] = df["models"].apply(lambda x: x[0] if isinstance(x, (list, tuple, np.ndarray)) and len(x) else str(x).strip("[]'\""))
    df["score_f"] = df["score"].astype(float)
    core4 = ["tool_calling", "openai_solo", "smolagents_code", "claude_code"]
    dfc = df[df["harness"].isin(core4)].copy()

    rng = np.random.default_rng(seed)
    benches = ["swebench", "browsecompplus", "appworld", "tau2_airline", "tau2_retail", "tau2_telecom"]
    out = {}
    for b in benches:
        sub = dfc[dfc["benchmark"] == b]
        m_cnt = sub.groupby("model")["harness"].nunique()
        keep_m = sorted(m_cnt[m_cnt >= 3].index.tolist())
        sub_b = sub[sub["model"].isin(keep_m)].copy().reset_index(drop=True)
        pt = m7.two_way_gtheory_vpc(sub_b, "score_f")
        pt_h_tot = pt["pct_Harness"] + pt["pct_Model_x_Harness"]
        pt_h_bet = pt["between_Harness_share"] + pt["between_MxH_share"]

        # Stratified within-(model, harness) cell bootstrap (resamples tasks/runs inside each cell)
        groups = [g.index.values for _, g in sub_b.groupby(["model", "harness"])]
        boot_tot, boot_bet = [], []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            r_b = m7.two_way_gtheory_vpc(sub_b.iloc[idx], "score_f")
            if r_b:
                boot_tot.append(r_b["pct_Harness"] + r_b["pct_Model_x_Harness"])
                boot_bet.append(r_b["between_Harness_share"] + r_b["between_MxH_share"])
        out[b] = {
            "M": int(len(keep_m)),
            "models": keep_m,
            "S": int(sub_b["harness"].nunique()),
            "N_rows": int(len(sub_b)),
            "harness_plus_MxH_total_pct": round(pt_h_tot, 2),
            "harness_plus_MxH_total_boot95": [round(float(np.percentile(boot_tot, 2.5)), 2), round(float(np.percentile(boot_tot, 97.5)), 2)],
            "harness_plus_MxH_nontask_pct": round(pt_h_bet, 1),
            "harness_plus_MxH_nontask_boot95": [round(float(np.percentile(boot_bet, 2.5)), 1), round(float(np.percentile(boot_bet, 97.5)), 1)],
        }
    return out


def main():
    print("[1/4] Loading deduplicated datasets...")
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()

    print("\n[2/4] Exp 1: Strongest Equal-Budget (40%) Showdown incl. Staggered 40% x n=5 + IRT BB Impute...")
    eq_res = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_equal_budget_with_staggered_irt(df_b, mc, tc, bname, n_reps=30)
        eq_res[bname] = r
        print(f"  === {bname} (M={r['M']}, T={r['T']}) ===")
        for mn, mv in r["results"].items():
            print(f"    {mn:30s}: MAE({mv['mae_pa5']*100:.2f}/{mv['mae_pp5']*100:.2f}pp) | rho({mv['rho_pa5']:.3f}/{mv['rho_pp5']:.3f}) | CellBrier({mv['cell_brier_pa5']:.4f}/{mv['cell_brier_pp5']:.4f})")

    print("\n[3/4] Exp 2: Table 4 Two-Way CGM (Model+Task) Inference on TB2 Excess Flips...")
    cgm_res = run_tb2_flip_twoway_cgm(tb2_dedup)
    for pk, pv in cgm_res.items():
        print(f"  [{pk:28s}] excess={pv['mean_net_excess_pct']:.2f}%, pos={pv['models_positive']} {pv['per_model_net_range_pct']} | 1way-M t={pv['oneway_model_t']:.2f} (p1={pv['oneway_model_p_1sided']:.2e}, p2={pv['oneway_model_p_2sided']:.2e}) | 2way-CGM t={pv['twoway_cgm_t']:.2f} df={pv['twoway_cgm_df']} (p1={pv['twoway_cgm_p_1sided']:.2e}, p2={pv['twoway_cgm_p_2sided']:.2e})")

    print("\n[4/4] Exp 3 (Config Sensitivity) & Exp 4 (Exgentic v2 Bootstrap CIs)...")
    cfg_res = run_config_sensitivity_audit()
    print("  [SWE-Py Config Sensitivity]")
    for k in ["variant_best_M23", "variant_worst_alt_M23", "variant_single_only_M19"]:
        v = cfg_res["SWE_Py"][k]
        bb = v["n2_to_5_results"]["IRT_BB_Post"]
        pl = v["n2_to_5_results"]["Plug_in"]
        print(f"    {k:25s}: M={v['M']}, rho={v['rho_full_mle']:.4f} | Plug MAE={pl['mae_pa5']*100:.2f}/{pl['mae_pp5']*100:.2f}pp -> BB MAE={bb['mae_pa5']*100:.2f}/{bb['mae_pp5']*100:.2f}pp | Brier={bb['brier_pa5']:.4f}/{bb['brier_pp5']:.4f}")
    print("  [SWE-Multi Config Sensitivity]")
    for k in ["variant_best_M14", "variant_swelike_only_M13_zero_selection"]:
        v = cfg_res["SWE_Multi"][k]
        bb = v["n2_to_5_results"]["IRT_BB_Post"]
        pl = v["n2_to_5_results"]["Plug_in"]
        print(f"    {k:40s}: M={v['M']}, rho={v['rho_full_mle']:.4f} | Plug MAE={pl['mae_pa5']*100:.2f}/{pl['mae_pp5']*100:.2f}pp -> BB MAE={bb['mae_pa5']*100:.2f}/{bb['mae_pp5']*100:.2f}pp")

    exg_res = run_exgentic_bootstrap_cis(n_boot=500)
    print("  [Exgentic v2 Bootstrap 95% CIs]")
    for bk, bv in exg_res.items():
        print(f"    {bk:16s} (M={bv['M']}, S={bv['S']}, N={bv['N_rows']:4d}): Tot={bv['harness_plus_MxH_total_pct']:5.2f}% {bv['harness_plus_MxH_total_boot95']} | NonTask={bv['harness_plus_MxH_nontask_pct']:4.1f}% {bv['harness_plus_MxH_nontask_boot95']}")

    out = {
        "Exp1_Equal_Budget_With_Staggered_IRT_Impute": eq_res,
        "Exp2_TB2_Flip_TwoWay_CGM": cgm_res,
        "Exp3_Config_Selection_Sensitivity": cfg_res,
        "Exp4_Exgentic_v2_Bootstrap_CIs": exg_res,
    }
    out_p = os.path.join(P1, "m23_v4_reviewer_lock.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved ->", out_p)


if __name__ == "__main__":
    main()
