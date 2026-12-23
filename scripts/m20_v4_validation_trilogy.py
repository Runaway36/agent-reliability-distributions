# -*- coding: utf-8 -*-
"""
m20_v4_validation_trilogy.py
Zero-API-cost Validation Trilogy for Paper 1 v4:
  1. Low-n Rollout Extrapolation Showdown (n_obs = 2 of 5 -> 60% rollout cost savings!):
     Compares real empirical baselines against IRT across TB2, SWE-Py, SWE-Multi (20 random 2/5 splits):
       (A) Task: Predict full 5-trial pass@5 & pass^5 (and strictly held-out 3-trial pass@3 & pass^3)
           - Empirical Unbiased (Chen 2021 / Yao 2024): UNDEFINED for k=5 when n_obs=2; evaluated on held-out pass@2/pass^2!
           - Empirical Plug-in from n_obs=2: 1-(1-p_hat)^k and p_hat^k
           - Binomial 1D Rasch fitted on n_obs=2
           - Beta-Binomial Global Prior (BB_Global, 0-trial unseen cell) fitted on n_obs=2
           - Conjugate Beta-Binomial Posterior (BB_Post, closed-form update with cell's 2 observed trials!)
     Reports model-leaderboard MAE, bias, and cell-level Brier score!
  2. Internal A/A Null Control for Eq. (2) Unbiased Flip Decomposition:
     Splits the SAME harness's 5 trials randomly into n_A=2 vs n_B=3 (200 replicates) across
     TB2 (t2, mini, openhands), SWE-Py, and SWE-Multi. Verifies E[(p_A-p_B)^2] == 0.00% under null!
  3. Controlled Fault-Injection Benchmark for paper1_audit_protocol.py:
     40 controlled cases (clean vs injected duplicates, epoch-mean overwrite, disconnected bridges,
     overdispersed vs binomial synthetic trials) -> exact Precision & Recall per gate + real 3-corpus run!

Output: paper1_agent_reliability/m20_v4_validation_trilogy.json
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln

warnings.filterwarnings("ignore")

ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(ROOT, "paper1_agent_reliability")
sys.path.insert(0, ROOT)
sys.path.insert(0, OUT_DIR)

import scripts.m14b_betabinomial_stability_rasch as m14b
import paper1_audit_protocol as audit_cli


def bb_pass_probs(a, b, k_target):
    """Exact closed-form Beta-Binomial P(>=1 pass in k) and P(all k pass) given Beta(a,b)."""
    # P(0 of k) = B(a, b+k) / B(a, b) = exp(gammaln(b+k) + gammaln(a+b) - gammaln(b) - gammaln(a+b+k))
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    pa = 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0))
    pp = np.exp(np.clip(log_pk, -50.0, 0.0))
    return pa, pp


def run_low_n_extrapolation(df, mcol, tcol, name, n_reps=15, seed=2026):
    """
    Observe ONLY n_obs = 2 trials per cell (60% cost reduction!) from exact n=5 cells.
    Evaluate TWO strictly honest targets:
      Target 1 (Full-5 recovery): Predict actual 5-trial pass@5 (k5>=1) & pass^5 (k5==5).
        - Notice for Conjugate BB_Post predicting total 5-trial from observed k2 in 2 trials:
            P(k5 >= 1 | k2) = 1 if k2 >= 1 else P(k_rem >= 1 in 3 trials | k2=0)
            P(k5 == 5 | k2) = 0 if k2 <  2 else P(k_rem == 3 in 3 trials | k2=2)
      Target 2 (Strict Held-out 3-trial prediction, ZERO overlap with observed 2 trials!):
        Predict held-out pass@2, pass^2 (where Chen 2021 unbiased IS defined at n_obs=2!),
        AND held-out pass@3, pass^3 (where Chen 2021 unbiased is UNDEFINED at n_obs=2!).
    """
    # Keep exact n == 5 cells with individual trial outcomes
    g_cnt = df.groupby([mcol, tcol])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub = df.set_index([mcol, tcol]).loc[valid_keys].reset_index()

    models = sorted(sub[mcol].unique())
    tasks = sorted(sub[tcol].unique())
    m_map = {m: i for i, m in enumerate(models)}
    t_map = {t: i for i, t in enumerate(tasks)}
    M, T = len(models), len(tasks)

    # Build (N_cells, 5) binary trial matrix
    grouped = sub.groupby([mcol, tcol])["resolved"].apply(list).reset_index()
    m_idx = grouped[mcol].map(m_map).values
    t_idx = grouped[tcol].map(t_map).values
    Y5 = np.array(grouped["resolved"].tolist(), dtype=float)  # shape (N, 5)
    N = len(Y5)

    k5 = Y5.sum(axis=1)
    obs_pa5 = (k5 >= 1).astype(float)
    obs_pp5 = (k5 == 5).astype(float)

    rng = np.random.default_rng(seed)

    # Accumulate metrics across n_reps random 2-vs-3 splits
    methods_5 = ["Empirical_Plugin", "Binomial_IRT", "BB_Global_Prior", "BB_Conjugate_Post"]
    methods_2 = ["Empirical_Unbiased_Chen", "Binomial_IRT", "BB_Global_Prior", "BB_Conjugate_Post"]
    methods_3 = ["Empirical_Plugin", "Binomial_IRT", "BB_Global_Prior", "BB_Conjugate_Post"]

    acc5 = {m: {"bias_pa5": [], "bias_pp5": [], "mae_pa5": [], "mae_pp5": [], "brier_pa5": [], "brier_pp5": []} for m in methods_5}
    acc3 = {m: {"bias_pa3": [], "bias_pp3": [], "mae_pa3": [], "mae_pp3": [], "brier_pa3": [], "brier_pp3": []} for m in methods_3}
    acc2 = {m: {"bias_pa2": [], "bias_pp2": [], "mae_pa2": [], "mae_pp2": [], "brier_pa2": [], "brier_pp2": []} for m in methods_2}

    def model_mae(y_true, y_pred):
        errs = []
        for i in range(M):
            mask = m_idx == i
            errs.append(abs(float(y_pred[mask].mean() - y_true[mask].mean())))
        return float(np.mean(errs))

    for rep in range(n_reps):
        # Independent random permutation of the 5 trials per cell
        # First 2 = observed (n_obs=2); last 3 = strictly held-out (n_rem=3)!
        k2 = np.zeros(N)
        k3 = np.zeros(N)
        for i in range(N):
            perm = rng.permutation(5)
            k2[i] = Y5[i, perm[:2]].sum()
            k3[i] = Y5[i, perm[2:]].sum()
        n2 = np.full(N, 2.0)

        # True strictly held-out targets on the remaining 3 trials:
        # Unbiased held-out pass@2 and pass^2 from 3 trials:
        #   pass@2(3, k3) = 1 - C(3-k3, 2)/C(3,2) = 1 if k3>=2 else (2/3 if k3==1 else 0)
        #   pass^2(3, k3) = C(k3, 2)/C(3,2)       = 1 if k3==3 else (1/3 if k3==2 else 0)
        true_pa2_ho = np.where(k3 >= 2, 1.0, np.where(k3 == 1, 2.0 / 3.0, 0.0))
        true_pp2_ho = np.where(k3 == 3, 1.0, np.where(k3 == 2, 1.0 / 3.0, 0.0))
        true_pa3_ho = (k3 >= 1).astype(float)
        true_pp3_ho = (k3 == 3).astype(float)

        # 1) Fit Binomial 1D Rasch on ONLY n_obs=2!
        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        p_bin = expit(th_b[m_idx] - b_b[t_idx])

        # 2) Fit single-scalar BB_Global on ONLY n_obs=2!
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[m_idx] - b_g[t_idx])
        rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho_2) / rho_2
        a_prior, b_prior = p_bb * conc, (1.0 - p_bb) * conc
        a_post, b_post = a_prior + k2, b_prior + (2.0 - k2)

        # Predictions for Target 1 (Full-5 recovery)
        p_emp = k2 / 2.0
        # Empirical plug-in for k=5
        pa5_plug, pp5_plug = 1.0 - (1.0 - p_emp) ** 5, p_emp ** 5
        # Binomial IRT for k=5
        pa5_bin, pp5_bin = 1.0 - (1.0 - p_bin) ** 5, p_bin ** 5
        # BB_Global prior (0-trial unseen-cell formula)
        pa5_bbg, pp5_bbg = bb_pass_probs(a_prior, b_prior, 5)
        # Conjugate BB Posterior for total 5 = observed 2 + unobserved 3:
        pa3_rem_post, pp3_rem_post = bb_pass_probs(a_post, b_post, 3)
        pa5_post = np.where(k2 >= 1, 1.0, pa3_rem_post)
        pp5_post = np.where(k2 == 2, pp3_rem_post, 0.0)

        for mn, pa, pp in [
            ("Empirical_Plugin", pa5_plug, pp5_plug),
            ("Binomial_IRT", pa5_bin, pp5_bin),
            ("BB_Global_Prior", pa5_bbg, pp5_bbg),
            ("BB_Conjugate_Post", pa5_post, pp5_post),
        ]:
            acc5[mn]["bias_pa5"].append(float((pa - obs_pa5).mean()))
            acc5[mn]["bias_pp5"].append(float((pp - obs_pp5).mean()))
            acc5[mn]["mae_pa5"].append(model_mae(obs_pa5, pa))
            acc5[mn]["mae_pp5"].append(model_mae(obs_pp5, pp))
            acc5[mn]["brier_pa5"].append(float(np.mean((pa - obs_pa5) ** 2)))
            acc5[mn]["brier_pp5"].append(float(np.mean((pp - obs_pp5) ** 2)))

        # Predictions for Target 2a (Strict Held-Out 3-trial pass@3 & pass^3)
        pa3_plug, pp3_plug = 1.0 - (1.0 - p_emp) ** 3, p_emp ** 3
        pa3_bin, pp3_bin = 1.0 - (1.0 - p_bin) ** 3, p_bin ** 3
        pa3_bbg, pp3_bbg = bb_pass_probs(a_prior, b_prior, 3)
        for mn, pa, pp in [
            ("Empirical_Plugin", pa3_plug, pp3_plug),
            ("Binomial_IRT", pa3_bin, pp3_bin),
            ("BB_Global_Prior", pa3_bbg, pp3_bbg),
            ("BB_Conjugate_Post", pa3_rem_post, pp3_rem_post),
        ]:
            acc3[mn]["bias_pa3"].append(float((pa - true_pa3_ho).mean()))
            acc3[mn]["bias_pp3"].append(float((pp - true_pp3_ho).mean()))
            acc3[mn]["mae_pa3"].append(model_mae(true_pa3_ho, pa))
            acc3[mn]["mae_pp3"].append(model_mae(true_pp3_ho, pp))
            acc3[mn]["brier_pa3"].append(float(np.mean((pa - true_pa3_ho) ** 2)))
            acc3[mn]["brier_pp3"].append(float(np.mean((pp - true_pp3_ho) ** 2)))

        # Predictions for Target 2b (Strict Held-Out pass@2 & pass^2 — direct showdown vs Chen 2021 unbiased!)
        # At n_obs=2, Chen 2021 unbiased pass@2 = 1[k2>=1], Yao 2024 unbiased pass^2 = 1[k2==2]!
        pa2_chen = (k2 >= 1).astype(float)
        pp2_chen = (k2 == 2).astype(float)
        pa2_bin, pp2_bin = 1.0 - (1.0 - p_bin) ** 2, p_bin ** 2
        pa2_bbg, pp2_bbg = bb_pass_probs(a_prior, b_prior, 2)
        pa2_post, pp2_post = bb_pass_probs(a_post, b_post, 2)
        for mn, pa, pp in [
            ("Empirical_Unbiased_Chen", pa2_chen, pp2_chen),
            ("Binomial_IRT", pa2_bin, pp2_bin),
            ("BB_Global_Prior", pa2_bbg, pp2_bbg),
            ("BB_Conjugate_Post", pa2_post, pp2_post),
        ]:
            acc2[mn]["bias_pa2"].append(float((pa - true_pa2_ho).mean()))
            acc2[mn]["bias_pp2"].append(float((pp - true_pp2_ho).mean()))
            acc2[mn]["mae_pa2"].append(model_mae(true_pa2_ho, pa))
            acc2[mn]["mae_pp2"].append(model_mae(true_pp2_ho, pp))
            acc2[mn]["brier_pa2"].append(float(np.mean((pa - true_pa2_ho) ** 2)))
            acc2[mn]["brier_pp2"].append(float(np.mean((pp - true_pp2_ho) ** 2)))

    def summarize(d):
        return {m: {k: round(float(np.mean(v)), 5) for k, v in md.items()} for m, md in d.items()}

    return {
        "benchmark": name, "n_cells": int(N), "n_models": int(M), "n_tasks": int(T), "n_reps": int(n_reps),
        "target_full5_from_n2": summarize(acc5),
        "target_heldout3_from_n2": summarize(acc3),
        "target_heldout2_from_n2_vs_Chen": summarize(acc2),
    }


def run_internal_aa_null(df, mcol, tcol, name, n_reps=200, seed=2026):
    """
    Internal A/A Null Control on REAL agent trajectories:
    Split the SAME harness's 5 trials randomly into pseudo-harness A (2 trials) vs B (3 trials).
    True (p_A - p_B)^2 == 0 identically! Verify Eq. (2)'s unbiased excess flip rate == 0.00%.
    """
    g_cnt = df.groupby([mcol, tcol])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub = df.set_index([mcol, tcol]).loc[valid_keys].reset_index()
    Y5 = np.array(sub.groupby([mcol, tcol])["resolved"].apply(list).tolist(), dtype=float)
    N = len(Y5)
    rng = np.random.default_rng(seed)

    within_means, cross_means, net_means = [], [], []
    for _ in range(n_reps):
        # Vectorized random selection of 2 indices per row
        rand_mat = rng.random((N, 5))
        ord_idx = np.argsort(rand_mat, axis=1)
        rows = np.arange(N)[:, None]
        kA = Y5[rows, ord_idx[:, :2]].sum(axis=1)
        kB = Y5[rows, ord_idx[:, 2:]].sum(axis=1)
        pA, pB = kA / 2.0, kB / 3.0
        vA = 2.0 * kA * (2.0 - kA) / (2.0 * 1.0)
        vB = 2.0 * kB * (3.0 - kB) / (3.0 * 2.0)
        within = 0.5 * (vA + vB)
        cross = pA * (1.0 - pB) + (1.0 - pA) * pB
        net = cross - within
        within_means.append(100.0 * float(within.mean()))
        cross_means.append(100.0 * float(cross.mean()))
        net_means.append(100.0 * float(net.mean()))

    return {
        "corpus": name, "n_cells": int(N), "n_reps": int(n_reps),
        "raw_cross_split_flip_pct_mean": round(float(np.mean(cross_means)), 2),
        "within_noise_pct_mean": round(float(np.mean(within_means)), 2),
        "aa_null_excess_flip_pct_mean": round(float(np.mean(net_means)), 4),
        "aa_null_excess_flip_pct_sd": round(float(np.std(net_means, ddof=1)), 4),
        "aa_null_95_interval_pct": [round(float(np.percentile(net_means, 2.5)), 3), round(float(np.percentile(net_means, 97.5)), 3)],
    }


def run_cli_fault_injection(tb2_dedup, swe_py, swe_multi, seed=2026):
    """
    Controlled Fault-Injection Precision/Recall Benchmark for paper1_audit_protocol.py:
    40 controlled cases (10 clean + 10 injected for each of 4 fault classes):
      Fault 1: Physical duplicate trials injected (5%–20% rows duplicated) -> Gate 1 dedup detector
      Fault 2: Epoch-mean overwrite injected (replace binary 0/1 with cell mean) -> Gate 1 overwrite detector
      Fault 3: Disconnected bridge models (remove all cross-scaffold edges) -> Gate 2 rank-deficiency detector
      Fault 4: Overdispersed Beta-Binomial (rho=0.25) vs pure Binomial (rho=0.00) synthetic logs -> Gate 4 detector
    Plus real-world execution summary on TB2, SWE-Py, SWE-Multi!
    """
    rng = np.random.default_rng(seed)
    base_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()
    open4_df = tb2_dedup[(tb2_dedup["scaffold"].isin(["terminus-2", "mini-swe-agent", "openhands", "claude-code"])) & (tb2_dedup["has_trace"] == 1)].copy()

    def pr_stats(tp, fp, fn, tn):
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": round(prec, 4), "recall": round(rec, 4)}

    # Fault 1: Physical Duplicate Trials (10 clean subsamples vs 10 dup-injected)
    tp = fp = fn = tn = 0
    for i in range(10):
        # Clean subsample of 15 models
        ms = rng.choice(base_t2["model_norm"].unique(), size=15, replace=False)
        clean_df = base_t2[base_t2["model_norm"].isin(ms)].copy()
        _, g1_c = audit_cli.gate1_variance_preservation(clean_df, "model_norm", "task_name", "scaffold", "resolved", ["duration_seconds", "n_input_tokens", "n_output_tokens"])
        if g1_c["physical_duplicates_removed"] > 0: fp += 1
        else: tn += 1
        # Inject 5%–15% duplicate rows
        dup_n = int(len(clean_df) * rng.uniform(0.05, 0.15))
        inj_df = pd.concat([clean_df, clean_df.sample(n=dup_n, random_state=seed + i)], ignore_index=True)
        _, g1_i = audit_cli.gate1_variance_preservation(inj_df, "model_norm", "task_name", "scaffold", "resolved", ["duration_seconds", "n_input_tokens", "n_output_tokens"])
        if g1_i["physical_duplicates_removed"] == dup_n: tp += 1
        else: fn += 1
    f1_res = pr_stats(tp, fp, fn, tn)

    # Fault 2: Epoch-Mean Overwrite (10 clean vs 10 overwritten)
    tp = fp = fn = tn = 0
    for i in range(10):
        ms = rng.choice(base_t2["model_norm"].unique(), size=15, replace=False)
        clean_df = base_t2[base_t2["model_norm"].isin(ms)].copy()
        _, g1_c = audit_cli.gate1_variance_preservation(clean_df, "model_norm", "task_name", "scaffold", "resolved", ["duration_seconds", "n_input_tokens", "n_output_tokens"])
        if g1_c["epoch_mean_overwrite_warning"]: fp += 1
        else: tn += 1
        inj_df = clean_df.copy()
        inj_df["resolved"] = inj_df.groupby(["scaffold", "model_norm", "task_name"])["resolved"].transform("mean")
        _, g1_i = audit_cli.gate1_variance_preservation(inj_df, "model_norm", "task_name", "scaffold", "resolved", ["duration_seconds", "n_input_tokens", "n_output_tokens"])
        if g1_i["epoch_mean_overwrite_warning"]: tp += 1
        else: fn += 1
    f2_res = pr_stats(tp, fp, fn, tn)

    # Fault 3: Disconnected Scaffolds (10 connected subsamples vs 10 disconnected)
    tp = fp = fn = tn = 0
    for i in range(10):
        # Connected: keep all 4 scaffolds & >=2 bridge models
        ts_sub = rng.choice(open4_df["task_name"].unique(), size=30, replace=False)
        sub4 = open4_df[open4_df["task_name"].isin(ts_sub)].copy()
        g2_c = audit_cli.gate2_additive_identifiability(sub4, "model_norm", "task_name", "scaffold", "resolved")
        if not g2_c["full_rank_identifiable"]: fp += 1
        else: tn += 1
        # Disconnected: assign each model to ONLY 1 scaffold!
        m_sc = sub4.groupby("model_norm")["scaffold"].first().to_dict()
        inj_df = sub4[sub4.apply(lambda r: r["scaffold"] == m_sc[r["model_norm"]], axis=1)].copy()
        g2_i = audit_cli.gate2_additive_identifiability(inj_df, "model_norm", "task_name", "scaffold", "resolved")
        if not g2_i["full_rank_identifiable"]: tp += 1
        else: fn += 1
    f3_res = pr_stats(tp, fp, fn, tn)

    # Fault 4: Overdispersion Detection (10 pure Binomial rho=0 synthetic logs vs 10 Beta-Binomial rho=0.22 logs)
    tp = fp = fn = tn = 0
    M_s, T_s = 20, 60
    for i in range(10):
        th_s = rng.normal(0.0, 1.0, size=M_s)
        b_s = rng.normal(0.0, 1.2, size=T_s)
        for is_od, rho_true in [(False, 0.0), (True, 0.22)]:
            rows_s = []
            for mi_s in range(M_s):
                for ti_s in range(T_s):
                    p = float(expit(th_s[mi_s] - b_s[ti_s]))
                    if is_od:
                        conc = (1.0 - rho_true) / rho_true
                        p_cell = float(rng.beta(max(p * conc, 1e-4), max((1.0 - p) * conc, 1e-4)))
                    else:
                        p_cell = p
                    ys = rng.binomial(1, p_cell, size=5)
                    for y in ys:
                        rows_s.append((f"m{mi_s}", f"t{ti_s}", int(y)))
            sdf = pd.DataFrame(rows_s, columns=["m", "t", "r"])
            g4 = audit_cli.gate4_betabinomial_and_flakiness(sdf, "m", "t", "r", min_trials=5)
            det = bool(g4["overdispersion_detected"])
            if is_od:
                if det: tp += 1
                else: fn += 1
            else:
                if det: fp += 1
                else: tn += 1
    f4_res = pr_stats(tp, fp, fn, tn)

    # Real-world 3-corpus Gate 4 CLI sweep
    real_sweep = {}
    for cname, cdf, mc, tc in [
        ("TB2_terminus2", base_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        g4_r = audit_cli.gate4_betabinomial_and_flakiness(cdf, mc, tc, "resolved", min_trials=4)
        real_sweep[cname] = {
            "rho_hat_global": g4_r["rho_hat_global"],
            "delta_bic": g4_r["delta_bic_bb_vs_binom"],
            "overdispersion_detected": g4_r["overdispersion_detected"],
            "flakiest_task": g4_r["top5_flakiest_tasks_1_minus_icc"][0],
            "steadiest_task": g4_r["top5_steadiest_tasks_1_minus_icc"][0],
        }

    return {
        "synthetic_fault_injection_80_runs": {
            "Gate1_Duplicate_Trials": f1_res,
            "Gate1_Epoch_Mean_Overwrite": f2_res,
            "Gate2_Disconnected_Scaffolds": f3_res,
            "Gate4_Overdispersion_vs_Binomial": f4_res,
        },
        "real_3_corpus_cli_sweep": real_sweep,
    }


def main():
    print("[1/3] Loading deduplicated datasets...")
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()
    tb2_ms = tb2_dedup[tb2_dedup["scaffold"] == "mini-swe-agent"].copy()
    tb2_oh = tb2_dedup[tb2_dedup["scaffold"] == "openhands"].copy()

    print("\n[2/3] Running Low-n Extrapolation Showdown (n_obs = 2 of 5 -> 60% cost reduction)...")
    low_n = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_low_n_extrapolation(df_b, mc, tc, bname, n_reps=15)
        low_n[bname] = r
        print(f"  === {bname} (Full-5 from n=2) ===")
        for mn, mv in r["target_full5_from_n2"].items():
            print(f"    {mn:22s}: pa5_bias={mv['bias_pa5']*100:+5.2f}pp pp5_bias={mv['bias_pp5']*100:+5.2f}pp | LB_MAE(pa5={mv['mae_pa5']:.4f}, pp5={mv['mae_pp5']:.4f}) | Brier(pa5={mv['brier_pa5']:.4f}, pp5={mv['brier_pp5']:.4f})")
        print(f"  === {bname} (Strict Held-Out pass@2/pass^2 from n=2 vs Chen 2021) ===")
        for mn, mv in r["target_heldout2_from_n2_vs_Chen"].items():
            print(f"    {mn:24s}: pa2_bias={mv['bias_pa2']*100:+5.2f}pp pp2_bias={mv['bias_pp2']*100:+5.2f}pp | Brier(pa2={mv['brier_pa2']:.4f}, pp2={mv['brier_pp2']:.4f})")

    print("\n[3/3] Running Internal A/A Null Control (200 splits of 2 vs 3 inside SAME harness)...")
    aa_nulls = {}
    for cname, cdf, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("TB2_mini_swe_agent", tb2_ms, "model_norm", "task_name"),
        ("TB2_openhands", tb2_oh, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        ar = run_internal_aa_null(cdf, mc, tc, cname, n_reps=200)
        aa_nulls[cname] = ar
        print(f"  [A/A Null {cname:18s}] raw_cross_flip={ar['raw_cross_split_flip_pct_mean']:5.2f}% | within={ar['within_noise_pct_mean']:5.2f}% | EXCESS={ar['aa_null_excess_flip_pct_mean']:+.4f}% (SD={ar['aa_null_excess_flip_pct_sd']:.3f}%, 95%={ar['aa_null_95_interval_pct']})")

    print("\n[Bonus] Running Controlled Fault-Injection Validation of paper1_audit_protocol.py (80 cases)...")
    cli_val = run_cli_fault_injection(tb2_dedup, swe_py, swe_multi)
    for gk, gv in cli_val["synthetic_fault_injection_80_runs"].items():
        print(f"  [CLI {gk:32s}] Precision={gv['precision']:.3f}, Recall={gv['recall']:.3f} (TP={gv['TP']} FP={gv['FP']} FN={gv['FN']} TN={gv['TN']})")

    out = {
        "Validation1_LowN_Extrapolation_n2_to_k5_and_HeldOut": low_n,
        "Validation2_Internal_AA_Null_Control": aa_nulls,
        "Validation3_CLI_Fault_Injection_and_Real_Sweep": cli_val,
    }
    out_p = os.path.join(OUT_DIR, "m20_v4_validation_trilogy.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved ->", out_p)


if __name__ == "__main__":
    main()
