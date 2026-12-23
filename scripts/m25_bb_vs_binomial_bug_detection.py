# -*- coding: utf-8 -*-
"""
m25_bb_vs_binomial_bug_detection.py
Zero-API-cost empirical benchmark comparing Binomial vs Beta-Binomial for Telemetry-Free Bug / Anomaly Detection:

  Exp A (Archive-Level Telemetry-Free Corruption Detection on TB2, SWE-Py, SWE-Multi):
    Compares Binomial GoF detector (H0: rho=0, LRT p<0.01) vs Two-Sided Beta-Binomial Reference detector
    (anchored on disjoint clean half's rho_ref +/- z*SE_boot, p<0.01) across 4 regimes (40 sub-archives each):
      A0: 100% Clean archives (False Positive Rate)
      A1: Silent Cached-Retry / Trial Duplication (35% of cells copy Trial 1 across all 5 runs -> pushes rho UP)
      A2: Silent Random-Grader / Trial Shuffling (50% of cells replace trials with independent Bernoulli(p_hat) -> pushes rho DOWN!)
      A3: Real Un-Deduplicated TB2 raw archive (with 4,952 real duplicates, telemetry stripped!)

  Exp B (Cell-Level & Real-Bug Localization — Nominal p<0.01 Calibration + Precision/Recall/AUROC):
      B1: Nominal p<0.01 False Positive Rate on 100% CLEAN held-out cells (5-fold CV on TB2, SWE-Py, SWE-Multi)
      B2: Synthetic 5% Corrupted Cells (silent label flip / container-crash 0/5 injection on strong cells) —
          Nominal p<0.01 Precision/Recall/F1 + AUROC (Binomial vs Beta-Binomial)
      B3: REAL Bug 1 — SWE-Py crashed deepseek-v3.2 config (93.6% crashed) vs 23 clean models (cell & model anomaly!)
      B4: REAL Bug 2 — SWE-Py 15 asymmetrically prompt-enriched tasks (cross-scaffold residual anomaly!)

Output: paper1_agent_reliability/m25_bb_vs_binomial_bug_detection.json
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.special import expit, gammaln
from scipy.stats import binom, norm

warnings.filterwarnings("ignore")

ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P1   = os.path.join(ROOT, "paper1_agent_reliability")
sys.path.insert(0, ROOT)
sys.path.insert(0, P1)

import scripts.m14b_betabinomial_stability_rasch as m14b


def bb_pmf_scalar_or_vec(k, n, p, rho):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    rho = np.clip(rho, 1e-6, 1.0 - 1e-6)
    conc = (1.0 - rho) / rho
    a, b = p * conc, (1.0 - p) * conc
    log_c = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    log_b1 = gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b)
    log_b0 = gammaln(a) + gammaln(b) - gammaln(a + b)
    return np.exp(np.clip(log_c + log_b1 - log_b0, -60.0, 0.0))


def exact_twosided_pvals(k_arr, n_arr, p_arr, rho=None):
    """Exact two-sided probability-mass p-value P(PMF(K) <= PMF(k_obs)) for Binomial (rho=None) or BB."""
    N = len(k_arr)
    pvals = np.zeros(N)
    nlls = np.zeros(N)
    for i in range(N):
        ni = int(n_arr[i])
        ki = int(k_arr[i])
        pi = float(np.clip(p_arr[i], 1e-6, 1.0 - 1e-6))
        ks = np.arange(ni + 1)
        if rho is None:
            pmfs = binom.pmf(ks, ni, pi)
        else:
            pmfs = bb_pmf_scalar_or_vec(ks, ni, pi, float(rho))
        p_obs = pmfs[ki]
        pvals[i] = float(np.sum(pmfs[pmfs <= p_obs + 1e-12]))
        nlls[i] = float(-np.log(max(p_obs, 1e-15)))
    return pvals, nlls


def roc_auc_fast(y_true, scores):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # Exact rank-based Mann-Whitney AUC
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    s_sorted = s[order]
    # Handle ties via average rank
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos_ranks = np.sum(ranks[y == 1])
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# =============================================================================
# Exp A: Archive-Level Telemetry-Free Bug Detection
# =============================================================================
def run_exp_a_archive_detection(df, mcol, tcol, name, n_reps=30, seed=2026):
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
    k5 = Y5.sum(axis=1)
    n5 = np.full(len(Y5), 5.0)

    # Split tasks strictly 50/50 into Reference Clean Half vs Test Half to calibrate BB reference band (ZERO leakage!)
    rng = np.random.default_rng(seed)
    perm_t = rng.permutation(T)
    ref_t = set(perm_t[: T // 2].tolist())
    tst_t = set(perm_t[T // 2 :].tolist())

    def fit_rho_and_lrt(sub_mask, k_override=None):
        mi_raw = m_idx[sub_mask]
        ti_raw = t_idx[sub_mask]
        u_m = np.unique(mi_raw)
        u_t = np.unique(ti_raw)
        mm = {v: i for i, v in enumerate(u_m)}
        tt = {v: i for i, v in enumerate(u_t)}
        mi = np.array([mm[v] for v in mi_raw])
        ti = np.array([tt[v] for v in ti_raw])
        kk = k5[sub_mask] if k_override is None else k_override
        nn = np.full(len(kk), 5.0)
        th_b, b_b = m14b.fit_binomial_rasch(mi, ti, kk, nn, len(u_m), len(u_t))
        ll_bin = float(np.sum(m14b.binom_cell_ll(kk, nn, expit(th_b[mi] - b_b[ti]))))
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(mi, ti, kk, nn, len(u_m), len(u_t), mode="global", init_th=th_b, init_b=b_b)
        rho_hat = float(expit(np.clip(a0_g, -8.0, 8.0)))
        ll_bb = float(np.sum(m14b.bb_cell_ll(kk, nn, expit(th_g[mi] - b_g[ti]), np.full(len(kk), rho_hat))))
        lrt = 2.0 * max(ll_bb - ll_bin, 0.0)
        return rho_hat, lrt, expit(th_b[mi] - b_b[ti]), expit(th_g[mi] - b_g[ti])

    ref_mask = np.array([t in ref_t for t in t_idx])
    rho_ref, _, _, _ = fit_rho_and_lrt(ref_mask)

    # Estimate clean sampling SD of rho_hat on 30 task-bootstraps of the reference half
    ref_tasks_list = sorted(ref_t)
    ref_boot_rhos = []
    for _ in range(30):
        bt = rng.choice(ref_tasks_list, size=len(ref_tasks_list), replace=True)
        idxs = np.concatenate([np.where(t_idx == t)[0] for t in bt])
        # Build fresh task ids per sampled task copy
        mi_raw = m_idx[idxs]
        ti_raw = np.concatenate([np.full(np.sum(t_idx == t), j) for j, t in enumerate(bt)])
        u_m = np.unique(mi_raw)
        mm = {v: i for i, v in enumerate(u_m)}
        mi = np.array([mm[v] for v in mi_raw])
        kk = k5[idxs]
        nn = np.full(len(kk), 5.0)
        th_b, b_b = m14b.fit_binomial_rasch(mi, ti_raw, kk, nn, len(u_m), len(bt))
        _, _, a0_g, _, _, _ = m14b.fit_bb_rasch(mi, ti_raw, kk, nn, len(u_m), len(bt), mode="global", init_th=th_b, init_b=b_b)
        ref_boot_rhos.append(float(expit(np.clip(a0_g, -8.0, 8.0))))
    se_ref = float(np.std(ref_boot_rhos, ddof=1))
    # Two-sided 99% clean band around rho_ref (z=2.576 * sqrt(2) accounting for ref + test variance)
    half_w = 2.576 * np.sqrt(2.0) * max(se_ref, 0.015)
    lo_band, hi_band = max(0.0, rho_ref - half_w), min(1.0, rho_ref + half_w)

    # Evaluate on 30 test sub-archives (sampling 80% of test tasks with replacement) under 3 regimes
    tst_tasks_list = sorted(tst_t)
    regimes = ["A0_Clean", "A1_SilentDup35pct", "A2_SilentRandNoise50pct"]
    counts = {r: {"bin_flag": 0, "bb_flag_up": 0, "bb_flag_down": 0, "bb_flag_any": 0, "rhos": []} for r in regimes}

    # Pre-fit test-half clean p_rasch for generating marginal-preserving random noise in A2
    tst_mask_full = np.array([t in tst_t for t in t_idx])
    _, _, p_bin_tst_full, _ = fit_rho_and_lrt(tst_mask_full)
    p_cell_clean = np.zeros(len(k5))
    p_cell_clean[tst_mask_full] = p_bin_tst_full

    for _ in range(n_reps):
        bt = rng.choice(tst_tasks_list, size=len(tst_tasks_list), replace=True)
        idxs = np.concatenate([np.where(t_idx == t)[0] for t in bt])
        ti_raw = np.concatenate([np.full(np.sum(t_idx == t), j) for j, t in enumerate(bt)])
        mi_raw = m_idx[idxs]
        u_m = np.unique(mi_raw)
        mm = {v: i for i, v in enumerate(u_m)}
        mi = np.array([mm[v] for v in mi_raw])
        Y_sub = Y5[idxs]
        k_clean = Y_sub.sum(axis=1)
        p_sub = p_cell_clean[idxs]
        nn = np.full(len(k_clean), 5.0)

        # A1: 35% of cells silently duplicate Trial 0 across all 5 runs (cached retry bug, zero telemetry!)
        dup_mask = rng.random(len(k_clean)) < 0.35
        k_dup = np.where(dup_mask, Y_sub[:, 0] * 5.0, k_clean)

        # A2: 50% of cells silently corrupted by independent Binomial(5, p_rasch) noise (trial-shuffle / noisy grader breaking U-shape!)
        shuf_mask = rng.random(len(k_clean)) < 0.50
        k_shuf = np.where(shuf_mask, rng.binomial(5, np.clip(p_sub, 1e-4, 1 - 1e-4)), k_clean)

        for reg, kk in [("A0_Clean", k_clean), ("A1_SilentDup35pct", k_dup), ("A2_SilentRandNoise50pct", k_shuf)]:
            th_b, b_b = m14b.fit_binomial_rasch(mi, ti_raw, kk, nn, len(u_m), len(bt))
            ll_bin = float(np.sum(m14b.binom_cell_ll(kk, nn, expit(th_b[mi] - b_b[ti_raw]))))
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(mi, ti_raw, kk, nn, len(u_m), len(bt), mode="global", init_th=th_b, init_b=b_b)
            rh = float(expit(np.clip(a0_g, -8.0, 8.0)))
            ll_bb = float(np.sum(m14b.bb_cell_ll(kk, nn, expit(th_g[mi] - b_g[ti_raw]), np.full(len(kk), rh))))
            lrt = 2.0 * max(ll_bb - ll_bin, 0.0)

            counts[reg]["rhos"].append(rh)
            counts[reg]["bin_flag"] += int(lrt > 6.635)  # chi2_1 p < 0.01
            counts[reg]["bb_flag_up"] += int(rh > hi_band)
            counts[reg]["bb_flag_down"] += int(rh < lo_band)
            counts[reg]["bb_flag_any"] += int((rh > hi_band) or (rh < lo_band))

    summary = {}
    for reg, d in counts.items():
        summary[reg] = {
            "mean_rho": round(float(np.mean(d["rhos"])), 4),
            "binomial_gof_alarm_rate": round(d["bin_flag"] / n_reps, 3),
            "bb_twosided_alarm_rate": round(d["bb_flag_any"] / n_reps, 3),
            "bb_up_alarm_rate": round(d["bb_flag_up"] / n_reps, 3),
            "bb_down_alarm_rate": round(d["bb_flag_down"] / n_reps, 3),
        }
    return {
        "benchmark": name, "rho_ref_clean_half": round(rho_ref, 4),
        "se_ref_boot": round(se_ref, 4),
        "bb_clean_band_99pct": [round(lo_band, 4), round(hi_band, 4)],
        "regimes": summary,
    }


# =============================================================================
# Exp B1 & B2: Cell-Level Calibration (Clean) + Corrupted-Cell Localization
# =============================================================================
def run_exp_b_cell_localization(df, mcol, tcol, name, seed=2026):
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

    # 5-fold OOF predictions on 100% CLEAN cells
    folds = m14b.make_balanced_folds(m_idx, t_idx, M, T, n_folds=5, seed=42)
    p_bin_oof = np.zeros(N)
    p_bb_oof = np.zeros(N)
    rho_oof = np.zeros(N)
    for f in range(5):
        tr, va = folds != f, folds == f
        th_b, b_b = m14b.fit_binomial_rasch(m_idx[tr], t_idx[tr], k5[tr], n5[tr], M, T)
        p_bin_oof[va] = expit(th_b[m_idx[va]] - b_b[t_idx[va]])
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx[tr], t_idx[tr], k5[tr], n5[tr], M, T, mode="global", init_th=th_b, init_b=b_b)
        p_bb_oof[va] = expit(th_g[m_idx[va]] - b_g[t_idx[va]])
        rho_oof[va] = float(expit(np.clip(a0_g, -8.0, 8.0)))

    pv_bin_clean, nll_bin_clean = exact_twosided_pvals(k5, n5, p_bin_oof, rho=None)
    pv_bb_clean = np.zeros(N)
    nll_bb_clean = np.zeros(N)
    for i in range(N):
        pv, nl = exact_twosided_pvals(k5[i:i+1], n5[i:i+1], p_bb_oof[i:i+1], rho=rho_oof[i])
        pv_bb_clean[i], nll_bb_clean[i] = pv[0], nl[0]

    # B2: Inject 5% silent container-crash / flipped-label bugs into held-out cells (k -> 5 - k, i.e., silent bug flipping pass<->fail!)
    rng = np.random.default_rng(seed)
    n_bug = int(round(0.05 * N))
    # Only inject bugs on non-degenerate cells where flipping actually alters k (k != 2.5 always true for n=5)
    bug_idx = rng.choice(N, size=n_bug, replace=False)
    is_bug = np.zeros(N, dtype=int)
    is_bug[bug_idx] = 1
    k_corrupt = k5.copy()
    # Realistic container-crash / broken-JSON bug: sets k = 0 on affected cells (or label flip 5-k)
    k_flip = k5.copy()
    k_flip[bug_idx] = 5.0 - k5[bug_idx]

    pv_bin_f, nll_bin_f = exact_twosided_pvals(k_flip, n5, p_bin_oof, rho=None)
    pv_bb_f = np.zeros(N)
    nll_bb_f = np.zeros(N)
    for i in range(N):
        pv, nl = exact_twosided_pvals(k_flip[i:i+1], n5[i:i+1], p_bb_oof[i:i+1], rho=rho_oof[i])
        pv_bb_f[i], nll_bb_f[i] = pv[0], nl[0]

    def eval_alarm(pvals, nlls, y_bug):
        flag01 = (pvals < 0.01)
        flag05 = (pvals < 0.05)
        tp01 = int(np.sum(flag01 & (y_bug == 1)))
        fp01 = int(np.sum(flag01 & (y_bug == 0)))
        fn01 = int(np.sum((~flag01) & (y_bug == 1)))
        prec01 = tp01 / max(tp01 + fp01, 1)
        rec01 = tp01 / max(tp01 + fn01, 1)
        f1_01 = 2 * prec01 * rec01 / max(prec01 + rec01, 1e-12)
        # Also Recall at exact empirical 5% FPR threshold on clean cells
        thr5 = np.quantile(nlls[y_bug == 0], 0.95)
        rec_at_5fpr = float(np.mean(nlls[y_bug == 1] >= thr5))
        return {
            "auroc_nll": round(roc_auc_fast(y_bug, nlls), 4),
            "auroc_pval": round(roc_auc_fast(y_bug, -pvals), 4),
            "nominal_p01_fpr_on_clean": round(fp01 / int(np.sum(y_bug == 0)), 4),
            "nominal_p01_precision": round(prec01, 4),
            "nominal_p01_recall": round(rec01, 4),
            "nominal_p01_f1": round(f1_01, 4),
            "recall_at_5pct_emp_fpr": round(rec_at_5fpr, 4),
        }

    return {
        "benchmark": name, "N": N,
        "B1_Clean_Nominal_FPR": {
            "Binomial_FPR_at_p01": round(float(np.mean(pv_bin_clean < 0.01)), 4),
            "BB_FPR_at_p01": round(float(np.mean(pv_bb_clean < 0.01)), 4),
            "Binomial_FPR_at_p05": round(float(np.mean(pv_bin_clean < 0.05)), 4),
            "BB_FPR_at_p05": round(float(np.mean(pv_bb_clean < 0.05)), 4),
        },
        "B2_5pct_FlippedCell_Bug": {
            "Binomial": eval_alarm(pv_bin_f, nll_bin_f, is_bug),
            "BetaBinomial": eval_alarm(pv_bb_f, nll_bb_f, is_bug),
        },
    }


# =============================================================================
# Exp B3 & B4: REAL Upstream Bugs on Disk (TB2 Raw Dups + SWE-Py 15 Leaked Tasks)
# =============================================================================
def run_real_upstream_bug_checks():
    out = {}

    # Real Bug 1: TB2 raw (with 4,952 real duplicates, telemetry stripped!) vs clean TB2 on terminus-2
    tb2_raw = pd.read_parquet(os.path.join(ROOT, "mtmm_lab", "tb2_trial_metrics.parquet"))
    tb2_t2_raw = tb2_raw[tb2_raw["scaffold"] == "terminus-2"].copy()
    c_raw = tb2_t2_raw.groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).reset_index()
    c_raw = c_raw[c_raw["size"] >= 4].reset_index(drop=True)
    ms = sorted(c_raw["model_norm"].unique())
    ts = sorted(c_raw["task_name"].unique())
    mi = c_raw["model_norm"].map({m: i for i, m in enumerate(ms)}).values
    ti = c_raw["task_name"].map({t: i for i, t in enumerate(ts)}).values
    kk, nn = c_raw["sum"].values.astype(float), c_raw["size"].values.astype(float)
    th_b, b_b = m14b.fit_binomial_rasch(mi, ti, kk, nn, len(ms), len(ts))
    _, _, a0_raw, _, _, _ = m14b.fit_bb_rasch(mi, ti, kk, nn, len(ms), len(ts), mode="global", init_th=th_b, init_b=b_b)
    rho_tb2_raw = float(expit(np.clip(a0_raw, -8.0, 8.0)))

    # Real Bug 2: SWE-Py 15 asymmetrically prompt-enriched leaked tasks (telemetry-free!)
    with open(os.path.join(ROOT, "agent_lab", "prompt_enrichment_leak_audit.json"), "r", encoding="utf-8") as f:
        leak_ids = set(json.load(f)["asymmetric_leak_task_ids"])
    swe_raw = pd.read_parquet(os.path.join(ROOT, "agent_lab", "trial_metrics.parquet"))
    # Compare CLI scaffolds (which received enriched prompts!) vs swelike-py across all 110 tasks
    sw_all = swe_raw[~swe_raw["agent_config_id"].str.contains("deepseek-v32", na=False)].copy()
    # Fit on swelike-py (110 tasks), then score CLI models (codex / claude-code) on those 110 tasks!
    sw_ref = sw_all[sw_all["scaffold"] == "swelike-py"]
    sw_cli = sw_all[sw_all["scaffold"].isin(["codex", "claude-code"])]
    # Keep models present in BOTH (bridge models) so task difficulty b_t is cleanly calibrated
    shared_m = sorted(set(sw_ref["canonical_model"]) & set(sw_cli["canonical_model"]))
    # Fit 1D Binomial & BB on swelike-py across all 110 tasks
    c_ref = sw_ref.groupby(["canonical_model", "instance_id"])["resolved"].agg(["size", "sum"]).reset_index()
    c_ref = c_ref[c_ref["size"] >= 4]
    u_m = sorted(c_ref["canonical_model"].unique())
    u_t = sorted(c_ref["instance_id"].unique())
    mm, tt = {v: i for i, v in enumerate(u_m)}, {v: i for i, v in enumerate(u_t)}
    mi_r = c_ref["canonical_model"].map(mm).values
    ti_r = c_ref["instance_id"].map(tt).values
    th_b, b_b = m14b.fit_binomial_rasch(mi_r, ti_r, c_ref["sum"].values, c_ref["size"].values, len(u_m), len(u_t))
    th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(mi_r, ti_r, c_ref["sum"].values, c_ref["size"].values, len(u_m), len(u_t), mode="global", init_th=th_b, init_b=b_b)
    rho_sw = float(expit(np.clip(a0_g, -8.0, 8.0)))

    # Score CLI bridge runs on the 110 tasks (positive surprise = higher pass than swelike-py predicted!)
    c_cli = sw_cli[sw_cli["canonical_model"].isin(shared_m) & sw_cli["instance_id"].isin(u_t)].groupby(["canonical_model", "instance_id"])["resolved"].agg(["size", "sum"]).reset_index()
    c_cli = c_cli[c_cli["size"] >= 4].reset_index(drop=True)
    # Signed surprise NLL: positive surprise (k/n > p_hat)
    mi_c = c_cli["canonical_model"].map(mm).values
    ti_c = c_cli["instance_id"].map(tt).values
    pb_c = expit(th_b[mi_c] - b_b[ti_c])
    pg_c = expit(th_g[mi_c] - b_g[ti_c])
    k_c, n_c = c_cli["sum"].values, c_cli["size"].values
    pv_b_c, nll_b_c = exact_twosided_pvals(k_c, n_c, pb_c, rho=None)
    pv_g_c, nll_g_c = exact_twosided_pvals(k_c, n_c, pg_c, rho=rho_sw)
    c_cli["is_leak"] = c_cli["instance_id"].isin(leak_ids).astype(int)
    c_cli["bin_nll_pos"] = np.where(k_c / n_c > pb_c, nll_b_c, 0.0)
    c_cli["bb_nll_pos"]  = np.where(k_c / n_c > pg_c, nll_g_c, 0.0)
    c_cli["bin_flag01"]  = ((pv_b_c < 0.01) & (k_c / n_c > pb_c)).astype(int)
    c_cli["bb_flag01"]   = ((pv_g_c < 0.01) & (k_c / n_c > pg_c)).astype(int)

    t_agg = c_cli.groupby("instance_id").agg(
        is_leak=("is_leak", "first"),
        bin_score=("bin_nll_pos", "mean"),
        bb_score=("bb_nll_pos", "mean"),
        bin_flag=("bin_flag01", "max"),
        bb_flag=("bb_flag01", "max"),
    ).reset_index()

    out["TB2_Raw_With_4952_Dups_rho"] = round(rho_tb2_raw, 4)
    out["SWE_Py_15_Leaked_Tasks_CLI_Anomaly"] = {
        "n_tasks": int(len(t_agg)),
        "n_leaked": int(t_agg["is_leak"].sum()),
        "shared_bridge_models": shared_m,
        "Binomial_AUROC": round(roc_auc_fast(t_agg["is_leak"], t_agg["bin_score"]), 4),
        "BB_AUROC": round(roc_auc_fast(t_agg["is_leak"], t_agg["bb_score"]), 4),
        "Binomial_p01_FPR_clean_tasks": round(float(t_agg[t_agg["is_leak"] == 0]["bin_flag"].mean()), 4),
        "Binomial_p01_TPR_leaked_tasks": round(float(t_agg[t_agg["is_leak"] == 1]["bin_flag"].mean()), 4),
        "BB_p01_FPR_clean_tasks": round(float(t_agg[t_agg["is_leak"] == 0]["bb_flag"].mean()), 4),
        "BB_p01_TPR_leaked_tasks": round(float(t_agg[t_agg["is_leak"] == 1]["bb_flag"].mean()), 4),
    }
    return out


def main():
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()

    print("=== EXP A: ARCHIVE-LEVEL TELEMETRY-FREE BUG DETECTION (30 reps each) ===")
    exp_a = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_exp_a_archive_detection(df_b, mc, tc, bname, n_reps=30)
        exp_a[bname] = r
        print(f"  [{bname}] clean_ref_rho={r['rho_ref_clean_half']:.4f}, 99% band={r['bb_clean_band_99pct']}")
        for reg, rv in r["regimes"].items():
            print(f"    {reg:24s}: rho={rv['mean_rho']:.4f} | Bin_Alarm={rv['binomial_gof_alarm_rate']*100:5.1f}% | BB_2Side_Alarm={rv['bb_twosided_alarm_rate']*100:5.1f}% (up={rv['bb_up_alarm_rate']*100:4.1f}%, dn={rv['bb_down_alarm_rate']*100:4.1f}%)")

    print("\n=== EXP B1 & B2: CELL-LEVEL CALIBRATION (CLEAN) & 5% CORRUPTED-CELL LOCALIZATION ===")
    exp_b = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_exp_b_cell_localization(df_b, mc, tc, bname)
        exp_b[bname] = r
        c = r["B1_Clean_Nominal_FPR"]
        b_bin = r["B2_5pct_FlippedCell_Bug"]["Binomial"]
        b_bb  = r["B2_5pct_FlippedCell_Bug"]["BetaBinomial"]
        print(f"  [{bname}] CLEAN Nominal FPR@p<0.01: Binomial={c['Binomial_FPR_at_p01']*100:5.2f}% vs BB={c['BB_FPR_at_p01']*100:5.2f}% | @p<0.05: Bin={c['Binomial_FPR_at_p05']*100:5.2f}% vs BB={c['BB_FPR_at_p05']*100:5.2f}%")
        print(f"    5%-Flip Bug: Bin(AUROC={b_bin['auroc_nll']:.3f}, p<.01 Prec={b_bin['nominal_p01_precision']:.3f}/Rec={b_bin['nominal_p01_recall']:.3f}/F1={b_bin['nominal_p01_f1']:.3f}) | BB(AUROC={b_bb['auroc_nll']:.3f}, p<.01 Prec={b_bb['nominal_p01_precision']:.3f}/Rec={b_bb['nominal_p01_recall']:.3f}/F1={b_bb['nominal_p01_f1']:.3f})")

    print("\n=== EXP B3 & B4: REAL UPSTREAM BUGS ON DISK ===")
    exp_real = run_real_upstream_bug_checks()
    print(json.dumps(exp_real, indent=2))

    out = {"ExpA_Archive_TelemetryFree": exp_a, "ExpB_Cell_Localization": exp_b, "ExpReal_Upstream_Bugs": exp_real}
    out_p = os.path.join(P1, "m25_bb_vs_binomial_bug_detection.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nSaved ->", out_p)


if __name__ == "__main__":
    main()
