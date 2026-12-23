# -*- coding: utf-8 -*-
"""
m29_reviewer_lock_v2.py
Zero-API-cost Phase 1 verification analyses for the surgical Paper 1 TMLR revision:

  (A) Headline Contrast Uncertainty (SWE-rebench Python, cleaned exact-n=5 95-task slice):
      - Exact pass@1, pass@5, pass^5, spread (pass@5 - pass^5), and all-or-nothing (0/5 or 5/5)
        for gpt-5.6-sol, glm-5.2, minimax-m3 (and auxiliary Table 12 models) with 10,000x
        task-cluster bootstrap 95% CIs.
      - Exact paired task-level contrasts (gpt-5.6-sol vs glm-5.2, gpt-5.6-sol vs minimax-m3,
        glm-5.2 vs minimax-m3) with 10,000x paired task-level bootstrap 95% CIs, paired
        sign-flip permutation p-values, exact McNemar p-values (with discordant counts n10/n01),
        paired Wilcoxon signed-rank p-values, paired t-tests, and bootstrap decision-reversal
        probability P(Delta pass^5 > 0 and Delta pass@5 < 0).

  (B) TB2 4,952 Deduplicated Rows Forensics & Deduplication Key Sensitivity:
      - Complete audit of all 14 raw upstream columns of yoonholee/terminalbench-trajectories
        (52,104 raw rows across traj_0000.parquet & traj_0001.parquet).
      - Exact 1-to-1 set-equality verification between Harbor `trial_name` duplicates and the
        paper's physical-telemetry key (scaffold, model_norm, task_name, resolved, duration,
        input_tokens, output_tokens): 0 FP, 0 FN across all 52,104 rows; root-cause schema
        fingerprint (UUID+timestamps vs blank-UUID+Flight `$NN` placeholder double-ingestion);
        coincidental collision audit among all 47,152 unique trials; cell multiplicity table.
      - Sensitivity analysis across dedup definitions on TB2 terminus-2:
          (1) Raw_Undedup_All_ge4 (N=2,838 cells incl. 623 doubled cells)
          (2) Strict_FullRow_All14Cols (drops 0 rows due to legacy-vs-UUID schema mismatch)
          (3) TrialName_Dedup (all n>=4 N=2,838; exact n=5 N=2,660)
          (4) Paper_PhysTelemetry_Dedup (exact 1-to-1 match to TrialName_Dedup; plus no-resolved check)
          (5) Conservative_Raw_Exact5_Only (zero dedup, drops all n_raw != 5 cells -> N=2,133)
          (6) Dedup_Cap5_AllGe5 (deduped n>=5 cells with 94 clean n=6 cells capped to first 5 -> N=2,754)
        reporting global rho MLE, 5-fold CV Binomial vs BB bias/TVD/LL, and n=2->5 BB MAE/Brier.

  (C) Beta Mixture Baselines (K=2 and K=3 Beta-Binomial Mixtures, addressing Tironi, Maia Polo
      & Mesquita 2026 arXiv:2611.00474) & Logit-Normal IRT vs Single Beta-Binomial IRT:
      - Part C1: Strict 5-fold zero-trial held-out cell CV (exact m14b folds, seed=42) on
        TB2 terminus-2 (N=2,660), SWE-Py (N=2,181), SWE-Multi (N=1,554).
      - Part C2: Exact n=2->5 Full-5 recovery & strictly disjoint held-out k=3 / k=2
        (exact m20/m22 15 random 2-vs-3 splits, seed=2026) across all 3 benchmarks, including
        held-out k=3 predictive LL & histogram TVD, parameter counts, and wall-clock runtimes.
      - Part C3: Real SWE-Py headline contrast recovery (gpt-5.6-sol vs glm-5.2 vs minimax-m3,
        30 splits of n=2->5 matching m27) comparing Beta mixtures against single BB IRT.

Output: paper1_agent_reliability/m29_reviewer_lock_v2.json (UTF-8 without BOM)
"""
import glob
import hashlib
import json
import math
import os
import sys
import time
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import check_grad, minimize
from scipy.special import digamma, expit, gammaln, logsumexp
from scipy.stats import binomtest, ttest_rel, wilcoxon

warnings.filterwarnings("ignore")

P1 = Path(__file__).resolve().parent.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

import scripts.m14b_betabinomial_stability_rasch as m14b


# =============================================================================
# Shared Utilities
# =============================================================================
def beta_ratio(a, b, da, db):
    return np.exp(
        gammaln(a + da) + gammaln(b + db) - gammaln(a + b + da + db)
        - (gammaln(a) + gammaln(b) - gammaln(a + b))
    )


def bb_pass_probs(a, b, k_target):
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


def bb_pmf_ab(n_val, a, b):
    """Exact Beta-Binomial PMF matrix (N, n_val+1) for arbitrary positive arrays a, b."""
    a = np.clip(np.asarray(a, dtype=float), 1e-6, 1e6)
    b = np.clip(np.asarray(b, dtype=float), 1e-6, 1e6)
    ks = np.arange(n_val + 1, dtype=float)[None, :]
    log_c = gammaln(n_val + 1.0) - gammaln(ks + 1.0) - gammaln(n_val - ks + 1.0)
    lpmf = (
        log_c
        + gammaln(ks + a[:, None])
        + gammaln(n_val - ks + b[:, None])
        - gammaln(n_val + a[:, None] + b[:, None])
        - gammaln(a[:, None])
        - gammaln(b[:, None])
        + gammaln(a[:, None] + b[:, None])
    )
    return np.exp(lpmf), lpmf


def bb_logpmf_vec(k, n, a, b):
    a = np.clip(a, 1e-6, 1e6)
    b = np.clip(b, 1e-6, 1e6)
    log_c = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    return (
        log_c
        + gammaln(k + a)
        + gammaln(n - k + b)
        - gammaln(n + a + b)
        - gammaln(a)
        - gammaln(b)
        + gammaln(a + b)
    )


def brier_score(y, p):
    return float(np.mean((y - p) ** 2))


def binary_logloss(y, p):
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def ece_10bin(y, p):
    return float(m14b.expected_calibration_error(y, p, n_bins=10))


def model_mae(y_true, y_pred, m_idx, M):
    return float(np.mean([abs(float(y_pred[m_idx == m].mean() - y_true[m_idx == m].mean())) for m in range(M)]))


def extract_exact5_matrix(df, mcol, tcol):
    """Exact same grouping order as m20/m22 for 100% identical splits."""
    g_cnt = df.groupby([mcol, tcol])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub = df.set_index([mcol, tcol]).loc[valid_keys].reset_index()
    models = sorted(sub[mcol].unique())
    tasks = sorted(sub[tcol].unique())
    m_map = {m: i for i, m in enumerate(models)}
    t_map = {t: i for i, t in enumerate(tasks)}
    grouped = sub.groupby([mcol, tcol])["resolved"].apply(list).reset_index()
    m_idx = grouped[mcol].map(m_map).values
    t_idx = grouped[tcol].map(t_map).values
    Y5 = np.array(grouped["resolved"].tolist(), dtype=float)
    return models, tasks, m_idx, t_idx, Y5


# =============================================================================
# PART (A): Headline Contrast Uncertainty on SWE-rebench Python
# =============================================================================
def run_part_a_headline_uncertainty(swe_py, n_boot=10000, n_perm=10000, seed=20261216):
    rng = np.random.default_rng(seed)
    headline_models = ["gpt-5.6-sol", "glm-5.2", "minimax-m3", "gpt-5.5", "claude-opus-5", "deepseek-v4-pro"]

    # Build task-level exact-5 vectors per model
    per_model = {}
    task_sets = {}
    for m in headline_models:
        sub = swe_py[swe_py["canonical_model"] == m]
        g = sub.groupby("instance_id")["resolved"].agg(["size", "sum"]).sort_index()
        g5 = g[g["size"] == 5]
        task_sets[m] = set(g5.index.tolist())
        k = g5["sum"].values.astype(float)
        p1 = k / 5.0
        pa5 = (k >= 1).astype(float)
        pp5 = (k == 5).astype(float)
        spread = pa5 - pp5
        aon = ((k == 0) | (k == 5)).astype(float)
        per_model[m] = {
            "df": g5,
            "n_rows_full": int(len(sub)),
            "n_tasks_full": int(len(g)),
            "n_tasks_eq5": int(len(g5)),
            "p1": p1,
            "pa5": pa5,
            "pp5": pp5,
            "spread": spread,
            "all_or_nothing": aon,
        }

    # Single-model 10,000x task bootstrap 95% CIs
    single_summary = {}
    for m in headline_models:
        d = per_model[m]
        T = d["n_tasks_eq5"]
        b_idx = rng.integers(0, T, size=(n_boot, T))
        entry = {
            "n_rows_full": d["n_rows_full"],
            "n_tasks_full": d["n_tasks_full"],
            "n_tasks_eq5": T,
            "k_counts_0_to_5": [int(x) for x in np.bincount(d["df"]["sum"].astype(int).values, minlength=6)],
        }
        for key in ["p1", "pa5", "pp5", "spread", "all_or_nothing"]:
            arr = d[key]
            pt = float(arr.mean()) * 100.0
            b_means = arr[b_idx].mean(axis=1) * 100.0
            ci = np.percentile(b_means, [2.5, 97.5])
            entry[key] = {
                "point_pct": round(pt, 2),
                "boot_se_pp": round(float(b_means.std(ddof=1)), 2),
                "boot_ci95_pct": [round(float(ci[0]), 2), round(float(ci[1]), 2)],
            }
        single_summary[m] = entry

    # Paired contrasts on exact common task set
    pairs = [
        ("gpt-5.6-sol", "glm-5.2"),
        ("gpt-5.6-sol", "minimax-m3"),
        ("glm-5.2", "minimax-m3"),
    ]
    contrasts = {}
    for mA, mB in pairs:
        common = sorted(task_sets[mA] & task_sets[mB])
        T_c = len(common)
        gA = per_model[mA]["df"].loc[common]
        gB = per_model[mB]["df"].loc[common]
        kA = gA["sum"].values.astype(float)
        kB = gB["sum"].values.astype(float)

        vecs = {
            "pass1": (kA / 5.0, kB / 5.0, False),
            "pass5": ((kA >= 1).astype(float), (kB >= 1).astype(float), True),
            "pass_pow5": ((kA == 5).astype(float), (kB == 5).astype(float), True),
            "spread_pa5_minus_pp5": ((kA >= 1).astype(float) - (kA == 5).astype(float),
                                     (kB >= 1).astype(float) - (kB == 5).astype(float), False),
            "all_or_nothing_0_or_5": (((kA == 0) | (kA == 5)).astype(float),
                                      ((kB == 0) | (kB == 5)).astype(float), True),
        }

        b_idx = rng.integers(0, T_c, size=(n_boot, T_c))
        # Paired sign-flip matrix for exact permutation test
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, T_c))

        c_entry = {
            "model_A": mA,
            "model_B": mB,
            "n_common_tasks": T_c,
            "full_equals_common": bool(T_c == per_model[mA]["n_tasks_full"] == per_model[mB]["n_tasks_full"]),
            "metrics": {},
        }

        boot_diffs = {}
        for mname, (vA, vB, is_binary) in vecs.items():
            diff = vA - vB
            pt_diff = float(diff.mean()) * 100.0
            b_d = diff[b_idx].mean(axis=1) * 100.0
            boot_diffs[mname] = b_d
            ci = np.percentile(b_d, [2.5, 97.5])

            # Paired permutation test (two-sided, +1 continuity correction)
            perm_means = (signs * diff[None, :]).mean(axis=1) * 100.0
            p_perm = float((np.sum(np.abs(perm_means) >= abs(pt_diff) - 1e-12) + 1) / (n_perm + 1))

            # Paired t-test
            t_res = ttest_rel(vA, vB)

            # Paired Wilcoxon signed-rank test (handle zero differences gracefully)
            nz = diff[np.abs(diff) > 1e-12]
            if len(nz) > 0:
                w_res = wilcoxon(nz, alternative="two-sided")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
            else:
                w_stat, w_p = 0.0, 1.0

            m_dict = {
                "mean_A_pct": round(float(vA.mean()) * 100.0, 2),
                "mean_B_pct": round(float(vB.mean()) * 100.0, 2),
                "diff_A_minus_B_pp": round(pt_diff, 2),
                "boot_se_pp": round(float(b_d.std(ddof=1)), 2),
                "boot_ci95_pp": [round(float(ci[0]), 2), round(float(ci[1]), 2)],
                "boot_prob_gt0": round(float(np.mean(b_d > 0.0)), 4),
                "boot_prob_lt0": round(float(np.mean(b_d < 0.0)), 4),
                "paired_perm_p_2sided": float(f"{p_perm:.4e}"),
                "paired_t_stat": round(float(t_res.statistic), 3),
                "paired_t_p_2sided": float(f"{float(t_res.pvalue):.4e}"),
                "wilcoxon_stat": round(w_stat, 2),
                "wilcoxon_p_2sided": float(f"{w_p:.4e}"),
                "n_nonzero_task_diffs": int(len(nz)),
            }
            if is_binary:
                n10 = int(np.sum((vA == 1.0) & (vB == 0.0)))
                n01 = int(np.sum((vA == 0.0) & (vB == 1.0)))
                n11 = int(np.sum((vA == 1.0) & (vB == 1.0)))
                n00 = int(np.sum((vA == 0.0) & (vB == 0.0)))
                mcn_p = float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue) if (n10 + n01) > 0 else 1.0
                m_dict["mcnemar_table"] = {"both_1": n11, "A1_B0": n10, "A0_B1": n01, "both_0": n00}
                m_dict["mcnemar_exact_p_2sided"] = float(f"{mcn_p:.4e}")
            c_entry["metrics"][mname] = m_dict

        # Joint bootstrap decision-reversal probability: A wins pass^5 AND B wins pass@5
        p_rev = float(np.mean((boot_diffs["pass_pow5"] > 0.0) & (boot_diffs["pass5"] < 0.0)))
        c_entry["joint_boot_prob_decision_reversal"] = round(p_rev, 4)
        contrasts[f"{mA}_vs_{mB}"] = c_entry

    return {
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": seed,
        "single_models": single_summary,
        "paired_contrasts": contrasts,
    }


# =============================================================================
# PART (B): TB2 4,952 Deduplicated Rows Forensics & Sensitivity Analysis
# =============================================================================
def _clean_model_tb2(m):
    s = str(m).strip().lower()
    if "@" in s:
        s = s.split("@")[0]
    if "/" in s:
        s = s.split("/")[-1]
    return s


def _eval_tb2_variant(df_t2, variant_name, seed=2026):
    """
    Evaluate a TB2 terminus-2 variant on:
      - Full-sample global rho MLE (all n>=4 cells, and exact-5 cells where applicable)
      - 5-fold CV (exact balanced folds): Binomial vs BB_Global (LL, TVD, pass@5/pass^5 bias)
      - n=2 -> 5 recovery (15 splits): Plug-in, Binomial IRT, IRT BB_Post (MAE, bias, Brier)
    """
    # Cell counts
    g_agg = df_t2.groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).reset_index()
    g_agg.columns = ["model", "task", "n", "k"]
    n_dist = {str(int(k)): int(v) for k, v in g_agg["n"].value_counts().sort_index().items()}

    # --- 1) All n>=4 cells: exact global rho MLE & 5-fold CV ---
    c4 = g_agg[g_agg["n"] >= 4].reset_index(drop=True)
    models4 = sorted(c4["model"].unique())
    tasks4 = sorted(c4["task"].unique())
    M4, T4, N4 = len(models4), len(tasks4), len(c4)
    mi4 = c4["model"].map({m: i for i, m in enumerate(models4)}).values
    ti4 = c4["task"].map({t: i for i, t in enumerate(tasks4)}).values
    k4 = c4["k"].values.astype(float)
    n4 = c4["n"].values.astype(float)

    th_b4, b_b4 = m14b.fit_binomial_rasch(mi4, ti4, k4, n4, M4, T4)
    th_g4, b_g4, a0_4, _, _, _ = m14b.fit_bb_rasch(mi4, ti4, k4, n4, M4, T4, mode="global", init_th=th_b4, init_b=b_b4)
    rho_ge4 = float(expit(np.clip(a0_4, -8.0, 8.0)))

    # 5-fold CV on all n>=5 cells (using combinatorial unbiased pass@5 / pass^5 when n>=5!)
    c5p = g_agg[g_agg["n"] >= 5].reset_index(drop=True)
    models5 = sorted(c5p["model"].unique())
    tasks5 = sorted(c5p["task"].unique())
    M5, T5, N5 = len(models5), len(tasks5), len(c5p)
    mi5 = c5p["model"].map({m: i for i, m in enumerate(models5)}).values
    ti5 = c5p["task"].map({t: i for i, t in enumerate(tasks5)}).values
    k5 = c5p["k"].values.astype(float)
    n5 = c5p["n"].values.astype(float)

    th_b5, b_b5 = m14b.fit_binomial_rasch(mi5, ti5, k5, n5, M5, T5)
    _, _, a0_5, _, _, _ = m14b.fit_bb_rasch(mi5, ti5, k5, n5, M5, T5, mode="global", init_th=th_b5, init_b=b_b5)
    rho_ge5 = float(expit(np.clip(a0_5, -8.0, 8.0)))

    obs_pa5 = np.array([
        1.0 - (comb(int(ni - ki), 5) / comb(int(ni), 5) if int(ni - ki) >= 5 else 0.0)
        for ni, ki in zip(n5, k5)
    ])
    obs_pp5 = np.array([
        (comb(int(ki), 5) / comb(int(ni), 5)) if int(ki) >= 5 else 0.0
        for ni, ki in zip(n5, k5)
    ])

    folds = m14b.make_balanced_folds(mi5, ti5, M5, T5, n_folds=5, seed=42)
    bin_pa5 = np.zeros(N5)
    bin_pp5 = np.zeros(N5)
    bb_pa5 = np.zeros(N5)
    bb_pp5 = np.zeros(N5)
    bin_ll = np.zeros(N5)
    bb_ll = np.zeros(N5)
    fold_rhos = []

    for f in range(5):
        tr, te = folds != f, folds == f
        th_b, b_b = m14b.fit_binomial_rasch(mi5[tr], ti5[tr], k5[tr], n5[tr], M5, T5)
        p_te_b = expit(th_b[mi5[te]] - b_b[ti5[te]])
        bin_ll[te] = m14b.binom_cell_ll(k5[te], n5[te], p_te_b)
        pmf_b, _ = m14b.binom_pmf_matrix(5, p_te_b)
        bin_pa5[te] = 1.0 - pmf_b[:, 0]
        bin_pp5[te] = pmf_b[:, 5]

        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(mi5[tr], ti5[tr], k5[tr], n5[tr], M5, T5, mode="global", init_th=th_b, init_b=b_b)
        p_te_g = expit(th_g[mi5[te]] - b_g[ti5[te]])
        rho_f = float(expit(np.clip(a0_g, -8.0, 8.0)))
        fold_rhos.append(rho_f)
        bb_ll[te] = m14b.bb_cell_ll(k5[te], n5[te], p_te_g, np.full(te.sum(), rho_f))
        pmf_g, _ = m14b.bb_pmf_matrix(5, p_te_g, np.full(te.sum(), rho_f))
        bb_pa5[te] = 1.0 - pmf_g[:, 0]
        bb_pp5[te] = pmf_g[:, 5]

    # --- 2) n=2 -> 5 recovery (15 splits, drawing 2 trials without replacement per n>=5 cell) ---
    # Target: combinatorial unbiased 5-trial pass@5 / pass^5 (reduces identically to 1[k5>=1] & 1[k5==5] when n==5)
    grouped_lists = df_t2.groupby(["model_norm", "task_name"])["resolved"].apply(list).reset_index()
    grouped_lists["n"] = grouped_lists["resolved"].apply(len)
    g5_rows = grouped_lists[grouped_lists["n"] >= 5].reset_index(drop=True)
    m_map5 = {m: i for i, m in enumerate(models5)}
    t_map5 = {t: i for i, t in enumerate(tasks5)}
    mi_g = g5_rows["model_norm"].map(m_map5).values
    ti_g = g5_rows["task_name"].map(t_map5).values
    trial_lists = [np.asarray(lst, dtype=float) for lst in g5_rows["resolved"].tolist()]
    n_g = np.array([len(a) for a in trial_lists], dtype=int)
    k_g = np.array([int(a.sum()) for a in trial_lists], dtype=int)

    # Target = exact 5-trial outcome of a 5-trial subsample (first 5 of random permutation: 2 observed + 3 remaining)
    rng = np.random.default_rng(seed)
    n_reps = 15
    acc = {m: {"mae_pa5_pp": [], "mae_pp5_pp": [], "bias_pa5_pp": [], "bias_pp5_pp": [], "brier_pa5": [], "brier_pp5": []}
           for m in ["PlugIn", "Binomial_IRT", "IRT_BB_Post"]}
    for _ in range(n_reps):
        k2 = np.zeros(len(trial_lists), dtype=float)
        k5_sub = np.zeros(len(trial_lists), dtype=float)
        for i, arr in enumerate(trial_lists):
            perm = rng.permutation(len(arr))
            k2[i] = arr[perm[:2]].sum()
            k5_sub[i] = arr[perm[:5]].sum()
        obs_pa5_sp = (k5_sub >= 1.0).astype(float)
        obs_pp5_sp = (k5_sub == 5.0).astype(float)
        n2 = np.full(len(trial_lists), 2.0)

        p_emp = k2 / 2.0
        pa_pl, pp_pl = 1.0 - (1.0 - p_emp) ** 5, p_emp ** 5

        th_b, b_b = m14b.fit_binomial_rasch(mi_g, ti_g, k2, n2, M5, T5)
        p_bn = expit(th_b[mi_g] - b_b[ti_g])
        pa_bn, pp_bn = 1.0 - (1.0 - p_bn) ** 5, p_bn ** 5

        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(mi_g, ti_g, k2, n2, M5, T5, mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[mi_g] - b_g[ti_g])
        rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho_2) / rho_2
        pa3_r, pp3_r = bb_pass_probs(p_bb * conc + k2, (1.0 - p_bb) * conc + (2.0 - k2), 3)
        pa_bb = np.where(k2 >= 1.0, 1.0, pa3_r)
        pp_bb = np.where(k2 == 2.0, pp3_r, 0.0)

        for mn, pa, pp in [("PlugIn", pa_pl, pp_pl), ("Binomial_IRT", pa_bn, pp_bn), ("IRT_BB_Post", pa_bb, pp_bb)]:
            acc[mn]["mae_pa5_pp"].append(model_mae(obs_pa5_sp, pa, mi_g, M5) * 100.0)
            acc[mn]["mae_pp5_pp"].append(model_mae(obs_pp5_sp, pp, mi_g, M5) * 100.0)
            acc[mn]["bias_pa5_pp"].append(float(np.mean(pa - obs_pa5_sp)) * 100.0)
            acc[mn]["bias_pp5_pp"].append(float(np.mean(pp - obs_pp5_sp)) * 100.0)
            acc[mn]["brier_pa5"].append(brier_score(obs_pa5_sp, pa))
            acc[mn]["brier_pp5"].append(brier_score(obs_pp5_sp, pp))

    return {
        "variant": variant_name,
        "n_rows_t2": int(len(df_t2)),
        "n_models": int(M5),
        "n_tasks": int(T5),
        "n_cells_ge4": int(N4),
        "n_cells_ge5": int(N5),
        "cell_n_dist": n_dist,
        "rho_mle_ge4": round(rho_ge4, 4),
        "rho_mle_ge5": round(rho_ge5, 4),
        "cv5_ge5": {
            "mean_fold_rho": round(float(np.mean(fold_rhos)), 4),
            "binom_oof_ll": round(float(bin_ll.sum()), 2),
            "bb_oof_ll": round(float(bb_ll.sum()), 2),
            "delta_oof_ll": round(float((bb_ll - bin_ll).sum()), 2),
            "binom_bias_pa5_pp": round(float(np.mean(bin_pa5 - obs_pa5)) * 100.0, 2),
            "binom_bias_pp5_pp": round(float(np.mean(bin_pp5 - obs_pp5)) * 100.0, 2),
            "bb_bias_pa5_pp": round(float(np.mean(bb_pa5 - obs_pa5)) * 100.0, 2),
            "bb_bias_pp5_pp": round(float(np.mean(bb_pp5 - obs_pp5)) * 100.0, 2),
        },
        "n2_to_5_15splits": {
            mn: {k: round(float(np.mean(v)), 4 if "brier" in k else 2) for k, v in d.items()}
            for mn, d in acc.items()
        },
    }


def run_part_b_tb2_forensics():
    tb2_dir = ROOT / "agent_lab" / "raw_rebench" / "terminalbench2"
    pqs = sorted(tb2_dir.glob("traj_*.parquet"))
    dfs = []
    raw_schema = {}
    for p in pqs:
        tbl = pq.read_table(p)
        if not raw_schema:
            raw_schema = {f.name: str(f.type) for f in tbl.schema}
        cols_no_steps = [c for c in tbl.schema.names if c != "steps"]
        df_p = tbl.select(cols_no_steps).to_pandas()
        st_col = tbl.column("steps").to_pylist()
        st_lens = []
        has_flight_ref = []
        st_sha = []
        for s in st_col:
            s_str = "" if s is None else str(s)
            st_sha.append(hashlib.sha256(s_str.encode("utf-8")).hexdigest())
            if not s_str or s_str == "null" or s_str == "[]":
                st_lens.append(0)
                has_flight_ref.append(False)
            else:
                try:
                    parsed = json.loads(s_str)
                    st_lens.append(len(parsed))
                    has_flight_ref.append(
                        any(
                            isinstance(st, dict)
                            and isinstance(st.get("msg"), str)
                            and len(st["msg"]) >= 2
                            and st["msg"].startswith("$")
                            and st["msg"][1:].isdigit()
                            for st in parsed
                        )
                    )
                except Exception:
                    st_lens.append(-1)
                    has_flight_ref.append(False)
        df_p["n_steps_json"] = st_lens
        df_p["has_flight_placeholder"] = has_flight_ref
        df_p["steps_sha256"] = st_sha
        dfs.append(df_p)

    raw = pd.concat(dfs, ignore_index=True)
    raw["model_norm"] = raw["model"].apply(_clean_model_tb2)
    raw["resolved"] = (raw["reward"] >= 0.5).astype(int)
    raw["scaffold"] = raw["agent"]
    raw["has_trial_id"] = raw["trial_id"].fillna("").astype(str).str.len() > 0
    raw["has_timestamps"] = (raw["started_at"].fillna("").astype(str).str.len() > 0) & (
        raw["ended_at"].fillna("").astype(str).str.len() > 0
    )

    phys_cols = ["scaffold", "model_norm", "task_name", "resolved", "duration_seconds", "input_tokens", "output_tokens"]
    phys_no_res = ["scaffold", "model_norm", "task_name", "duration_seconds", "input_tokens", "output_tokens"]
    all_raw_cols = [c for c in raw_schema.keys() if c != "steps"] + ["steps_sha256"]

    dup_phys_all = raw.duplicated(subset=phys_cols, keep=False)
    dup_phys_nores_all = raw.duplicated(subset=phys_no_res, keep=False)
    dup_tname_all = raw.duplicated(subset=["trial_name"], keep=False)
    dup_fullrow_drop = raw.duplicated(subset=all_raw_cols, keep="first")

    # Exact 4,952 pair audit
    dups = raw[dup_tname_all].copy()
    g_dup = dups.groupby("trial_name").agg(
        cnt=("task_name", "size"),
        n_has_tid=("has_trial_id", "sum"),
        n_has_ts=("has_timestamps", "sum"),
        n_has_flight=("has_flight_placeholder", "sum"),
        n_agent=("agent", "nunique"),
        n_model_raw=("model", "nunique"),
        n_task=("task_name", "nunique"),
        n_reward=("reward", "nunique"),
        n_dur=("duration_seconds", lambda s: s.nunique(dropna=False)),
        n_in=("input_tokens", lambda s: s.nunique(dropna=False)),
        n_out=("output_tokens", lambda s: s.nunique(dropna=False)),
        n_cost=("cost_cents", lambda s: s.nunique(dropna=False)),
        n_steps=("n_steps_json", "nunique"),
    )

    # Check random suffix length of trial_name among duplicates
    suffix_lens = dups.drop_duplicates("trial_name")["trial_name"].apply(
        lambda s: len(str(s).split("__")[-1]) if "__" in str(s) else -1
    )

    # Coincidental collision check among the 47,152 unique trial_name rows
    uniq = raw.drop_duplicates(subset=["trial_name"], keep="first").copy()
    uniq_collisions = {}
    for label, cols, dropna_cols in [
        ("cell_plus_dur_in_out_resolved (paper key)", phys_cols, []),
        ("cell_plus_dur_in_out (no resolved)", phys_no_res, []),
        ("cell_plus_dur_only", ["scaffold", "model_norm", "task_name", "duration_seconds"], ["duration_seconds"]),
        ("cell_plus_in_out_tokens_only (non-null)", ["scaffold", "model_norm", "task_name", "input_tokens", "output_tokens"], ["input_tokens", "output_tokens"]),
        ("cell_plus_dur_cost_only", ["scaffold", "model_norm", "task_name", "duration_seconds", "cost_cents"], ["duration_seconds", "cost_cents"]),
    ]:
        sub_u = uniq.dropna(subset=dropna_cols) if dropna_cols else uniq
        n_col = int(sub_u.duplicated(subset=cols, keep="first").sum())
        uniq_collisions[label] = {"collisions": n_col, "eligible_unique_rows": int(len(sub_u)), "rate_pct": round(100.0 * n_col / max(len(sub_u), 1), 5)}

    # Breakdown of duplicates by scaffold and (n_raw -> n_clean) cell multiplicity
    dup_by_scaffold = {str(k): int(v) for k, v in dups.drop_duplicates("trial_name")["scaffold"].value_counts().items()}
    dup_by_model_t2 = {
        str(k): int(v)
        for k, v in dups[dups["scaffold"] == "terminus-2"].drop_duplicates("trial_name")["model_norm"].value_counts().items()
    }
    raw["is_dup_first"] = raw.duplicated(subset=["trial_name"], keep="first")
    cell_mult_by_sc = {}
    for sc in ["terminus-2", "mini-swe-agent", "openhands"]:
        sub_sc = raw[raw["scaffold"] == sc]
        ci = sub_sc.groupby(["model_norm", "task_name"]).agg(n_raw=("resolved", "size"), n_dup=("is_dup_first", "sum"))
        ci["n_clean"] = ci["n_raw"] - ci["n_dup"]
        aff = ci[ci["n_dup"] > 0]
        cell_mult_by_sc[sc] = {
            "affected_cells": int(len(aff)),
            "raw_n_eq5_with_dup": int(((ci["n_raw"] == 5) & (ci["n_dup"] > 0)).sum()),
            "transitions_nraw_to_nclean": {
                f"{int(nr)}->{int(nc)}": int(cnt)
                for (nr, nc), cnt in aff.value_counts(["n_raw", "n_clean"]).sort_index().items()
            },
        }

    # --- Sensitivity Analysis on terminus-2 ---
    # Prefer keeping the UUID-bearing copy when deduplicating by trial_name (same outcomes as keep='first')
    raw_sorted_uuid = raw.sort_values("has_trial_id", ascending=False)
    t2_raw = raw[raw["scaffold"] == "terminus-2"].copy()
    t2_fullrow = raw.drop_duplicates(subset=all_raw_cols, keep="first")
    t2_fullrow = t2_fullrow[t2_fullrow["scaffold"] == "terminus-2"].copy()
    t2_tname = raw_sorted_uuid.drop_duplicates(subset=["trial_name"], keep="first")
    t2_tname = t2_tname[t2_tname["scaffold"] == "terminus-2"].copy()
    t2_phys = raw.drop_duplicates(subset=phys_cols, keep="first")
    t2_phys = t2_phys[t2_phys["scaffold"] == "terminus-2"].copy()

    # Exact-5 variants:
    # (a) Paper's exact-5 after phys dedup (N=2,660)
    c_p = t2_phys.groupby(["model_norm", "task_name"]).size()
    t2_phys_eq5 = t2_phys.set_index(["model_norm", "task_name"]).loc[c_p[c_p == 5].index].reset_index()

    # (b) Conservative raw exact-5 only (ZERO dedup, drop all cells with n_raw != 5 -> N=2,133)
    c_r = t2_raw.groupby(["model_norm", "task_name"]).size()
    t2_raw_eq5 = t2_raw.set_index(["model_norm", "task_name"]).loc[c_r[c_r == 5].index].reset_index()

    # (c) Deduped n>=5 capped to first 5 trials per cell (includes 94 clean n=6 cells -> N=2,754)
    t2_cap5 = (
        t2_tname.groupby(["model_norm", "task_name"], group_keys=False)
        .apply(lambda g: g.iloc[:5] if len(g) >= 5 else g.iloc[0:0])
        .reset_index(drop=True)
    )

    # Verify exact cell-count identity between TrialName dedup and Paper PhysTelemetry dedup
    chk_t = t2_tname.groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).sort_index()
    chk_p = t2_phys.groupby(["model_norm", "task_name"])["resolved"].agg(["size", "sum"]).sort_index()
    exact_tname_vs_phys_equal = bool(chk_t.equals(chk_p))

    sensitivity = {
        "1_Raw_Undedup_AllGe5": _eval_tb2_variant(t2_raw, "Raw_Undedup_AllGe5"),
        "2_Strict_FullRow_All14Cols": {
            "rows_dropped_total": int(dup_fullrow_drop.sum()),
            "note": "Identical to 1_Raw_Undedup_AllGe5 because all 4,952 duplicate pairs differ on trial_id/started_at/ended_at/steps ($NN Flight placeholders).",
        },
        "3_TrialName_Dedup_AllGe5": _eval_tb2_variant(t2_tname, "TrialName_Dedup_AllGe5"),
        "4_Paper_PhysTelemetry_Dedup_Exact5": _eval_tb2_variant(t2_phys_eq5, "Paper_PhysTelemetry_Dedup_Exact5"),
        "5_Conservative_Raw_Exact5_Only_NoDedup": _eval_tb2_variant(t2_raw_eq5, "Conservative_Raw_Exact5_Only_NoDedup"),
        "6_Dedup_Cap5_AllGe5_Incl94_n6": _eval_tb2_variant(t2_cap5, "Dedup_Cap5_AllGe5_Incl94_n6"),
    }

    forensics = {
        "raw_total_rows": int(len(raw)),
        "raw_columns_schema": raw_schema,
        "id_and_timestamp_columns_present": ["trial_name", "trial_id", "started_at", "ended_at"],
        "rows_with_nonempty_trial_id": int(raw["has_trial_id"].sum()),
        "rows_with_empty_trial_id": int((~raw["has_trial_id"]).sum()),
        "exact_full_row_all14cols_duplicates": int(dup_fullrow_drop.sum()),
        "trial_name_duplicates_dropped": int(raw.duplicated(subset=["trial_name"], keep="first").sum()),
        "paper_phys_key_duplicates_dropped": int(raw.duplicated(subset=phys_cols, keep="first").sum()),
        "phys_key_without_resolved_duplicates_dropped": int(raw.duplicated(subset=phys_no_res, keep="first").sum()),
        "exact_row_set_equality_phys_vs_trial_name": bool((dup_phys_all == dup_tname_all).all()),
        "exact_row_set_equality_phys_nores_vs_trial_name": bool((dup_phys_nores_all == dup_tname_all).all()),
        "fp_phys_vs_trial_name": int((dup_phys_all & ~dup_tname_all).sum()),
        "fn_phys_vs_trial_name": int((dup_tname_all & ~dup_phys_all).sum()),
        "exact_t2_cell_matrix_equal_trial_name_vs_phys": exact_tname_vs_phys_equal,
        "duplicate_pair_audit_4952": {
            "n_groups": int(len(g_dup)),
            "group_size_dist": {str(int(k)): int(v) for k, v in g_dup["cnt"].value_counts().items()},
            "trial_name_suffix_len_dist": {str(int(k)): int(v) for k, v in suffix_lens.value_counts().items()},
            "base62_7char_collision_prob_per_pair": float(f"{62.0 ** (-7):.3e}"),
            "pairs_one_uuid_one_blank": int(((g_dup["cnt"] == 2) & (g_dup["n_has_tid"] == 1)).sum()),
            "pairs_one_ts_one_blank": int(((g_dup["cnt"] == 2) & (g_dup["n_has_ts"] == 1)).sum()),
            "pairs_one_flight_placeholder_copy": int(((g_dup["cnt"] == 2) & (g_dup["n_has_flight"] == 1)).sum()),
            "pairs_identical_agent_model_task": int(((g_dup["n_agent"] == 1) & (g_dup["n_model_raw"] == 1) & (g_dup["n_task"] == 1)).sum()),
            "pairs_identical_reward": int((g_dup["n_reward"] == 1).sum()),
            "pairs_identical_duration_double": int((g_dup["n_dur"] == 1).sum()),
            "pairs_identical_input_tokens": int((g_dup["n_in"] == 1).sum()),
            "pairs_identical_output_tokens": int((g_dup["n_out"] == 1).sum()),
            "pairs_identical_cost_cents": int((g_dup["n_cost"] == 1).sum()),
            "pairs_identical_step_count": int((g_dup["n_steps"] == 1).sum()),
        },
        "coincidental_collisions_among_47152_unique_trials": uniq_collisions,
        "duplicates_by_scaffold": dup_by_scaffold,
        "terminus2_duplicates_by_model": dup_by_model_t2,
        "cell_multiplicity_transitions": cell_mult_by_sc,
    }

    return {"forensics": forensics, "sensitivity_terminus2": sensitivity}


# =============================================================================
# PART (C): Logit-Normal IRT & Beta-Binomial Mixtures (K=2, K=3) vs Single BB IRT
# =============================================================================
# Precompute 31-node Gauss-Hermite quadrature for standard normal Z ~ N(0, 1)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(31)
GH_Z = _GH_X * np.sqrt(2.0)                  # (Q,)
GH_LOG_PI = np.log(_GH_W / np.sqrt(np.pi))   # (Q,)


def fit_logit_normal_irt(m_idx, t_idx, k, n, M, T, lam_tb=1e-2, init_th=None, init_b=None):
    """Joint MLE of Logit-Normal 1D Rasch: logit(P_{m,t}) ~ N(theta_m - b_t, sigma^2)."""
    if init_th is None or init_b is None:
        init_th, init_b = m14b.fit_binomial_rasch(m_idx, t_idx, k, n, M, T, lam=lam_tb)
    x0 = np.concatenate([init_th, init_b, [0.0]])
    log_c = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    k_col = k[:, None]
    n_col = n[:, None]

    def obj(x):
        th = x[:M]
        bt = x[M : M + T]
        lsig = float(np.clip(x[M + T], -5.0, 2.5))
        sig = math.exp(lsig)
        eta = np.clip(th[m_idx] - bt[t_idx], -14.0, 14.0)
        z_mat = eta[:, None] + sig * GH_Z[None, :]  # (N, Q)
        # log(p^k (1-p)^(n-k)) = k*z - n*log(1+exp(z))
        log_terms = GH_LOG_PI[None, :] + k_col * z_mat - n_col * np.logaddexp(0.0, z_mat)
        lse = logsumexp(log_terms, axis=1)
        ll = float(np.sum(log_c + lse))
        r = np.exp(log_terms - lse[:, None])  # (N, Q)
        p_q = expit(z_mat)
        diff = k_col - n_col * p_q  # (N, Q)
        d_eta = np.sum(r * diff, axis=1)
        d_lsig = float(sig * np.sum(r * diff * GH_Z[None, :]))
        if x[M + T] <= -5.0 or x[M + T] >= 2.5:
            d_lsig = 0.0

        pen = 0.5 * lam_tb * (np.sum(th ** 2) + np.sum(bt ** 2)) + 0.5 * 1e-4 * (x[M + T] ** 2)
        g_th = np.bincount(m_idx, weights=-d_eta, minlength=M) + lam_tb * th
        g_bt = np.bincount(t_idx, weights=d_eta, minlength=T) + lam_tb * bt
        g_ls = np.array([-d_lsig + 1e-4 * x[M + T]])
        return -ll + pen, np.concatenate([g_th, g_bt, g_ls])

    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-11})
    th, bt, lsig = res.x[:M], res.x[M : M + T], float(np.clip(res.x[M + T], -5.0, 2.5))
    shift = float(th.mean())
    return th - shift, bt - shift, math.exp(lsig)


def logit_normal_pmf(eta, sig, n_val, k_obs=None, n_obs=None):
    """Exact Gauss-Hermite predictive PMF (N, n_val+1) for prior (k_obs=None) or posterior given (k_obs, n_obs)."""
    z_mat = np.clip(eta, -14.0, 14.0)[:, None] + sig * GH_Z[None, :]  # (N, Q)
    if k_obs is None:
        log_w = np.broadcast_to(GH_LOG_PI[None, :], z_mat.shape)
    else:
        lt = GH_LOG_PI[None, :] + k_obs[:, None] * z_mat - n_obs[:, None] * np.logaddexp(0.0, z_mat)
        log_w = lt - logsumexp(lt, axis=1, keepdims=True)
    ks = np.arange(n_val + 1, dtype=float)
    log_c = gammaln(n_val + 1.0) - gammaln(ks + 1.0) - gammaln(n_val - ks + 1.0)
    # log_pmf[i, j] = log_c[j] + logsumexp_q(log_w[i,q] + j*z[i,q] - n_val*logaddexp(0, z[i,q]))
    l1p = np.logaddexp(0.0, z_mat)
    lpmf = np.zeros((len(eta), n_val + 1), dtype=float)
    for j in range(n_val + 1):
        lpmf[:, j] = log_c[j] + logsumexp(log_w + float(j) * z_mat - float(n_val) * l1p, axis=1)
    return np.exp(lpmf), lpmf


# --- Tironi-style Per-Model Marginal K-Component Beta-Binomial Mixture ---
def fit_marginal_beta_mixture(k_vec, n_vec, K=2, lam_ab=1e-4):
    """
    Fit a K-component marginal Beta-Binomial mixture on a single model's cells:
      P ~ sum_{c=1}^K w_c Beta(a_c, b_c)
    Uses sufficient-count compression over unique (k, n) pairs and multi-start L-BFGS-B
    with exact analytical gradients (matches Tironi, Maia Polo & Mesquita 2026 arXiv:2611.00474).
    """
    # Compress to unique (k, n) pairs with multiplicity counts
    df_u = pd.DataFrame({"k": k_vec, "n": n_vec}).value_counts().reset_index(name="cnt")
    ku = df_u["k"].values.astype(float)
    nu = df_u["n"].values.astype(float)
    cu = df_u["cnt"].values.astype(float)
    log_c = gammaln(nu + 1.0) - gammaln(ku + 1.0) - gammaln(nu - ku + 1.0)
    U = len(ku)

    if K == 1:
        def obj1(x):
            la, lb = float(x[0]), float(x[1])
            a, b = math.exp(la), math.exp(lb)
            ll_u = log_c + gammaln(ku + a) + gammaln(nu - ku + b) - gammaln(nu + a + b) - gammaln(a) - gammaln(b) + gammaln(a + b)
            ga = (digamma(ku + a) - digamma(nu + a + b) - digamma(a) + digamma(a + b)) * a
            gb = (digamma(nu - ku + b) - digamma(nu + a + b) - digamma(b) + digamma(a + b)) * b
            pen = lam_ab * (la ** 2 + lb ** 2)
            return -float(np.sum(cu * ll_u)) + pen, np.array([-float(np.sum(cu * ga)) + 2.0 * lam_ab * la,
                                                              -float(np.sum(cu * gb)) + 2.0 * lam_ab * lb])

        p0 = float(np.clip(k_vec.sum() / max(n_vec.sum(), 1.0), 0.05, 0.95))
        res = minimize(obj1, [math.log(p0), math.log(1.0 - p0)], jac=True, method="L-BFGS-B", bounds=[(-4.5, 4.5), (-4.5, 4.5)])
        return np.array([1.0]), np.array([math.exp(res.x[0])]), np.array([math.exp(res.x[1])])

    # K >= 2: params = [u_1..u_{K-1} (with u_0=0), la_0..la_{K-1}, lb_0..lb_{K-1}]
    def objK(x):
        u = np.concatenate([[0.0], x[: K - 1]])
        log_w = u - logsumexp(u)
        w = np.exp(log_w)
        la = x[K - 1 : 2 * K - 1]
        lb = x[2 * K - 1 : 3 * K - 1]
        a = np.exp(la)
        b = np.exp(lb)

        # (U, K)
        ll_uk = (
            log_c[:, None]
            + gammaln(ku[:, None] + a[None, :])
            + gammaln((nu - ku)[:, None] + b[None, :])
            - gammaln(nu[:, None] + a[None, :] + b[None, :])
            - gammaln(a[None, :])
            - gammaln(b[None, :])
            + gammaln(a[None, :] + b[None, :])
        )
        lt = log_w[None, :] + ll_uk
        lse = logsumexp(lt, axis=1)
        ll = float(np.sum(cu * lse))
        r = np.exp(lt - lse[:, None])  # (U, K)
        rc = r * cu[:, None]

        # Exact analytical gradients
        g_u_full = np.sum(rc, axis=0) - float(np.sum(cu)) * w
        ga = (digamma(ku[:, None] + a[None, :]) - digamma(nu[:, None] + a[None, :] + b[None, :]) - digamma(a[None, :]) + digamma(a[None, :] + b[None, :])) * a[None, :]
        gb = (digamma((nu - ku)[:, None] + b[None, :]) - digamma(nu[:, None] + a[None, :] + b[None, :]) - digamma(b[None, :]) + digamma(a[None, :] + b[None, :])) * b[None, :]
        g_la = np.sum(rc * ga, axis=0)
        g_lb = np.sum(rc * gb, axis=0)

        pen = lam_ab * (float(np.sum(la ** 2)) + float(np.sum(lb ** 2))) + 1e-4 * float(np.sum(x[: K - 1] ** 2))
        grad = np.concatenate([
            -g_u_full[1:] + 2e-4 * x[: K - 1],
            -g_la + 2.0 * lam_ab * la,
            -g_lb + 2.0 * lam_ab * lb,
        ])
        return -ll + pen, grad

    bounds = [(-6.0, 6.0)] * (K - 1) + [(-4.5, 4.5)] * (2 * K)

    # Multi-start deterministic initializations spanning U-shape + interior + skewed regimes
    if K == 2:
        inits = [
            [0.0, -2.5, 1.5, 1.5, -2.5],     # sharp fail spike + sharp pass spike
            [0.0, -2.0, -2.0, 1.0, 1.0],     # U-shape boundary + interior bell
            [0.5, -1.5, 0.5, 0.8, 0.2],      # low-pass + moderate-pass
            [-0.5, -0.5, 1.2, 2.0, -1.0],    # moderate-fail + high-pass
        ]
    else:  # K == 3
        inits = [
            [0.0, 0.0, -2.5, 0.8, 2.0, 1.5, 0.8, -2.5],     # fail spike + interior + pass spike
            [0.0, 0.0, -2.0, 0.0, 1.5, 2.0, 0.0, -2.0],     # sharp 0, uniform, sharp 1
            [0.3, -0.3, -1.5, 0.5, 1.8, 1.0, 1.5, -1.2],    # skewed 3-mode
            [-0.3, 0.3, -2.5, -1.0, 1.0, -2.5, 1.5, 0.5],   # U-shape + low + high
        ]

    best_res = None
    for x0 in inits:
        res = minimize(objK, np.asarray(x0, dtype=float), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300, "ftol": 1e-11})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    x = best_res.x
    u = np.concatenate([[0.0], x[: K - 1]])
    w = np.exp(u - logsumexp(u))
    a = np.exp(x[K - 1 : 2 * K - 1])
    b = np.exp(x[2 * K - 1 : 3 * K - 1])
    return w, a, b


def marginal_beta_mixture_pmf(w, a, b, n_val, k_obs=None, n_obs=None):
    """Exact prior (k_obs=None) or posterior (given k_obs, n_obs) PMF for a K-component Beta mixture."""
    K = len(w)
    log_w = np.log(np.clip(w, 1e-15, 1.0))
    if k_obs is None:
        # Returns (1, n_val+1)
        ks = np.arange(n_val + 1, dtype=float)
        log_c = gammaln(n_val + 1.0) - gammaln(ks + 1.0) - gammaln(n_val - ks + 1.0)
        # (n_val+1, K)
        comp_lpmf = (
            log_c[:, None]
            + gammaln(ks[:, None] + a[None, :])
            + gammaln((n_val - ks)[:, None] + b[None, :])
            - gammaln(n_val + a[None, :] + b[None, :])
            - gammaln(a[None, :])
            - gammaln(b[None, :])
            + gammaln(a[None, :] + b[None, :])
        )
        lpmf = logsumexp(log_w[None, :] + comp_lpmf, axis=1)
        return np.exp(lpmf), lpmf
    else:
        N = len(k_obs)
        # Posterior weights tilde_w[i, c]
        log_like = np.zeros((N, K), dtype=float)
        for c in range(K):
            log_like[:, c] = log_w[c] + bb_logpmf_vec(k_obs, n_obs, np.full(N, a[c]), np.full(N, b[c]))
        log_post_w = log_like - logsumexp(log_like, axis=1, keepdims=True)
        # Future n_val PMF per component
        ks = np.arange(n_val + 1, dtype=float)
        log_c = gammaln(n_val + 1.0) - gammaln(ks + 1.0) - gammaln(n_val - ks + 1.0)
        # Compute lpmf (N, n_val+1) via logsumexp over K
        comp_all = np.zeros((N, n_val + 1, K), dtype=float)
        for c in range(K):
            ap = a[c] + k_obs
            bp = b[c] + (n_obs - k_obs)
            comp_all[:, :, c] = (
                log_post_w[:, c : c + 1]
                + log_c[None, :]
                + gammaln(ks[None, :] + ap[:, None])
                + gammaln((n_val - ks)[None, :] + bp[:, None])
                - gammaln(n_val + ap[:, None] + bp[:, None])
                - gammaln(ap[:, None])
                - gammaln(bp[:, None])
                + gammaln(ap[:, None] + bp[:, None])
            )
        lpmf = logsumexp(comp_all, axis=2)
        return np.exp(lpmf), lpmf


# --- Rasch-Anchored K-Component Beta-Binomial Mixture (Scale-only & Location-Scale) ---
def fit_irt_beta_mixture(m_idx, t_idx, k, n, M, T, K=2, allow_shift=True, lam_tb=1e-2, init_th=None, init_b=None, init_a0=-1.0):
    """
    Joint MLE of Rasch-anchored K-component Beta-Binomial mixture:
      P_{m,t} ~ sum_{c=1}^K w_c Beta(p_{m,t,c} * nu_c, (1 - p_{m,t,c}) * nu_c)
      p_{m,t,c} = sigmoid(theta_m - b_t + delta_c),  sum_c w_c delta_c = 0
      nu_c = exp(-zeta_c) = (1 - rho_c) / rho_c.
    Exact analytical gradients; multi-start over mixture hyperparameters.
    """
    if init_th is None or init_b is None:
        init_th, init_b, init_a0, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k, n, M, T, mode="global", lam_tb=lam_tb)

    log_c = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    k_col = k[:, None]
    n_col = n[:, None]
    n_u = K - 1
    n_s = (K - 1) if allow_shift else 0

    def unpack(x):
        th = x[:M]
        bt = x[M : M + T]
        pos = M + T
        u_free = x[pos : pos + n_u]
        pos += n_u
        s_free = x[pos : pos + n_s] if allow_shift else np.zeros(0)
        pos += n_s
        zeta = x[pos : pos + K]
        return th, bt, u_free, s_free, zeta

    def obj(x):
        th, bt, u_free, s_free, zeta = unpack(x)
        u = np.concatenate([[0.0], np.clip(u_free, -6.0, 6.0)])
        log_w = u - logsumexp(u)
        w = np.exp(log_w)
        if allow_shift:
            s = np.concatenate([[0.0], np.clip(s_free, -5.0, 5.0)])
            s_bar = float(np.sum(w * s))
            delta = s - s_bar
        else:
            delta = np.zeros(K)

        zc = np.clip(zeta, -6.5, 6.5)
        conc = np.exp(-zc)  # (K,)
        eta_base = th[m_idx] - bt[t_idx]  # (N,)
        eta_raw = eta_base[:, None] + delta[None, :]  # (N, K)
        eta = np.clip(eta_raw, -13.0, 13.0)
        p = expit(eta)
        a = p * conc[None, :]
        bb = (1.0 - p) * conc[None, :]

        ll_ic = (
            log_c[:, None]
            + gammaln(k_col + a)
            + gammaln((n_col - k_col) + bb)
            - gammaln(n_col + conc[None, :])
            - gammaln(a)
            - gammaln(bb)
            + gammaln(conc[None, :])
        )
        lt = log_w[None, :] + ll_ic
        lse = logsumexp(lt, axis=1)
        ll = float(np.sum(lse))
        r = np.exp(lt - lse[:, None])  # (N, K)

        ga = digamma(k_col + a) - digamma(a)
        gb = digamma((n_col - k_col) + bb) - digamma(bb)
        gM = digamma(conc[None, :]) - digamma(n_col + conc[None, :])

        in_eta = (eta_raw > -13.0) & (eta_raw < 13.0)
        d_eta_ic = np.where(in_eta, r * (ga - gb) * conc[None, :] * p * (1.0 - p), 0.0)
        in_z = (zeta > -6.5) & (zeta < 6.5)
        d_zeta = np.where(in_z, np.sum(r * (-conc[None, :] * (p * ga + (1.0 - p) * gb + gM)), axis=0), 0.0)

        d_eta_i = np.sum(d_eta_ic, axis=1)
        g_delta = np.sum(d_eta_ic, axis=0)
        sum_g_delta = float(np.sum(g_delta))

        # Softmax weight gradient incl. shift-centering chain rule
        g_u_full = np.sum(r, axis=0) - float(len(k)) * w - (w * delta * sum_g_delta if allow_shift else 0.0)
        g_u_free = np.where((u_free > -6.0) & (u_free < 6.0), g_u_full[1:], 0.0)

        pen = (
            0.5 * lam_tb * (np.sum(th ** 2) + np.sum(bt ** 2))
            + 0.5 * 1e-3 * (np.sum(u_free ** 2) + np.sum(s_free ** 2) + np.sum(zeta ** 2))
        )
        grads = [
            np.bincount(m_idx, weights=-d_eta_i, minlength=M) + lam_tb * th,
            np.bincount(t_idx, weights=d_eta_i, minlength=T) + lam_tb * bt,
            -g_u_free + 1e-3 * u_free,
        ]
        if allow_shift:
            g_s_full = g_delta - w * sum_g_delta
            g_s_free = np.where((s_free > -5.0) & (s_free < 5.0), g_s_full[1:], 0.0)
            grads.append(-g_s_free + 1e-3 * s_free)
        grads.append(-d_zeta + 1e-3 * zeta)
        return -ll + pen, np.concatenate(grads)

    # 3 deterministic initializations breaking symmetry cleanly
    if K == 2:
        if allow_shift:
            mix_inits = [
                (np.array([0.0]), np.array([1.5]), np.array([init_a0 - 1.5, init_a0 + 1.5])),
                (np.array([0.0]), np.array([0.0]), np.array([-3.0, 1.5])),
                (np.array([0.5]), np.array([-2.0]), np.array([init_a0, init_a0 + 2.0])),
            ]
        else:
            mix_inits = [
                (np.array([0.0]), np.zeros(0), np.array([-3.5, 1.5])),
                (np.array([0.5]), np.zeros(0), np.array([init_a0 - 2.0, init_a0 + 2.0])),
            ]
    else:  # K == 3
        mix_inits = [
            (np.array([0.0, 0.0]), np.array([-1.8, 1.8]), np.array([1.0, -2.5, 1.0])),
            (np.array([0.0, 0.0]), np.array([-1.0, 1.5]), np.array([-3.0, init_a0, 2.0])),
            (np.array([0.4, -0.4]), np.array([0.0, 2.5]), np.array([-3.5, 0.0, 2.0])),
        ]

    best_res = None
    for u0, s0, z0 in mix_inits:
        x0 = np.concatenate([init_th, init_b, u0, s0, z0])
        res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-10})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    th, bt, u_free, s_free, zeta = unpack(best_res.x)
    shift = float(th.mean())
    th, bt = th - shift, bt - shift
    u = np.concatenate([[0.0], np.clip(u_free, -6.0, 6.0)])
    w = np.exp(u - logsumexp(u))
    if allow_shift:
        s = np.concatenate([[0.0], np.clip(s_free, -5.0, 5.0)])
        delta = s - float(np.sum(w * s))
    else:
        delta = np.zeros(K)
    rho = expit(np.clip(zeta, -6.5, 6.5))
    return th, bt, w, delta, rho


def irt_beta_mixture_pmf(eta, w, delta, rho, n_val, k_obs=None, n_obs=None):
    """Exact prior or conjugate mixture posterior PMF (N, n_val+1) for Rasch-anchored K-component Beta mixture."""
    N = len(eta)
    K = len(w)
    log_w = np.log(np.clip(w, 1e-15, 1.0))
    conc = (1.0 - np.clip(rho, 1e-6, 1.0 - 1e-6)) / np.clip(rho, 1e-6, 1.0 - 1e-6)

    a_prior = np.zeros((N, K), dtype=float)
    b_prior = np.zeros((N, K), dtype=float)
    for c in range(K):
        p_c = expit(np.clip(eta + delta[c], -13.0, 13.0))
        a_prior[:, c] = np.clip(p_c * conc[c], 1e-6, 1e6)
        b_prior[:, c] = np.clip((1.0 - p_c) * conc[c], 1e-6, 1e6)

    if k_obs is None:
        log_pw = np.broadcast_to(log_w[None, :], (N, K))
        a_use, b_use = a_prior, b_prior
    else:
        log_like = np.zeros((N, K), dtype=float)
        for c in range(K):
            log_like[:, c] = log_w[c] + bb_logpmf_vec(k_obs, n_obs, a_prior[:, c], b_prior[:, c])
        log_pw = log_like - logsumexp(log_like, axis=1, keepdims=True)
        a_use = a_prior + k_obs[:, None]
        b_use = b_prior + (n_obs - k_obs)[:, None]

    ks = np.arange(n_val + 1, dtype=float)
    log_c = gammaln(n_val + 1.0) - gammaln(ks + 1.0) - gammaln(n_val - ks + 1.0)
    comp_all = np.zeros((N, n_val + 1, K), dtype=float)
    for c in range(K):
        ap = a_use[:, c : c + 1]
        bp = b_use[:, c : c + 1]
        comp_all[:, :, c] = (
            log_pw[:, c : c + 1]
            + log_c[None, :]
            + gammaln(ks[None, :] + ap)
            + gammaln((n_val - ks)[None, :] + bp)
            - gammaln(n_val + ap + bp)
            - gammaln(ap)
            - gammaln(bp)
            + gammaln(ap + bp)
        )
    lpmf = logsumexp(comp_all, axis=2)
    return np.exp(lpmf), lpmf


def verify_new_analytical_gradients():
    """Finite-difference gradient verification for LogitNormal IRT, Marginal BetaMix, and IRT BetaMix."""
    rng = np.random.default_rng(777)
    M, T = 5, 8
    m_idx = np.repeat(np.arange(M), T)
    t_idx = np.tile(np.arange(T), M)
    N = M * T
    n = np.full(N, 5.0)
    k = rng.integers(0, 6, size=N).astype(float)

    # 1. Logit-Normal IRT gradient check
    k_col, n_col = k[:, None], n[:, None]
    log_c = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    def ln_obj(x):
        th, bt, lsig = x[:M], x[M:M+T], float(x[M+T])
        sig = math.exp(lsig)
        eta = th[m_idx] - bt[t_idx]
        z_mat = eta[:, None] + sig * GH_Z[None, :]
        lt = GH_LOG_PI[None, :] + k_col * z_mat - n_col * np.logaddexp(0.0, z_mat)
        lse = logsumexp(lt, axis=1)
        r = np.exp(lt - lse[:, None])
        diff = k_col - n_col * expit(z_mat)
        d_eta = np.sum(r * diff, axis=1)
        d_ls = float(sig * np.sum(r * diff * GH_Z[None, :]))
        pen = 0.5 * 1e-2 * (np.sum(th**2) + np.sum(bt**2)) + 0.5 * 1e-4 * lsig**2
        g = np.concatenate([np.bincount(m_idx, -d_eta, minlength=M) + 1e-2*th,
                            np.bincount(t_idx, d_eta, minlength=T) + 1e-2*bt,
                            [-d_ls + 1e-4*lsig]])
        return -float(np.sum(log_c + lse)) + pen, g
    x0_ln = rng.normal(0.0, 0.5, M + T + 1)
    err_ln = float(check_grad(lambda z: ln_obj(z)[0], lambda z: ln_obj(z)[1], x0_ln))
    assert err_ln < 1e-4, f"LogitNormal grad failed: {err_ln}"

    # 2. Marginal BetaMix K=3 gradient check
    K = 3
    df_u = pd.DataFrame({"k": k, "n": n}).value_counts().reset_index(name="cnt")
    ku, nu, cu = df_u["k"].values.astype(float), df_u["n"].values.astype(float), df_u["cnt"].values.astype(float)
    lc_u = gammaln(nu + 1.0) - gammaln(ku + 1.0) - gammaln(nu - ku + 1.0)
    def bm_obj(x):
        u = np.concatenate([[0.0], x[:K-1]])
        log_w = u - logsumexp(u); w = np.exp(log_w)
        la, lb = x[K-1:2*K-1], x[2*K-1:3*K-1]
        a, b = np.exp(la), np.exp(lb)
        ll_uk = lc_u[:, None] + gammaln(ku[:, None]+a[None,:]) + gammaln((nu-ku)[:,None]+b[None,:]) - gammaln(nu[:,None]+a[None,:]+b[None,:]) - gammaln(a[None,:]) - gammaln(b[None,:]) + gammaln(a[None,:]+b[None,:])
        lt = log_w[None, :] + ll_uk; lse = logsumexp(lt, axis=1)
        rc = np.exp(lt - lse[:, None]) * cu[:, None]
        g_u = np.sum(rc, axis=0) - np.sum(cu) * w
        ga = (digamma(ku[:,None]+a[None,:]) - digamma(nu[:,None]+a[None,:]+b[None,:]) - digamma(a[None,:]) + digamma(a[None,:]+b[None,:])) * a[None,:]
        gb = (digamma((nu-ku)[:,None]+b[None,:]) - digamma(nu[:,None]+a[None,:]+b[None,:]) - digamma(b[None,:]) + digamma(a[None,:]+b[None,:])) * b[None,:]
        pen = 1e-4 * (np.sum(la**2) + np.sum(lb**2) + np.sum(x[:K-1]**2))
        g = np.concatenate([-g_u[1:] + 2e-4*x[:K-1], -np.sum(rc*ga, axis=0) + 2e-4*la, -np.sum(rc*gb, axis=0) + 2e-4*lb])
        return -float(np.sum(cu * lse)) + pen, g
    x0_bm = rng.normal(0.0, 0.5, 3 * K - 1)
    err_bm = float(check_grad(lambda z: bm_obj(z)[0], lambda z: bm_obj(z)[1], x0_bm))
    assert err_bm < 1e-4, f"Marginal BetaMix grad failed: {err_bm}"

    # 3. IRT BetaMix LocScale K=3 gradient check
    def im_obj(x):
        th, bt = x[:M], x[M:M+T]
        u_f, s_f, zeta = x[M+T:M+T+2], x[M+T+2:M+T+4], x[M+T+4:M+T+7]
        u = np.concatenate([[0.0], u_f]); log_w = u - logsumexp(u); w = np.exp(log_w)
        s = np.concatenate([[0.0], s_f]); delta = s - float(np.sum(w * s))
        conc = np.exp(-zeta)
        eta = (th[m_idx] - bt[t_idx])[:, None] + delta[None, :]
        p = expit(eta); a = p * conc[None, :]; bb = (1.0 - p) * conc[None, :]
        ll_ic = log_c[:, None] + gammaln(k_col+a) + gammaln(n_col-k_col+bb) - gammaln(n_col+conc[None,:]) - gammaln(a) - gammaln(bb) + gammaln(conc[None,:])
        lt = log_w[None, :] + ll_ic; lse = logsumexp(lt, axis=1); r = np.exp(lt - lse[:, None])
        ga = digamma(k_col+a) - digamma(a); gb = digamma(n_col-k_col+bb) - digamma(bb); gM = digamma(conc[None,:]) - digamma(n_col+conc[None,:])
        d_eta_ic = r * (ga - gb) * conc[None, :] * p * (1.0 - p)
        d_zeta = np.sum(r * (-conc[None, :] * (p*ga + (1.0-p)*gb + gM)), axis=0)
        d_eta_i = np.sum(d_eta_ic, axis=1); g_delta = np.sum(d_eta_ic, axis=0); sg = float(np.sum(g_delta))
        g_u = np.sum(r, axis=0) - N*w - w*delta*sg
        g_s = g_delta - w*sg
        pen = 0.5*1e-2*(np.sum(th**2)+np.sum(bt**2)) + 0.5*1e-3*(np.sum(u_f**2)+np.sum(s_f**2)+np.sum(zeta**2))
        g = np.concatenate([np.bincount(m_idx,-d_eta_i,minlength=M)+1e-2*th, np.bincount(t_idx,d_eta_i,minlength=T)+1e-2*bt,
                            -g_u[1:]+1e-3*u_f, -g_s[1:]+1e-3*s_f, -d_zeta+1e-3*zeta])
        return -float(np.sum(lse)) + pen, g
    x0_im = rng.normal(0.0, 0.4, M + T + 7)
    err_im = float(check_grad(lambda z: im_obj(z)[0], lambda z: im_obj(z)[1], x0_im))
    assert err_im < 1e-4, f"IRT BetaMix grad failed: {err_im}"
    return {"logit_normal_grad_err": round(err_ln, 8), "marginal_betamix_grad_err": round(err_bm, 8), "irt_betamix_grad_err": round(err_im, 8)}


# --- Part C1: 5-Fold Zero-Trial Held-Out Cell CV (exact m14b folds, seed=42) ---
def run_part_c1_cv5(datasets):
    model_order = [
        "Binomial_IRT",
        "LogitNormal_IRT",
        "Single_BB_IRT_Global",
        "Single_BB_IRT_Model",
        "Single_BB_IRT_Task",
        "ModelOnly_BetaMix_K1",
        "ModelOnly_BetaMix_K2",
        "ModelOnly_BetaMix_K3",
        "IRT_BetaMix_Scale_K2",
        "IRT_BetaMix_LocScale_K2",
        "IRT_BetaMix_LocScale_K3",
    ]
    out = {}
    for bname, (models, tasks, m_idx, t_idx, Y5) in datasets.items():
        M, T, N = len(models), len(tasks), len(Y5)
        k = Y5.sum(axis=1).astype(float)
        n = np.full(N, 5.0)
        folds = m14b.make_balanced_folds(m_idx, t_idx, M, T, n_folds=5, seed=42)
        obs_pa5 = (k >= 1.0).astype(float)
        obs_pp5 = (k == 5.0).astype(float)
        obs_p0 = (k == 0.0).astype(float)
        obs_hist = np.bincount(k.astype(int), minlength=6) / N

        param_counts = {
            "Binomial_IRT": M + T - 1,
            "LogitNormal_IRT": M + T,
            "Single_BB_IRT_Global": M + T,
            "Single_BB_IRT_Model": 2 * M + T,
            "Single_BB_IRT_Task": M + 2 * T,
            "ModelOnly_BetaMix_K1": 2 * M,
            "ModelOnly_BetaMix_K2": 5 * M,
            "ModelOnly_BetaMix_K3": 8 * M,
            "IRT_BetaMix_Scale_K2": M + T + 2,
            "IRT_BetaMix_LocScale_K2": M + T + 3,
            "IRT_BetaMix_LocScale_K3": M + T + 6,
        }

        b_res = {"M": M, "T": T, "N": N, "models": {}}
        oof_store = {mn: {"pmf": np.zeros((N, 6)), "ll": np.zeros(N), "fit_secs": []} for mn in model_order}

        for f in range(5):
            tr, te = folds != f, folds == f
            m_tr, t_tr, k_tr, n_tr = m_idx[tr], t_idx[tr], k[tr], n[tr]
            m_te, t_te, k_te = m_idx[te], t_idx[te], k[te].astype(int)

            # 1. Binomial IRT
            t0 = time.perf_counter()
            th_b, b_b = m14b.fit_binomial_rasch(m_tr, t_tr, k_tr, n_tr, M, T)
            oof_store["Binomial_IRT"]["fit_secs"].append(time.perf_counter() - t0)
            pmf, lpmf = m14b.binom_pmf_matrix(5, expit(th_b[m_te] - b_b[t_te]))
            oof_store["Binomial_IRT"]["pmf"][te] = pmf
            oof_store["Binomial_IRT"]["ll"][te] = lpmf[np.arange(te.sum()), k_te]

            # 2. Logit-Normal IRT
            t0 = time.perf_counter()
            th_ln, b_ln, sig_ln = fit_logit_normal_irt(m_tr, t_tr, k_tr, n_tr, M, T, init_th=th_b, init_b=b_b)
            oof_store["LogitNormal_IRT"]["fit_secs"].append(time.perf_counter() - t0)
            pmf, lpmf = logit_normal_pmf(th_ln[m_te] - b_ln[t_te], sig_ln, 5)
            oof_store["LogitNormal_IRT"]["pmf"][te] = pmf
            oof_store["LogitNormal_IRT"]["ll"][te] = lpmf[np.arange(te.sum()), k_te]

            # 3. Single BB IRT Global
            t0 = time.perf_counter()
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_tr, t_tr, k_tr, n_tr, M, T, mode="global", init_th=th_b, init_b=b_b)
            oof_store["Single_BB_IRT_Global"]["fit_secs"].append(time.perf_counter() - t0)
            rho_g = float(expit(np.clip(a0_g, -8.0, 8.0)))
            pmf, lpmf = m14b.bb_pmf_matrix(5, expit(th_g[m_te] - b_g[t_te]), np.full(te.sum(), rho_g))
            oof_store["Single_BB_IRT_Global"]["pmf"][te] = pmf
            oof_store["Single_BB_IRT_Global"]["ll"][te] = lpmf[np.arange(te.sum()), k_te]

            # 4. Single BB IRT Model (lam_u=2.0)
            t0 = time.perf_counter()
            th_m, b_m, a0_m, u_m, _, _ = m14b.fit_bb_rasch(m_tr, t_tr, k_tr, n_tr, M, T, mode="model", lam_u=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g)
            oof_store["Single_BB_IRT_Model"]["fit_secs"].append(time.perf_counter() - t0)
            rho_m = expit(np.clip(a0_m + u_m[m_te], -8.0, 8.0))
            pmf, lpmf = m14b.bb_pmf_matrix(5, expit(th_m[m_te] - b_m[t_te]), rho_m)
            oof_store["Single_BB_IRT_Model"]["pmf"][te] = pmf
            oof_store["Single_BB_IRT_Model"]["ll"][te] = lpmf[np.arange(te.sum()), k_te]

            # 5. Single BB IRT Task (lam_v=2.0)
            t0 = time.perf_counter()
            th_t, b_t, a0_t, _, v_t, _ = m14b.fit_bb_rasch(m_tr, t_tr, k_tr, n_tr, M, T, mode="task", lam_v=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g)
            oof_store["Single_BB_IRT_Task"]["fit_secs"].append(time.perf_counter() - t0)
            rho_t = expit(np.clip(a0_t + v_t[t_te], -8.0, 8.0))
            pmf, lpmf = m14b.bb_pmf_matrix(5, expit(th_t[m_te] - b_t[t_te]), rho_t)
            oof_store["Single_BB_IRT_Task"]["pmf"][te] = pmf
            oof_store["Single_BB_IRT_Task"]["ll"][te] = lpmf[np.arange(te.sum()), k_te]

            # 6-8. Tironi-style Per-Model Marginal Beta Mixtures (K=1, 2, 3)
            for K_mix in (1, 2, 3):
                mn = f"ModelOnly_BetaMix_K{K_mix}"
                t0 = time.perf_counter()
                pmf_te = np.zeros((te.sum(), 6))
                lpmf_te = np.zeros((te.sum(), 6))
                for m_i in range(M):
                    mask_tr = m_tr == m_i
                    w_m, a_m, b_m_c = fit_marginal_beta_mixture(k_tr[mask_tr], n_tr[mask_tr], K=K_mix)
                    p1_m, lp1_m = marginal_beta_mixture_pmf(w_m, a_m, b_m_c, 5)
                    mask_te = m_te == m_i
                    if np.any(mask_te):
                        pmf_te[mask_te] = p1_m[None, :]
                        lpmf_te[mask_te] = lp1_m[None, :]
                oof_store[mn]["fit_secs"].append(time.perf_counter() - t0)
                oof_store[mn]["pmf"][te] = pmf_te
                oof_store[mn]["ll"][te] = lpmf_te[np.arange(te.sum()), k_te]

            # 9-11. Rasch-Anchored Beta-Binomial Mixtures
            for mn, K_mix, allow_s in [
                ("IRT_BetaMix_Scale_K2", 2, False),
                ("IRT_BetaMix_LocScale_K2", 2, True),
                ("IRT_BetaMix_LocScale_K3", 3, True),
            ]:
                t0 = time.perf_counter()
                th_x, b_x, w_x, del_x, rho_x = fit_irt_beta_mixture(
                    m_tr, t_tr, k_tr, n_tr, M, T, K=K_mix, allow_shift=allow_s, init_th=th_g, init_b=b_g, init_a0=a0_g
                )
                oof_store[mn]["fit_secs"].append(time.perf_counter() - t0)
                pmf, lpmf = irt_beta_mixture_pmf(th_x[m_te] - b_x[t_te], w_x, del_x, rho_x, 5)
                oof_store[mn]["pmf"][te] = pmf
                oof_store[mn]["ll"][te] = lpmf[np.arange(te.sum()), k_te]

        ll_bbg = float(oof_store["Single_BB_IRT_Global"]["ll"].sum())
        for mn in model_order:
            pmf = oof_store[mn]["pmf"]
            ll_vec = oof_store[mn]["ll"]
            pred_pa5 = 1.0 - pmf[:, 0]
            pred_pp5 = pmf[:, 5]
            pred_p0 = pmf[:, 0]
            pred_hist = pmf.mean(axis=0)
            tot_ll = float(ll_vec.sum())
            b_res["models"][mn] = {
                "n_params": int(param_counts[mn]),
                "mean_fit_sec_per_fold": round(float(np.mean(oof_store[mn]["fit_secs"])), 3),
                "oof_total_ll": round(tot_ll, 2),
                "oof_ll_per_cell": round(float(ll_vec.mean()), 5),
                "delta_ll_vs_bb_global": round(tot_ll - ll_bbg, 2),
                "hist_tvd_pct": round(50.0 * float(np.sum(np.abs(pred_hist - obs_hist))), 2),
                "bias_pa5_pp": round(float(np.mean(pred_pa5 - obs_pa5)) * 100.0, 2),
                "bias_pp5_pp": round(float(np.mean(pred_pp5 - obs_pp5)) * 100.0, 2),
                "mae_pa5_pp": round(model_mae(obs_pa5, pred_pa5, m_idx, M) * 100.0, 2),
                "mae_pp5_pp": round(model_mae(obs_pp5, pred_pp5, m_idx, M) * 100.0, 2),
                "brier_pa5": round(brier_score(obs_pa5, pred_pa5), 4),
                "brier_pp5": round(brier_score(obs_pp5, pred_pp5), 4),
                "tail_ece_pp5_pct": round(ece_10bin(obs_pp5, pred_pp5) * 100.0, 2),
                "tail_bce_pp5": round(binary_logloss(obs_pp5, pred_pp5), 4),
                "tail_ece_p0_pct": round(ece_10bin(obs_p0, pred_p0) * 100.0, 2),
                "tail_bce_p0": round(binary_logloss(obs_p0, pred_p0), 4),
            }
        out[bname] = b_res
    return out


# --- Part C2: n=2 -> 5 Full-5 & Strictly Disjoint Held-Out k=3 / k=2 (15 splits, exact m20/m22 seed=2026) ---
def run_part_c2_n2_to_5(datasets, n_reps=15, seed=2026):
    methods = [
        "Empirical_Plugin_or_Chen",
        "Binomial_IRT",
        "LogitNormal_IRT_Post",
        "Single_BB_IRT_Global_Post",
        "Single_BB_IRT_Model_Post",
        "Single_BB_IRT_Task_Post",
        "ModelOnly_BetaMix_K1_Post",
        "ModelOnly_BetaMix_K2_Post",
        "ModelOnly_BetaMix_K3_Post",
        "IRT_BetaMix_Scale_K2_Post",
        "IRT_BetaMix_LocScale_K2_Post",
        "IRT_BetaMix_LocScale_K3_Post",
    ]
    out = {}
    for bname, (models, tasks, m_idx, t_idx, Y5) in datasets.items():
        M, T, N = len(models), len(tasks), len(Y5)
        k5 = Y5.sum(axis=1).astype(float)
        obs_pa5 = (k5 >= 1.0).astype(float)
        obs_pp5 = (k5 == 5.0).astype(float)
        param_counts = {
            "Empirical_Plugin_or_Chen": 0,
            "Binomial_IRT": M + T - 1,
            "LogitNormal_IRT_Post": M + T,
            "Single_BB_IRT_Global_Post": M + T,
            "Single_BB_IRT_Model_Post": 2 * M + T,
            "Single_BB_IRT_Task_Post": M + 2 * T,
            "ModelOnly_BetaMix_K1_Post": 2 * M,
            "ModelOnly_BetaMix_K2_Post": 5 * M,
            "ModelOnly_BetaMix_K3_Post": 8 * M,
            "IRT_BetaMix_Scale_K2_Post": M + T + 2,
            "IRT_BetaMix_LocScale_K2_Post": M + T + 3,
            "IRT_BetaMix_LocScale_K3_Post": M + T + 6,
        }

        acc5 = {mn: {"bias_pa5_pp": [], "bias_pp5_pp": [], "mae_pa5_pp": [], "mae_pp5_pp": [], "brier_pa5": [], "brier_pp5": []} for mn in methods}
        acc3 = {mn: {"bias_pa3_pp": [], "bias_pp3_pp": [], "mae_pa3_pp": [], "mae_pp3_pp": [], "brier_pa3": [], "brier_pp3": [], "ho3_ll_per_cell": [], "ho3_tvd_pct": []} for mn in methods}
        acc2 = {mn: {"bias_pa2_pp": [], "bias_pp2_pp": [], "mae_pa2_pp": [], "mae_pp2_pp": [], "brier_pa2": [], "brier_pp2": []} for mn in methods}
        fit_secs = {mn: [] for mn in methods}

        # Exact same RNG draw order as m20/m22!
        rng = np.random.default_rng(seed)
        for rep in range(n_reps):
            k2 = np.zeros(N, dtype=float)
            k3 = np.zeros(N, dtype=float)
            for i in range(N):
                perm = rng.permutation(5)
                k2[i] = Y5[i, perm[:2]].sum()
                k3[i] = Y5[i, perm[2:]].sum()
            n2 = np.full(N, 2.0)
            k3_int = k3.astype(int)
            obs_k3_hist = np.bincount(k3_int, minlength=4) / N
            true_pa3 = (k3 >= 1.0).astype(float)
            true_pp3 = (k3 == 3.0).astype(float)
            true_pa2 = np.where(k3 >= 2.0, 1.0, np.where(k3 == 1.0, 2.0 / 3.0, 0.0))
            true_pp2 = np.where(k3 == 3.0, 1.0, np.where(k3 == 2.0, 1.0 / 3.0, 0.0))

            preds = {}

            # 0. Empirical Plug-in / Chen-Yao unbiased at k=2
            t0 = time.perf_counter()
            p_emp = k2 / 2.0
            pmf3_emp, lpmf3_emp = m14b.binom_pmf_matrix(3, np.clip(p_emp, 1e-4, 1.0 - 1e-4))
            fit_secs["Empirical_Plugin_or_Chen"].append(time.perf_counter() - t0)
            preds["Empirical_Plugin_or_Chen"] = (
                1.0 - (1.0 - p_emp) ** 5, p_emp ** 5,
                1.0 - (1.0 - p_emp) ** 3, p_emp ** 3, pmf3_emp, lpmf3_emp,
                (k2 >= 1.0).astype(float), (k2 == 2.0).astype(float),
            )

            # 1. Binomial IRT
            t0 = time.perf_counter()
            th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            fit_secs["Binomial_IRT"].append(time.perf_counter() - t0)
            p_b = expit(th_b[m_idx] - b_b[t_idx])
            pmf3_b, lpmf3_b = m14b.binom_pmf_matrix(3, p_b)
            preds["Binomial_IRT"] = (
                1.0 - (1.0 - p_b) ** 5, p_b ** 5,
                1.0 - pmf3_b[:, 0], pmf3_b[:, 3], pmf3_b, lpmf3_b,
                1.0 - (1.0 - p_b) ** 2, p_b ** 2,
            )

            # 2. Logit-Normal IRT Posterior
            t0 = time.perf_counter()
            th_ln, b_ln, sig_ln = fit_logit_normal_irt(m_idx, t_idx, k2, n2, M, T, init_th=th_b, init_b=b_b)
            fit_secs["LogitNormal_IRT_Post"].append(time.perf_counter() - t0)
            eta_ln = th_ln[m_idx] - b_ln[t_idx]
            pmf3_ln, lpmf3_ln = logit_normal_pmf(eta_ln, sig_ln, 3, k_obs=k2, n_obs=n2)
            pmf2_ln, _ = logit_normal_pmf(eta_ln, sig_ln, 2, k_obs=k2, n_obs=n2)
            preds["LogitNormal_IRT_Post"] = (
                np.where(k2 >= 1.0, 1.0, 1.0 - pmf3_ln[:, 0]),
                np.where(k2 == 2.0, pmf3_ln[:, 3], 0.0),
                1.0 - pmf3_ln[:, 0], pmf3_ln[:, 3], pmf3_ln, lpmf3_ln,
                1.0 - pmf2_ln[:, 0], pmf2_ln[:, 2],
            )

            # 3. Single BB IRT Global Posterior
            t0 = time.perf_counter()
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
            fit_secs["Single_BB_IRT_Global_Post"].append(time.perf_counter() - t0)
            rho_g = float(expit(np.clip(a0_g, -8.0, 8.0)))
            conc_g = (1.0 - rho_g) / rho_g
            p_g = expit(th_g[m_idx] - b_g[t_idx])
            ag, bg = p_g * conc_g + k2, (1.0 - p_g) * conc_g + (2.0 - k2)
            pmf3_g, lpmf3_g = bb_pmf_ab(3, ag, bg)
            pa2_g, pp2_g = bb_pass_probs(ag, bg, 2)
            preds["Single_BB_IRT_Global_Post"] = (
                np.where(k2 >= 1.0, 1.0, 1.0 - pmf3_g[:, 0]),
                np.where(k2 == 2.0, pmf3_g[:, 3], 0.0),
                1.0 - pmf3_g[:, 0], pmf3_g[:, 3], pmf3_g, lpmf3_g,
                pa2_g, pp2_g,
            )

            # 4. Single BB IRT Model Posterior (lam_u=2.0)
            t0 = time.perf_counter()
            th_m, b_m, a0_m, u_m, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="model", lam_u=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g)
            fit_secs["Single_BB_IRT_Model_Post"].append(time.perf_counter() - t0)
            rho_m = np.clip(expit(np.clip(a0_m + u_m[m_idx], -8.0, 8.0)), 1e-4, 0.99)
            conc_m = (1.0 - rho_m) / rho_m
            p_m = expit(th_m[m_idx] - b_m[t_idx])
            am, bm = p_m * conc_m + k2, (1.0 - p_m) * conc_m + (2.0 - k2)
            pmf3_m, lpmf3_m = bb_pmf_ab(3, am, bm)
            pa2_m, pp2_m = bb_pass_probs(am, bm, 2)
            preds["Single_BB_IRT_Model_Post"] = (
                np.where(k2 >= 1.0, 1.0, 1.0 - pmf3_m[:, 0]),
                np.where(k2 == 2.0, pmf3_m[:, 3], 0.0),
                1.0 - pmf3_m[:, 0], pmf3_m[:, 3], pmf3_m, lpmf3_m,
                pa2_m, pp2_m,
            )

            # 5. Single BB IRT Task Posterior (lam_v=2.0)
            t0 = time.perf_counter()
            th_t, b_t, a0_t, _, v_t, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="task", lam_v=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g)
            fit_secs["Single_BB_IRT_Task_Post"].append(time.perf_counter() - t0)
            rho_t = np.clip(expit(np.clip(a0_t + v_t[t_idx], -8.0, 8.0)), 1e-4, 0.99)
            conc_t = (1.0 - rho_t) / rho_t
            p_t = expit(th_t[m_idx] - b_t[t_idx])
            at, bt_p = p_t * conc_t + k2, (1.0 - p_t) * conc_t + (2.0 - k2)
            pmf3_t, lpmf3_t = bb_pmf_ab(3, at, bt_p)
            pa2_t, pp2_t = bb_pass_probs(at, bt_p, 2)
            preds["Single_BB_IRT_Task_Post"] = (
                np.where(k2 >= 1.0, 1.0, 1.0 - pmf3_t[:, 0]),
                np.where(k2 == 2.0, pmf3_t[:, 3], 0.0),
                1.0 - pmf3_t[:, 0], pmf3_t[:, 3], pmf3_t, lpmf3_t,
                pa2_t, pp2_t,
            )

            # 6-8. Tironi-style Per-Model Marginal Beta Mixtures (K=1, 2, 3) + Bayes Mixture Posterior
            for K_mix in (1, 2, 3):
                mn = f"ModelOnly_BetaMix_K{K_mix}_Post"
                t0 = time.perf_counter()
                pmf3_mm = np.zeros((N, 4))
                lpmf3_mm = np.zeros((N, 4))
                pmf2_mm = np.zeros((N, 3))
                for m_i in range(M):
                    mask = m_idx == m_i
                    w_m, a_m, b_m_c = fit_marginal_beta_mixture(k2[mask], n2[mask], K=K_mix)
                    p3, lp3 = marginal_beta_mixture_pmf(w_m, a_m, b_m_c, 3, k_obs=k2[mask], n_obs=n2[mask])
                    p2, _ = marginal_beta_mixture_pmf(w_m, a_m, b_m_c, 2, k_obs=k2[mask], n_obs=n2[mask])
                    pmf3_mm[mask] = p3
                    lpmf3_mm[mask] = lp3
                    pmf2_mm[mask] = p2
                fit_secs[mn].append(time.perf_counter() - t0)
                preds[mn] = (
                    np.where(k2 >= 1.0, 1.0, 1.0 - pmf3_mm[:, 0]),
                    np.where(k2 == 2.0, pmf3_mm[:, 3], 0.0),
                    1.0 - pmf3_mm[:, 0], pmf3_mm[:, 3], pmf3_mm, lpmf3_mm,
                    1.0 - pmf2_mm[:, 0], pmf2_mm[:, 2],
                )

            # 9-11. Rasch-Anchored Beta-Binomial Mixtures + Bayes Mixture Posterior
            for mn, K_mix, allow_s in [
                ("IRT_BetaMix_Scale_K2_Post", 2, False),
                ("IRT_BetaMix_LocScale_K2_Post", 2, True),
                ("IRT_BetaMix_LocScale_K3_Post", 3, True),
            ]:
                t0 = time.perf_counter()
                th_x, b_x, w_x, del_x, rho_x = fit_irt_beta_mixture(
                    m_idx, t_idx, k2, n2, M, T, K=K_mix, allow_shift=allow_s, init_th=th_g, init_b=b_g, init_a0=a0_g
                )
                fit_secs[mn].append(time.perf_counter() - t0)
                eta_x = th_x[m_idx] - b_x[t_idx]
                pmf3_x, lpmf3_x = irt_beta_mixture_pmf(eta_x, w_x, del_x, rho_x, 3, k_obs=k2, n_obs=n2)
                pmf2_x, _ = irt_beta_mixture_pmf(eta_x, w_x, del_x, rho_x, 2, k_obs=k2, n_obs=n2)
                preds[mn] = (
                    np.where(k2 >= 1.0, 1.0, 1.0 - pmf3_x[:, 0]),
                    np.where(k2 == 2.0, pmf3_x[:, 3], 0.0),
                    1.0 - pmf3_x[:, 0], pmf3_x[:, 3], pmf3_x, lpmf3_x,
                    1.0 - pmf2_x[:, 0], pmf2_x[:, 2],
                )

            # Accumulate all metrics
            for mn in methods:
                pa5, pp5, pa3, pp3, pmf3, lpmf3, pa2, pp2 = preds[mn]
                acc5[mn]["bias_pa5_pp"].append(float(np.mean(pa5 - obs_pa5)) * 100.0)
                acc5[mn]["bias_pp5_pp"].append(float(np.mean(pp5 - obs_pp5)) * 100.0)
                acc5[mn]["mae_pa5_pp"].append(model_mae(obs_pa5, pa5, m_idx, M) * 100.0)
                acc5[mn]["mae_pp5_pp"].append(model_mae(obs_pp5, pp5, m_idx, M) * 100.0)
                acc5[mn]["brier_pa5"].append(brier_score(obs_pa5, pa5))
                acc5[mn]["brier_pp5"].append(brier_score(obs_pp5, pp5))

                acc3[mn]["bias_pa3_pp"].append(float(np.mean(pa3 - true_pa3)) * 100.0)
                acc3[mn]["bias_pp3_pp"].append(float(np.mean(pp3 - true_pp3)) * 100.0)
                acc3[mn]["mae_pa3_pp"].append(model_mae(true_pa3, pa3, m_idx, M) * 100.0)
                acc3[mn]["mae_pp3_pp"].append(model_mae(true_pp3, pp3, m_idx, M) * 100.0)
                acc3[mn]["brier_pa3"].append(brier_score(true_pa3, pa3))
                acc3[mn]["brier_pp3"].append(brier_score(true_pp3, pp3))
                acc3[mn]["ho3_ll_per_cell"].append(float(np.mean(lpmf3[np.arange(N), k3_int])))
                acc3[mn]["ho3_tvd_pct"].append(50.0 * float(np.sum(np.abs(pmf3.mean(axis=0) - obs_k3_hist))))

                acc2[mn]["bias_pa2_pp"].append(float(np.mean(pa2 - true_pa2)) * 100.0)
                acc2[mn]["bias_pp2_pp"].append(float(np.mean(pp2 - true_pp2)) * 100.0)
                acc2[mn]["mae_pa2_pp"].append(model_mae(true_pa2, pa2, m_idx, M) * 100.0)
                acc2[mn]["mae_pp2_pp"].append(model_mae(true_pp2, pp2, m_idx, M) * 100.0)
                acc2[mn]["brier_pa2"].append(brier_score(true_pa2, pa2))
                acc2[mn]["brier_pp2"].append(brier_score(true_pp2, pp2))

        def _summ(acc_d):
            res_d = {}
            for mn in methods:
                res_d[mn] = {
                    "n_params": int(param_counts[mn]),
                    "mean_fit_sec": round(float(np.mean(fit_secs[mn])), 3),
                }
                for mk, mv in acc_d[mn].items():
                    digits = 4 if ("brier" in mk or "ll_" in mk) else 2
                    res_d[mn][mk] = round(float(np.mean(mv)), digits)
            return res_d

        out[bname] = {
            "M": M, "T": T, "N": N, "n_reps": n_reps,
            "full5_from_n2": _summ(acc5),
            "heldout3_from_n2": _summ(acc3),
            "heldout2_from_n2": _summ(acc2),
        }
    return out


# --- Part C3: SWE-Py Headline Contrast Recovery at n=2 (30 splits, matching m27) ---
def run_part_c3_headline_n2(swe_py_tuple, n_splits=30, seed=2026):
    models, tasks, m_idx, t_idx, Y5 = swe_py_tuple
    M, T, N = len(models), len(tasks), len(Y5)
    m_map = {m: i for i, m in enumerate(models)}
    targets = ["gpt-5.6-sol", "glm-5.2", "minimax-m3"]

    methods = [
        "PlugIn_n2",
        "LogitNormal_IRT_Post",
        "Single_BB_IRT_Global_Post",
        "Single_BB_IRT_Model_Post",
        "ModelOnly_BetaMix_K1_Post",
        "ModelOnly_BetaMix_K2_Post",
        "ModelOnly_BetaMix_K3_Post",
        "IRT_BetaMix_LocScale_K2_Post",
    ]
    rec = {tm: {meth: {"pa5": [], "pp5": []} for meth in methods} for tm in targets}
    gap_rec = {meth: [] for meth in methods}
    rng = np.random.default_rng(seed)

    for _ in range(n_splits):
        idx2 = np.array([rng.choice(5, size=2, replace=False) for _ in range(N)])
        k2 = np.array([Y5[i, idx2[i]].sum() for i in range(N)], dtype=float)
        n2 = np.full(N, 2.0)

        p2 = k2 / 2.0
        preds = {"PlugIn_n2": (1.0 - (1.0 - p2) ** 5, p2 ** 5)}

        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        th_ln, b_ln, sig_ln = fit_logit_normal_irt(m_idx, t_idx, k2, n2, M, T, init_th=th_b, init_b=b_b)
        pmf3_ln, _ = logit_normal_pmf(th_ln[m_idx] - b_ln[t_idx], sig_ln, 3, k_obs=k2, n_obs=n2)
        preds["LogitNormal_IRT_Post"] = (np.where(k2 >= 1, 1.0, 1.0 - pmf3_ln[:, 0]), np.where(k2 == 2, pmf3_ln[:, 3], 0.0))

        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
        rho_g = float(expit(np.clip(a0_g, -8.0, 8.0)))
        Mg = (1.0 - rho_g) / rho_g
        pg = expit(th_g[m_idx] - b_g[t_idx])
        ag, bg = pg * Mg + k2, (1.0 - pg) * Mg + (2.0 - k2)
        preds["Single_BB_IRT_Global_Post"] = (np.where(k2 >= 1, 1.0, 1.0 - beta_ratio(ag, bg, 0.0, 3.0)), np.where(k2 == 2, beta_ratio(ag, bg, 3.0, 0.0), 0.0))

        th_m, b_m, a0_m, um_m, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="model", lam_u=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g)
        rho_m = np.clip(expit(np.clip(a0_m + um_m[m_idx], -8.0, 8.0)), 1e-4, 0.99)
        Mm = (1.0 - rho_m) / rho_m
        pm = expit(th_m[m_idx] - b_m[t_idx])
        am, bm = pm * Mm + k2, (1.0 - pm) * Mm + (2.0 - k2)
        preds["Single_BB_IRT_Model_Post"] = (np.where(k2 >= 1, 1.0, 1.0 - beta_ratio(am, bm, 0.0, 3.0)), np.where(k2 == 2, beta_ratio(am, bm, 3.0, 0.0), 0.0))

        for K_mix in (1, 2, 3):
            mn = f"ModelOnly_BetaMix_K{K_mix}_Post"
            pa_arr = np.zeros(N)
            pp_arr = np.zeros(N)
            for tm in targets:
                mm = m_idx == m_map[tm]
                w_c, a_c, b_c = fit_marginal_beta_mixture(k2[mm], n2[mm], K=K_mix)
                p3, _ = marginal_beta_mixture_pmf(w_c, a_c, b_c, 3, k_obs=k2[mm], n_obs=n2[mm])
                pa_arr[mm] = np.where(k2[mm] >= 1, 1.0, 1.0 - p3[:, 0])
                pp_arr[mm] = np.where(k2[mm] == 2, p3[:, 3], 0.0)
            preds[mn] = (pa_arr, pp_arr)

        th_x, b_x, w_x, del_x, rho_x = fit_irt_beta_mixture(m_idx, t_idx, k2, n2, M, T, K=2, allow_shift=True, init_th=th_g, init_b=b_g, init_a0=a0_g)
        pmf3_x, _ = irt_beta_mixture_pmf(th_x[m_idx] - b_x[t_idx], w_x, del_x, rho_x, 3, k_obs=k2, n_obs=n2)
        preds["IRT_BetaMix_LocScale_K2_Post"] = (np.where(k2 >= 1, 1.0, 1.0 - pmf3_x[:, 0]), np.where(k2 == 2, pmf3_x[:, 3], 0.0))

        for meth, (pa, pp) in preds.items():
            for tm in targets:
                mm = m_idx == m_map[tm]
                rec[tm][meth]["pa5"].append(float(pa[mm].mean()) * 100.0)
                rec[tm][meth]["pp5"].append(float(pp[mm].mean()) * 100.0)
            gap_rec[meth].append(rec["gpt-5.6-sol"][meth]["pp5"][-1] - rec["glm-5.2"][meth]["pp5"][-1])

    out = {"n_splits": n_splits, "recovered_n2": {}, "gpt_minus_glm_pass_pow5_gap_pp": {}}
    for tm in targets:
        out["recovered_n2"][tm] = {
            meth: {
                "pa5_mean": round(float(np.mean(rec[tm][meth]["pa5"])), 1),
                "pa5_sd": round(float(np.std(rec[tm][meth]["pa5"])), 1),
                "pp5_mean": round(float(np.mean(rec[tm][meth]["pp5"])), 1),
                "pp5_sd": round(float(np.std(rec[tm][meth]["pp5"])), 1),
            }
            for meth in methods
        }
    for meth in methods:
        arr = np.asarray(gap_rec[meth])
        out["gpt_minus_glm_pass_pow5_gap_pp"][meth] = {
            "mean_pp": round(float(arr.mean()), 1),
            "sd_pp": round(float(arr.std()), 1),
            "frac_correct_sign": round(float((arr > 0.0).mean()), 3),
        }
    return out


def main():
    t_start = time.time()
    print("[0/4] Verifying analytical gradients for LogitNormal IRT & Beta Mixtures...")
    grad_errs = verify_new_analytical_gradients()
    print("  Gradient checks PASS:", grad_errs)

    print("[1/4] Loading deduplicated Paper 1 datasets...")
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()

    datasets = {
        "TB2_terminus2": extract_exact5_matrix(tb2_t2, "model_norm", "task_name"),
        "SWE_Py":        extract_exact5_matrix(swe_py, "canonical_model", "instance_id"),
        "SWE_Multi":     extract_exact5_matrix(swe_multi, "canonical_model", "instance_id"),
    }
    for b, (ms, ts, mi, ti, Y5) in datasets.items():
        print(f"  Loaded {b}: M={len(ms)}, T={len(ts)}, N={len(Y5)}")

    print("\n[2/4] Running Part (A): SWE-Py Headline Contrast Uncertainty (10,000x Bootstrap & Perm)...")
    part_a = run_part_a_headline_uncertainty(swe_py, n_boot=10000, n_perm=10000, seed=20261216)
    c_main = part_a["paired_contrasts"]["gpt-5.6-sol_vs_glm-5.2"]
    print(f"  gpt-5.6-sol vs glm-5.2 (T={c_main['n_common_tasks']} common tasks):")
    for mk in ["pass1", "pass5", "pass_pow5", "spread_pa5_minus_pp5"]:
        m = c_main["metrics"][mk]
        extra = f" McNemar p={m['mcnemar_exact_p_2sided']:.2e} {m['mcnemar_table']}" if "mcnemar_exact_p_2sided" in m else ""
        print(f"    {mk:22s}: diff={m['diff_A_minus_B_pp']:+6.2f} pp, 95% CI {m['boot_ci95_pp']}, perm p={m['paired_perm_p_2sided']:.2e}, t={m['paired_t_stat']:+.2f} (p={m['paired_t_p_2sided']:.2e}), wilcox p={m['wilcoxon_p_2sided']:.2e}{extra}")
    print(f"    Joint boot P(pass^5>0 & pass@5<0) = {c_main['joint_boot_prob_decision_reversal']*100:.2f}%")

    print("\n[3/4] Running Part (B): TB2 4,952 Duplicate Forensics & Dedup Key Sensitivity...")
    part_b = run_part_b_tb2_forensics()
    f_b = part_b["forensics"]
    print(f"  Raw rows={f_b['raw_total_rows']}, trial_name dup={f_b['trial_name_duplicates_dropped']}, phys dup={f_b['paper_phys_key_duplicates_dropped']}, exact_set_eq={f_b['exact_row_set_equality_phys_vs_trial_name']} (FP={f_b['fp_phys_vs_trial_name']}, FN={f_b['fn_phys_vs_trial_name']})")
    print("  Sensitivity on TB2 terminus-2:")
    for vk, vv in part_b["sensitivity_terminus2"].items():
        if "rho_mle_ge5" not in vv:
            print(f"    {vk:42s}: drops={vv['rows_dropped_total']} ({vv['note'][:60]}...)")
            continue
        cv = vv["cv5_ge5"]
        n2bb = vv["n2_to_5_15splits"]["IRT_BB_Post"]
        print(f"    {vk:42s}: N5={vv['n_cells_ge5']:4d}, rho_ge4={vv['rho_mle_ge4']:.4f}, rho_ge5={vv['rho_mle_ge5']:.4f} | BinBias={cv['binom_bias_pa5_pp']:+5.2f}/{cv['binom_bias_pp5_pp']:+5.2f}pp | BB_Post n2->5 MAE={n2bb['mae_pa5_pp']:.2f}/{n2bb['mae_pp5_pp']:.2f}pp")

    print("\n[4/4] Running Part (C): Beta Mixture (K=2,3) & LogitNormal vs Single BB IRT...")
    print("  [C1] 5-Fold Zero-Trial Held-Out Cell CV (seed=42)...")
    part_c1 = run_part_c1_cv5(datasets)
    for b, bd in part_c1.items():
        print(f"  === C1 5-Fold CV: {b} (M={bd['M']}, T={bd['T']}, N={bd['N']}) ===")
        for mn, mv in bd["models"].items():
            print(f"    {mn:26s} P={mv['n_params']:3d} t={mv['mean_fit_sec_per_fold']:5.2f}s | LL={mv['oof_total_ll']:8.1f} (dBB={mv['delta_ll_vs_bb_global']:+6.1f}) | TVD={mv['hist_tvd_pct']:5.2f}% | Bias={mv['bias_pa5_pp']:+5.2f}/{mv['bias_pp5_pp']:+5.2f} | MAE={mv['mae_pa5_pp']:4.2f}/{mv['mae_pp5_pp']:4.2f} | Brier={mv['brier_pa5']:.4f}/{mv['brier_pp5']:.4f} | TailECE(^5/0)={mv['tail_ece_pp5_pct']:.2f}/{mv['tail_ece_p0_pct']:.2f}%")

    print("\n  [C2] n=2 -> 5 Full-5 & Disjoint Held-Out k=3 / k=2 (15 splits, seed=2026)...")
    part_c2 = run_part_c2_n2_to_5(datasets, n_reps=15, seed=2026)
    for b, bd in part_c2.items():
        print(f"  === C2 n=2->5 Full-5 & Held-Out k=3: {b} ===")
        for mn in bd["full5_from_n2"]:
            f5 = bd["full5_from_n2"][mn]
            h3 = bd["heldout3_from_n2"][mn]
            print(f"    {mn:28s} P={f5['n_params']:3d} t={f5['mean_fit_sec']:5.2f}s | F5 Bias={f5['bias_pa5_pp']:+5.2f}/{f5['bias_pp5_pp']:+5.2f} MAE={f5['mae_pa5_pp']:4.2f}/{f5['mae_pp5_pp']:4.2f} Brier={f5['brier_pa5']:.4f}/{f5['brier_pp5']:.4f} | HO3 LL={h3['ho3_ll_per_cell']:.4f} TVD={h3['ho3_tvd_pct']:4.2f}% Brier={h3['brier_pa3']:.4f}/{h3['brier_pp3']:.4f}")

    print("\n  [C3] SWE-Py Headline Contrast Recovery at n=2 (30 splits, seed=2026)...")
    part_c3 = run_part_c3_headline_n2(datasets["SWE_Py"], n_splits=30, seed=2026)
    for meth, gd in part_c3["gpt_minus_glm_pass_pow5_gap_pp"].items():
        g_m = part_c3["recovered_n2"]["gpt-5.6-sol"][meth]
        l_m = part_c3["recovered_n2"]["glm-5.2"][meth]
        print(f"    {meth:28s}: gpt^5={g_m['pp5_mean']:4.1f}+-{g_m['pp5_sd']:3.1f}, glm^5={l_m['pp5_mean']:4.1f}+-{l_m['pp5_sd']:3.1f} | gap={gd['mean_pp']:+5.1f}+-{gd['sd_pp']:3.1f}pp (signOK={gd['frac_correct_sign']*100:.1f}%)")

    out = {
        "gradient_checks": grad_errs,
        "PartA_Headline_Contrast_Uncertainty": part_a,
        "PartB_TB2_Forensics_and_Dedup_Sensitivity": part_b,
        "PartC1_BetaMix_vs_BB_5Fold_CV": part_c1,
        "PartC2_BetaMix_vs_BB_n2_to_5_and_HeldOut": part_c2,
        "PartC3_BetaMix_vs_BB_Headline_n2": part_c3,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    out_path = P1 / "m29_reviewer_lock_v2.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {out_path} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
