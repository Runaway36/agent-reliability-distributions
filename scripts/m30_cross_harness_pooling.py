# -*- coding: utf-8 -*-
"""
m30_cross_harness_pooling.py
Zero-API-cost offline experiment welding Section 3 (cross-harness shifts) to Section 4
(fixed-harness Beta-Binomial IRT) on TB2 Open-4 (terminus-2, mini-swe-agent, openhands, claude-code).

Tests whether additive cross-harness pooling (theta_m + gamma_s - b_t, Bulut-style explanatory IRT + BB)
or cross-harness parameter transfer (terminus-2 -> target harness + oracle scalar gamma_s) can replace
conditioning on a fixed harness.

Experiments (all on exact-n=5 physically deduplicated cells from m14b.load_datasets()):
  Exp 1: 5-Fold Zero-Trial Held-Out Cell CV on TB2 Open-4 (nested hierarchy):
         (A) Pooled_NoHarness_BB       : theta_m - b_t, global rho
         (B) Pooled_Additive_BB        : theta_m + gamma_s - b_t, global rho
         (B2) Pooled_Additive_BB_RhoS  : theta_m + gamma_s - b_t, harness-specific rho_s
         (C) Pooled_MxH_SharedTask_BB  : theta_{m,s} - b_t, harness-specific rho_s (tests M x H only)
         (D) Fixed_Harness_BB          : theta_{m,s} - b_{s,t}, harness-specific rho_s (Section 4 protocol)
         Evaluates OOF BB LL (plus 2-way clustered t/p), fitted rho, cell Brier (pass@1/@5/^5),
         histogram TVD, and aggregate (model, harness) leaderboard MAE.
  Exp 2: Low-Budget n=2 -> 5 Full-5 Completion & Strictly Disjoint Held-Out k=3 (15 splits, seed=2026)
         comparing Pooled_Additive_BB (Prior & Post) vs Fixed_Harness_BB (Prior & Post) on TB2 Open-4.
  Exp 3: Cross-Harness Transfer (Fit on terminus-2 -> Predict mini-swe-agent / openhands / claude-code
         on shared models, with best-case oracle scalar gamma_s) vs In-Harness 5-fold CV and n=2 Post.

Output: paper1_agent_reliability/m30_cross_harness_pooling.json (UTF-8 without BOM)
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import digamma, expit, gammaln
from scipy.stats import t as student_t

warnings.filterwarnings("ignore")

P1 = Path(__file__).resolve().parent.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

import scripts.m14b_betabinomial_stability_rasch as m14b

OPEN4 = ["terminus-2", "mini-swe-agent", "openhands", "claude-code"]


# =============================================================================
# Core Beta-Binomial Helpers
# =============================================================================
def bb_logpmf(k, n, p, rho):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    rho = np.clip(rho, 1e-6, 0.999)
    nu = (1.0 - rho) / rho
    a = p * nu
    b = (1.0 - p) * nu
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


def bb_logpmf_ab(k, n, a, b):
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


def bb_pmf_ab(n_val, a, b):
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


def bb_pass_probs_ab(a, b, k_target):
    a = np.clip(a, 1e-6, 1e6)
    b = np.clip(b, 1e-6, 1e6)
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


def fit_scalar_rho(k, n, p):
    def nll(logit_rho):
        rho = float(expit(np.clip(logit_rho, -10.0, 10.0)))
        return -float(np.sum(bb_logpmf(k, n, p, rho)))
    res = minimize_scalar(nll, bounds=(-8.0, 4.0), method="bounded")
    return float(expit(res.x))


def fit_linear_bb_joint(X, k, n, l2=0.1, s_idx=None, per_s_rho=False, S=1):
    """
    Joint MLE for linear-logit Beta-Binomial model:
      logit(p_i) = (X @ beta)_i,  rho_i = expit(eta) [or expit(eta_{s_i})]
    with analytical gradient and mild L2 penalty on beta (excluding intercept/first block? uniform L2 matching m14b).
    """
    N, D = X.shape
    n_rho = S if per_s_rho else 1

    # Warm start with Binomial L2 logistic regression
    def bin_obj(beta):
        z = np.clip(X @ beta, -18.0, 18.0)
        p = expit(z)
        nll = -np.sum(k * np.log(np.clip(p, 1e-12, 1.0)) + (n - k) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        pen = 0.5 * l2 * np.sum(beta ** 2)
        grad = X.T @ (n * p - k) + l2 * beta
        return float(nll + pen), grad

    res_bin = minimize(bin_obj, np.zeros(D), jac=True, method="L-BFGS-B", options={"maxiter": 400})
    beta0 = res_bin.x
    p0 = expit(np.clip(X @ beta0, -18.0, 18.0))
    if per_s_rho:
        eta0 = np.zeros(S)
        for s in range(S):
            msk = (s_idx == s)
            r_s = fit_scalar_rho(k[msk], n[msk], p0[msk]) if np.any(msk) else 0.2
            eta0[s] = np.log(np.clip(r_s, 1e-4, 0.99) / (1.0 - np.clip(r_s, 1e-4, 0.99)))
    else:
        r0 = fit_scalar_rho(k, n, p0)
        eta0 = np.array([np.log(np.clip(r0, 1e-4, 0.99) / (1.0 - np.clip(r0, 1e-4, 0.99)))])

    params0 = np.concatenate([beta0, eta0])

    def bb_obj(params):
        beta = params[:D]
        eta = np.clip(params[D:], -8.0, 4.0)
        z = np.clip(X @ beta, -15.0, 15.0)
        p = expit(z)
        rho_vec = expit(eta[s_idx]) if per_s_rho else np.full(N, float(expit(eta[0])))
        nu = (1.0 - rho_vec) / rho_vec
        a = np.clip(p * nu, 1e-6, 1e6)
        b = np.clip((1.0 - p) * nu, 1e-6, 1e6)

        # Negative log-likelihood (excluding constant log comb(n,k))
        nll = -np.sum(
            gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b)
            - gammaln(a) - gammaln(b) + gammaln(a + b)
        ) + 0.5 * l2 * np.sum(beta ** 2)

        # Analytical derivatives wrt a, b
        da = digamma(k + a) - digamma(n + a + b) - digamma(a) + digamma(a + b)
        db = digamma(n - k + b) - digamma(n + a + b) - digamma(b) + digamma(a + b)

        # dp/dz = p(1-p), da/dz = nu * p(1-p), db/dz = -nu * p(1-p)
        dL_dz = (da - db) * nu * p * (1.0 - p)
        grad_beta = -(X.T @ dL_dz) + l2 * beta

        # dnu/drho = -1 / rho^2, drho/deta = rho(1-rho) => dnu/deta = -(1-rho)/rho = -nu
        # da/deta = -a, db/deta = -b  (Wait: d(nu)/d(eta) = -1/rho^2 * rho(1-rho) = -(1-rho)/rho = -nu!)
        # Wait let's double-check: nu = exp(-eta)! Indeed: rho = 1/(1+e^{-eta}) => (1-rho)/rho = e^{-eta}!
        # So d(nu)/d(eta) = -nu, da/d(eta) = -a, db/d(eta) = -b!
        dL_deta = -(da * a + db * b)
        if per_s_rho:
            grad_eta = np.zeros(S)
            for s in range(S):
                msk = (s_idx == s)
                grad_eta[s] = -float(np.sum(dL_deta[msk]))
        else:
            grad_eta = np.array([-float(np.sum(dL_deta))])

        return float(nll), np.concatenate([grad_beta, grad_eta])

    res = minimize(bb_obj, params0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    beta = res.x[:D]
    rho_out = expit(np.clip(res.x[D:], -8.0, 4.0))
    return beta, rho_out


def two_way_cgm_t(diff_vec, c1_idx, c2_idx):
    """Cameron-Gelbach-Miller two-way clustered t-stat & two-sided p-value for mean(diff_vec) != 0."""
    d = np.asarray(diff_vec, dtype=float)
    N = len(d)
    mu = float(np.mean(d))
    r = d - mu

    def sum_sq_cluster(idx):
        s = {}
        for v, g in zip(r, idx):
            s[g] = s.get(g, 0.0) + v
        return sum(val * val for val in s.values()), len(s)

    v1, G1 = sum_sq_cluster(c1_idx)
    v2, G2 = sum_sq_cluster(c2_idx)
    v12 = float(np.sum(r ** 2))
    var_sum = max(v1 + v2 - v12, v12)
    se = np.sqrt(var_sum) / N
    t_val = mu / se if se > 1e-12 else 0.0
    df = max(min(G1, G2) - 1, 1)
    p_val = float(2.0 * student_t.sf(abs(t_val), df=df))
    return round(float(t_val), 2), float(f"{p_val:.3e}"), int(df)


def evaluate_predictions(k_true, n_val, p_pred, rho_pred, group_ids):
    """Comprehensive cell-level and aggregate (model, harness) leaderboard metrics."""
    nu = (1.0 - np.clip(rho_pred, 1e-6, 0.999)) / np.clip(rho_pred, 1e-6, 0.999)
    a = np.clip(p_pred, 1e-6, 1.0 - 1e-6) * nu
    b = (1.0 - np.clip(p_pred, 1e-6, 1.0 - 1e-6)) * nu

    ll_vec = bb_logpmf_ab(k_true, np.full(len(k_true), float(n_val)), a, b)
    pmf, _ = bb_pmf_ab(n_val, a, b)
    emp_hist = np.bincount(k_true.astype(int), minlength=n_val + 1) / len(k_true)
    pred_hist = pmf.mean(axis=0)
    tvd = 0.5 * float(np.sum(np.abs(emp_hist - pred_hist)))

    pred_pa5 = 1.0 - pmf[:, 0]
    pred_pp5 = pmf[:, n_val]
    obs_pa1 = k_true / float(n_val)
    obs_pa5 = (k_true >= 1).astype(float)
    obs_pp5 = (k_true == n_val).astype(float)

    # Cell Brier
    brier_p1 = float(np.mean((obs_pa1 - p_pred) ** 2))
    brier_pa5 = float(np.mean((obs_pa5 - pred_pa5) ** 2))
    brier_pp5 = float(np.mean((obs_pp5 - pred_pp5) ** 2))

    # Signed bias (pp)
    bias_pa5 = 100.0 * float(np.mean(pred_pa5 - obs_pa5))
    bias_pp5 = 100.0 * float(np.mean(pred_pp5 - obs_pp5))

    # Aggregate leaderboard MAE across (model, harness) groups
    uniq_g = sorted(set(group_ids))
    mae_pa1_list, mae_pa5_list, mae_pp5_list = [], [], []
    for g in uniq_g:
        msk = (group_ids == g)
        mae_pa1_list.append(abs(float(p_pred[msk].mean() - obs_pa1[msk].mean())))
        mae_pa5_list.append(abs(float(pred_pa5[msk].mean() - obs_pa5[msk].mean())))
        mae_pp5_list.append(abs(float(pred_pp5[msk].mean() - obs_pp5[msk].mean())))

    return {
        "total_ll": round(float(np.sum(ll_vec)), 2),
        "mean_ll_per_cell": round(float(np.mean(ll_vec)), 4),
        "brier_pass1": round(brier_p1, 5),
        "brier_pass_at_5": round(brier_pa5, 5),
        "brier_pass_pow_5": round(brier_pp5, 5),
        "hist_tvd_pct": round(100.0 * tvd, 2),
        "bias_pa5_pp": round(bias_pa5, 2),
        "bias_pp5_pp": round(bias_pp5, 2),
        "lb_mae_pass1_pp": round(100.0 * float(np.mean(mae_pa1_list)), 2),
        "lb_mae_pa5_pp": round(100.0 * float(np.mean(mae_pa5_list)), 2),
        "lb_mae_pp5_pp": round(100.0 * float(np.mean(mae_pp5_list)), 2),
        "_ll_vec": ll_vec,
    }


def make_design_matrix(spec, m_idx, s_idx, t_idx, M, S, T, ms_idx=None, MS=0, st_idx=None, ST=0):
    """Build exact design matrix X for each candidate specification."""
    N = len(m_idx)
    rows = np.arange(N)
    if spec == "A_Pooled_NoHarness":
        X = np.zeros((N, M + T))
        X[rows, m_idx] = 1.0
        X[rows, M + t_idx] = -1.0
        return X
    elif spec == "B_Pooled_Additive":
        # theta_m + gamma_s - b_t (anchor gamma_0 = 0, terminus-2)
        X = np.zeros((N, M + (S - 1) + T))
        X[rows, m_idx] = 1.0
        for s in range(1, S):
            X[s_idx == s, M + s - 1] = 1.0
        X[rows, M + (S - 1) + t_idx] = -1.0
        return X
    elif spec == "C_MxH_SharedTask":
        # theta_{m,s} - b_t (harness-specific model ability, pooled task difficulty b_t)
        X = np.zeros((N, MS + T))
        X[rows, ms_idx] = 1.0
        X[rows, MS + t_idx] = -1.0
        return X
    elif spec == "D_Fixed_Harness":
        # theta_{m,s} - b_{s,t} (completely separate Rasch model per fixed harness)
        X = np.zeros((N, MS + ST))
        X[rows, ms_idx] = 1.0
        X[rows, MS + st_idx] = -1.0
        return X
    raise ValueError(spec)


# =============================================================================
# Main Script
# =============================================================================
def main():
    t0 = time.time()
    print("[1/4] Loading physically deduplicated TB2 via m14b.load_datasets()...")
    tb2_dedup, _, _, _ = m14b.load_datasets()

    # Exact-n=5 cells on TB2 Open-4
    sub_all = tb2_dedup[(tb2_dedup["scaffold"].isin(OPEN4)) & (tb2_dedup["resolved"].notna())].copy()
    g_cnt = sub_all.groupby(["scaffold", "model_norm", "task_name"])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub = sub_all.set_index(["scaffold", "model_norm", "task_name"]).loc[valid_keys].reset_index()

    grouped = sub.groupby(["scaffold", "model_norm", "task_name"])["resolved"].apply(list).reset_index()
    grouped["k5"] = grouped["resolved"].apply(lambda lst: int(sum(lst)))
    Y5 = np.array(grouped["resolved"].tolist(), dtype=float)
    k5 = grouped["k5"].values.astype(float)
    n5 = np.full(len(grouped), 5.0)

    # Index maps (force terminus-2 to index 0)
    s_list = OPEN4
    s_map = {s: i for i, s in enumerate(s_list)}
    m_list = sorted(grouped["model_norm"].unique())
    m_map = {m: i for i, m in enumerate(m_list)}
    t_list = sorted(grouped["task_name"].unique())
    t_map = {t: i for i, t in enumerate(t_list)}

    s_idx = grouped["scaffold"].map(s_map).values
    m_idx = grouped["model_norm"].map(m_map).values
    t_idx = grouped["task_name"].map(t_map).values

    ms_keys = sorted(set(zip(grouped["model_norm"], grouped["scaffold"])))
    ms_map = {k: i for i, k in enumerate(ms_keys)}
    ms_idx = np.array([ms_map[(m, s)] for m, s in zip(grouped["model_norm"], grouped["scaffold"])])

    st_keys = sorted(set(zip(grouped["scaffold"], grouped["task_name"])))
    st_map = {k: i for i, k in enumerate(st_keys)}
    st_idx = np.array([st_map[(s, t)] for s, t in zip(grouped["scaffold"], grouped["task_name"])])

    M, S, T, MS, ST = len(m_list), len(s_list), len(t_list), len(ms_keys), len(st_keys)
    N = len(grouped)

    bridge_counts = grouped.groupby("model_norm")["scaffold"].nunique()
    n_bridge = int((bridge_counts >= 2).sum())
    per_s_summary = {}
    for si, s in enumerate(s_list):
        msk = (s_idx == si)
        per_s_summary[s] = {
            "cells": int(np.sum(msk)),
            "models": int(len(set(m_idx[msk]))),
            "tasks": int(len(set(t_idx[msk]))),
            "mean_pass1_pct": round(100.0 * float(np.mean(k5[msk] / 5.0)), 2),
        }
    print(f"TB2 Open-4 exact-n=5: N={N} cells, M={M} models ({n_bridge} bridge models), S={S} harnesses, T={T} tasks, MS={MS} (m,s) pairs")
    for s, info in per_s_summary.items():
        print(f"  {s:16s}: {info}")

    # =========================================================================
    # EXP 1: 5-Fold Zero-Trial Held-Out Cell CV on TB2 Open-4
    # =========================================================================
    print("\n[2/4] Exp 1: 5-Fold Zero-Trial Held-Out Cell CV across nested cross-harness models...")
    # Balanced stratified 5 folds within each (model, harness) pair so every (m,s) and (s,t) is present in train
    rng = np.random.default_rng(42)
    folds = np.zeros(N, dtype=int)
    for g in range(MS):
        idxs = np.where(ms_idx == g)[0]
        perm = rng.permutation(idxs)
        for pos, idx in enumerate(perm):
            folds[idx] = pos % 5

    # Check L2 regularization sensitivity lightly on Pooled_Additive vs Fixed_Harness (use l2=0.1 matching m14b default, also check l2=0.05, 0.25)
    l2_default = 0.1
    specs = [
        ("A_Pooled_NoHarness", False),
        ("B_Pooled_Additive", False),
        ("B2_Pooled_Additive_RhoS", True),
        ("C_MxH_SharedTask", True),
        ("D_Fixed_Harness", True),
    ]

    exp1_results = {}
    ll_vecs = {}
    full_rhos = {}

    for name, per_s_rho in specs:
        base_spec = "B_Pooled_Additive" if name == "B2_Pooled_Additive_RhoS" else name
        X_all = make_design_matrix(base_spec, m_idx, s_idx, t_idx, M, S, T, ms_idx, MS, st_idx, ST)

        # Full-data fit for fitted rho & AIC/BIC check
        beta_full, rho_full = fit_linear_bb_joint(X_all, k5, n5, l2=l2_default, s_idx=s_idx, per_s_rho=per_s_rho, S=S)
        full_rhos[name] = [round(float(r), 4) for r in rho_full]

        # 5-fold OOF predictions
        oof_p = np.zeros(N)
        oof_rho = np.zeros(N)
        fold_rhos = []
        for f in range(5):
            tr = (folds != f)
            te = (folds == f)
            beta_f, rho_f = fit_linear_bb_joint(
                X_all[tr], k5[tr], n5[tr], l2=l2_default, s_idx=s_idx[tr], per_s_rho=per_s_rho, S=S
            )
            oof_p[te] = expit(np.clip(X_all[te] @ beta_f, -15.0, 15.0))
            oof_rho[te] = rho_f[s_idx[te]] if per_s_rho else float(rho_f[0])
            fold_rhos.append(rho_f.tolist())

        metrics = evaluate_predictions(k5, 5, oof_p, oof_rho, ms_idx)
        ll_vecs[name] = metrics.pop("_ll_vec")
        metrics["full_fit_rho"] = full_rhos[name]
        metrics["oof_mean_rho"] = round(float(np.mean(oof_rho)), 4)
        if name == "B_Pooled_Additive":
            gamma_hat = {s_list[s]: round(float(beta_full[M + s - 1]), 4) for s in range(1, S)}
            metrics["full_fit_gamma_s_logit_vs_t2"] = gamma_hat
        exp1_results[name] = metrics
        print(
            f"  {name:24s} | rho={metrics['oof_mean_rho']:.4f} | OOF LL={metrics['total_ll']:9.2f} "
            f"| Brier(p1/@5/^5)={metrics['brier_pass1']:.4f}/{metrics['brier_pass_at_5']:.4f}/{metrics['brier_pass_pow_5']:.4f} "
            f"| TVD={metrics['hist_tvd_pct']:.2f}% | LB_MAE(@5/^5)={metrics['lb_mae_pa5_pp']:.2f}/{metrics['lb_mae_pp5_pp']:.2f} pp"
        )

    # Pairwise 2-way clustered tests vs D_Fixed_Harness (clustering on model_norm and task_name)
    exp1_contrasts = {}
    for cmp_name in ["A_Pooled_NoHarness", "B_Pooled_Additive", "B2_Pooled_Additive_RhoS", "C_MxH_SharedTask"]:
        diff = ll_vecs["D_Fixed_Harness"] - ll_vecs[cmp_name]
        t_val, p_val, df_val = two_way_cgm_t(diff, m_idx, t_idx)
        # Also evaluate strictly on the 18 bridge models (where cross-harness pooling actually links models!)
        bridge_set = set(m_map[m] for m in bridge_counts[bridge_counts >= 2].index)
        b_msk = np.array([mi in bridge_set for mi in m_idx])
        t_b, p_b, df_b = two_way_cgm_t(diff[b_msk], m_idx[b_msk], t_idx[b_msk])
        exp1_contrasts[f"D_Fixed_vs_{cmp_name}"] = {
            "delta_oof_ll_all": round(float(np.sum(diff)), 2),
            "delta_ll_per_cell_all": round(float(np.mean(diff)), 4),
            "two_way_cgm_t_all": t_val,
            "two_way_cgm_p_all": p_val,
            "df_all": df_val,
            "delta_oof_ll_bridges_only": round(float(np.sum(diff[b_msk])), 2),
            "n_bridge_cells": int(np.sum(b_msk)),
            "two_way_cgm_t_bridges": t_b,
            "two_way_cgm_p_bridges": p_b,
        }
        print(
            f"  Contrast D_Fixed - {cmp_name:23s}: dLL={np.sum(diff):+7.2f} (2-way t={t_val:5.2f}, p={p_val:.2e}) "
            f"| bridges-only dLL={np.sum(diff[b_msk]):+7.2f} (t={t_b:5.2f}, p={p_b:.2e})"
        )

    # Also check L2 regularization sweep (0.01, 0.1, 0.5, 1.0) on B_Pooled_Additive vs D_Fixed_Harness
    l2_sens = {}
    X_B = make_design_matrix("B_Pooled_Additive", m_idx, s_idx, t_idx, M, S, T, ms_idx, MS, st_idx, ST)
    X_D = make_design_matrix("D_Fixed_Harness", m_idx, s_idx, t_idx, M, S, T, ms_idx, MS, st_idx, ST)
    for l2_val in [0.02, 0.1, 0.5, 1.0]:
        oof_pB, oof_rB = np.zeros(N), np.zeros(N)
        oof_pD, oof_rD = np.zeros(N), np.zeros(N)
        for f in range(5):
            tr, te = (folds != f), (folds == f)
            bB, rB = fit_linear_bb_joint(X_B[tr], k5[tr], n5[tr], l2=l2_val, s_idx=s_idx[tr], per_s_rho=False, S=S)
            oof_pB[te] = expit(np.clip(X_B[te] @ bB, -15.0, 15.0))
            oof_rB[te] = float(rB[0])
            bD, rD = fit_linear_bb_joint(X_D[tr], k5[tr], n5[tr], l2=l2_val, s_idx=s_idx[tr], per_s_rho=True, S=S)
            oof_pD[te] = expit(np.clip(X_D[te] @ bD, -15.0, 15.0))
            oof_rD[te] = rD[s_idx[te]]
        mB = evaluate_predictions(k5, 5, oof_pB, oof_rB, ms_idx)
        mD = evaluate_predictions(k5, 5, oof_pD, oof_rD, ms_idx)
        l2_sens[str(l2_val)] = {
            "B_oof_ll": mB["total_ll"], "B_rho": round(float(np.mean(oof_rB)), 4), "B_brier_pa5": mB["brier_pass_at_5"],
            "D_oof_ll": mD["total_ll"], "D_rho": round(float(np.mean(oof_rD)), 4), "D_brier_pa5": mD["brier_pass_at_5"],
            "delta_ll_D_minus_B": round(mD["total_ll"] - mB["total_ll"], 2),
        }
    print("  L2 sensitivity (D_Fixed - B_Additive dLL):", {k: v["delta_ll_D_minus_B"] for k, v in l2_sens.items()})

    # =========================================================================
    # EXP 2: Low-Budget n=2 -> 5 & Strictly Disjoint Held-Out k=3 (15 splits)
    # =========================================================================
    print("\n[3/4] Exp 2: n=2 -> 5 Full-5 Recovery & Disjoint Held-Out k=3 (15 splits, seed=2026)...")
    rng2 = np.random.default_rng(2026)
    n_splits = 15
    exp2_accum = {
        k: {m: [] for m in [
            "rho", "full5_mae_pa5_pp", "full5_mae_pp5_pp", "full5_brier_pa5", "full5_brier_pp5",
            "ho3_ll", "ho3_brier_pa3", "ho3_brier_pp3", "ho3_mae_pa3_pp", "ho3_mae_pp3_pp", "ho3_tvd_pct"
        ]}
        for k in ["B_Additive_Prior", "B_Additive_Post", "C_MxH_Post", "D_Fixed_Prior", "D_Fixed_Post"]
    }

    X_C = make_design_matrix("C_MxH_SharedTask", m_idx, s_idx, t_idx, M, S, T, ms_idx, MS, st_idx, ST)
    n2_vec = np.full(N, 2.0)
    n3_vec = np.full(N, 3.0)
    obs_pa5 = (k5 >= 1).astype(float)
    obs_pp5 = (k5 == 5).astype(float)

    for sp in range(n_splits):
        # For each cell, randomly choose 2 trials as observed and 3 as disjoint held-out
        k2 = np.zeros(N)
        k3 = np.zeros(N)
        for i in range(N):
            perm = rng2.permutation(5)
            k2[i] = float(np.sum(Y5[i, perm[:2]]))
            k3[i] = float(np.sum(Y5[i, perm[2:]]))
        obs_pa3 = (k3 >= 1).astype(float)
        obs_pp3 = (k3 == 3).astype(float)
        emp_h3 = np.bincount(k3.astype(int), minlength=4) / N

        # Fit B (Additive), C (MxH), D (Fixed Harness) strictly on n=2 data
        bB, rB = fit_linear_bb_joint(X_B, k2, n2_vec, l2=l2_default, s_idx=s_idx, per_s_rho=False, S=S)
        pB = expit(np.clip(X_B @ bB, -15.0, 15.0))
        rhoB = np.full(N, float(rB[0]))

        bC, rC = fit_linear_bb_joint(X_C, k2, n2_vec, l2=l2_default, s_idx=s_idx, per_s_rho=True, S=S)
        pC = expit(np.clip(X_C @ bC, -15.0, 15.0))
        rhoC = rC[s_idx]

        bD, rD = fit_linear_bb_joint(X_D, k2, n2_vec, l2=l2_default, s_idx=s_idx, per_s_rho=True, S=S)
        pD = expit(np.clip(X_D @ bD, -15.0, 15.0))
        rhoD = rD[s_idx]

        def record_arm(arm_name, p_prior, rho_vec, use_post):
            nu = (1.0 - np.clip(rho_vec, 1e-6, 0.999)) / np.clip(rho_vec, 1e-6, 0.999)
            a0 = np.clip(p_prior, 1e-6, 1.0 - 1e-6) * nu
            b0 = (1.0 - np.clip(p_prior, 1e-6, 1.0 - 1e-6)) * nu
            if use_post:
                a_use = a0 + k2
                b_use = b0 + (2.0 - k2)
                # Full-5 completion predictions (k5 = k2 + k3)
                pa3_rem, pp3_rem = bb_pass_probs_ab(a_use, b_use, 3.0)
                pred_pa5 = np.where(k2 >= 1, 1.0, pa3_rem)
                pred_pp5 = np.where(k2 == 2, pp3_rem, 0.0)
            else:
                a_use, b_use = a0, b0
                pred_pa5, pred_pp5 = bb_pass_probs_ab(a0, b0, 5.0)

            # Disjoint held-out k=3 predictions
            pa3_ho, pp3_ho = bb_pass_probs_ab(a_use, b_use, 3.0)
            ho3_ll = float(np.sum(bb_logpmf_ab(k3, n3_vec, a_use, b_use)))
            pmf3, _ = bb_pmf_ab(3, a_use, b_use)
            ho3_tvd = 0.5 * float(np.sum(np.abs(emp_h3 - pmf3.mean(axis=0))))

            # Group MAEs across MS (model, harness) leaderboard entries
            m_pa5, m_pp5, m_pa3, m_pp3 = [], [], [], []
            for g in range(MS):
                msk = (ms_idx == g)
                m_pa5.append(abs(float(pred_pa5[msk].mean() - obs_pa5[msk].mean())))
                m_pp5.append(abs(float(pred_pp5[msk].mean() - obs_pp5[msk].mean())))
                m_pa3.append(abs(float(pa3_ho[msk].mean() - obs_pa3[msk].mean())))
                m_pp3.append(abs(float(pp3_ho[msk].mean() - obs_pp3[msk].mean())))

            d = exp2_accum[arm_name]
            d["rho"].append(float(np.mean(rho_vec)))
            d["full5_mae_pa5_pp"].append(100.0 * float(np.mean(m_pa5)))
            d["full5_mae_pp5_pp"].append(100.0 * float(np.mean(m_pp5)))
            d["full5_brier_pa5"].append(float(np.mean((obs_pa5 - pred_pa5) ** 2)))
            d["full5_brier_pp5"].append(float(np.mean((obs_pp5 - pred_pp5) ** 2)))
            d["ho3_ll"].append(ho3_ll)
            d["ho3_brier_pa3"].append(float(np.mean((obs_pa3 - pa3_ho) ** 2)))
            d["ho3_brier_pp3"].append(float(np.mean((obs_pp3 - pp3_ho) ** 2)))
            d["ho3_mae_pa3_pp"].append(100.0 * float(np.mean(m_pa3)))
            d["ho3_mae_pp3_pp"].append(100.0 * float(np.mean(m_pp3)))
            d["ho3_tvd_pct"].append(100.0 * ho3_tvd)

        record_arm("B_Additive_Prior", pB, rhoB, False)
        record_arm("B_Additive_Post", pB, rhoB, True)
        record_arm("C_MxH_Post", pC, rhoC, True)
        record_arm("D_Fixed_Prior", pD, rhoD, False)
        record_arm("D_Fixed_Post", pD, rhoD, True)

    exp2_summary = {}
    for arm, d in exp2_accum.items():
        exp2_summary[arm] = {k: round(float(np.mean(v)), 4) for k, v in d.items()}
        exp2_summary[arm]["ho3_ll_sd"] = round(float(np.std(d["ho3_ll"], ddof=1)), 2)
        print(
            f"  {arm:18s} | rho={exp2_summary[arm]['rho']:.4f} "
            f"| Full5 MAE(@5/^5)={exp2_summary[arm]['full5_mae_pa5_pp']:.2f}/{exp2_summary[arm]['full5_mae_pp5_pp']:.2f} pp "
            f"| Full5 Brier={exp2_summary[arm]['full5_brier_pa5']:.4f}/{exp2_summary[arm]['full5_brier_pp5']:.4f} "
            f"| HO-k3 LL={exp2_summary[arm]['ho3_ll']:.1f} | HO-k3 Brier={exp2_summary[arm]['ho3_brier_pa3']:.4f}/{exp2_summary[arm]['ho3_brier_pp3']:.4f}"
        )

    # =========================================================================
    # EXP 3: Direct Cross-Harness Parameter Transfer (terminus-2 -> target)
    # =========================================================================
    print("\n[4/4] Exp 3: Cross-Harness Transfer (Fit on terminus-2 -> Predict Target Harnesses)...")
    t2_msk = (s_idx == 0)
    t2_models = sorted(set(m_idx[t2_msk]))
    t2_m_map = {m: i for i, m in enumerate(t2_models)}
    M_t2 = len(t2_models)
    X_t2 = np.zeros((int(np.sum(t2_msk)), M_t2 + T))
    rows_t2 = np.arange(int(np.sum(t2_msk)))
    X_t2[rows_t2, [t2_m_map[m] for m in m_idx[t2_msk]]] = 1.0
    X_t2[rows_t2, M_t2 + t_idx[t2_msk]] = -1.0
    beta_t2, rho_t2_arr = fit_linear_bb_joint(X_t2, k5[t2_msk], n5[t2_msk], l2=l2_default)
    theta_t2 = beta_t2[:M_t2]
    b_t2 = beta_t2[M_t2:]
    rho_t2 = float(rho_t2_arr[0])

    exp3_results = {"source_harness": "terminus-2", "source_cells": int(np.sum(t2_msk)), "source_rho": round(rho_t2, 4), "targets": {}}

    for target_si, target_s in enumerate(s_list[1:], start=1):
        # Shared models present in BOTH terminus-2 and target_s
        tgt_msk_all = (s_idx == target_si)
        shared_m = sorted(set(m_idx[tgt_msk_all]) & set(t2_models))
        sh_msk = tgt_msk_all & np.isin(m_idx, shared_m)
        k_sh = k5[sh_msk]
        n_sh = n5[sh_msk]
        m_sh = m_idx[sh_msk]
        t_sh = t_idx[sh_msk]
        N_sh = len(k_sh)

        z_raw = np.array([theta_t2[t2_m_map[mi]] - b_t2[ti] for mi, ti in zip(m_sh, t_sh)])

        # (1) Zero-shot raw transfer (gamma_s = 0)
        p_tr0 = expit(np.clip(z_raw, -15.0, 15.0))
        res_rho_tr0 = fit_scalar_rho(k_sh, n_sh, p_tr0)
        m_tr0 = evaluate_predictions(k_sh, 5, p_tr0, np.full(N_sh, rho_t2), m_sh)
        ll_tr0 = m_tr0.pop("_ll_vec")
        m_tr0["residual_rho_mle"] = round(res_rho_tr0, 4)

        # (2) Oracle scalar additive shift gamma_s fitted on target (best-case additive transfer!)
        def nll_gamma(g):
            p_g = expit(np.clip(z_raw + g, -15.0, 15.0))
            return -float(np.sum(bb_logpmf(k_sh, n_sh, p_g, rho_t2)))
        opt_g = minimize_scalar(nll_gamma, bounds=(-4.0, 4.0), method="bounded")
        gamma_oracle = float(opt_g.x)
        p_tr_g = expit(np.clip(z_raw + gamma_oracle, -15.0, 15.0))
        res_rho_trg = fit_scalar_rho(k_sh, n_sh, p_tr_g)
        m_tr_g = evaluate_predictions(k_sh, 5, p_tr_g, np.full(N_sh, rho_t2), m_sh)
        ll_trg = m_tr_g.pop("_ll_vec")
        m_tr_g["oracle_gamma_s_logit"] = round(gamma_oracle, 4)
        m_tr_g["residual_rho_mle"] = round(res_rho_trg, 4)

        # (3) Target in-harness 5-fold OOF CV (exact same cells sh_msk, extracted from Exp 1 D_Fixed_Harness OOF!)
        # Re-run strictly inside target_s alone so zero leakage from terminus-2!
        tgt_models_all = sorted(set(m_idx[tgt_msk_all]))
        tm_map = {m: i for i, m in enumerate(tgt_models_all)}
        N_tgt = int(np.sum(tgt_msk_all))
        X_tgt = np.zeros((N_tgt, len(tgt_models_all) + T))
        r_tgt = np.arange(N_tgt)
        X_tgt[r_tgt, [tm_map[m] for m in m_idx[tgt_msk_all]]] = 1.0
        X_tgt[r_tgt, len(tgt_models_all) + t_idx[tgt_msk_all]] = -1.0
        k_tgt = k5[tgt_msk_all]
        n_tgt = n5[tgt_msk_all]
        f_tgt = folds[tgt_msk_all]
        oof_p_tgt = np.zeros(N_tgt)
        oof_r_tgt = np.zeros(N_tgt)
        for f in range(5):
            tr_f, te_f = (f_tgt != f), (f_tgt == f)
            bt, rt = fit_linear_bb_joint(X_tgt[tr_f], k_tgt[tr_f], n_tgt[tr_f], l2=l2_default)
            oof_p_tgt[te_f] = expit(np.clip(X_tgt[te_f] @ bt, -15.0, 15.0))
            oof_r_tgt[te_f] = float(rt[0])
        # Slice to the exact same shared-model cells sh_msk!
        in_sh_local = np.isin(m_idx[tgt_msk_all], shared_m)
        m_in_cv = evaluate_predictions(k_sh, 5, oof_p_tgt[in_sh_local], oof_r_tgt[in_sh_local], m_sh)
        ll_in_cv = m_in_cv.pop("_ll_vec")
        m_in_cv["oof_mean_rho"] = round(float(np.mean(oof_r_tgt[in_sh_local])), 4)

        # Two-way clustered contrast: In-Harness 5-fold CV vs Oracle-gamma Transfer
        diff_tr = ll_in_cv - ll_trg
        t_tr, p_tr, df_tr = two_way_cgm_t(diff_tr, m_sh, t_sh)

        exp3_results["targets"][target_s] = {
            "shared_models": len(shared_m),
            "shared_cells": N_sh,
            "transfer_zero_gamma": m_tr0,
            "transfer_oracle_gamma": m_tr_g,
            "in_harness_5fold_cv": m_in_cv,
            "in_harness_minus_oracle_transfer_ll": round(float(np.sum(diff_tr)), 2),
            "two_way_cgm_t": t_tr,
            "two_way_cgm_p": p_tr,
            "df": df_tr,
        }
        print(
            f"  t2 -> {target_s:16s} (M={len(shared_m):2d}, N={N_sh:4d}) | "
            f"OracleTransfer: LL={m_tr_g['total_ll']:7.1f}, res_rho={m_tr_g['residual_rho_mle']:.3f}, "
            f"Brier@5={m_tr_g['brier_pass_at_5']:.4f}, LB_MAE@5={m_tr_g['lb_mae_pa5_pp']:.2f}pp | "
            f"InHarnessCV: LL={m_in_cv['total_ll']:7.1f}, rho={m_in_cv['oof_mean_rho']:.3f}, "
            f"Brier@5={m_in_cv['brier_pass_at_5']:.4f}, LB_MAE@5={m_in_cv['lb_mae_pa5_pp']:.2f}pp | "
            f"dLL={np.sum(diff_tr):+6.1f} (t={t_tr}, p={p_tr:.2e})"
        )

    out = {
        "script": "m30_cross_harness_pooling.py",
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset": {
            "slice": "TB2 Open-4 exact-n=5 physically deduplicated cells",
            "harnesses": OPEN4,
            "N_cells": N,
            "M_models": M,
            "n_bridge_models": n_bridge,
            "S_harnesses": S,
            "T_tasks": T,
            "MS_pairs": MS,
            "per_harness": per_s_summary,
        },
        "exp1_5fold_cv_nested_hierarchy": exp1_results,
        "exp1_contrasts_vs_fixed_harness": exp1_contrasts,
        "exp1_l2_sensitivity": l2_sens,
        "exp2_lown_2to5_and_ho3_15splits": exp2_summary,
        "exp3_cross_harness_transfer_from_t2": exp3_results,
    }
    out_path = P1 / "m30_cross_harness_pooling.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
