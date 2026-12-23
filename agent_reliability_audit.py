# -*- coding: utf-8 -*-
"""
agent_reliability_audit.py
Standalone open-source implementation of the Agent Reliability Audit & Low-Budget
Distribution Estimation CLI introduced in:
  "Distributions, Not Points: Modeling Multi-Trial Reliability in LLM Agent Benchmarks"

Usage:
  python agent_reliability_audit.py --input <trials.parquet|csv> \
      --model-col model_norm --task-col task_name \
      --scaffold-col scaffold --resolved-col resolved \
      [--dedup-cols duration_seconds,n_input_tokens,n_output_tokens] \
      [--primary-scaffold terminus-2] \
      [--extrapolate-k 5] [--rho-mode auto] [--target-mode completion] \
      [--bootstrap-ci 200] [--card-md leaderboard_card.md] \
      [--recommend-retest 0.3] [--retest-csv retest_queue.csv] \
      [--out-json audit_report.json]

Performs six modular gates automatically:
  Gate 1 (Variance Preservation): Detects physical duplicate trials & zeroed-out
          within-cell variance (e.g., epoch-mean overwrite bugs).
  Gate 2 (Additive Identifiability): Computes model-scaffold bipartite Fiedler
          connectivity lambda_2, connected components, and additive Fisher rank.
  Gate 3 (Exact Cross-Harness Flip Decomposition): Applies Eq. (1) unbiased
          decomposition of single-trial flips into within-harness noise vs
          exact net harness shift E[(p_A - p_B)^2].
  Gate 4 (Beta-Binomial Overdispersion & Task 1-ICC): Fits Binomial vs single-scalar
          Beta-Binomial Rasch (rho) and computes difficulty-corrected task flakiness
          (1 - ICC) flagging top coin-flip tasks.
  Gate 5 (Low-Budget n -> k Extrapolation & Minimal Distribution Leaderboard Card):
          Fits conjugate Beta-Binomial IRT (global / per-model / model-only with
          automatic M < 5 fallback) on multi-trial logs starting at n >= 2,
          extrapolates pass@k and pass^k (completion or independent future-k),
          optionally computes offline CPU task-cluster bootstrap 95% CIs (zero
          extra LLM rollouts), and renders a Minimal Distribution Leaderboard Card.
  Gate 6 (Posterior-Guided Adaptive Retest Recommendation Queue):
          Ranks all (model, task) cells by BB_Joint_Uncert (completion mode) or
          BB_FutureRel variance (future mode), flags the top q fraction for
          targeted retesting, and optionally exports the full queue to CSV.
"""
import argparse
import json
import os
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, digamma

warnings.filterwarnings("ignore")


# =============================================================================
# Core Beta-Binomial IRT & Conjugate Posterior Helpers
# =============================================================================
def _beta_ratio(a, b, da, db):
    """Numerically stable B(a + da, b + db) / B(a, b)."""
    log_r = (
        gammaln(a + da) + gammaln(b + db) - gammaln(a + b + da + db)
        - (gammaln(a) + gammaln(b) - gammaln(a + b))
    )
    return np.exp(np.clip(log_r, -60.0, 0.0))


def _bb_pass_probs(a, b, k_target):
    """Exact Beta-Binomial predictive E[1-(1-P)^k] and E[P^k] for scalar or vector k_target >= 0."""
    k_arr = np.asarray(k_target, dtype=float)
    pa = np.zeros_like(a, dtype=float)
    pp = np.ones_like(a, dtype=float)
    pos = k_arr > 0.0
    if np.any(pos):
        ap = a[pos] if np.ndim(a) > 0 else a
        bp = b[pos] if np.ndim(b) > 0 else b
        kp = k_arr[pos] if np.ndim(k_arr) > 0 else k_arr
        pa[pos] = 1.0 - _beta_ratio(ap, bp, 0.0, kp)
        pp[pos] = _beta_ratio(ap, bp, kp, 0.0)
    return pa, pp


def _exact_combinatorial_pass(k_obs, n_obs, k_target):
    """Exact unbiased without-replacement pass@k and pass^k when n_obs >= k_target."""
    k = np.asarray(k_obs, dtype=float)
    n = np.asarray(n_obs, dtype=float)
    kt = float(k_target)

    # pass@k = 1 - C(n - k, kt) / C(n, kt); equals 1 whenever n - k < kt
    n_fail = n - k
    pa = np.ones_like(k, dtype=float)
    m_pa = n_fail >= kt
    if np.any(m_pa):
        log_p0 = (
            gammaln(n_fail[m_pa] + 1.0) + gammaln(n[m_pa] - kt + 1.0)
            - gammaln(n_fail[m_pa] - kt + 1.0) - gammaln(n[m_pa] + 1.0)
        )
        pa[m_pa] = 1.0 - np.exp(np.clip(log_p0, -60.0, 0.0))

    # pass^k = C(k, kt) / C(n, kt); equals 0 whenever k < kt
    pp = np.zeros_like(k, dtype=float)
    m_pp = k >= kt
    if np.any(m_pp):
        log_pk = (
            gammaln(k[m_pp] + 1.0) + gammaln(n[m_pp] - kt + 1.0)
            - gammaln(k[m_pp] - kt + 1.0) - gammaln(n[m_pp] + 1.0)
        )
        pp[m_pp] = np.exp(np.clip(log_pk, -60.0, 0.0))
    return pa, pp


def _fit_binomial_rasch(m_idx, t_idx, k, n, M, T, lam=1e-2, init_th=None, init_b=None, maxiter=400, ftol=1e-11):
    x0 = np.zeros(M + T) if (init_th is None or init_b is None) else np.concatenate([init_th, init_b])

    def obj(x):
        th = x[:M]
        b = x[M:]
        eta = np.clip(th[m_idx] - b[t_idx], -14.0, 14.0)
        ll = np.sum(k * eta - n * np.logaddexp(0.0, eta))
        pen = 0.5 * lam * (np.sum(th ** 2) + np.sum(b ** 2))
        diff = k - n * expit(eta)
        g_th = np.bincount(m_idx, weights=-diff, minlength=M) + lam * th
        g_b = np.bincount(t_idx, weights=diff, minlength=T) + lam * b
        return -ll + pen, np.concatenate([g_th, g_b])

    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": ftol})
    th, b = res.x[:M], res.x[M:]
    shift = float(th.mean())
    return th - shift, b - shift


def _fit_bb_rasch(
    m_idx,
    t_idx,
    k,
    n,
    M,
    T,
    mode="global",
    lam_tb=1e-2,
    lam_u=2.0,
    init_th=None,
    init_b=None,
    init_a0=-1.0,
    init_u=None,
    maxiter=500,
    ftol=1e-11,
):
    """Joint MLE of Beta-Binomial 1D Rasch matching m14b / m27 / m29b verbatim."""
    if init_th is None or init_b is None:
        init_th, init_b = _fit_binomial_rasch(m_idx, t_idx, k, n, M, T, lam=lam_tb)
    use_u = (mode == "model")
    u0 = np.zeros(M) if (not use_u) else (np.zeros(M) if init_u is None else np.asarray(init_u, dtype=float))
    x0 = np.concatenate([init_th, init_b, [float(init_a0)], u0]) if use_u else np.concatenate([init_th, init_b, [float(init_a0)]])
    log_comb = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)

    def unpack(x):
        th = x[:M]
        b = x[M : M + T]
        a0 = x[M + T]
        u = x[M + T + 1 :] if use_u else None
        return th, b, a0, u

    def obj(x):
        th, b, a0, u = unpack(x)
        eta_raw = th[m_idx] - b[t_idx]
        eta = np.clip(eta_raw, -14.0, 14.0)
        zeta = np.full_like(eta, a0)
        if use_u:
            zeta = zeta + u[m_idx]
        zc = np.clip(zeta, -8.0, 8.0)
        p = expit(eta)
        conc = np.exp(-zc)
        a = p * conc
        bb = (1.0 - p) * conc
        ll = np.sum(
            log_comb + gammaln(k + a) + gammaln(n - k + bb) - gammaln(n + conc)
            - gammaln(a) - gammaln(bb) + gammaln(conc)
        )
        ga = digamma(k + a) - digamma(a)
        gb = digamma(n - k + bb) - digamma(bb)
        gM = digamma(conc) - digamma(n + conc)
        d_eta = np.where((eta_raw <= -14.0) | (eta_raw >= 14.0), 0.0, (ga - gb) * conc * p * (1.0 - p))
        d_zeta = np.where((zeta <= -8.0) | (zeta >= 8.0), 0.0, -conc * (p * ga + (1.0 - p) * gb + gM))

        pen = 0.5 * lam_tb * (np.sum(th ** 2) + np.sum(b ** 2)) + 0.5 * 1e-4 * (a0 ** 2)
        grads = [
            np.bincount(m_idx, weights=-d_eta, minlength=M) + lam_tb * th,
            np.bincount(t_idx, weights=d_eta, minlength=T) + lam_tb * b,
            np.array([-np.sum(d_zeta) + 1e-4 * a0]),
        ]
        if use_u:
            pen += 0.5 * lam_u * np.sum(u ** 2)
            grads.append(np.bincount(m_idx, weights=-d_zeta, minlength=M) + lam_u * u)
        return -ll + pen, np.concatenate(grads)

    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": ftol})
    th, b, a0, u = unpack(res.x)
    shift = float(th.mean())
    return th - shift, b - shift, float(a0), u, bool(res.success)


def _fit_model_only_bb(k_vec, n_vec):
    """Fast 2-parameter Beta-Binomial(p_m, rho_m) MLE handling both uniform and variable n_vec."""
    k_arr = np.asarray(k_vec, dtype=float)
    n_arr = np.asarray(n_vec, dtype=float)
    p_init = float(np.clip(k_arr.sum() / max(n_arr.sum(), 1.0), 0.02, 0.98))
    x0 = np.array([np.log(p_init / (1.0 - p_init)), 0.0])

    # Compress to unique (k, n) counts for speed while preserving generality for variable n
    pairs = np.column_stack([k_arr, n_arr])
    uniq, counts = np.unique(pairs, axis=0, return_counts=True)
    ku = uniq[:, 0]
    nu = uniq[:, 1]
    cu = counts.astype(float)

    def nll_grad(x):
        eta = float(np.clip(x[0], -8.0, 8.0))
        zeta = float(np.clip(x[1], -8.0, 6.0))
        p = float(expit(eta))
        conc = float(np.exp(-zeta))
        a = p * conc
        b = (1.0 - p) * conc
        ll = gammaln(ku + a) + gammaln(nu - ku + b) - gammaln(nu + conc) - gammaln(a) - gammaln(b) + gammaln(conc)
        ga = digamma(ku + a) - digamma(a)
        gb = digamma(nu - ku + b) - digamma(b)
        gM = digamma(conc) - digamma(nu + conc)
        d_eta = float(np.sum(cu * (ga - gb))) * conc * p * (1.0 - p)
        d_zeta = -conc * float(np.sum(cu * (p * ga + (1.0 - p) * gb + gM)))
        return -float(np.sum(cu * ll)) + 1e-4 * float(x[1] ** 2), np.array([-d_eta, -d_zeta + 2e-4 * float(x[1])])

    res = minimize(
        nll_grad, x0, jac=True, method="L-BFGS-B",
        bounds=[(-8.0, 8.0), (-8.0, 5.0)], options={"maxiter": 80, "ftol": 1e-9},
    )
    pm = float(expit(res.x[0]))
    rm = float(np.clip(expit(res.x[1]), 1e-4, 0.99))
    nu_c = (1.0 - rm) / rm
    return pm * nu_c, (1.0 - pm) * nu_c, rm


def _predict_cell_metrics(k_obs, n_obs, a_prior, b_prior, k_target, target_mode="completion"):
    """Compute exact closed-form Beta-Binomial posterior predictions for pass@k and pass^k."""
    a_post = a_prior + k_obs
    b_post = b_prior + (n_obs - k_obs)
    p_post = a_post / (a_post + b_post)

    # Future-k reliability moments (always well-defined for any n_obs and k_target)
    e_qk = _beta_ratio(a_post, b_post, 0.0, float(k_target))
    e_q2k = _beta_ratio(a_post, b_post, 0.0, 2.0 * float(k_target))
    e_pk = _beta_ratio(a_post, b_post, float(k_target), 0.0)
    e_p2k = _beta_ratio(a_post, b_post, 2.0 * float(k_target), 0.0)
    pa_fut = 1.0 - e_qk
    pp_fut = e_pk
    var_pa_fut = np.clip(e_q2k - e_qk ** 2, 0.0, 1.0)
    var_pp_fut = np.clip(e_p2k - e_pk ** 2, 0.0, 1.0)
    u_future_rel = var_pa_fut + var_pp_fut

    # Completion reliability (exact conjugate completion for n_obs < k_target; exact combinatorial for n_obs >= k_target)
    pa_comp = np.empty_like(k_obs, dtype=float)
    pp_comp = np.empty_like(k_obs, dtype=float)
    lt_mask = n_obs < float(k_target)
    ge_mask = ~lt_mask
    if np.any(lt_mask):
        k_rem = float(k_target) - n_obs[lt_mask]
        pa_rem, pp_rem = _bb_pass_probs(a_post[lt_mask], b_post[lt_mask], k_rem)
        pa_comp[lt_mask] = np.where(k_obs[lt_mask] >= 1.0, 1.0, pa_rem)
        pp_comp[lt_mask] = np.where(k_obs[lt_mask] >= n_obs[lt_mask], pp_rem, 0.0)
    if np.any(ge_mask):
        pa_ex, pp_ex = _exact_combinatorial_pass(k_obs[ge_mask], n_obs[ge_mask], k_target)
        pa_comp[ge_mask] = pa_ex
        pp_comp[ge_mask] = pp_ex

    # Uncertainty scores for adaptive retesting
    u_varp = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1.0))
    u_rel_comp = np.where(lt_mask, pa_comp * (1.0 - pa_comp) + pp_comp * (1.0 - pp_comp), 0.0)
    max_rel = float(np.max(u_rel_comp)) if len(u_rel_comp) else 0.0
    max_varp = float(np.max(u_varp)) if len(u_varp) else 0.0
    u_joint_comp = (
        (u_rel_comp / (max_rel + 1e-12) if max_rel > 0.0 else 0.0)
        + (u_varp / (max_varp + 1e-12) if max_varp > 0.0 else 0.0)
    )

    if target_mode == "future":
        pa_active, pp_active = pa_fut, pp_fut
    else:
        pa_active, pp_active = pa_comp, pp_comp

    return {
        "a_post": a_post,
        "b_post": b_post,
        "p_post": p_post,
        "pa_active": pa_active,
        "pp_active": pp_active,
        "pa_comp": pa_comp,
        "pp_comp": pp_comp,
        "pa_fut": pa_fut,
        "pp_fut": pp_fut,
        "u_varp": u_varp,
        "u_rel_comp": u_rel_comp,
        "u_joint_comp": u_joint_comp,
        "u_future_rel": u_future_rel,
    }


def _fit_prior_params(m_idx, t_idx, k, n, M, T, resolved_mode, warm=None, is_boot=False):
    """Fit prior Beta(a_prior, b_prior) per cell under resolved_mode in {global, per_model, model_only}."""
    N = len(k)
    maxiter = 220 if is_boot else 500
    ftol = 1e-9 if is_boot else 1e-11

    if resolved_mode == "model_only":
        a_pr = np.zeros(N)
        b_pr = np.zeros(N)
        rho_m = np.full(M, np.nan)
        for mi in range(M):
            mm = (m_idx == mi)
            if not np.any(mm):
                continue
            am, bm, rm = _fit_model_only_bb(k[mm], n[mm])
            a_pr[mm] = am
            b_pr[mm] = bm
            rho_m[mi] = rm
        rho_global = float(np.nanmean(rho_m)) if np.any(~np.isnan(rho_m)) else 0.0
        return a_pr, b_pr, rho_m, rho_global, None

    init_th = None if warm is None else warm.get("th")
    init_b = None if warm is None else warm.get("b")
    init_a0 = -1.0 if warm is None else warm.get("a0", -1.0)
    init_u = None if warm is None else warm.get("u")

    if resolved_mode == "global":
        th_g, b_g, a0_g, _, _ = _fit_bb_rasch(
            m_idx, t_idx, k, n, M, T, mode="global",
            init_th=init_th, init_b=init_b, init_a0=init_a0, maxiter=maxiter, ftol=ftol,
        )
        rho_g = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
        nu_g = (1.0 - rho_g) / rho_g
        p_g = expit(np.clip(th_g[m_idx] - b_g[t_idx], -14.0, 14.0))
        rho_m = np.full(M, rho_g)
        fit_state = {"th": th_g, "b": b_g, "a0": a0_g, "u": None}
        return p_g * nu_g, (1.0 - p_g) * nu_g, rho_m, rho_g, fit_state

    # resolved_mode == "per_model"
    if not is_boot and init_th is None:
        th_g, b_g, a0_g, _, _ = _fit_bb_rasch(
            m_idx, t_idx, k, n, M, T, mode="global", maxiter=maxiter, ftol=ftol
        )
        init_th, init_b, init_a0 = th_g, b_g, a0_g
    th_m, b_m, a0_m, u_m, _ = _fit_bb_rasch(
        m_idx, t_idx, k, n, M, T, mode="model", lam_u=2.0,
        init_th=init_th, init_b=init_b, init_a0=init_a0, init_u=init_u,
        maxiter=maxiter, ftol=ftol,
    )
    rho_m = np.clip(expit(np.clip(a0_m + u_m, -8.0, 8.0)), 1e-4, 0.99)
    rho_cell = rho_m[m_idx]
    nu_cell = (1.0 - rho_cell) / rho_cell
    p_m = expit(np.clip(th_m[m_idx] - b_m[t_idx], -14.0, 14.0))
    rho_global = float(np.clip(expit(np.clip(a0_m, -8.0, 8.0)), 1e-4, 0.99))
    fit_state = {"th": th_m, "b": b_m, "a0": a0_m, "u": u_m}
    return p_m * nu_cell, (1.0 - p_m) * nu_cell, rho_m, rho_global, fit_state


def _select_modeling_slice(dedup, scol, primary_scaffold):
    """Enforce single-harness conditioning for Gates 4-6 without silent cross-harness pooling."""
    if not scol or scol not in dedup.columns:
        return dedup, None, None
    counts = dedup[scol].dropna().value_counts()
    if len(counts) == 0:
        return dedup, None, None
    if primary_scaffold:
        if primary_scaffold not in counts.index:
            avail = ", ".join(str(s) for s in counts.index.tolist())
            raise ValueError(f"--primary-scaffold '{primary_scaffold}' not found. Available scaffolds: {avail}")
        return dedup[dedup[scol] == primary_scaffold].copy(), str(primary_scaffold), None
    if len(counts) == 1:
        only_sc = str(counts.index[0])
        return dedup[dedup[scol] == counts.index[0]].copy(), only_sc, None

    # Multiple scaffolds without --primary-scaffold: choose largest deterministically (tie-break alphabetically)
    best_cnt = int(counts.iloc[0])
    top_scaffolds = sorted(str(s) for s, c in counts.items() if int(c) == best_cnt)
    selected = top_scaffolds[0]
    sc_summary = ", ".join(f"{s} ({int(c)})" for s, c in counts.items())
    warn_msg = (
        f"Multiple scaffolds detected ({len(counts)}: {sc_summary}) without --primary-scaffold; "
        f"Gates 4-6 automatically conditioned on largest scaffold '{selected}' ({best_cnt} rows) "
        f"rather than pooling across harnesses (pooling inflates rho and distorts cell-level reliability). "
        f"Pass --primary-scaffold to evaluate another harness."
    )
    return dedup[dedup[scol].astype(str) == selected].copy(), selected, warn_msg


# =============================================================================
# Gates 1 - 4 (100% Backward-Compatible)
# =============================================================================
def gate1_variance_preservation(df, mcol, tcol, scol, rcol, extra_dedup_cols):
    n_raw = len(df)
    key_cols = [c for c in [scol, mcol, tcol, rcol] + extra_dedup_cols if c and c in df.columns]
    if extra_dedup_cols and len(key_cols) > 4:
        dedup = df.drop_duplicates(subset=key_cols).copy()
    else:
        dedup = df.copy()
    n_dedup = len(dedup)

    # Check if resolved contains non-binary floats (signature of epoch-mean overwrite!)
    vals = dedup[rcol].dropna().unique()
    non_binary_vals = [float(v) for v in vals if float(v) not in (0.0, 1.0)]
    grp_cols = [c for c in [scol, mcol, tcol] if c and c in dedup.columns]
    cell_stats = dedup.groupby(grp_cols)[rcol].agg(["size", "nunique", "mean"]).reset_index()
    multi = cell_stats[cell_stats["size"] >= 2]
    frac_zero_var_multi = float((multi["nunique"] == 1).mean()) if len(multi) else None
    suspicious_epoch_overwrite = bool(
        len(non_binary_vals) > 0 and len(multi) > 0 and frac_zero_var_multi > 0.99
    )
    return dedup, {
        "raw_rows": int(n_raw),
        "dedup_rows": int(n_dedup),
        "physical_duplicates_removed": int(n_raw - n_dedup),
        "dedup_key_used": key_cols,
        "non_binary_score_values_detected": len(non_binary_vals) > 0,
        "n_multi_trial_cells": int(len(multi)),
        "frac_multi_trial_cells_zero_var": round(frac_zero_var_multi, 4) if frac_zero_var_multi is not None else None,
        "epoch_mean_overwrite_warning": suspicious_epoch_overwrite,
    }


def gate2_additive_identifiability(df, mcol, tcol, scol, rcol):
    if not scol or scol not in df.columns or df[scol].nunique() < 2:
        return {"skipped": True, "reason": "Fewer than 2 scaffolds present."}
    cdf = df.groupby([mcol, scol, tcol])[rcol].agg(["size", "mean"]).reset_index()
    ms = sorted(cdf[mcol].unique())
    scs = sorted(cdf[scol].unique())
    ts = sorted(cdf[tcol].unique())
    M, S, T = len(ms), len(scs), len(ts)
    m_map = {m: i for i, m in enumerate(ms)}
    s_map = {s: i for i, s in enumerate(scs)}
    t_map = {t: i for i, t in enumerate(ts)}

    A = np.zeros((M, S))
    for (m, s), g in cdf.groupby([mcol, scol]):
        if len(g) > 0:
            A[m_map[m], s_map[s]] = 1.0
    W = np.zeros((M + S, M + S))
    W[:M, M:] = A
    W[M:, :M] = A.T
    L = np.diag(W.sum(axis=1)) - W
    eigs = np.sort(np.linalg.eigvalsh(L))
    lam2 = float(eigs[1]) if len(eigs) > 1 else 0.0
    n_comp = int(np.sum(eigs < 1e-8))
    n_bridges = int(np.sum(A.sum(axis=1) >= 2))

    # Additive Fisher matrix rank & condition number
    p_dim = M + (S - 1) + (T - 1)
    mi = cdf[mcol].map(m_map).values
    si = cdf[scol].map(s_map).values
    ti = cdf[tcol].map(t_map).values
    w = cdf["size"].values * np.clip(cdf["mean"].values, 0.1, 0.9) * (1.0 - np.clip(cdf["mean"].values, 0.1, 0.9))
    X = np.zeros((len(cdf), p_dim))
    rows = np.arange(len(cdf))
    X[rows, mi] = 1.0
    for s in range(1, S):
        X[si == s, M + s - 1] = 1.0
    for t in range(1, T):
        X[ti == t, M + (S - 1) + t - 1] = -1.0
    F = (X.T * w) @ X
    fe = np.sort(np.linalg.eigvalsh(F))
    rank = int(np.sum(fe > 1e-6))
    kappa = float(fe[-1] / fe[0]) if fe[0] > 1e-6 else None
    mean_se_gamma = None
    if rank == p_dim:
        cov = np.linalg.inv(F)
        mean_se_gamma = round(float(np.mean([np.sqrt(cov[M + s - 1, M + s - 1]) for s in range(1, S)])), 4)
    return {
        "M_models": M, "S_scaffolds": S, "T_tasks": T,
        "n_bridge_models": n_bridges,
        "bipartite_components": n_comp,
        "fiedler_lambda2": round(lam2, 4),
        "additive_fisher_rank": f"{rank}/{p_dim}",
        "full_rank_identifiable": bool(rank == p_dim),
        "condition_number_kappa": round(kappa, 1) if kappa is not None else "INF",
        "mean_SE_gamma_logit": mean_se_gamma if mean_se_gamma is not None else "INF",
    }


def gate3_flip_decomposition(df, mcol, tcol, scol, rcol, min_trials=2):
    if not scol or scol not in df.columns or df[scol].nunique() < 2:
        return {"skipped": True, "reason": "Fewer than 2 scaffolds present."}
    scs = sorted(df[scol].unique())
    res = {}
    for i in range(len(scs)):
        for j in range(i + 1, len(scs)):
            sA, sB = scs[i], scs[j]
            cA = df[df[scol] == sA].groupby([mcol, tcol])[rcol].agg(["size", "sum"]).reset_index()
            cB = df[df[scol] == sB].groupby([mcol, tcol])[rcol].agg(["size", "sum"]).reset_index()
            cA.columns = ["m", "t", "nA", "kA"]
            cB.columns = ["m", "t", "nB", "kB"]
            mg = cA.merge(cB, on=["m", "t"])
            mg = mg[(mg["nA"] >= min_trials) & (mg["nB"] >= min_trials)]
            if len(mg) < 20:
                continue
            pA, pB = mg["kA"].values / mg["nA"].values, mg["kB"].values / mg["nB"].values
            vA = 2.0 * mg["kA"].values * (mg["nA"].values - mg["kA"].values) / (mg["nA"].values * (mg["nA"].values - 1.0))
            vB = 2.0 * mg["kB"].values * (mg["nB"].values - mg["kB"].values) / (mg["nB"].values * (mg["nB"].values - 1.0))
            within = 0.5 * (vA + vB)
            cross = pA * (1.0 - pB) + (1.0 - pA) * pB
            net = cross - within
            net_mean = float(net.mean())
            rms_pp = 100.0 * float(np.sqrt(max(net_mean, 0.0)))
            res[f"{sA}_vs_{sB}"] = {
                "n_shared_models": int(mg["m"].nunique()),
                "n_shared_cells": int(len(mg)),
                "within_harness_noise_pct": round(100.0 * float(within.mean()), 2),
                "cross_harness_flip_pct": round(100.0 * float(cross.mean()), 2),
                "excess_flip_e_dp2_pct": round(100.0 * net_mean, 2),
                "net_harness_shift_pct": round(100.0 * net_mean, 2),
                "rms_item_shift_pp": round(rms_pp, 2),
                "net_share_pct": round(100.0 * float(net_mean / max(cross.mean(), 1e-9)), 1),
            }
    return res


def gate4_betabinomial_and_flakiness(df, mcol, tcol, rcol, min_trials=4):
    cells = df.groupby([mcol, tcol])[rcol].agg(["size", "sum"]).reset_index()
    cells.columns = ["m", "t", "n", "k"]
    cells = cells[cells["n"] >= min_trials].reset_index(drop=True)
    if len(cells) < 30:
        return {"skipped": True, "reason": f"Too few cells with n>={min_trials}."}
    ms, ts = sorted(cells["m"].unique()), sorted(cells["t"].unique())
    M, T = len(ms), len(ts)
    mi = cells["m"].map({m: i for i, m in enumerate(ms)}).values
    ti = cells["t"].map({t: i for i, t in enumerate(ts)}).values
    k, n = cells["k"].values.astype(float), cells["n"].values.astype(float)
    log_c = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    # Fit Binomial 1D Rasch
    def bin_obj(x):
        th, b = x[:M], x[M:]
        eta = np.clip(th[mi] - b[ti], -14.0, 14.0)
        ll = np.sum(log_c + k * eta - n * np.logaddexp(0.0, eta))
        pen = 0.005 * (np.sum(th**2) + np.sum(b**2))
        diff = k - n * expit(eta)
        return -ll + pen, np.concatenate([
            np.bincount(mi, weights=-diff, minlength=M) + 0.01 * th,
            np.bincount(ti, weights=diff, minlength=T) + 0.01 * b,
        ])
    res_b = minimize(bin_obj, np.zeros(M + T), jac=True, method="L-BFGS-B")
    th0, b0 = res_b.x[:M], res_b.x[M:]
    p_bin = expit(np.clip(th0[mi] - b0[ti], -14.0, 14.0))
    ll_bin = float(np.sum(log_c + k * np.log(np.clip(p_bin, 1e-12, 1-1e-12)) + (n - k) * np.log(np.clip(1-p_bin, 1e-12, 1-1e-12))))

    # Fit single-scalar BB_Global Rasch
    def bb_obj(x):
        th, b, a0 = x[:M], x[M:M+T], x[M+T]
        eta = np.clip(th[mi] - b[ti], -14.0, 14.0)
        zc = np.clip(a0, -8.0, 8.0)
        p, conc = expit(eta), np.exp(-zc)
        a, bb = p * conc, (1.0 - p) * conc
        ll = np.sum(log_c + gammaln(k + a) + gammaln(n - k + bb) - gammaln(n + conc) - gammaln(a) - gammaln(bb) + gammaln(conc))
        ga, gb, gM = digamma(k + a) - digamma(a), digamma(n - k + bb) - digamma(bb), digamma(conc) - digamma(n + conc)
        d_eta = (ga - gb) * conc * p * (1.0 - p)
        d_a0 = -conc * np.sum(p * ga + (1.0 - p) * gb + gM)
        pen = 0.005 * (np.sum(th**2) + np.sum(b**2)) + 5e-5 * (a0**2)
        return -ll + pen, np.concatenate([
            np.bincount(mi, weights=-d_eta, minlength=M) + 0.01 * th,
            np.bincount(ti, weights=d_eta, minlength=T) + 0.01 * b,
            np.array([-d_a0 + 1e-4 * a0]),
        ])
    res_g = minimize(bb_obj, np.concatenate([th0, b0, [-1.0]]), jac=True, method="L-BFGS-B")
    thg, bg, a0g = res_g.x[:M], res_g.x[M:M+T], float(res_g.x[M+T])
    rho_hat = float(expit(np.clip(a0g, -8.0, 8.0)))
    conc_g = (1.0 - rho_hat) / rho_hat
    pg = expit(np.clip(thg[mi] - bg[ti], -14.0, 14.0))
    ll_bb = float(np.sum(log_c + gammaln(k + pg*conc_g) + gammaln(n - k + (1-pg)*conc_g)
                         - gammaln(n + conc_g) - gammaln(pg*conc_g) - gammaln((1-pg)*conc_g) + gammaln(conc_g)))
    delta_bic = 2.0 * (ll_bb - ll_bin) - np.log(len(cells))

    # Difficulty-corrected task flakiness (1 - ICC) on mid-difficulty tasks
    cells["p"] = cells["k"] / cells["n"]
    cells["p1p"] = cells["p"] * (1.0 - cells["p"])
    flak_rows = []
    for t, g in cells.groupby("t"):
        pb = float(g["p"].mean())
        if 0.15 <= pb <= 0.85:
            flak = float(g["p1p"].mean() / (pb * (1.0 - pb)))
            flak_rows.append({"task": str(t), "p_bar": round(pb, 3), "flakiness_1_minus_icc": round(flak, 3)})
    flak_rows.sort(key=lambda r: -r["flakiness_1_minus_icc"])

    return {
        "n_cells_ge_min_trials": int(len(cells)),
        "M_models": M, "T_tasks": T,
        "rho_hat_global": round(rho_hat, 4),
        "delta_ll_bb_vs_binom": round(ll_bb - ll_bin, 1),
        "delta_bic_bb_vs_binom": round(float(delta_bic), 1),
        "overdispersion_detected": bool(delta_bic > 10.0),
        "top5_flakiest_tasks_1_minus_icc": flak_rows[:5],
        "top5_steadiest_tasks_1_minus_icc": flak_rows[-5:][::-1] if len(flak_rows) >= 5 else flak_rows[::-1],
    }


# =============================================================================
# Gate 5: Low-Budget n -> k Extrapolation & Minimal Distribution Leaderboard Card
# =============================================================================
def _format_leaderboard_card_md(g5_report):
    """Render a crisp Markdown Minimal Distribution Leaderboard Card."""
    k_t = g5_report["k_target"]
    has_ci = g5_report["bootstrap_ci_replicates"] > 0
    scaf = g5_report.get("selected_scaffold_for_modeling")
    scaf_hdr = f" | Scaffold: `{scaf}`" if scaf else ""
    lines = [
        f"### Minimal Distribution Leaderboard Card (`k={k_t}`, mode=`{g5_report['target_mode']}`, estimator=`{g5_report['estimator_used']}`{scaf_hdr})",
        "",
    ]
    if g5_report.get("cross_harness_warning"):
        lines.append(f"> **Note:** {g5_report['cross_harness_warning']}")
        lines.append("")
    if g5_report.get("fallback_note"):
        lines.append(f"> **Operating Boundary:** {g5_report['fallback_note']}")
        lines.append("")

    if has_ci:
        lines.append(
            f"| Model | Cells (n_obs) | pass@1 | pass^{k_t} (Floor, 95% CI) | pass@{k_t} (Ceiling, 95% CI) | Spread | rho_hat | Method / Hygiene |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    else:
        lines.append(
            f"| Model | Cells (n_obs) | pass@1 | pass^{k_t} (Floor) | pass@{k_t} (Ceiling) | Spread | rho_hat | Method / Hygiene |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")

    for row in g5_report["leaderboard"]:
        n_disp = (
            f"{row['n_cells']} (n={row['n_obs_min']})"
            if row["n_obs_min"] == row["n_obs_max"]
            else f"{row['n_cells']} (n={row['n_obs_min']}-{row['n_obs_max']})"
        )
        p1_str = f"{row['pass1_pct']:.1f}%"
        sp_str = f"{row['spread_pp']:.1f} pp"
        rho_str = f"{row['rho_hat']:.3f}" if row["rho_hat"] is not None else "n/a"
        if has_ci and row.get("pass_pow_k_ci95_pct") and row.get("pass_at_k_ci95_pct"):
            lo_pp, hi_pp = row["pass_pow_k_ci95_pct"]
            lo_pa, hi_pa = row["pass_at_k_ci95_pct"]
            pp_str = f"{row['pass_pow_k_pct']:.1f}% [{lo_pp:.1f}, {hi_pp:.1f}]"
            pa_str = f"{row['pass_at_k_pct']:.1f}% [{lo_pa:.1f}, {hi_pa:.1f}]"
        else:
            pp_str = f"{row['pass_pow_k_pct']:.1f}%"
            pa_str = f"{row['pass_at_k_pct']:.1f}%"
        lines.append(
            f"| {row['model']} | {n_disp} | {p1_str} | {pp_str} | {pa_str} | {sp_str} | {rho_str} | {row['method_hygiene']} |"
        )
    return "\n".join(lines)


def gate5_extrapolate_distribution_card(
    df,
    mcol,
    tcol,
    rcol,
    k_target=5,
    rho_mode="auto",
    target_mode="completion",
    bootstrap_ci=0,
    min_trials=2,
    hygiene_report=None,
    selected_scaffold=None,
    cross_harness_warning=None,
    seed=2026,
):
    """
    Fit Beta-Binomial IRT (or Model-Only BB) on multi-trial cells (n >= 2),
    extrapolate pass@k & pass^k, optionally compute offline CPU task-cluster
    bootstrap 95% CIs, and return both JSON summary and cell-level DataFrame
    for Gate 6.
    """
    if k_target is None or int(k_target) <= 0:
        return {"skipped": True, "reason": "Disabled (--extrapolate-k 0)."}, None
    k_target = int(k_target)

    cells = df.groupby([mcol, tcol])[rcol].agg(["size", "sum"]).reset_index()
    cells.columns = ["model", "task", "n_obs", "k_obs"]
    cells = cells[cells["n_obs"] >= min_trials].reset_index(drop=True)
    if len(cells) < 5:
        return {"skipped": True, "reason": f"Too few cells with n>={min_trials} (found {len(cells)})."}, None

    ms = sorted(cells["model"].unique().tolist())
    ts = sorted(cells["task"].unique().tolist())
    M, T, N = len(ms), len(ts), len(cells)
    m_map = {m: i for i, m in enumerate(ms)}
    t_map = {t: i for i, t in enumerate(ts)}
    m_idx = cells["model"].map(m_map).values.astype(int)
    t_idx = cells["task"].map(t_map).values.astype(int)
    n_obs = cells["n_obs"].values.astype(float)
    k_obs = np.clip(cells["k_obs"].values.astype(float), 0.0, n_obs)

    # Resolve rho_mode cleanly with M < 5 operating boundary
    fallback_note = None
    if rho_mode == "auto":
        if M >= 5:
            resolved_mode = "per_model"
            estimator_label = "IRT_BB_Model_Post"
        else:
            resolved_mode = "model_only"
            estimator_label = "ModelOnly_BB_Post"
            fallback_note = (
                f"M={M} < 5 models: auto-selected Model-Only BB_Post (per-model Beta without IRT task pooling) "
                f"to avoid small-cohort task-difficulty estimation noise."
            )
    elif rho_mode == "global":
        if M < 2:
            resolved_mode = "model_only"
            estimator_label = "ModelOnly_BB_Post"
            fallback_note = "M=1 model: IRT task pooling requires M>=2; automatically fell back to Model-Only BB_Post."
        else:
            resolved_mode = "global"
            estimator_label = "IRT_BB_Global_Post"
    elif rho_mode == "per_model":
        if M < 2:
            resolved_mode = "model_only"
            estimator_label = "ModelOnly_BB_Post"
            fallback_note = "M=1 model: IRT task pooling requires M>=2; automatically fell back to Model-Only BB_Post."
        else:
            resolved_mode = "per_model"
            estimator_label = "IRT_BB_Model_Post"
    elif rho_mode == "model_only":
        resolved_mode = "model_only"
        estimator_label = "ModelOnly_BB_Post"
    else:
        raise ValueError(f"Unsupported --rho-mode: {rho_mode}")

    a_pr, b_pr, rho_m, rho_global, fit_state = _fit_prior_params(
        m_idx, t_idx, k_obs, n_obs, M, T, resolved_mode, warm=None, is_boot=False
    )
    pred = _predict_cell_metrics(k_obs, n_obs, a_pr, b_pr, k_target, target_mode=target_mode)
    p_obs = k_obs / n_obs

    # Optional offline CPU task-cluster bootstrap 95% CIs (zero extra LLM rollouts)
    ci_pa = None
    ci_pp = None
    ci_p1 = None
    ci_sp = None
    boot_n = int(bootstrap_ci) if bootstrap_ci else 0
    if boot_n > 0:
        rng = np.random.default_rng(seed)
        task_cells = [np.where(t_idx == t)[0] for t in range(T)]
        boot_p1 = np.full((boot_n, M), np.nan)
        boot_pa = np.full((boot_n, M), np.nan)
        boot_pp = np.full((boot_n, M), np.nan)
        boot_sp = np.full((boot_n, M), np.nan)

        for bi in range(boot_n):
            t_draw = rng.integers(0, T, size=T)
            c_list = [task_cells[t] for t in t_draw]
            t_new_list = [np.full(len(task_cells[t]), j, dtype=int) for j, t in enumerate(t_draw)]
            b_cells = np.concatenate(c_list)
            bm_idx = m_idx[b_cells]
            bt_idx = np.concatenate(t_new_list)
            bk = k_obs[b_cells]
            bn = n_obs[b_cells]
            bp_obs = bk / bn

            warm_b = None
            if fit_state is not None:
                warm_b = {
                    "th": fit_state["th"],
                    "b": fit_state["b"][t_draw],
                    "a0": fit_state["a0"],
                    "u": fit_state["u"],
                }
            ba_pr, bb_pr, _, _, _ = _fit_prior_params(
                bm_idx, bt_idx, bk, bn, M, T, resolved_mode, warm=warm_b, is_boot=True
            )
            bpred = _predict_cell_metrics(bk, bn, ba_pr, bb_pr, k_target, target_mode=target_mode)
            for mi in range(M):
                mm = (bm_idx == mi)
                if np.any(mm):
                    m_pa = float(bpred["pa_active"][mm].mean())
                    m_pp = float(bpred["pp_active"][mm].mean())
                    boot_p1[bi, mi] = float(bp_obs[mm].mean())
                    boot_pa[bi, mi] = m_pa
                    boot_pp[bi, mi] = m_pp
                    boot_sp[bi, mi] = m_pa - m_pp

        ci_p1 = np.nanpercentile(boot_p1, [2.5, 97.5], axis=0) * 100.0
        ci_pa = np.nanpercentile(boot_pa, [2.5, 97.5], axis=0) * 100.0
        ci_pp = np.nanpercentile(boot_pp, [2.5, 97.5], axis=0) * 100.0
        ci_sp = np.nanpercentile(boot_sp, [2.5, 97.5], axis=0) * 100.0

    # Build hygiene tag
    if hygiene_report and hygiene_report.get("epoch_mean_overwrite_warning"):
        hyg_tag = "WARN: epoch-overwrite"
    elif hygiene_report and hygiene_report.get("physical_duplicates_removed", 0) > 0:
        hyg_tag = f"Pass (dedup -{hygiene_report['physical_duplicates_removed']})"
    else:
        hyg_tag = "Pass"

    short_est = {
        "IRT_BB_Model_Post": "IRT-BB-Model",
        "IRT_BB_Global_Post": "IRT-BB-Global",
        "ModelOnly_BB_Post": "Model-Only-BB",
    }[estimator_label]

    leaderboard = []
    for mi, mname in enumerate(ms):
        mm = (m_idx == mi)
        n_m = n_obs[mm]
        p1_pct = 100.0 * float(p_obs[mm].mean())
        pa_pct = 100.0 * float(pred["pa_active"][mm].mean())
        pp_pct = 100.0 * float(pred["pp_active"][mm].mean())
        sp_pp = pa_pct - pp_pct
        n_min, n_max = int(np.min(n_m)), int(np.max(n_m))
        all_exact = (target_mode == "completion" and n_min >= k_target)
        m_tag = f"{'Exact' if all_exact else short_est} / {hyg_tag}"
        entry = {
            "model": str(mname),
            "n_cells": int(np.sum(mm)),
            "n_obs_min": n_min,
            "n_obs_max": n_max,
            "pass1_pct": round(p1_pct, 2),
            "pass_pow_k_pct": round(pp_pct, 2),
            "pass_at_k_pct": round(pa_pct, 2),
            "spread_pp": round(sp_pp, 2),
            "rho_hat": round(float(rho_m[mi]), 4) if not np.isnan(rho_m[mi]) else None,
            "method_hygiene": m_tag,
        }
        if boot_n > 0:
            entry["pass1_ci95_pct"] = [round(float(ci_p1[0, mi]), 2), round(float(ci_p1[1, mi]), 2)]
            entry["pass_pow_k_ci95_pct"] = [round(float(ci_pp[0, mi]), 2), round(float(ci_pp[1, mi]), 2)]
            entry["pass_at_k_ci95_pct"] = [round(float(ci_pa[0, mi]), 2), round(float(ci_pa[1, mi]), 2)]
            entry["spread_ci95_pp"] = [round(float(ci_sp[0, mi]), 2), round(float(ci_sp[1, mi]), 2)]
        leaderboard.append(entry)

    # Sort by pass@1 descending (tie-break by pass^k descending)
    leaderboard.sort(key=lambda r: (-r["pass1_pct"], -r["pass_pow_k_pct"], r["model"]))

    cell_df = pd.DataFrame({
        "model": cells["model"].astype(str).values,
        "task": cells["task"].astype(str).values,
        "k_obs": k_obs.astype(int),
        "n_obs": n_obs.astype(int),
        "p_obs": np.round(p_obs, 4),
        "p_post_mean": np.round(pred["p_post"], 4),
        "pred_pass_at_k": np.round(pred["pa_active"], 4),
        "pred_pass_pow_k": np.round(pred["pp_active"], 4),
        "u_varp_mean": np.round(pred["u_varp"], 6),
        "u_rel_completion": np.round(pred["u_rel_comp"], 6),
        "u_joint_completion": np.round(pred["u_joint_comp"], 6),
        "u_future_rel": np.round(pred["u_future_rel"], 6),
    })

    g5_report = {
        "k_target": k_target,
        "rho_mode_requested": rho_mode,
        "rho_mode_resolved": resolved_mode,
        "estimator_used": estimator_label,
        "target_mode": target_mode,
        "bootstrap_ci_replicates": boot_n,
        "selected_scaffold_for_modeling": selected_scaffold,
        "cross_harness_warning": cross_harness_warning,
        "fallback_note": fallback_note,
        "M_models": M,
        "T_tasks": T,
        "N_cells": N,
        "n_obs_min": int(np.min(n_obs)),
        "n_obs_max": int(np.max(n_obs)),
        "rho_hat_global_or_mean": round(float(rho_global), 4),
        "leaderboard": leaderboard,
    }
    g5_report["leaderboard_card_markdown"] = _format_leaderboard_card_md(g5_report)
    return g5_report, cell_df


# =============================================================================
# Gate 6: Posterior-Guided Adaptive Retest Recommendation Queue
# =============================================================================
def gate6_adaptive_retest_queue(cell_df, k_target=5, target_mode="completion", recommend_fraction=0.3, retest_csv=None):
    """Rank all (model, task) cells by posterior uncertainty and flag top q fraction for retesting."""
    if cell_df is None or len(cell_df) == 0:
        return {"skipped": True, "reason": "Skipped because Gate 5 extrapolation was skipped or empty."}
    if recommend_fraction is None or float(recommend_fraction) <= 0.0:
        return {"skipped": True, "reason": "Disabled (--recommend-retest 0)."}
    q = float(recommend_fraction)
    if not (0.0 < q <= 1.0):
        raise ValueError(f"--recommend-retest must lie in [0, 1], got {q}")

    qdf = cell_df.copy()
    if target_mode == "future":
        active_col = "u_future_rel"
        tie_col = "u_joint_completion"
    else:
        active_col = "u_joint_completion"
        tie_col = "u_future_rel"

    qdf["active_score"] = qdf[active_col]
    qdf = qdf.sort_values(
        by=["active_score", tie_col, "model", "task"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    qdf.insert(0, "rank", np.arange(1, len(qdf) + 1))

    n_total = len(qdf)
    n_rec = int(round(q * n_total))
    qdf["recommend_retest"] = False
    if n_rec > 0:
        qdf.loc[: n_rec - 1, "recommend_retest"] = True

    if retest_csv:
        qdf.to_csv(retest_csv, index=False, encoding="utf-8", lineterminator="\n")

    # Estimate expected average rollouts if recommended cells are upgraded to k_target (completion mode)
    extra_needed = np.maximum(int(k_target) - qdf["n_obs"].values, 0)
    avg_n_now = float(qdf["n_obs"].mean())
    avg_n_after = float((qdf["n_obs"].values + np.where(qdf["recommend_retest"].values, extra_needed, 0)).mean())

    top10 = []
    for _, r in qdf.head(10).iterrows():
        top10.append({
            "rank": int(r["rank"]),
            "model": str(r["model"]),
            "task": str(r["task"]),
            "k_obs": int(r["k_obs"]),
            "n_obs": int(r["n_obs"]),
            "pred_pass_at_k": float(r["pred_pass_at_k"]),
            "pred_pass_pow_k": float(r["pred_pass_pow_k"]),
            "u_joint_completion": float(r["u_joint_completion"]),
            "u_future_rel": float(r["u_future_rel"]),
            "recommend_retest": bool(r["recommend_retest"]),
        })

    return {
        "k_target": int(k_target),
        "target_mode": target_mode,
        "ranking_metric": active_col,
        "recommend_fraction_q": round(q, 4),
        "n_total_cells": int(n_total),
        "n_recommended_cells": int(n_rec),
        "avg_rollouts_current": round(avg_n_now, 2),
        "avg_rollouts_if_upgraded_to_k": round(avg_n_after, 2),
        "retest_csv_written": str(retest_csv) if retest_csv else None,
        "top10_retest_cells": top10,
    }


def main():
    ap = argparse.ArgumentParser(description="Six-Gate Agent Reliability Audit & Distribution Estimation CLI")
    ap.add_argument("--input", required=True, help="Path to multi-trial parquet or CSV file")
    ap.add_argument("--model-col", default="model_norm")
    ap.add_argument("--task-col", default="task_name")
    ap.add_argument("--scaffold-col", default="scaffold")
    ap.add_argument("--resolved-col", default="resolved")
    ap.add_argument("--dedup-cols", default="duration_seconds,n_input_tokens,n_output_tokens")
    ap.add_argument("--primary-scaffold", default=None, help="Single scaffold filter for Gates 4-6 BB-IRT modeling")
    ap.add_argument("--out-json", default=None)

    # Gate 5 flags: Low-Budget n -> k Extrapolation & Minimal Distribution Leaderboard Card
    ap.add_argument("--extrapolate-k", type=int, default=5, help="Target k for pass@k / pass^k extrapolation (0 disables Gate 5)")
    ap.add_argument(
        "--rho-mode", choices=["auto", "global", "per_model", "model_only"], default="auto",
        help="Overdispersion estimator (auto uses IRT BB_Model_Post for M>=5 and Model-Only BB_Post for M<5)",
    )
    ap.add_argument(
        "--target-mode", choices=["completion", "future"], default="completion",
        help="Target estimand: 'completion' (Full-k archive completion) or 'future' (independent future-k deployment)",
    )
    ap.add_argument(
        "--bootstrap-ci", type=int, default=0,
        help="Offline CPU task-cluster bootstrap replicates for 95%% CIs (0 disables; e.g. 200 uses zero extra LLM rollouts)",
    )
    ap.add_argument("--card-md", default=None, help="Optional output path for Minimal Distribution Leaderboard Card Markdown")

    # Gate 6 flags: Posterior-Guided Adaptive Retest Queue
    ap.add_argument(
        "--recommend-retest", type=float, default=0.3,
        help="Fraction q in [0, 1] of cells flagged for adaptive retesting (0 disables Gate 6)",
    )
    ap.add_argument("--retest-csv", default=None, help="Optional CSV output path for the full ranked adaptive retest queue")
    args = ap.parse_args()

    df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input)
    extra_cols = [c.strip() for c in args.dedup_cols.split(",") if c.strip()]

    dedup, g1 = gate1_variance_preservation(df, args.model_col, args.task_col, args.scaffold_col, args.resolved_col, extra_cols)
    g2 = gate2_additive_identifiability(dedup, args.model_col, args.task_col, args.scaffold_col, args.resolved_col)
    g3 = gate3_flip_decomposition(dedup, args.model_col, args.task_col, args.scaffold_col, args.resolved_col)

    df_model, selected_scaffold, cross_harness_warning = _select_modeling_slice(
        dedup, args.scaffold_col, args.primary_scaffold
    )

    g4 = gate4_betabinomial_and_flakiness(df_model, args.model_col, args.task_col, args.resolved_col, min_trials=4)
    if g4.get("skipped"):
        g4_low = gate4_betabinomial_and_flakiness(df_model, args.model_col, args.task_col, args.resolved_col, min_trials=2)
        if not g4_low.get("skipped"):
            g4_low["min_trials_used"] = 2
            g4 = g4_low

    g5, cell_df = gate5_extrapolate_distribution_card(
        df_model,
        args.model_col,
        args.task_col,
        args.resolved_col,
        k_target=args.extrapolate_k,
        rho_mode=args.rho_mode,
        target_mode=args.target_mode,
        bootstrap_ci=args.bootstrap_ci,
        min_trials=2,
        hygiene_report=g1,
        selected_scaffold=selected_scaffold,
        cross_harness_warning=cross_harness_warning,
    )

    g6 = gate6_adaptive_retest_queue(
        cell_df,
        k_target=args.extrapolate_k,
        target_mode=args.target_mode,
        recommend_fraction=args.recommend_retest,
        retest_csv=args.retest_csv,
    )

    report = {
        "input_file": os.path.basename(args.input),
        "selected_scaffold_for_modeling": selected_scaffold,
        "cross_harness_warning": cross_harness_warning,
        "Gate1_Variance_Preservation": g1,
        "Gate2_Additive_Identifiability": g2,
        "Gate3_Cross_Harness_Flip_Decomposition": g3,
        "Gate4_BetaBinomial_and_Task_Flakiness": g4,
        "Gate5_Extrapolation_and_Distribution_Card": {
            k: v for k, v in g5.items() if k != "leaderboard_card_markdown"
        },
        "Gate6_Adaptive_Retest_Queue": g6,
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if g5.get("leaderboard_card_markdown"):
        print("\n" + g5["leaderboard_card_markdown"])
        if args.card_md:
            with open(args.card_md, "w", encoding="utf-8", newline="\n") as f:
                f.write(g5["leaderboard_card_markdown"] + "\n")
            print(f"\nSaved Minimal Distribution Leaderboard Card -> {args.card_md}")

    if not g6.get("skipped"):
        print(
            f"\n[Gate 6 Adaptive Retest Queue] Flagged top {g6['n_recommended_cells']}/{g6['n_total_cells']} cells "
            f"(q={g6['recommend_fraction_q']:.0%}, metric={g6['ranking_metric']}, "
            f"avg rollouts {g6['avg_rollouts_current']:.2f} -> {g6['avg_rollouts_if_upgraded_to_k']:.2f})"
        )
        if args.retest_csv:
            print(f"Saved full ranked adaptive retest queue -> {args.retest_csv}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved audit report -> {args.out_json}")


if __name__ == "__main__":
    main()
