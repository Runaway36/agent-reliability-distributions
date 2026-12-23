# -*- coding: utf-8 -*-
"""
m28_reviewer2_lock.py
Three focused zero-API experiments closing Reviewer 2's core methodological critiques:
  1. 100% Real-Data Strictly Disjoint Future Adaptive Retesting ({1,2} -> upgrade q% to {3} -> evaluate on untouched {4,5}):
     Tests Random, Task Flaky (1-ICC), Naive Split (k2=1), BB_FutureRel2_Var, and exact 1-step Bayes-optimal
     BB_FutureRel2_EVR across 30 random trial permutations on all 3 real exact-n=5 benchmarks (TB2, SWE-Py, SWE-Multi).
  2. Misspecified Non-Beta-Binomial DGPs for Independent Future-5 Deployment:
     Tests Logit-Normal Binomial mixtures and Nonparametric 3-component discrete mixtures (zero Beta parametric form)
     calibrated to TB2 & SWE-Py overdispersion, evaluating a misspecified Beta-Binomial model (BB_FutureRel)
     against Random, Task Flaky, and Naive Split (k2=1).
  3. 1D Rasch vs. 2PL IRT vs. 2D MIRT vs. 3D MIRT (5-fold cell CV + residual overdispersion rho_res + n=2 -> 5):
     Tests whether adding item discrimination (2PL) or multidimensional latent factors (2D/3D MIRT, tuned across
     an L2 regularization grid with analytical gradients) eliminates the U-shaped overdispersion, and compares
     held-out LL, Jensen bias, histogram TVD, residual rho, and n=2 -> 5 extrapolation against 1D Rasch + BB.

Output: paper1_agent_reliability/m28_reviewer2_lock.json
"""
import os, sys, json, time, warnings
from pathlib import Path
import numpy as np
from scipy.special import expit, gammaln
from scipy.optimize import minimize, minimize_scalar

warnings.filterwarnings("ignore")

P1 = Path(__file__).resolve().parent.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

import scripts.m14b_betabinomial_stability_rasch as m14b


def beta_ratio(a, b, da, db):
    return np.exp(
        gammaln(a + da) + gammaln(b + db) - gammaln(a + b + da + db)
        - (gammaln(a) + gammaln(b) - gammaln(a + b))
    )


def bb_ll_given_p(k, n, p, rho):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    rho = float(np.clip(rho, 1e-6, 0.999))
    nu = (1.0 - rho) / rho
    a = p * nu
    b = (1.0 - p) * nu
    log_c = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    ll = log_c + gammaln(k + a) + gammaln(n - k + b) - gammaln(n + a + b) - (gammaln(a) + gammaln(b) - gammaln(a + b))
    return ll


def fit_scalar_rho_given_p(k, n, p):
    """Exact 1D MLE of scalar Beta-Binomial rho given fixed cell means p."""
    def nll(logit_rho):
        rho = float(expit(np.clip(logit_rho, -10.0, 10.0)))
        return -float(np.sum(bb_ll_given_p(k, n, p, rho)))
    res = minimize_scalar(nll, bounds=(-8.0, 5.0), method="bounded")
    return float(expit(res.x))


def binom_ll(k, n, p):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    log_c = gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
    return log_c + k * np.log(p) + (n - k) * np.log(1.0 - p)


def bb_hist_and_metrics(k_obs, p_pred, rho=0.0, n=5):
    """Compute expected 0..n histogram TVD, pass@n / pass^n bias (pp), and LL."""
    N = len(k_obs)
    emp_hist = np.bincount(k_obs.astype(int), minlength=n + 1) / N
    p = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
    ks = np.arange(n + 1, dtype=float)
    pred_pmf = np.zeros((N, n + 1))
    if rho <= 1e-7:
        for ki in range(n + 1):
            pred_pmf[:, ki] = np.exp(binom_ll(np.full(N, float(ki)), np.full(N, float(n)), p))
        ll = float(np.sum(binom_ll(k_obs, np.full(N, float(n)), p)))
    else:
        for ki in range(n + 1):
            pred_pmf[:, ki] = np.exp(bb_ll_given_p(np.full(N, float(ki)), np.full(N, float(n)), p, rho))
        ll = float(np.sum(bb_ll_given_p(k_obs, np.full(N, float(n)), p, rho)))
    pred_hist = pred_pmf.mean(axis=0)
    tvd = 0.5 * float(np.sum(np.abs(emp_hist - pred_hist)))
    pred_pa = 1.0 - pred_pmf[:, 0]
    pred_pp = pred_pmf[:, n]
    obs_pa = (k_obs >= 1).astype(float)
    obs_pp = (k_obs == n).astype(float)
    bias_pa_pp = 100.0 * float(np.mean(pred_pa - obs_pa))
    bias_pp_pp = 100.0 * float(np.mean(pred_pp - obs_pp))
    return {
        "ll": round(ll, 2),
        "tvd_pct": round(100.0 * tvd, 2),
        "bias_pa5_pp": round(bias_pa_pp, 2),
        "bias_pp5_pp": round(bias_pp_pp, 2),
    }


def extract_real_exact5(df, mcol, tcol):
    """Return m_idx, t_idx, Y (N x 5 binary array), M, T for exact-n=5 cells."""
    g_cnt = df.groupby([mcol, tcol])["resolved"].size()
    valid_keys = g_cnt[g_cnt == 5].index
    sub = df.set_index([mcol, tcol]).loc[valid_keys].reset_index()
    models = sorted(sub[mcol].unique())
    tasks = sorted(sub[tcol].unique())
    m2i = {m: i for i, m in enumerate(models)}
    t2i = {t: i for i, t in enumerate(tasks)}
    m_list, t_list, y_rows = [], [], []
    for (m, t), grp in sub.groupby([mcol, tcol], sort=True):
        vals = grp["resolved"].astype(int).to_numpy()
        if len(vals) == 5:
            m_list.append(m2i[m])
            t_list.append(t2i[t])
            y_rows.append(vals)
    return (
        np.asarray(m_list, dtype=int),
        np.asarray(t_list, dtype=int),
        np.asarray(y_rows, dtype=int),
        len(models),
        len(tasks),
    )


def estimate_task_flakiness_n2(m_idx, t_idx, k2, M, T):
    """Estimate task 1-ICC strictly from n=2 observations."""
    p2 = k2 / 2.0
    v_cell = k2 * (2.0 - k2) / 2.0  # unbiased 2*p*(1-p)/2 = p*(1-p)
    flak = np.zeros(T)
    for t in range(T):
        mask = (t_idx == t)
        if not np.any(mask):
            continue
        pbar = float(np.mean(p2[mask]))
        denom = pbar * (1.0 - pbar)
        if denom > 1e-4:
            flak[t] = float(np.mean(v_cell[mask])) / denom
        else:
            flak[t] = 0.0
    return flak[t_idx]


def bb_future2_moments_and_evr(a, b):
    """Exact posterior means, variances, and 1-step Bayes-optimal EVR for future k=2 reliability."""
    s = a + b
    # Future pass@2 = 1 - (1-P)^2; Future pass^2 = P^2
    e_q2 = (b * (b + 1.0)) / (s * (s + 1.0))
    e_p2 = (a * (a + 1.0)) / (s * (s + 1.0))
    mu_pa2 = 1.0 - e_q2
    mu_pp2 = e_p2

    e_q4 = beta_ratio(a, b, 0.0, 4.0)
    e_p4 = beta_ratio(a, b, 4.0, 0.0)
    var_pa2 = np.clip(e_q4 - e_q2 ** 2, 0.0, 1.0)
    var_pp2 = np.clip(e_p4 - e_p2 ** 2, 0.0, 1.0)

    # Exact 1-step Expected Variance Reduction (EVR) from observing Y3 ~ Bern(P)
    # By Law of Total Variance: EVR = p_hat * (1 - p_hat) * (mu(a+1,b) - mu(a,b+1))^2
    p_hat = a / s
    s1 = s + 1.0
    mu_pa2_1 = 1.0 - (b * (b + 1.0)) / (s1 * (s1 + 1.0))
    mu_pa2_0 = 1.0 - ((b + 1.0) * (b + 2.0)) / (s1 * (s1 + 1.0))
    mu_pp2_1 = ((a + 1.0) * (a + 2.0)) / (s1 * (s1 + 1.0))
    mu_pp2_0 = (a * (a + 1.0)) / (s1 * (s1 + 1.0))
    evr_rel = p_hat * (1.0 - p_hat) * ((mu_pa2_1 - mu_pa2_0) ** 2 + (mu_pp2_1 - mu_pp2_0) ** 2)
    evr_mean = p_hat * (1.0 - p_hat) * ((a + 1.0) / s1 - a / s1) ** 2
    return mu_pa2, mu_pp2, var_pa2 + var_pp2, evr_rel, evr_mean


# =============================================================================
# Experiment 1: 100% Real-Data Disjoint Future Adaptive Retesting ({1,2}->{3}->{4,5})
# =============================================================================
def run_exp1_real_disjoint_future(datasets, n_reps=30, seed=2026):
    rng = np.random.default_rng(seed)
    qs = [0.3, 0.5]
    policies = [
        "Baseline_n2",
        "Random",
        "Task_Flaky_1mICC",
        "Naive_Split_k2eq1",
        "BB_FutureRel2_Var",
        "BB_FutureRel2_EVR",
        "Full_n3_OracleBudget",
    ]
    out = {}
    for bname, (m_idx, t_idx, Y, M, T) in datasets.items():
        N = len(m_idx)
        acc = {pol: {str(q): {"brier_pa2": [], "brier_pp2": [], "brier_avg": [], "mse_p1": []}
                     for q in qs} for pol in policies}
        for rep in range(n_reps):
            # Independently permute the 5 real rollouts per cell
            perm = np.argsort(rng.random((N, 5)), axis=1)
            Yp = np.take_along_axis(Y, perm, axis=1)
            k2 = (Yp[:, 0] + Yp[:, 1]).astype(float)
            y3 = Yp[:, 2].astype(float)
            k3 = k2 + y3
            k_fut2 = (Yp[:, 3] + Yp[:, 4]).astype(float)
            obs_pa2 = (k_fut2 >= 1.0).astype(float)
            obs_pp2 = (k_fut2 == 2.0).astype(float)
            obs_p1 = k_fut2 / 2.0

            # Fit single-scalar BB IRT strictly on initial n=2
            n2 = np.full(N, 2.0)
            th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
                m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b
            )
            rho_hat = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
            nu_hat = (1.0 - rho_hat) / rho_hat
            p_hat = expit(th_g[m_idx] - b_g[t_idx])
            a0 = p_hat * nu_hat
            b0 = (1.0 - p_hat) * nu_hat

            a2, b2 = a0 + k2, b0 + (2.0 - k2)
            a3, b3 = a0 + k3, b0 + (3.0 - k3)

            pa2_2, pp2_2, var_rel2, evr_rel2, _ = bb_future2_moments_and_evr(a2, b2)
            pa2_3, pp2_3, _, _, _ = bb_future2_moments_and_evr(a3, b3)
            p1_2 = a2 / (a2 + b2)
            p1_3 = a3 / (a3 + b3)

            flak_score = estimate_task_flakiness_n2(m_idx, t_idx, k2, M, T)
            jitter = rng.uniform(0.0, 1e-9, N)
            scores = {
                "Random": rng.random(N),
                "Task_Flaky_1mICC": flak_score + jitter,
                "Naive_Split_k2eq1": (k2 == 1.0).astype(float) + jitter,
                "BB_FutureRel2_Var": var_rel2 + jitter,
                "BB_FutureRel2_EVR": evr_rel2 + jitter,
            }

            for q in qs:
                K = int(round(q * N))
                for pol in policies:
                    if pol == "Baseline_n2":
                        sel = np.zeros(N, dtype=bool)
                    elif pol == "Full_n3_OracleBudget":
                        sel = np.ones(N, dtype=bool)
                    else:
                        idx = np.argpartition(-scores[pol], K - 1)[:K]
                        sel = np.zeros(N, dtype=bool)
                        sel[idx] = True

                    pred_pa2 = np.where(sel, pa2_3, pa2_2)
                    pred_pp2 = np.where(sel, pp2_3, pp2_2)
                    pred_p1 = np.where(sel, p1_3, p1_2)

                    b_pa = float(np.mean((pred_pa2 - obs_pa2) ** 2))
                    b_pp = float(np.mean((pred_pp2 - obs_pp2) ** 2))
                    b_av = 0.5 * (b_pa + b_pp)
                    m_p1 = float(np.mean((pred_p1 - obs_p1) ** 2))
                    acc[pol][str(q)]["brier_pa2"].append(b_pa)
                    acc[pol][str(q)]["brier_pp2"].append(b_pp)
                    acc[pol][str(q)]["brier_avg"].append(b_av)
                    acc[pol][str(q)]["mse_p1"].append(m_p1)

        b_res = {}
        for q in qs:
            qs_key = f"q={int(q*100)}%"
            base_arr = np.asarray(acc["Baseline_n2"][str(q)]["brier_avg"])
            full_arr = np.asarray(acc["Full_n3_OracleBudget"][str(q)]["brier_avg"])
            rand_arr = np.asarray(acc["Random"][str(q)]["brier_avg"])
            split_arr = np.asarray(acc["Naive_Split_k2eq1"][str(q)]["brier_avg"])
            full_gain = float(np.mean(base_arr - full_arr))

            q_dict = {"full_n3_brier_gain": round(full_gain, 6)}
            for pol in policies:
                cur_arr = np.asarray(acc[pol][str(q)]["brier_avg"])
                gain = float(np.mean(base_arr - cur_arr))
                pct_of_full = 100.0 * gain / full_gain if full_gain > 1e-9 else 0.0
                diff_vs_rand = cur_arr - rand_arr
                diff_vs_split = cur_arr - split_arr
                q_dict[pol] = {
                    "brier_pa2": round(float(np.mean(acc[pol][str(q)]["brier_pa2"])), 5),
                    "brier_pp2": round(float(np.mean(acc[pol][str(q)]["brier_pp2"])), 5),
                    "brier_avg": round(float(np.mean(cur_arr)), 5),
                    "mse_p1": round(float(np.mean(acc[pol][str(q)]["mse_p1"])), 5),
                    "pct_of_full_n3_gain": round(pct_of_full, 1),
                    "win_rate_vs_random_pct": round(100.0 * float(np.mean(diff_vs_rand < 0.0)), 1),
                    "win_rate_vs_split_pct": round(100.0 * float(np.mean(diff_vs_split < 0.0)), 1),
                    "paired_t_vs_random": round(float(np.mean(diff_vs_rand) / (np.std(diff_vs_rand, ddof=1) / np.sqrt(n_reps) + 1e-12)), 2),
                }
            b_res[qs_key] = q_dict
        out[bname] = b_res
    return out


# =============================================================================
# Experiment 2: Misspecified Non-Beta-Binomial DGPs for Independent Future-5
# =============================================================================
def bb_future5_moments(a, b):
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


def run_exp2_misspecified_future5(n_reps=20, seed=2027):
    rng = np.random.default_rng(seed)
    # Four misspecified regimes (NO Beta distribution used to generate P_true!):
    # 1-2: Logit-Normal Binomial mixtures tuned to match TB2 (rho~0.22) and SWE-Py (rho~0.27)
    # 3-4: Nonparametric 3-component discrete-spike mixtures (sharp boundary spikes + uniform interior)
    regimes = [
        ("LogitNormal_TB2",   32, 89, "logit_normal", 1.38),
        ("LogitNormal_SWEPy", 23, 95, "logit_normal", 1.62),
        ("NonParamMix_TB2",   32, 89, "discrete_mix", 0.34),
        ("NonParamMix_SWEPy", 23, 95, "discrete_mix", 0.42),
    ]
    policies = ["Random", "Task_Flaky_1mICC", "Naive_Split_k2eq1", "BB_Joint_Future", "BB_FutureRel"]
    q = 0.30
    out = {}

    for rname, M, T, dgp_type, param in regimes:
        m_idx = np.repeat(np.arange(M), T)
        t_idx = np.tile(np.arange(T), M)
        N = M * T
        acc = {pol: {"mse_lat_pa5": [], "mse_lat_pp5": [], "brier_fut_pa5": [], "brier_fut_pp5": [],
                     "mae_lat_pa5": [], "mae_lat_pp5": [], "mse_lat_p": []}
               for pol in policies}
        rho_hats = []

        for rep in range(n_reps):
            th = rng.normal(0.0, 1.1, M)
            bt = rng.normal(0.0, 1.5, T)
            eta0 = th[m_idx] - bt[t_idx]
            p_base = expit(eta0)

            if dgp_type == "logit_normal":
                # Strictly Logit-Normal (non-Beta!)
                P_true = expit(eta0 + rng.normal(0.0, param, N))
            else:
                # Strictly Nonparametric 3-component mixture (boundary spikes at 0.01/0.99 + interior triangular)
                # With prob = param, cell snaps to boundary (0.99 with prob p_base, else 0.01);
                # otherwise cell sits in noisy interior centered near p_base
                u_comp = rng.random(N)
                is_boundary = u_comp < param
                is_hi = rng.random(N) < p_base
                p_interior = np.clip(p_base + rng.uniform(-0.12, 0.12, N), 0.05, 0.95)
                P_true = np.where(is_boundary, np.where(is_hi, 0.99, 0.01), p_interior)

            lat_pa5 = 1.0 - (1.0 - P_true) ** 5
            lat_pp5 = P_true ** 5
            true_m_pa5 = np.array([lat_pa5[m_idx == m].mean() for m in range(M)])
            true_m_pp5 = np.array([lat_pp5[m_idx == m].mean() for m in range(M)])

            k_fut5 = rng.binomial(5, P_true)
            obs_fut_pa5 = (k_fut5 >= 1).astype(float)
            obs_fut_pp5 = (k_fut5 == 5).astype(float)

            k2 = rng.binomial(2, P_true).astype(float)
            k3_up = rng.binomial(3, P_true).astype(float)
            k5_obs = k2 + k3_up

            # Fit MISSPECIFIED single-scalar Beta-Binomial IRT strictly on n=2
            n2 = np.full(N, 2.0)
            th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
                m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b
            )
            rho_hat = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
            rho_hats.append(rho_hat)
            nu_hat = (1.0 - rho_hat) / rho_hat
            p_hat = expit(th_g[m_idx] - b_g[t_idx])
            a0 = p_hat * nu_hat
            b0 = (1.0 - p_hat) * nu_hat

            a2, b2 = a0 + k2, b0 + (2.0 - k2)
            a5, b5 = a0 + k5_obs, b0 + (5.0 - k5_obs)

            f_pa5_2, f_pp5_2, v_pa5_2, v_pp5_2, vp_2 = bb_future5_moments(a2, b2)
            f_pa5_5, f_pp5_5, _, _, _ = bb_future5_moments(a5, b5)
            p_post_2 = a2 / (a2 + b2)
            p_post_5 = a5 / (a5 + b5)

            flak_score = estimate_task_flakiness_n2(m_idx, t_idx, k2, M, T)
            v_rel = v_pa5_2 + v_pp5_2
            jitter = rng.uniform(0.0, 1e-9, N)
            scores = {
                "Random": rng.random(N),
                "Task_Flaky_1mICC": flak_score + jitter,
                "Naive_Split_k2eq1": (k2 == 1.0).astype(float) + jitter,
                "BB_Joint_Future": v_rel / (np.max(v_rel) + 1e-9) + vp_2 / (np.max(vp_2) + 1e-9) + jitter,
                "BB_FutureRel": v_rel + jitter,
            }

            K = int(round(q * N))
            for pol in policies:
                idx = np.argpartition(-scores[pol], K - 1)[:K]
                sel = np.zeros(N, dtype=bool)
                sel[idx] = True
                pr_pa5 = np.where(sel, f_pa5_5, f_pa5_2)
                pr_pp5 = np.where(sel, f_pp5_5, f_pp5_2)
                pr_p = np.where(sel, p_post_5, p_post_2)

                m_pa5 = np.array([pr_pa5[m_idx == m].mean() for m in range(M)])
                m_pp5 = np.array([pr_pp5[m_idx == m].mean() for m in range(M)])

                acc[pol]["mse_lat_pa5"].append(float(np.mean((pr_pa5 - lat_pa5) ** 2)))
                acc[pol]["mse_lat_pp5"].append(float(np.mean((pr_pp5 - lat_pp5) ** 2)))
                acc[pol]["brier_fut_pa5"].append(float(np.mean((pr_pa5 - obs_fut_pa5) ** 2)))
                acc[pol]["brier_fut_pp5"].append(float(np.mean((pr_pp5 - obs_fut_pp5) ** 2)))
                acc[pol]["mae_lat_pa5"].append(100.0 * float(np.mean(np.abs(m_pa5 - true_m_pa5))))
                acc[pol]["mae_lat_pp5"].append(100.0 * float(np.mean(np.abs(m_pp5 - true_m_pp5))))
                acc[pol]["mse_lat_p"].append(float(np.mean((pr_p - P_true) ** 2)))

        r_dict = {"mean_fitted_rho_on_n2": round(float(np.mean(rho_hats)), 3)}
        rand_avg = 0.5 * (np.mean(acc["Random"]["mse_lat_pa5"]) + np.mean(acc["Random"]["mse_lat_pp5"]))
        for pol in policies:
            pa = float(np.mean(acc[pol]["mse_lat_pa5"]))
            pp = float(np.mean(acc[pol]["mse_lat_pp5"]))
            avg = 0.5 * (pa + pp)
            r_dict[pol] = {
                "mse_lat_pa5": round(pa, 4),
                "mse_lat_pp5": round(pp, 4),
                "rel_vs_random_pct": round(100.0 * (avg - rand_avg) / rand_avg, 2),
                "brier_fut_pa5": round(float(np.mean(acc[pol]["brier_fut_pa5"])), 4),
                "brier_fut_pp5": round(float(np.mean(acc[pol]["brier_fut_pp5"])), 4),
                "mae_lat_pa5_pp": round(float(np.mean(acc[pol]["mae_lat_pa5"])), 2),
                "mae_lat_pp5_pp": round(float(np.mean(acc[pol]["mae_lat_pp5"])), 2),
                "mse_lat_p": round(float(np.mean(acc[pol]["mse_lat_p"])), 4),
            }
        out[rname] = r_dict
    return out


# =============================================================================
# Experiment 3: 1D Rasch vs. 2PL IRT vs. 2D MIRT vs. 3D MIRT (5-Fold CV + n=2->5)
# =============================================================================
def fit_2pl_binomial(m_idx, t_idx, k, n, M, T, lam_a=0.5, lam_tb=0.05):
    """Regularized 2PL Binomial IRT: eta = exp(log_a[t]) * theta[m] - b[t]."""
    def obj_grad(x):
        th = x[:M]
        bt = x[M:M + T]
        la = np.clip(x[M + T:], -2.0, 2.0)
        a = np.exp(la)
        eta = a[t_idx] * th[m_idx] - bt[t_idx]
        p = expit(eta)
        # nll = -sum(k*log(p) + (n-k)*log(1-p)) = sum(n*log(1+exp(eta)) - k*eta)
        nll = np.sum(n * np.logaddexp(0.0, eta) - k * eta)
        reg = 0.5 * lam_tb * (np.sum(th ** 2) + np.sum(bt ** 2)) + 0.5 * lam_a * np.sum(la ** 2)
        d_eta = n * p - k
        g_th = np.bincount(m_idx, weights=d_eta * a[t_idx], minlength=M) + lam_tb * th
        g_bt = np.bincount(t_idx, weights=-d_eta, minlength=T) + lam_tb * bt
        g_la = np.bincount(t_idx, weights=d_eta * a[t_idx] * th[m_idx], minlength=T) + lam_a * la
        return float(nll + reg), np.concatenate([g_th, g_bt, g_la])

    th0, b0 = m14b.fit_binomial_rasch(m_idx, t_idx, k, n, M, T)
    x0 = np.concatenate([th0, b0, np.zeros(T)])
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    x = res.x
    return x[:M], x[M:M + T], np.exp(np.clip(x[M + T:], -2.0, 2.0))


def fit_mirt_binomial(m_idx, t_idx, k, n, M, T, d_extra=1, lam_fac=1.0, lam_tb=0.05, seed=0):
    """
    Multidimensional IRT (d = 1 + d_extra dimensions) parameterized cleanly around 1D Rasch:
      eta_{m,t} = theta_m - b_t + sum_{r=1}^{d_extra} U_{m,r} V_{t,r}
    With d_extra=1 this is a full 2D compensatory MIRT; with d_extra=2 it is a 3D MIRT.
    Using multi-start SVD/random init + exact analytical gradients.
    """
    th0, b0 = m14b.fit_binomial_rasch(m_idx, t_idx, k, n, M, T)
    rng = np.random.default_rng(seed)

    def obj_grad(x):
        th = x[:M]
        bt = x[M:M + T]
        U = x[M + T:M + T + M * d_extra].reshape(M, d_extra)
        V = x[M + T + M * d_extra:].reshape(T, d_extra)
        eta = th[m_idx] - bt[t_idx] + np.sum(U[m_idx] * V[t_idx], axis=1)
        p = expit(eta)
        nll = np.sum(n * np.logaddexp(0.0, eta) - k * eta)
        reg = (0.5 * lam_tb * (np.sum(th ** 2) + np.sum(bt ** 2))
               + 0.5 * lam_fac * (np.sum(U ** 2) + np.sum(V ** 2)))
        d_eta = n * p - k
        g_th = np.bincount(m_idx, weights=d_eta, minlength=M) + lam_tb * th
        g_bt = np.bincount(t_idx, weights=-d_eta, minlength=T) + lam_tb * bt
        g_U = np.zeros_like(U)
        g_V = np.zeros_like(V)
        for r in range(d_extra):
            g_U[:, r] = np.bincount(m_idx, weights=d_eta * V[t_idx, r], minlength=M) + lam_fac * U[:, r]
            g_V[:, r] = np.bincount(t_idx, weights=d_eta * U[m_idx, r], minlength=T) + lam_fac * V[:, r]
        return float(nll + reg), np.concatenate([g_th, g_bt, g_U.ravel(), g_V.ravel()])

    # Residual-SVD initialization for deterministic, high-quality local optimum
    R_mat = np.zeros((M, T))
    p0 = expit(th0[m_idx] - b0[t_idx])
    R_mat[m_idx, t_idx] = (k / np.maximum(n, 1.0)) - p0
    u_svd, s_svd, vt_svd = np.linalg.svd(R_mat, full_matrices=False)
    U0 = u_svd[:, :d_extra] * np.sqrt(np.maximum(s_svd[:d_extra], 1e-3))
    V0 = vt_svd[:d_extra, :].T * np.sqrt(np.maximum(s_svd[:d_extra], 1e-3))
    # Add tiny jitter to break exact symmetry
    U0 = U0 + rng.normal(0.0, 0.05, U0.shape)
    V0 = V0 + rng.normal(0.0, 0.05, V0.shape)

    x0 = np.concatenate([th0, b0, U0.ravel(), V0.ravel()])
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    x = res.x
    th = x[:M]
    bt = x[M:M + T]
    U = x[M + T:M + T + M * d_extra].reshape(M, d_extra)
    V = x[M + T + M * d_extra:].reshape(T, d_extra)
    return th, bt, U, V


def run_exp3_mirt_comparison(datasets, seed=42):
    rng = np.random.default_rng(seed)
    out = {}
    for bname, (m_idx, t_idx, Y, M, T) in datasets.items():
        N = len(m_idx)
        k_all = Y.sum(axis=1).astype(float)
        n_all = np.full(N, 5.0)

        # Stratified 5-fold CV over cells (balanced across models)
        fold_id = np.zeros(N, dtype=int)
        for m in range(M):
            idx_m = np.where(m_idx == m)[0]
            perm_m = rng.permutation(idx_m)
            for j, ii in enumerate(perm_m):
                fold_id[ii] = j % 5

        def eval_model_cv(model_name, lam_grid):
            best = None
            for lam in lam_grid:
                oof_p = np.zeros(N)
                oof_rho = np.zeros(N)
                fold_rhos = []
                for f in range(5):
                    tr = (fold_id != f)
                    te = (fold_id == f)
                    if model_name == "1D_Rasch":
                        th, bt = m14b.fit_binomial_rasch(m_idx[tr], t_idx[tr], k_all[tr], n_all[tr], M, T)
                        p_tr = expit(th[m_idx[tr]] - bt[t_idx[tr]])
                        p_te = expit(th[m_idx[te]] - bt[t_idx[te]])
                    elif model_name == "2PL":
                        th, bt, a = fit_2pl_binomial(m_idx[tr], t_idx[tr], k_all[tr], n_all[tr], M, T, lam_a=lam, lam_tb=0.02)
                        p_tr = expit(a[t_idx[tr]] * th[m_idx[tr]] - bt[t_idx[tr]])
                        p_te = expit(a[t_idx[te]] * th[m_idx[te]] - bt[t_idx[te]])
                    elif model_name == "2D_MIRT":
                        th, bt, U, V = fit_mirt_binomial(m_idx[tr], t_idx[tr], k_all[tr], n_all[tr], M, T, d_extra=1, lam_fac=lam, lam_tb=0.02, seed=seed + f)
                        p_tr = expit(th[m_idx[tr]] - bt[t_idx[tr]] + np.sum(U[m_idx[tr]] * V[t_idx[tr]], axis=1))
                        p_te = expit(th[m_idx[te]] - bt[t_idx[te]] + np.sum(U[m_idx[te]] * V[t_idx[te]], axis=1))
                    elif model_name == "3D_MIRT":
                        th, bt, U, V = fit_mirt_binomial(m_idx[tr], t_idx[tr], k_all[tr], n_all[tr], M, T, d_extra=2, lam_fac=lam, lam_tb=0.02, seed=seed + f)
                        p_tr = expit(th[m_idx[tr]] - bt[t_idx[tr]] + np.sum(U[m_idx[tr]] * V[t_idx[tr]], axis=1))
                        p_te = expit(th[m_idx[te]] - bt[t_idx[te]] + np.sum(U[m_idx[te]] * V[t_idx[te]], axis=1))
                    # Fit residual scalar BB rho on training fold (joint-style or conditional on p_tr)
                    if model_name == "1D_Rasch":
                        th_g, bt_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
                            m_idx[tr], t_idx[tr], k_all[tr], n_all[tr], M, T, mode="global", init_th=th, init_b=bt
                        )
                        rho_tr = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
                    else:
                        rho_tr = fit_scalar_rho_given_p(k_all[tr], n_all[tr], p_tr)
                    oof_p[te] = p_te
                    oof_rho[te] = rho_tr
                    fold_rhos.append(rho_tr)

                # Evaluate Binomial OOF metrics
                bin_m = bb_hist_and_metrics(k_all, oof_p, rho=0.0, n=5)
                # Also measure OOF residual rho directly on held-out cells (unbiased diagnostic!)
                rho_oof_diag = fit_scalar_rho_given_p(k_all, n_all, oof_p)
                # Evaluate Model + fold-fitted scalar BB OOF metrics
                bb_ll_cells = np.array([bb_ll_given_p(k_all[i], 5.0, oof_p[i], oof_rho[i]) for i in range(N)])
                bb_m = bb_hist_and_metrics(k_all, oof_p, rho=float(np.mean(fold_rhos)), n=5)
                bb_m["ll"] = round(float(np.sum(bb_ll_cells)), 2)

                cand = {
                    "best_lam": lam,
                    "bin_oof": bin_m,
                    "bb_oof": bb_m,
                    "mean_train_rho_res": round(float(np.mean(fold_rhos)), 3),
                    "oof_rho_res": round(rho_oof_diag, 3),
                }
                if best is None or cand["bin_oof"]["ll"] > best["bin_oof"]["ll"]:
                    best = cand
            return best

        res_1d = eval_model_cv("1D_Rasch", [0.0])
        res_2pl = eval_model_cv("2PL", [0.3, 1.0, 3.0, 10.0, 25.0])
        res_2d = eval_model_cv("2D_MIRT", [0.5, 1.5, 3.0, 6.0, 12.0])
        res_3d = eval_model_cv("3D_MIRT", [1.0, 3.0, 6.0, 12.0, 20.0])

        # Also run n=2 -> 5 extrapolation comparison (10 random 2-vs-3 splits)
        n2_rng = np.random.default_rng(seed + 100)
        n2_acc = {k: {"mae_pa5": [], "mae_pp5": [], "brier_pa5": [], "brier_pp5": []}
                  for k in ["1D_Rasch_Bin", "2PL_Bin", "2D_MIRT_Bin", "1D_BB_Post", "2D_MIRT_BB_Post"]}
        lam_2pl = res_2pl["best_lam"]
        lam_2d = res_2d["best_lam"]

        for sp in range(10):
            perm = np.argsort(n2_rng.random((N, 5)), axis=1)
            Yp = np.take_along_axis(Y, perm, axis=1)
            k2 = (Yp[:, 0] + Yp[:, 1]).astype(float)
            k5 = k_all
            obs_pa5 = (k5 >= 1.0).astype(float)
            obs_pp5 = (k5 == 5.0).astype(float)
            true_m_pa5 = np.array([obs_pa5[m_idx == m].mean() for m in range(M)])
            true_m_pp5 = np.array([obs_pp5[m_idx == m].mean() for m in range(M)])
            n2 = np.full(N, 2.0)

            # 1D Rasch Binomial + 1D BB Post
            th1, b1 = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            p1 = expit(th1[m_idx] - b1[t_idx])
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th1, init_b=b1)
            rho1 = float(np.clip(expit(np.clip(a0_g, -8.0, 8.0)), 1e-4, 0.99))
            p1g = expit(th_g[m_idx] - b_g[t_idx])

            # 2PL Binomial
            th2p, b2p, a2p = fit_2pl_binomial(m_idx, t_idx, k2, n2, M, T, lam_a=lam_2pl, lam_tb=0.02)
            p2p = expit(a2p[t_idx] * th2p[m_idx] - b2p[t_idx])

            # 2D MIRT Binomial + 2D MIRT BB Post
            th2d, b2d, U2, V2 = fit_mirt_binomial(m_idx, t_idx, k2, n2, M, T, d_extra=1, lam_fac=lam_2d, lam_tb=0.02, seed=sp)
            p2d = expit(th2d[m_idx] - b2d[t_idx] + np.sum(U2[m_idx] * V2[t_idx], axis=1))
            rho2d = fit_scalar_rho_given_p(k2, n2, p2d)

            def full5_from_binom(p):
                pa = np.where(k2 >= 1.0, 1.0, 1.0 - (1.0 - p) ** 3)
                pp = np.where(k2 < 2.0, 0.0, p ** 3)
                return pa, pp

            def full5_from_bb(p, rho):
                nu = (1.0 - rho) / rho
                a_post = np.clip(p * nu, 1e-4, 1e4) + k2
                b_post = np.clip((1.0 - p) * nu, 1e-4, 1e4) + (2.0 - k2)
                pa = np.where(k2 >= 1.0, 1.0, 1.0 - beta_ratio(a_post, b_post, 0.0, 3.0))
                pp = np.where(k2 < 2.0, 0.0, beta_ratio(a_post, b_post, 3.0, 0.0))
                return pa, pp

            preds = {
                "1D_Rasch_Bin": full5_from_binom(p1),
                "2PL_Bin": full5_from_binom(p2p),
                "2D_MIRT_Bin": full5_from_binom(p2d),
                "1D_BB_Post": full5_from_bb(p1g, rho1),
                "2D_MIRT_BB_Post": full5_from_bb(p2d, rho2d),
            }
            for nm, (pa, pp) in preds.items():
                m_pa = np.array([pa[m_idx == m].mean() for m in range(M)])
                m_pp = np.array([pp[m_idx == m].mean() for m in range(M)])
                n2_acc[nm]["mae_pa5"].append(100.0 * float(np.mean(np.abs(m_pa - true_m_pa5))))
                n2_acc[nm]["mae_pp5"].append(100.0 * float(np.mean(np.abs(m_pp - true_m_pp5))))
                n2_acc[nm]["brier_pa5"].append(float(np.mean((pa - obs_pa5) ** 2)))
                n2_acc[nm]["brier_pp5"].append(float(np.mean((pp - obs_pp5) ** 2)))

        n2_sum = {
            nm: {
                "mae_pa5_pp": round(float(np.mean(d["mae_pa5"])), 2),
                "mae_pp5_pp": round(float(np.mean(d["mae_pp5"])), 2),
                "brier_pa5": round(float(np.mean(d["brier_pa5"])), 4),
                "brier_pp5": round(float(np.mean(d["brier_pp5"])), 4),
            }
            for nm, d in n2_acc.items()
        }

        out[bname] = {
            "M": M, "T": T, "N": N,
            "cv_5fold": {
                "1D_Rasch": res_1d,
                "2PL": res_2pl,
                "2D_MIRT": res_2d,
                "3D_MIRT": res_3d,
            },
            "n2_to_5_10splits": n2_sum,
        }
    return out


def main():
    t0 = time.time()
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()

    datasets = {
        "TB2_terminus2": extract_real_exact5(tb2_t2, "model_norm", "task_name"),
        "SWE_Py":        extract_real_exact5(swe_py, "canonical_model", "instance_id"),
        "SWE_Multi":     extract_real_exact5(swe_multi, "canonical_model", "instance_id"),
    }
    for k, (m, t, y, M, T) in datasets.items():
        print(f"Loaded {k}: M={M}, T={T}, N={len(m)}")

    print("\n--- Running Exp 1: 100% Real-Data Disjoint Future {1,2}->{3}->{4,5} (30 perms) ---")
    exp1 = run_exp1_real_disjoint_future(datasets, n_reps=30, seed=2026)

    print("\n--- Running Exp 2: Misspecified Non-BB DGPs for Independent Future-5 (20 reps) ---")
    exp2 = run_exp2_misspecified_future5(n_reps=20, seed=2027)

    print("\n--- Running Exp 3: 1D Rasch vs 2PL vs 2D/3D MIRT (5-fold CV + n=2->5) ---")
    exp3 = run_exp3_mirt_comparison(datasets, seed=42)

    out = {
        "exp1_real_disjoint_future2": exp1,
        "exp2_misspecified_future5": exp2,
        "exp3_mirt_vs_bb": exp3,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = P1 / "m28_reviewer2_lock.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {out_path} ({out['elapsed_sec']}s)")

    # Print crisp summary tables
    print("\n=== EXP 1 SUMMARY (Real {1,2}->{3}->{4,5}, q=30%) ===")
    for b, d in exp1.items():
        q30 = d["q=30%"]
        print(f"  {b} (Full n=3 gain={q30['full_n3_brier_gain']:.5f}):")
        for pol in ["Random", "Task_Flaky_1mICC", "Naive_Split_k2eq1", "BB_FutureRel2_Var", "BB_FutureRel2_EVR"]:
            p = q30[pol]
            print(f"    {pol:20s} Brier={p['brier_avg']:.5f} (%FullGain={p['pct_of_full_n3_gain']:5.1f}%, winRand={p['win_rate_vs_random_pct']:5.1f}%, t={p['paired_t_vs_random']:+5.2f}) MSE@1={p['mse_p1']:.5f}")

    print("\n=== EXP 2 SUMMARY (Misspecified Future-5, q=30%) ===")
    for r, d in exp2.items():
        print(f"  {r} (fitted rho={d['mean_fitted_rho_on_n2']}):")
        for pol in ["Random", "Task_Flaky_1mICC", "Naive_Split_k2eq1", "BB_Joint_Future", "BB_FutureRel"]:
            p = d[pol]
            print(f"    {pol:20s} LatMSE={p['mse_lat_pa5']:.4f}/{p['mse_lat_pp5']:.4f} ({p['rel_vs_random_pct']:+5.2f}%) FutBrier={p['brier_fut_pa5']:.4f}/{p['brier_fut_pp5']:.4f}")

    print("\n=== EXP 3 SUMMARY (5-Fold CV: 1D Rasch vs 2PL vs 2D/3D MIRT) ===")
    for b, d in exp3.items():
        print(f"  {b}:")
        for mn in ["1D_Rasch", "2PL", "2D_MIRT", "3D_MIRT"]:
            c = d["cv_5fold"][mn]
            bo, gbo = c["bin_oof"], c["bb_oof"]
            print(f"    {mn:10s} (lam={c['best_lam']:4}) BinLL={bo['ll']:8.1f} Bias={bo['bias_pa5_pp']:+5.2f}/{bo['bias_pp5_pp']:+5.2f} TVD={bo['tvd_pct']:5.2f}% | rho_oof={c['oof_rho_res']:.3f} | +BB LL={gbo['ll']:8.1f} TVD={gbo['tvd_pct']:4.2f}%")
        print("    n=2->5 MAE(@5/^5) & Brier(@5/^5):")
        for nm, s in d["n2_to_5_10splits"].items():
            print(f"      {nm:16s} MAE={s['mae_pa5_pp']:4.2f}/{s['mae_pp5_pp']:4.2f} pp  Brier={s['brier_pa5']:.4f}/{s['brier_pp5']:.4f}")


if __name__ == "__main__":
    main()
