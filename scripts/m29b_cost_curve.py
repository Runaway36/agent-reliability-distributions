# -*- coding: utf-8 -*-
"""
m29b_cost_curve.py
Lightweight offline verification for the final precision-fix pass of Paper 1:
  1. Exact n in {2, 3, 4, 5} cost-accuracy ladder (40% / 60% / 80% / 100% rollout compute)
     across TB2 (N=2,660), SWE-Py (N=2,181), and SWE-Multi (N=1,554) over 15 random splits:
       - Empirical Plug-in (1 - (1 - k/n)^5, (k/n)^5)
       - Binomial IRT
       - Model-Only BB_Post (per-model Beta, no IRT)
       - Single_BB_IRT_Global_Post (global overdispersion rho)
       - Single_BB_IRT_Model_Post (per-model overdispersion rho_m, ridge lam_u=2.0)
       - Single_BB_IRT_Task_Post (per-task overdispersion rho_t, ridge lam_v=2.0)
     Reports Full-5 pass@5 and pass^5 leaderboard MAE (pp), bias (pp), and cell Brier.

  2. Offline task-cluster bootstrap 95% CI coverage at n=2 (ZERO additional LLM rollouts!)
     across all three exact-n=5 benchmarks (10 random n=2 splits x 200 offline task-cluster
     bootstrap refits per split, warm-started on CPU):
       - Compares empirical 95% coverage of true Full-5 model scores AND pairwise model
         contrasts (plus mean CI half-width in pp) for:
           * Naive_PlugIn_Cond_CI (conditional rollout SE only; ignores hyperparameter &
             shrinkage uncertainty)
           * Offline_TaskBoot_Refit_CI (purely offline task-cluster bootstrap refitting on
             the already-collected n=2 matrix — zero extra LLM calls!)
       - Evaluated for Single_BB_IRT_Global_Post, Single_BB_IRT_Model_Post, and
         ModelOnly_BB_Post.

Output: paper1_agent_reliability/m29b_cost_curve.json (UTF-8 without BOM)
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

warnings.filterwarnings("ignore")

P1 = Path(__file__).resolve().parent.parent
ROOT = P1.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P1))

import scripts.m14b_betabinomial_stability_rasch as m14b


def bb_pass_probs(a, b, k_target):
    if k_target == 0:
        return np.zeros_like(a, dtype=float), np.ones_like(a, dtype=float)
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


def extract_exact5_matrix(df, mcol, tcol):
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


def fit_model_only_bb_fast(k_vec, n_vec):
    """Fast 2-parameter Beta-Binomial(p_m, rho_m) MLE with exact analytical gradient over unique (k, n)."""
    p_init = float(np.clip(k_vec.sum() / max(n_vec.sum(), 1.0), 0.02, 0.98))
    x0 = np.array([np.log(p_init / (1.0 - p_init)), 0.0])
    # Fast histogram compression for fixed n_vec (all equal n_obs)
    n0 = int(n_vec[0])
    cu = np.bincount(k_vec.astype(int), minlength=n0 + 1).astype(float)
    nz = cu > 0
    ku = np.arange(n0 + 1, dtype=float)[nz]
    nu = np.full_like(ku, float(n0))
    cu = cu[nz]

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

    res = minimize(nll_grad, x0, jac=True, method="L-BFGS-B", bounds=[(-8.0, 8.0), (-8.0, 5.0)], options={"maxiter": 80, "ftol": 1e-9})
    pm = float(expit(res.x[0]))
    rm = float(expit(res.x[1]))
    nu_c = (1.0 - rm) / rm
    return pm * nu_c, (1.0 - pm) * nu_c


def model_mae_pp(y_true, y_pred, m_idx, M):
    return 100.0 * float(np.mean([abs(float(y_pred[m_idx == m].mean() - y_true[m_idx == m].mean())) for m in range(M)]))


def brier(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def predict_full5_from_kn(k_obs, n_obs, a_prior, b_prior):
    """Exact closed-form conjugate posterior prediction of Full-5 pass@5 & pass^5 given k_obs of n_obs."""
    k_rem = int(5 - n_obs)
    if k_rem == 0:
        return (k_obs >= 1.0).astype(float), (k_obs == 5.0).astype(float)
    a_post = a_prior + k_obs
    b_post = b_prior + (float(n_obs) - k_obs)
    pa_rem, pp_rem = bb_pass_probs(a_post, b_post, k_rem)
    pa5 = np.where(k_obs >= 1.0, 1.0, pa_rem)
    pp5 = np.where(k_obs == float(n_obs), pp_rem, 0.0)
    return pa5, pp5


# =============================================================================
# Part 1: Exact n in {2, 3, 4, 5} Cost-Accuracy Ladder (15 random splits)
# =============================================================================
def run_part1_cost_ladder(datasets, n_reps=15, seed=2026):
    methods = [
        "Empirical_Plugin",
        "Binomial_IRT",
        "ModelOnly_BB_Post",
        "Single_BB_IRT_Global_Post",
        "Single_BB_IRT_Model_Post",
        "Single_BB_IRT_Task_Post",
    ]
    out = {}
    for bname, (models, tasks, m_idx, t_idx, Y5) in datasets.items():
        M, T, N = len(models), len(tasks), len(Y5)
        k5 = Y5.sum(axis=1)
        obs_pa5 = (k5 >= 1.0).astype(float)
        obs_pp5 = (k5 == 5.0).astype(float)

        b_out = {"M": M, "T": T, "N": N, "n_reps": n_reps, "by_n": {}}
        for n_obs in (2, 3, 4, 5):
            rng = np.random.default_rng(seed)  # Same seed at each n_obs -> n=2 reproduces m20/m29 identically!
            acc = {
                mn: {"mae_pa5_pp": [], "mae_pp5_pp": [], "bias_pa5_pp": [], "bias_pp5_pp": [], "brier_pa5": [], "brier_pp5": []}
                for mn in methods
            }
            rho_list = []

            for _ in range(n_reps):
                k_obs = np.zeros(N, dtype=float)
                for i in range(N):
                    perm = rng.permutation(5)
                    k_obs[i] = Y5[i, perm[:n_obs]].sum()
                n_vec = np.full(N, float(n_obs))

                # 1. Empirical Plug-in
                p_emp = k_obs / float(n_obs)
                pa_pl = 1.0 - (1.0 - p_emp) ** 5
                pp_pl = p_emp ** 5

                # 2. Binomial IRT (zero-conditioning plug-in on fitted p_b)
                th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k_obs, n_vec, M, T)
                p_b = expit(th_b[m_idx] - b_b[t_idx])
                pa_bn = 1.0 - (1.0 - p_b) ** 5
                pp_bn = p_b ** 5

                # 3. Model-Only BB_Post
                if n_obs == 5:
                    pa_mo, pp_mo = obs_pa5, obs_pp5
                else:
                    a_mo = np.zeros(N)
                    b_mo = np.zeros(N)
                    for mi in range(M):
                        mm = m_idx == mi
                        am, bm = fit_model_only_bb_fast(k_obs[mm], n_vec[mm])
                        a_mo[mm], b_mo[mm] = am, bm
                    pa_mo, pp_mo = predict_full5_from_kn(k_obs, n_obs, a_mo, b_mo)

                # 4. Single_BB_IRT_Global_Post
                th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(
                    m_idx, t_idx, k_obs, n_vec, M, T, mode="global", init_th=th_b, init_b=b_b
                )
                rho_g = float(expit(np.clip(a0_g, -8.0, 8.0)))
                rho_list.append(rho_g)
                nu_g = (1.0 - rho_g) / rho_g
                p_g = expit(th_g[m_idx] - b_g[t_idx])
                pa_g, pp_g = predict_full5_from_kn(k_obs, n_obs, p_g * nu_g, (1.0 - p_g) * nu_g)

                # 5. Single_BB_IRT_Model_Post (lam_u=2.0)
                if n_obs == 5:
                    pa_m, pp_m = obs_pa5, obs_pp5
                    pa_t, pp_t = obs_pa5, obs_pp5
                else:
                    th_m, b_m, a0_m, u_m, _, _ = m14b.fit_bb_rasch(
                        m_idx, t_idx, k_obs, n_vec, M, T, mode="model", lam_u=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g
                    )
                    rho_m = np.clip(expit(np.clip(a0_m + u_m[m_idx], -8.0, 8.0)), 1e-4, 0.99)
                    nu_m = (1.0 - rho_m) / rho_m
                    p_m = expit(th_m[m_idx] - b_m[t_idx])
                    pa_m, pp_m = predict_full5_from_kn(k_obs, n_obs, p_m * nu_m, (1.0 - p_m) * nu_m)

                    th_t, b_t, a0_t, _, v_t, _ = m14b.fit_bb_rasch(
                        m_idx, t_idx, k_obs, n_vec, M, T, mode="task", lam_v=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g
                    )
                    rho_t = np.clip(expit(np.clip(a0_t + v_t[t_idx], -8.0, 8.0)), 1e-4, 0.99)
                    nu_t = (1.0 - rho_t) / rho_t
                    p_t = expit(th_t[m_idx] - b_t[t_idx])
                    pa_t, pp_t = predict_full5_from_kn(k_obs, n_obs, p_t * nu_t, (1.0 - p_t) * nu_t)

                for mn, pa, pp in [
                    ("Empirical_Plugin", pa_pl, pp_pl),
                    ("Binomial_IRT", pa_bn, pp_bn),
                    ("ModelOnly_BB_Post", pa_mo, pp_mo),
                    ("Single_BB_IRT_Global_Post", pa_g, pp_g),
                    ("Single_BB_IRT_Model_Post", pa_m, pp_m),
                    ("Single_BB_IRT_Task_Post", pa_t, pp_t),
                ]:
                    acc[mn]["mae_pa5_pp"].append(model_mae_pp(obs_pa5, pa, m_idx, M))
                    acc[mn]["mae_pp5_pp"].append(model_mae_pp(obs_pp5, pp, m_idx, M))
                    acc[mn]["bias_pa5_pp"].append(100.0 * float(np.mean(pa - obs_pa5)))
                    acc[mn]["bias_pp5_pp"].append(100.0 * float(np.mean(pp - obs_pp5)))
                    acc[mn]["brier_pa5"].append(brier(obs_pa5, pa))
                    acc[mn]["brier_pp5"].append(brier(obs_pp5, pp))

            b_out["by_n"][f"n={n_obs}"] = {
                "compute_pct": int(round(100.0 * n_obs / 5.0)),
                "mean_rho_global": round(float(np.mean(rho_list)), 4),
                "methods": {
                    mn: {k: round(float(np.mean(v)), 4 if "brier" in k else 2) for k, v in d.items()}
                    for mn, d in acc.items()
                },
            }
        out[bname] = b_out
    return out


# =============================================================================
# Part 2: Offline Task-Cluster Bootstrap 95% CI Coverage at n=2 (ZERO extra LLM calls!)
# =============================================================================
def run_part2_offline_bootstrap_coverage(datasets, n_splits=10, n_boot=100, seed=202612):
    """
    For each benchmark and each of n_splits independent n=2 subsamples:
      1. Fit Single_BB_IRT_Global_Post, Single_BB_IRT_Model_Post, and ModelOnly_BB_Post
         purely on the n=2 matrix (zero extra LLM rollouts).
      2. Compute:
         (a) Naive_PlugIn_Cond_CI: conditional remaining-rollout SE only,
             hat_mu_m +/- 1.96 * sqrt(sum_t p_hat_{m,t}(1 - p_hat_{m,t})) / T_m
             (and paired contrast SE = sqrt(SE_A^2 + SE_B^2) under naive independence).
         (b) Offline_TaskBoot_Refit_CI: resample T tasks with replacement B=200 times purely
             offline on CPU from the n=2 matrix, refit the model on each resampled n=2 matrix
             (warm-started for speed), and take empirical [2.5%, 97.5%] quantiles of model
             means and all M*(M-1)/2 pairwise model contrasts.
      3. Evaluate empirical 95% coverage of the true Full-5 benchmark scores AND pairwise
         contrasts, plus mean CI half-width (pp) and wall-clock CPU seconds per 200-boot CI.
    """
    est_names = ["Single_BB_IRT_Global_Post", "Single_BB_IRT_Model_Post", "ModelOnly_BB_Post"]
    out = {}

    for bname, (models, tasks, m_idx, t_idx, Y5) in datasets.items():
        M, T, N = len(models), len(tasks), len(Y5)
        k5 = Y5.sum(axis=1)
        obs_pa5 = (k5 >= 1.0).astype(float)
        obs_pp5 = (k5 == 5.0).astype(float)
        true_m_pa5 = np.array([obs_pa5[m_idx == m].mean() for m in range(M)])
        true_m_pp5 = np.array([obs_pp5[m_idx == m].mean() for m in range(M)])

        # Build fast task -> cell-indices map for task-cluster resampling
        task_cells = [np.where(t_idx == t)[0] for t in range(T)]
        pair_i, pair_j = np.triu_indices(M, k=1)
        true_pair_pa5 = true_m_pa5[pair_i] - true_m_pa5[pair_j]
        true_pair_pp5 = true_m_pp5[pair_i] - true_m_pp5[pair_j]

        rng = np.random.default_rng(seed)

        # Accumulators
        stats = {
            est: {
                ci_type: {
                    "cov_model_pa5": [],
                    "cov_model_pp5": [],
                    "hw_model_pa5_pp": [],
                    "hw_model_pp5_pp": [],
                    "cov_pair_pa5": [],
                    "cov_pair_pp5": [],
                    "hw_pair_pa5_pp": [],
                    "hw_pair_pp5_pp": [],
                }
                for ci_type in ["Naive_PlugIn_Cond_CI", "Offline_TaskBoot_Refit_CI"]
            }
            for est in est_names
        }
        boot_cpu_secs = {est: [] for est in est_names}

        for sp in range(n_splits):
            # Sample n=2 per cell
            ord_idx = np.argsort(rng.random((N, 5)), axis=1)
            k2 = Y5[np.arange(N)[:, None], ord_idx[:, :2]].sum(axis=1)
            n2 = np.full(N, 2.0)

            # Fit full-n=2 point estimates (also used as warm-starts for offline bootstrap refits)
            th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
            th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
            th_m, b_m, a0_m, u_m, _, _ = m14b.fit_bb_rasch(
                m_idx, t_idx, k2, n2, M, T, mode="model", lam_u=2.0, init_th=th_g, init_b=b_g, init_a0=a0_g
            )

            rho_g = float(expit(np.clip(a0_g, -8.0, 8.0)))
            nu_g = (1.0 - rho_g) / rho_g
            p_g = expit(th_g[m_idx] - b_g[t_idx])
            pa_g, pp_g = predict_full5_from_kn(k2, 2, p_g * nu_g, (1.0 - p_g) * nu_g)

            rho_m = np.clip(expit(np.clip(a0_m + u_m[m_idx], -8.0, 8.0)), 1e-4, 0.99)
            nu_m = (1.0 - rho_m) / rho_m
            p_m = expit(th_m[m_idx] - b_m[t_idx])
            pa_m, pp_m = predict_full5_from_kn(k2, 2, p_m * nu_m, (1.0 - p_m) * nu_m)

            a_mo = np.zeros(N)
            b_mo = np.zeros(N)
            for mi in range(M):
                mm = m_idx == mi
                am, bm = fit_model_only_bb_fast(k2[mm], n2[mm])
                a_mo[mm], b_mo[mm] = am, bm
            pa_mo, pp_mo = predict_full5_from_kn(k2, 2, a_mo, b_mo)

            point_preds = {
                "Single_BB_IRT_Global_Post": (pa_g, pp_g),
                "Single_BB_IRT_Model_Post": (pa_m, pp_m),
                "ModelOnly_BB_Post": (pa_mo, pp_mo),
            }

            # (a) Naive Plug-In Conditional Rollout CI (ignores hyperparameter/shrinkage & task variance)
            for est, (pa_c, pp_c) in point_preds.items():
                mu_pa = np.array([pa_c[m_idx == m].mean() for m in range(M)])
                mu_pp = np.array([pp_c[m_idx == m].mean() for m in range(M)])
                se_pa = np.array([np.sqrt(np.sum(pa_c[m_idx == m] * (1.0 - pa_c[m_idx == m]))) / np.sum(m_idx == m) for m in range(M)])
                se_pp = np.array([np.sqrt(np.sum(pp_c[m_idx == m] * (1.0 - pp_c[m_idx == m]))) / np.sum(m_idx == m) for m in range(M)])

                hw_pa = 1.96 * se_pa
                hw_pp = 1.96 * se_pp
                cov_pa = float(np.mean((true_m_pa5 >= mu_pa - hw_pa) & (true_m_pa5 <= mu_pa + hw_pa)))
                cov_pp = float(np.mean((true_m_pp5 >= mu_pp - hw_pp) & (true_m_pp5 <= mu_pp + hw_pp)))

                diff_pa = mu_pa[pair_i] - mu_pa[pair_j]
                diff_pp = mu_pp[pair_i] - mu_pp[pair_j]
                hw_p_pa = 1.96 * np.sqrt(se_pa[pair_i] ** 2 + se_pa[pair_j] ** 2)
                hw_p_pp = 1.96 * np.sqrt(se_pp[pair_i] ** 2 + se_pp[pair_j] ** 2)
                cov_p_pa = float(np.mean((true_pair_pa5 >= diff_pa - hw_p_pa) & (true_pair_pa5 <= diff_pa + hw_p_pa)))
                cov_p_pp = float(np.mean((true_pair_pp5 >= diff_pp - hw_p_pp) & (true_pair_pp5 <= diff_pp + hw_p_pp)))

                d = stats[est]["Naive_PlugIn_Cond_CI"]
                d["cov_model_pa5"].append(cov_pa)
                d["cov_model_pp5"].append(cov_pp)
                d["hw_model_pa5_pp"].append(100.0 * float(np.mean(hw_pa)))
                d["hw_model_pp5_pp"].append(100.0 * float(np.mean(hw_pp)))
                d["cov_pair_pa5"].append(cov_p_pa)
                d["cov_pair_pp5"].append(cov_p_pp)
                d["hw_pair_pa5_pp"].append(100.0 * float(np.mean(hw_p_pa)))
                d["hw_pair_pp5_pp"].append(100.0 * float(np.mean(hw_p_pp)))

            # (b) Offline Task-Cluster Bootstrap Refit CI (B=n_boot resamples of T tasks with replacement)
            # Sample task indices once per replicate so all 3 estimators share identical resampled tasks
            boot_tasks = rng.integers(0, T, size=(n_boot, T))
            boot_mu_pa = {est: np.zeros((n_boot, M)) for est in est_names}
            boot_mu_pp = {est: np.zeros((n_boot, M)) for est in est_names}

            t_cpu_g = 0.0
            t_cpu_m = 0.0
            t_cpu_mo = 0.0

            for b_i in range(n_boot):
                # Build resampled n=2 matrix where each drawn task slot j in 0..T-1 gets its own task ID j
                t_draw = boot_tasks[b_i]
                cell_idx_list = [task_cells[t] for t in t_draw]
                t_new_list = [np.full(len(task_cells[t]), j, dtype=int) for j, t in enumerate(t_draw)]
                b_cells = np.concatenate(cell_idx_list)
                bm_idx = m_idx[b_cells]
                bt_idx = np.concatenate(t_new_list)
                bk2 = k2[b_cells]
                bn2 = np.full(len(bk2), 2.0)
                b_init_b = b_g[t_draw]  # Exact warm start for resampled task difficulties!

                # 1) Single_BB_IRT_Global_Post refit
                t0 = time.perf_counter()
                th_gb, b_gb, a0_gb, _, _, _ = m14b.fit_bb_rasch(
                    bm_idx, bt_idx, bk2, bn2, M, T, mode="global", init_th=th_g, init_b=b_init_b, init_a0=a0_g
                )
                rho_gb = float(expit(np.clip(a0_gb, -8.0, 8.0)))
                nu_gb = (1.0 - rho_gb) / rho_gb
                p_gb = expit(th_gb[bm_idx] - b_gb[bt_idx])
                pa_gb, pp_gb = predict_full5_from_kn(bk2, 2, p_gb * nu_gb, (1.0 - p_gb) * nu_gb)
                t_cpu_g += time.perf_counter() - t0
                for mi in range(M):
                    mm = bm_idx == mi
                    boot_mu_pa["Single_BB_IRT_Global_Post"][b_i, mi] = pa_gb[mm].mean()
                    boot_mu_pp["Single_BB_IRT_Global_Post"][b_i, mi] = pp_gb[mm].mean()

                # 2) Single_BB_IRT_Model_Post refit
                t0 = time.perf_counter()
                th_mb, b_mb, a0_mb, u_mb, _, _ = m14b.fit_bb_rasch(
                    bm_idx, bt_idx, bk2, bn2, M, T, mode="model", lam_u=2.0, init_th=th_gb, init_b=b_gb, init_a0=a0_gb
                )
                rho_mb = np.clip(expit(np.clip(a0_mb + u_mb[bm_idx], -8.0, 8.0)), 1e-4, 0.99)
                nu_mb = (1.0 - rho_mb) / rho_mb
                p_mb = expit(th_mb[bm_idx] - b_mb[bt_idx])
                pa_mb, pp_mb = predict_full5_from_kn(bk2, 2, p_mb * nu_mb, (1.0 - p_mb) * nu_mb)
                t_cpu_m += time.perf_counter() - t0
                for mi in range(M):
                    mm = bm_idx == mi
                    boot_mu_pa["Single_BB_IRT_Model_Post"][b_i, mi] = pa_mb[mm].mean()
                    boot_mu_pp["Single_BB_IRT_Model_Post"][b_i, mi] = pp_mb[mm].mean()

                # 3) ModelOnly_BB_Post refit
                t0 = time.perf_counter()
                for mi in range(M):
                    mm = bm_idx == mi
                    am, bm = fit_model_only_bb_fast(bk2[mm], bn2[mm])
                    pa_mob, pp_mob = predict_full5_from_kn(bk2[mm], 2, np.full(mm.sum(), am), np.full(mm.sum(), bm))
                    boot_mu_pa["ModelOnly_BB_Post"][b_i, mi] = pa_mob.mean()
                    boot_mu_pp["ModelOnly_BB_Post"][b_i, mi] = pp_mob.mean()
                t_cpu_mo += time.perf_counter() - t0

            boot_cpu_secs["Single_BB_IRT_Global_Post"].append(t_cpu_g)
            boot_cpu_secs["Single_BB_IRT_Model_Post"].append(t_cpu_g + t_cpu_m)
            boot_cpu_secs["ModelOnly_BB_Post"].append(t_cpu_mo)

            for est in est_names:
                lo_pa, hi_pa = np.percentile(boot_mu_pa[est], [2.5, 97.5], axis=0)
                lo_pp, hi_pp = np.percentile(boot_mu_pp[est], [2.5, 97.5], axis=0)
                cov_pa = float(np.mean((true_m_pa5 >= lo_pa) & (true_m_pa5 <= hi_pa)))
                cov_pp = float(np.mean((true_m_pp5 >= lo_pp) & (true_m_pp5 <= hi_pp)))

                b_pair_pa = boot_mu_pa[est][:, pair_i] - boot_mu_pa[est][:, pair_j]
                b_pair_pp = boot_mu_pp[est][:, pair_i] - boot_mu_pp[est][:, pair_j]
                plo_pa, phi_pa = np.percentile(b_pair_pa, [2.5, 97.5], axis=0)
                plo_pp, phi_pp = np.percentile(b_pair_pp, [2.5, 97.5], axis=0)
                cov_p_pa = float(np.mean((true_pair_pa5 >= plo_pa) & (true_pair_pa5 <= phi_pa)))
                cov_p_pp = float(np.mean((true_pair_pp5 >= plo_pp) & (true_pair_pp5 <= phi_pp)))

                d = stats[est]["Offline_TaskBoot_Refit_CI"]
                d["cov_model_pa5"].append(cov_pa)
                d["cov_model_pp5"].append(cov_pp)
                d["hw_model_pa5_pp"].append(50.0 * float(np.mean(hi_pa - lo_pa)))
                d["hw_model_pp5_pp"].append(50.0 * float(np.mean(hi_pp - lo_pp)))
                d["cov_pair_pa5"].append(cov_p_pa)
                d["cov_pair_pp5"].append(cov_p_pp)
                d["hw_pair_pa5_pp"].append(50.0 * float(np.mean(phi_pa - plo_pa)))
                d["hw_pair_pp5_pp"].append(50.0 * float(np.mean(phi_pp - plo_pp)))

        b_res = {"M": M, "T": T, "n_pairs": int(len(pair_i)), "n_splits": n_splits, "n_boot": n_boot, "estimators": {}}
        for est in est_names:
            b_res["estimators"][est] = {
                "mean_boot_cpu_sec": round(float(np.mean(boot_cpu_secs[est])), 2),
                "Naive_PlugIn_Cond_CI": {
                    k: round(100.0 * float(np.mean(v)) if k.startswith("cov_") else float(np.mean(v)), 2)
                    for k, v in stats[est]["Naive_PlugIn_Cond_CI"].items()
                },
                "Offline_TaskBoot_Refit_CI": {
                    k: round(100.0 * float(np.mean(v)) if k.startswith("cov_") else float(np.mean(v)), 2)
                    for k, v in stats[est]["Offline_TaskBoot_Refit_CI"].items()
                },
            }
        out[bname] = b_res
    return out


def main():
    t0 = time.time()
    print("[1/3] Loading deduplicated Paper 1 datasets...")
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()
    datasets = {
        "TB2_terminus2": extract_exact5_matrix(tb2_t2, "model_norm", "task_name"),
        "SWE_Py": extract_exact5_matrix(swe_py, "canonical_model", "instance_id"),
        "SWE_Multi": extract_exact5_matrix(swe_multi, "canonical_model", "instance_id"),
    }

    print("\n[2/3] Running Part 1: Exact n in {2, 3, 4, 5} Cost-Accuracy Ladder (15 splits)...")
    part1 = run_part1_cost_ladder(datasets, n_reps=15, seed=2026)
    for b, bd in part1.items():
        print(f"  === {b} (M={bd['M']}, T={bd['T']}, N={bd['N']}) ===")
        for nk, nd in bd["by_n"].items():
            m = nd["methods"]
            ep = m["Empirical_Plugin"]
            bg = m["Single_BB_IRT_Global_Post"]
            bm = m["Single_BB_IRT_Model_Post"]
            bt = m["Single_BB_IRT_Task_Post"]
            print(
                f"    {nk} ({nd['compute_pct']:3d}% compute): "
                f"PlugIn MAE={ep['mae_pa5_pp']:4.2f}/{ep['mae_pp5_pp']:4.2f} | "
                f"BB-Global MAE={bg['mae_pa5_pp']:4.2f}/{bg['mae_pp5_pp']:4.2f} Brier={bg['brier_pa5']:.4f}/{bg['brier_pp5']:.4f} | "
                f"BB-Model MAE={bm['mae_pa5_pp']:4.2f}/{bm['mae_pp5_pp']:4.2f} | "
                f"BB-Task MAE={bt['mae_pa5_pp']:4.2f}/{bt['mae_pp5_pp']:4.2f}"
            )

    print("\n[3/3] Running Part 2: Offline Task-Cluster Bootstrap 95% CI Coverage at n=2 (10 splits x 100 refits)...", flush=True)
    part2 = run_part2_offline_bootstrap_coverage(datasets, n_splits=10, n_boot=100, seed=202612)
    for b, bd in part2.items():
        print(f"  === {b} (M={bd['M']}, pairs={bd['n_pairs']}) ===", flush=True)
        for est, ed in bd["estimators"].items():
            nc = ed["Naive_PlugIn_Cond_CI"]
            ob = ed["Offline_TaskBoot_Refit_CI"]
            print(f"    {est:26s} (100-refit CPU={ed['mean_boot_cpu_sec']:5.1f}s):", flush=True)
            print(f"      Naive Cond CI : Model Cov={nc['cov_model_pa5']:5.1f}/{nc['cov_model_pp5']:5.1f}% (HW={nc['hw_model_pa5_pp']:4.2f}/{nc['hw_model_pp5_pp']:4.2f}pp) | Pair Cov={nc['cov_pair_pa5']:5.1f}/{nc['cov_pair_pp5']:5.1f}% (HW={nc['hw_pair_pa5_pp']:4.2f}/{nc['hw_pair_pp5_pp']:4.2f}pp)")
            print(f"      Offline Boot  : Model Cov={ob['cov_model_pa5']:5.1f}/{ob['cov_model_pp5']:5.1f}% (HW={ob['hw_model_pa5_pp']:4.2f}/{ob['hw_model_pp5_pp']:4.2f}pp) | Pair Cov={ob['cov_pair_pa5']:5.1f}/{ob['cov_pair_pp5']:5.1f}% (HW={ob['hw_pair_pa5_pp']:4.2f}/{ob['hw_pair_pp5_pp']:4.2f}pp)")

    out = {
        "Part1_Cost_Accuracy_Ladder_n2345": part1,
        "Part2_Offline_TaskBoot_CI_Coverage_n2": part2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = P1 / "m29b_cost_curve.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {out_path} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
