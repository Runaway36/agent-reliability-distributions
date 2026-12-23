# -*- coding: utf-8 -*-
"""
m22_model_only_bb_ablation.py
Critical ablation for Table 5 & Appendix Table 11 of Paper 1 v4:
  Separates the gain of "Beta-Binomial conjugacy alone" from "IRT cross-model task pooling (b_t)"!
  Uses the EXACT same 15 random 2-vs-3 splits (seed=2026) as m20_v4_validation_trilogy.py!

  New baseline: Model_Only_BB_Post (no task difficulty b_t!)
    For each model m independently on its n_obs=2 cell counts {k_{m,1},...,k_{m,T}},
    fit a per-model Beta(alpha_m, beta_m) by Beta-Binomial MLE (2 scalars per model, ZERO cross-model
    task difficulty b_t!), then apply the EXACT same 2-line conjugate update:
      P_{m,t} | k_2 ~ Beta(alpha_m + k_2, beta_m + 2 - k_2)
    and compute Full-5 pass@5/pass^5, strictly held-out k=3, and strictly held-out k=2!

Output: paper1_agent_reliability/m22_model_only_bb_ablation.json
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln

warnings.filterwarnings("ignore")

ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
P1   = os.path.join(ROOT, "paper1_agent_reliability")
sys.path.insert(0, ROOT)
sys.path.insert(0, P1)

import scripts.m14b_betabinomial_stability_rasch as m14b


def bb_pass_probs(a, b, k_target):
    log_p0 = gammaln(b + k_target) + gammaln(a + b) - gammaln(b) - gammaln(a + b + k_target)
    log_pk = gammaln(a + k_target) + gammaln(a + b) - gammaln(a) - gammaln(a + b + k_target)
    return 1.0 - np.exp(np.clip(log_p0, -50.0, 0.0)), np.exp(np.clip(log_pk, -50.0, 0.0))


def fit_model_only_bb(k_vec, n_vec):
    """Fit 2-parameter Beta-Binomial(p_m, rho_m) MLE for a single model's cells (NO task b_t!)."""
    p_init = float(np.clip(k_vec.sum() / max(n_vec.sum(), 1.0), 0.02, 0.98))
    x0 = np.array([np.log(p_init / (1.0 - p_init)), 0.0])  # logit(p_m), logit(rho_m)

    def nll(x):
        pm = expit(np.clip(x[0], -8.0, 8.0))
        rm = expit(np.clip(x[1], -8.0, 6.0))
        M_c = (1.0 - rm) / rm
        a = pm * M_c
        b = (1.0 - pm) * M_c
        ll = (gammaln(k_vec + a) + gammaln(n_vec - k_vec + b) - gammaln(n_vec + a + b)
              - gammaln(a) - gammaln(b) + gammaln(a + b))
        return -float(np.sum(ll)) + 1e-4 * float(x[1] ** 2)

    res = minimize(nll, x0, method="L-BFGS-B", bounds=[(-8.0, 8.0), (-8.0, 5.0)])
    pm = float(expit(res.x[0]))
    rm = float(expit(res.x[1]))
    M_c = (1.0 - rm) / rm
    return pm * M_c, (1.0 - pm) * M_c, pm, rm


def run_ablation(df, mcol, tcol, name, n_reps=15, seed=2026):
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
    obs_pa5, obs_pp5 = (k5 >= 1).astype(float), (k5 == 5).astype(float)

    rng = np.random.default_rng(seed)  # EXACT same RNG sequence as m20!

    def model_mae(y_true, y_pred):
        return float(np.mean([abs(float(y_pred[m_idx == i].mean() - y_true[m_idx == i].mean())) for i in range(M)]))

    acc5 = {m: {"bias_pa5": [], "bias_pp5": [], "mae_pa5": [], "mae_pp5": [], "brier_pa5": [], "brier_pp5": []}
            for m in ["Model_Only_BB_Prior", "Model_Only_BB_Post", "IRT_BB_Conjugate_Post"]}
    acc3 = {m: {"bias_pa3": [], "bias_pp3": [], "mae_pa3": [], "mae_pp3": [], "brier_pa3": [], "brier_pp3": []}
            for m in ["Model_Only_BB_Prior", "Model_Only_BB_Post", "IRT_BB_Conjugate_Post"]}
    acc2 = {m: {"bias_pa2": [], "bias_pp2": [], "mae_pa2": [], "mae_pp2": [], "brier_pa2": [], "brier_pp2": []}
            for m in ["Model_Only_BB_Prior", "Model_Only_BB_Post", "IRT_BB_Conjugate_Post"]}

    for rep in range(n_reps):
        # Exact same loop order as m20 for identical splits!
        k2 = np.zeros(N)
        k3 = np.zeros(N)
        for i in range(N):
            perm = rng.permutation(5)
            k2[i] = Y5[i, perm[:2]].sum()
            k3[i] = Y5[i, perm[2:]].sum()
        n2 = np.full(N, 2.0)

        true_pa2_ho = np.where(k3 >= 2, 1.0, np.where(k3 == 1, 2.0 / 3.0, 0.0))
        true_pp2_ho = np.where(k3 == 3, 1.0, np.where(k3 == 2, 1.0 / 3.0, 0.0))
        true_pa3_ho = (k3 >= 1).astype(float)
        true_pp3_ho = (k3 == 3).astype(float)

        # 1) Model-Only BB (NO task difficulty b_t!)
        a_mo = np.zeros(N)
        b_mo = np.zeros(N)
        for mi in range(M):
            mask = m_idx == mi
            am, bm, _, _ = fit_model_only_bb(k2[mask], n2[mask])
            a_mo[mask] = am
            b_mo[mask] = bm
        a_mo_post, b_mo_post = a_mo + k2, b_mo + (2.0 - k2)

        pa5_mo_pr, pp5_mo_pr = bb_pass_probs(a_mo, b_mo, 5)
        pa3_mo_pr, pp3_mo_pr = bb_pass_probs(a_mo, b_mo, 3)
        pa2_mo_pr, pp2_mo_pr = bb_pass_probs(a_mo, b_mo, 2)

        pa3_mo_po, pp3_mo_po = bb_pass_probs(a_mo_post, b_mo_post, 3)
        pa5_mo_po = np.where(k2 >= 1, 1.0, pa3_mo_po)
        pp5_mo_po = np.where(k2 == 2, pp3_mo_po, 0.0)
        pa2_mo_po, pp2_mo_po = bb_pass_probs(a_mo_post, b_mo_post, 2)

        # 2) IRT BB_Conjugate_Post (re-verify exact match to m20)
        th_b, b_b = m14b.fit_binomial_rasch(m_idx, t_idx, k2, n2, M, T)
        th_g, b_g, a0_g, _, _, _ = m14b.fit_bb_rasch(m_idx, t_idx, k2, n2, M, T, mode="global", init_th=th_b, init_b=b_b)
        p_bb = expit(th_g[m_idx] - b_g[t_idx])
        rho_2 = float(expit(np.clip(a0_g, -8.0, 8.0)))
        conc = (1.0 - rho_2) / rho_2
        a_post, b_post = p_bb * conc + k2, (1.0 - p_bb) * conc + (2.0 - k2)
        pa3_irt, pp3_irt = bb_pass_probs(a_post, b_post, 3)
        pa5_irt = np.where(k2 >= 1, 1.0, pa3_irt)
        pp5_irt = np.where(k2 == 2, pp3_irt, 0.0)
        pa2_irt, pp2_irt = bb_pass_probs(a_post, b_post, 2)

        for mn, pa, pp in [
            ("Model_Only_BB_Prior", pa5_mo_pr, pp5_mo_pr),
            ("Model_Only_BB_Post", pa5_mo_po, pp5_mo_po),
            ("IRT_BB_Conjugate_Post", pa5_irt, pp5_irt),
        ]:
            acc5[mn]["bias_pa5"].append(float((pa - obs_pa5).mean()))
            acc5[mn]["bias_pp5"].append(float((pp - obs_pp5).mean()))
            acc5[mn]["mae_pa5"].append(model_mae(obs_pa5, pa))
            acc5[mn]["mae_pp5"].append(model_mae(obs_pp5, pp))
            acc5[mn]["brier_pa5"].append(float(np.mean((pa - obs_pa5) ** 2)))
            acc5[mn]["brier_pp5"].append(float(np.mean((pp - obs_pp5) ** 2)))

        for mn, pa, pp in [
            ("Model_Only_BB_Prior", pa3_mo_pr, pp3_mo_pr),
            ("Model_Only_BB_Post", pa3_mo_po, pp3_mo_po),
            ("IRT_BB_Conjugate_Post", pa3_irt, pp3_irt),
        ]:
            acc3[mn]["bias_pa3"].append(float((pa - true_pa3_ho).mean()))
            acc3[mn]["bias_pp3"].append(float((pp - true_pp3_ho).mean()))
            acc3[mn]["mae_pa3"].append(model_mae(true_pa3_ho, pa))
            acc3[mn]["mae_pp3"].append(model_mae(true_pp3_ho, pp))
            acc3[mn]["brier_pa3"].append(float(np.mean((pa - true_pa3_ho) ** 2)))
            acc3[mn]["brier_pp3"].append(float(np.mean((pp - true_pp3_ho) ** 2)))

        for mn, pa, pp in [
            ("Model_Only_BB_Prior", pa2_mo_pr, pp2_mo_pr),
            ("Model_Only_BB_Post", pa2_mo_po, pp2_mo_po),
            ("IRT_BB_Conjugate_Post", pa2_irt, pp2_irt),
        ]:
            acc2[mn]["bias_pa2"].append(float((pa - true_pa2_ho).mean()))
            acc2[mn]["bias_pp2"].append(float((pp - true_pp2_ho).mean()))
            acc2[mn]["mae_pa2"].append(model_mae(true_pa2_ho, pa))
            acc2[mn]["mae_pp2"].append(model_mae(true_pp2_ho, pp))
            acc2[mn]["brier_pa2"].append(float(np.mean((pa - true_pa2_ho) ** 2)))
            acc2[mn]["brier_pp2"].append(float(np.mean((pp - true_pp2_ho) ** 2)))

    def summ(d):
        return {m: {k: round(float(np.mean(v)), 5) for k, v in md.items()} for m, md in d.items()}

    return {"benchmark": name, "full5": summ(acc5), "heldout3": summ(acc3), "heldout2": summ(acc2)}


def main():
    tb2_dedup, swe_py, swe_multi, _ = m14b.load_datasets()
    tb2_t2 = tb2_dedup[tb2_dedup["scaffold"] == "terminus-2"].copy()
    out = {}
    for bname, df_b, mc, tc in [
        ("TB2_terminus2", tb2_t2, "model_norm", "task_name"),
        ("SWE_Py", swe_py, "canonical_model", "instance_id"),
        ("SWE_Multi", swe_multi, "canonical_model", "instance_id"),
    ]:
        r = run_ablation(df_b, mc, tc, bname, n_reps=15, seed=2026)
        out[bname] = r
        print(f"=== {bname} ===")
        for tgt in ("full5", "heldout3", "heldout2"):
            print(f"  [{tgt}]")
            for mn, mv in r[tgt].items():
                print(f"    {mn:22s}: {mv}")

    out_p = os.path.join(P1, "m22_model_only_bb_ablation.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("Saved ->", out_p)


if __name__ == "__main__":
    main()
