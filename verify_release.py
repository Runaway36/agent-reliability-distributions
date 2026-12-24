# -*- coding: utf-8 -*-
"""
verify_release.py
One-command offline release-consistency check for the Paper 1 repository.
It is not a raw-data re-analysis; see DATA_PROVENANCE.md for the boundary.
  1. Verifies the standalone 4-gate audit CLI (`agent_reliability_audit.py`) on
     controlled synthetic clean logs, injected defects (duplicates, epoch-mean
     overwrite, Remark 1 disjoint-task rank deficiency, Beta-Binomial overdispersion),
     and near-miss negative controls (legitimate retries, zero-overdispersion Binomial).
  2. Verifies all 14 bundled JSON experiment artifacts exist and cross-checks
     key headline numbers reported in `paper/paper1_tmlr.pdf`.
  3. Regenerates the TMLR figures via `scripts/make_tmlr_*.py`
     and confirms all 10 figures referenced by `paper/main_tmlr.tex` are present.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

import agent_reliability_audit as cli

BASE = Path(__file__).resolve().parent
ART = BASE / "artifacts"
FIGS = BASE / "figures"


def make_synthetic_clean(seed=42, M=10, T=30, n=5, rho=0.25):
    rng = np.random.default_rng(seed)
    th = rng.normal(0.0, 1.0, M)
    b = rng.normal(0.0, 1.2, T)
    conc = (1.0 - rho) / rho if rho > 0 else None
    rows = []
    for s_idx, sc in enumerate(["scaffold_A", "scaffold_B"]):
        g = 0.0 if s_idx == 0 else 0.35
        for m in range(M):
            for t in range(T):
                p_mean = 1.0 / (1.0 + np.exp(-(th[m] + g - b[t])))
                if conc is not None:
                    p_cell = rng.beta(max(p_mean * conc, 1e-3), max((1.0 - p_mean) * conc, 1e-3))
                else:
                    p_cell = p_mean
                for r in range(n):
                    y = int(rng.random() < p_cell)
                    rows.append({
                        "model_norm": f"m{m:02d}",
                        "task_name": f"t{t:02d}",
                        "scaffold": sc,
                        "resolved": float(y),
                        "duration_seconds": round(float(rng.uniform(5.0, 120.0)), 3),
                        "n_input_tokens": int(rng.integers(500, 9000)),
                        "n_output_tokens": int(rng.integers(100, 3000)),
                    })
    return pd.DataFrame(rows)


def check_cli_gates():
    print("[1/3] Testing standalone 4-gate audit CLI...")
    df_clean = make_synthetic_clean(seed=42, rho=0.25)

    # Clean check: 0 physical duplicates, full Fisher rank, overdispersion detected
    dedup, g1 = cli.gate1_variance_preservation(
        df_clean, "model_norm", "task_name", "scaffold", "resolved",
        ["duration_seconds", "n_input_tokens", "n_output_tokens"],
    )
    assert g1["physical_duplicates_removed"] == 0, f"Unexpected dedup: {g1}"
    assert not g1["epoch_mean_overwrite_warning"], f"False overwrite alarm: {g1}"

    g2 = cli.gate2_additive_identifiability(dedup, "model_norm", "task_name", "scaffold", "resolved")
    assert g2["full_rank_identifiable"] and g2["fiedler_lambda2"] > 0.0, f"Gate 2 failed: {g2}"

    g3 = cli.gate3_flip_decomposition(dedup, "model_norm", "task_name", "scaffold", "resolved")
    pair = g3["scaffold_A_vs_scaffold_B"]
    assert "rms_item_shift_pp" in pair and pair["cross_harness_flip_pct"] > 0.0, f"Gate 3 failed: {g3}"

    g4 = cli.gate4_betabinomial_and_flakiness(
        dedup[dedup["scaffold"] == "scaffold_A"], "model_norm", "task_name", "resolved"
    )
    assert g4["overdispersion_detected"] and g4["rho_hat_global"] > 0.10, f"Gate 4 failed: {g4}"

    # Fault injection: exact physical duplicates (100 duplicated rows)
    df_dup = pd.concat([df_clean, df_clean.iloc[:100]], ignore_index=True)
    _, g1_dup = cli.gate1_variance_preservation(
        df_dup, "model_norm", "task_name", "scaffold", "resolved",
        ["duration_seconds", "n_input_tokens", "n_output_tokens"],
    )
    assert g1_dup["physical_duplicates_removed"] == 100, f"Dup not caught: {g1_dup}"

    # Fault injection: epoch-mean overwrite (every rollout replaced by cell mean)
    df_ov = df_clean.copy()
    df_ov["resolved"] = df_ov.groupby(["scaffold", "model_norm", "task_name"])["resolved"].transform("mean")
    _, g1_ov = cli.gate1_variance_preservation(
        df_ov, "model_norm", "task_name", "scaffold", "resolved",
        ["duration_seconds", "n_input_tokens", "n_output_tokens"],
    )
    assert g1_ov["epoch_mean_overwrite_warning"], f"Epoch overwrite not caught: {g1_ov}"

    # Fault injection: Remark 1 disjoint scaffold-task counterexample
    df_rmk1 = df_clean[
        ((df_clean["scaffold"] == "scaffold_A") & (df_clean["task_name"] < "t15")) |
        ((df_clean["scaffold"] == "scaffold_B") & (df_clean["task_name"] >= "t15"))
    ].copy()
    g2_rmk1 = cli.gate2_additive_identifiability(df_rmk1, "model_norm", "task_name", "scaffold", "resolved")
    assert not g2_rmk1["full_rank_identifiable"], f"Remark 1 rank deficiency missed: {g2_rmk1}"

    # Near-miss negative control: pure Binomial (rho=0) must NOT trigger overdispersion
    df_bin = make_synthetic_clean(seed=7, rho=0.0)
    g4_bin = cli.gate4_betabinomial_and_flakiness(
        df_bin[df_bin["scaffold"] == "scaffold_A"], "model_norm", "task_name", "resolved"
    )
    assert not g4_bin["overdispersion_detected"], f"False overdispersion alarm at rho=0: {g4_bin}"

    # End-to-end CLI invocation via subprocess on temp CSV (n=5 backward-compat + Gates 5-6)
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "sample.csv"
        out_path = Path(td) / "report.json"
        card_path = Path(td) / "card.md"
        retest_path = Path(td) / "retest.csv"
        df_clean.to_csv(csv_path, index=False)
        subprocess.run(
            [sys.executable, str(BASE / "agent_reliability_audit.py"),
             "--input", str(csv_path), "--primary-scaffold", "scaffold_A",
             "--out-json", str(out_path)],
            capture_output=True, text=True, check=True,
        )
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        assert rep["Gate4_BetaBinomial_and_Task_Flakiness"]["overdispersion_detected"]
        assert rep["Gate5_Extrapolation_and_Distribution_Card"]["estimator_used"] == "IRT_BB_Model_Post"
        assert rep["Gate6_Adaptive_Retest_Queue"]["n_recommended_cells"] == int(round(0.3 * 300))

        # Multi-scaffold auto-conditioning without --primary-scaffold (never silently pool harnesses)
        out_multi = Path(td) / "report_multi.json"
        subprocess.run(
            [sys.executable, str(BASE / "agent_reliability_audit.py"),
             "--input", str(csv_path), "--out-json", str(out_multi)],
            capture_output=True, text=True, check=True,
        )
        rep_m = json.loads(out_multi.read_text(encoding="utf-8"))
        assert rep_m["selected_scaffold_for_modeling"] in ("scaffold_A", "scaffold_B")
        assert rep_m["cross_harness_warning"] is not None

        # Real low-budget n=2 -> 5 extrapolation + offline task-cluster bootstrap CI + card-md + retest-csv
        df_n2 = make_synthetic_clean(seed=42, M=8, T=25, n=2, rho=0.25)
        df_n2_a = df_n2[df_n2["scaffold"] == "scaffold_A"].copy()
        csv_n2 = Path(td) / "sample_n2.csv"
        out_n2 = Path(td) / "report_n2.json"
        df_n2_a.to_csv(csv_n2, index=False)
        subprocess.run(
            [sys.executable, str(BASE / "agent_reliability_audit.py"),
             "--input", str(csv_n2),
             "--extrapolate-k", "5", "--rho-mode", "auto", "--target-mode", "completion",
             "--bootstrap-ci", "20", "--card-md", str(card_path),
             "--recommend-retest", "0.3", "--retest-csv", str(retest_path),
             "--out-json", str(out_n2)],
            capture_output=True, text=True, check=True,
        )
        rep_n2 = json.loads(out_n2.read_text(encoding="utf-8"))
        g5 = rep_n2["Gate5_Extrapolation_and_Distribution_Card"]
        g6 = rep_n2["Gate6_Adaptive_Retest_Queue"]
        assert g5["estimator_used"] == "IRT_BB_Model_Post"
        assert g5["bootstrap_ci_replicates"] == 20
        assert len(g5["leaderboard"]) == 8
        for row in g5["leaderboard"]:
            assert row["pass_pow_k_ci95_pct"][0] <= row["pass_pow_k_ci95_pct"][1]
            assert row["pass_at_k_ci95_pct"][0] <= row["pass_at_k_ci95_pct"][1]
        assert card_path.exists() and "Minimal Distribution Leaderboard Card" in card_path.read_text(encoding="utf-8")
        assert retest_path.exists()
        qdf = pd.read_csv(retest_path)
        assert len(qdf) == 200 and int(qdf["recommend_retest"].sum()) == 60
        assert g6["ranking_metric"] == "u_joint_completion"
        assert np.all(np.diff(qdf["active_score"].values) <= 1e-12)

        # Small-cohort M < 5 auto fallback -> ModelOnly_BB_Post + future target mode
        df_m3 = df_n2_a[df_n2_a["model_norm"].isin(["m00", "m01", "m02"])].copy()
        csv_m3 = Path(td) / "sample_m3.csv"
        out_m3 = Path(td) / "report_m3.json"
        df_m3.to_csv(csv_m3, index=False)
        subprocess.run(
            [sys.executable, str(BASE / "agent_reliability_audit.py"),
             "--input", str(csv_m3),
             "--extrapolate-k", "5", "--rho-mode", "auto", "--target-mode", "future",
             "--recommend-retest", "0.25", "--out-json", str(out_m3)],
            capture_output=True, text=True, check=True,
        )
        rep_m3 = json.loads(out_m3.read_text(encoding="utf-8"))
        assert rep_m3["Gate5_Extrapolation_and_Distribution_Card"]["rho_mode_resolved"] == "model_only"
        assert rep_m3["Gate5_Extrapolation_and_Distribution_Card"]["estimator_used"] == "ModelOnly_BB_Post"
        assert rep_m3["Gate5_Extrapolation_and_Distribution_Card"]["fallback_note"] is not None
        assert rep_m3["Gate6_Adaptive_Retest_Queue"]["ranking_metric"] == "u_future_rel"
    print("  PASS: All 6 CLI gates (audits, n=2->5 extrapolation, M<5 fallback, bootstrap CIs, retest queue) passed.")


def check_artifacts():
    print("[2/3] Verifying bundled JSON artifacts against manuscript headline figures...")
    required = [
        "m14b_betabinomial_stability_results.json",
        "m16b_v2b_latest_snapshot_audit.json",
        "m20_v4_validation_trilogy.json",
        "m21_v4_polish_experiments.json",
        "m22_model_only_bb_ablation.json",
        "m23_v4_reviewer_lock.json",
        "m24_adaptive_retesting_pareto.json",
        "m25_bb_vs_binomial_bug_detection.json",
        "m26_tail_calibration_curves.json",
        "m27_final_tmlr_polish.json",
        "m28_reviewer2_lock.json",
        "m29_reviewer_lock_v2.json",
        "m29b_cost_curve.json",
        "m30_cross_harness_pooling.json",
    ]
    data = {}
    for name in required:
        p = ART / name
        assert p.exists(), f"Missing artifact: {p}"
        data[name] = json.loads(p.read_text(encoding="utf-8"))

    # Spot-check key manuscript claims directly from JSON
    m20 = data["m20_v4_validation_trilogy.json"]
    tb2_n2 = m20["Validation1_LowN_Extrapolation_n2_to_k5_and_HeldOut"]["TB2_terminus2"]["target_full5_from_n2"]
    assert abs(tb2_n2["BB_Conjugate_Post"]["mae_pa5"] - 0.0249) < 0.001

    m24 = data["m24_adaptive_retesting_pareto.json"]
    for b in ["TB2_terminus2", "SWE_Py", "SWE_Multi"]:
        assert m24[b]["calibration_rem3"]["heldout_k3_tvd_BB_pct"] < 0.60
        assert m24[b]["policies"]["BB_Joint_Uncert"]["0.3"]["brier_pa5"] < \
               m24[b]["policies"]["Random"]["0.3"]["brier_pa5"]

    m25 = data["m25_bb_vs_binomial_bug_detection.json"]
    for b in ["TB2_terminus2", "SWE_Py", "SWE_Multi"]:
        arch = m25["ExpA_Archive_TelemetryFree"][b]["regimes"]
        assert arch["A0_Clean"]["binomial_gof_alarm_rate"] == 1.0
        assert arch["A0_Clean"]["bb_twosided_alarm_rate"] < 0.05
        cell = m25["ExpB_Cell_Localization"][b]["B2_5pct_FlippedCell_Bug"]
        assert cell["BetaBinomial"]["nominal_p01_f1"] > cell["Binomial"]["nominal_p01_f1"]

    m26 = data["m26_tail_calibration_curves.json"]
    assert m26["Pooled_3Bench"]["all5_BB"]["ece"] < 0.025 < m26["Pooled_3Bench"]["all5_Binomial"]["ece"]
    assert m26["Pooled_3Bench"]["zero5_BB"]["bce"] < m26["Pooled_3Bench"]["zero5_Binomial"]["bce"]

    m27 = data["m27_final_tmlr_polish.json"]
    assert m27["Exp2_Headline_Models_n2_Recovery"]["gpt_minus_glm_pass_pow5_gap_pp"]["IRT_BB_Model_Post"]["frac_correct_sign"] == 1.0
    assert m27["Exp1_Independent_Future5_Adaptive"]["TB2_cal_sim"]["BB_FutureRel_Var"]["0.3"]["mse_lat_pa5"] < \
           m27["Exp1_Independent_Future5_Adaptive"]["TB2_cal_sim"]["Random"]["0.3"]["mse_lat_pa5"]

    m28 = data["m28_reviewer2_lock.json"]
    for b in ["TB2_terminus2", "SWE_Py", "SWE_Multi"]:
        q30 = m28["exp1_real_disjoint_future2"][b]["q=30%"]
        assert q30["BB_FutureRel2_EVR"]["brier_avg"] < q30["Naive_Split_k2eq1"]["brier_avg"]
        assert q30["BB_FutureRel2_EVR"]["pct_of_full_n3_gain"] > 50.0
        cv = m28["exp3_mirt_vs_bb"][b]["cv_5fold"]
        assert cv["1D_Rasch"]["bb_oof"]["ll"] > cv["2D_MIRT"]["bin_oof"]["ll"] + 200.0
        assert cv["3D_MIRT"]["oof_rho_res"] > 0.20
    for r in ["LogitNormal_TB2", "LogitNormal_SWEPy", "NonParamMix_TB2", "NonParamMix_SWEPy"]:
        assert m28["exp2_misspecified_future5"][r]["BB_Joint_Future"]["rel_vs_random_pct"] < -2.0

    m29 = data["m29_reviewer_lock_v2.json"]
    c_main = m29["PartA_Headline_Contrast_Uncertainty"]["paired_contrasts"]["gpt-5.6-sol_vs_glm-5.2"]
    assert c_main["n_common_tasks"] == 95
    assert c_main["joint_boot_prob_decision_reversal"] > 0.99
    assert c_main["metrics"]["pass_pow5"]["mcnemar_exact_p_2sided"] < 0.005
    assert c_main["metrics"]["pass5"]["mcnemar_exact_p_2sided"] < 0.005

    fb = m29["PartB_TB2_Forensics_and_Dedup_Sensitivity"]["forensics"]
    assert fb["trial_name_duplicates_dropped"] == 4952
    assert fb["exact_row_set_equality_phys_vs_trial_name"] is True
    assert fb["fp_phys_vs_trial_name"] == 0 and fb["fn_phys_vs_trial_name"] == 0
    assert fb["coincidental_collisions_among_47152_unique_trials"]["cell_plus_dur_in_out_resolved (paper key)"]["collisions"] == 0

    for b in ["TB2_terminus2", "SWE_Py", "SWE_Multi"]:
        c1 = m29["PartC1_BetaMix_vs_BB_5Fold_CV"][b]["models"]
        assert c1["Single_BB_IRT_Global"]["oof_total_ll"] > c1["ModelOnly_BetaMix_K2"]["oof_total_ll"] + 500.0
        c2 = m29["PartC2_BetaMix_vs_BB_n2_to_5_and_HeldOut"][b]["heldout3_from_n2"]
        assert c2["Single_BB_IRT_Global_Post"]["ho3_ll_per_cell"] > c2["ModelOnly_BetaMix_K2_Post"]["ho3_ll_per_cell"] + 0.05

    m29b = data["m29b_cost_curve.json"]
    for b in ["TB2_terminus2", "SWE_Py", "SWE_Multi"]:
        ladder = m29b["Part1_Cost_Accuracy_Ladder_n2345"][b]["by_n"]
        assert ladder["n=2"]["methods"]["Single_BB_IRT_Global_Post"]["mae_pa5_pp"] > ladder["n=3"]["methods"]["Single_BB_IRT_Global_Post"]["mae_pa5_pp"] > ladder["n=4"]["methods"]["Single_BB_IRT_Global_Post"]["mae_pa5_pp"] > ladder["n=5"]["methods"]["Single_BB_IRT_Global_Post"]["mae_pa5_pp"] == 0.0
        boot_m = m29b["Part2_Offline_TaskBoot_CI_Coverage_n2"][b]["estimators"]["Single_BB_IRT_Model_Post"]
        assert boot_m["Offline_TaskBoot_Refit_CI"]["cov_pair_pa5"] > 92.0
        assert boot_m["Offline_TaskBoot_Refit_CI"]["cov_pair_pp5"] > 92.0
        assert boot_m["Naive_PlugIn_Cond_CI"]["cov_pair_pp5"] < 86.0

    m30 = data["m30_cross_harness_pooling.json"]
    assert m30["dataset"]["N_cells"] == 5472
    e1 = m30["exp1_5fold_cv_nested_hierarchy"]
    assert e1["B_Pooled_Additive"]["oof_mean_rho"] > 0.28
    assert e1["D_Fixed_Harness"]["oof_mean_rho"] < 0.23
    assert e1["B_Pooled_Additive"]["lb_mae_pass1_pp"] > 2.0
    assert e1["D_Fixed_Harness"]["lb_mae_pass1_pp"] < 0.6
    e3 = m30["exp3_cross_harness_transfer_from_t2"]["targets"]
    total_trf_loss = sum(e3[h]["in_harness_minus_oracle_transfer_ll"] for h in ["mini-swe-agent", "openhands", "claude-code"])
    assert total_trf_loss > 150.0
    assert e3["claude-code"]["two_way_cgm_p"] < 0.05
    assert e3["claude-code"]["transfer_oracle_gamma"]["residual_rho_mle"] > 0.37

    print(f"  PASS: All {len(required)} artifacts validated against manuscript claims.")


def check_figures():
    print("[3/3] Regenerating TMLR figures cleanly via scripts/make_tmlr_overview.py, make_tmlr_adaptive_fig.py & make_tmlr_figures.py...")
    subprocess.run([sys.executable, str(BASE / "scripts" / "make_tmlr_overview.py")], check=True)
    subprocess.run([sys.executable, str(BASE / "scripts" / "make_tmlr_adaptive_fig.py")], check=True)
    subprocess.run([sys.executable, str(BASE / "scripts" / "make_tmlr_figures.py")], check=True)
    needed_pdfs = [
        "fig_tmlr_overview.pdf",
        "fig_tmlr_adaptive.pdf",
        "fig_tmlr_flips.pdf",
        "fig_tmlr_bb_cv.pdf",
        "fig_tmlr_mtmm.pdf",
        "fig_tmlr_diagnostics.pdf",
        "fig_tmlr_hero.pdf",
        "fig_tmlr_invariants.pdf",
        "fig_tmlr_m24_m25.pdf",
        "fig_tmlr_tail_cal.pdf",
    ]
    for fn in needed_pdfs:
        p = FIGS / fn
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty figure: {p}"
    print(f"  PASS: All {len(needed_pdfs)} figures verified in figures/.")


if __name__ == "__main__":
    check_cli_gates()
    check_artifacts()
    check_figures()
    print("\nALL RELEASE-CONSISTENCY CHECKS PASSED.")
    print("Scope: synthetic CLI tests, artifact-vs-manuscript checks, figure regeneration.")
    print("Not a raw-data re-analysis; see DATA_PROVENANCE.md.")
