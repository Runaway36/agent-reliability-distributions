# Distributions, Not Points: Modeling Multi-Trial Reliability in LLM Agent Benchmarks

**Preprint (December 2026) — not peer-reviewed or accepted.**  
Haijun Song, Beijing University of Posts and Telecommunications

[**Paper (PDF)**](paper/paper1_tmlr.pdf) · [**Audit and estimation CLI**](agent_reliability_audit.py) · [**Verify the release**](verify_release.py)

**Preprint and verification package.** This repository contains the manuscript, a standalone six-gate audit and distribution-estimation CLI, the bundled JSON artifacts, figure generators, and archival copies of the full-archive experiment scripts. It is **not** an end-to-end reproduction of every table; see [What the verification covers](#what-the-verification-covers). The manuscript is typeset with the official TMLR style file's `preprint` option.

![Visual Overview](figures/fig_tmlr_overview.png)

## Quick Start: Offline Verification

Install minimal Python dependencies and run the offline verification suite:

```bash
pip install -r requirements.txt
python verify_release.py
```

## What the verification covers

`verify_release.py` is a **release-consistency check**, not an end-to-end re-analysis. It:

1. Tests the standalone audit and distribution-estimation CLI (`agent_reliability_audit.py`) on clean synthetic multi-trial logs, controlled fault injections (physical duplicate rows, epoch-mean overwrite, Remark 1 disjoint-task rank deficiency), and near-miss negative controls (exact $\rho = 0$ Binomial).
2. Compares fields in the 14 bundled JSON artifacts in `artifacts/` against headline numbers asserted in the manuscript.
3. Regenerates selected TMLR figures (`fig_tmlr_overview`, `fig_tmlr_adaptive`, `fig_tmlr_hero`, `fig_tmlr_invariants`, `fig_tmlr_m24_m25`) from `artifacts/` into `figures/`.

It **does not** download or read the raw trajectory archives, re-run the `m20`–`m30` full-archive experiments, or independently derive the paper's effect sizes from raw trials. Those scripts are archival snapshots: they need the author's full research tree, experiment-only helper modules, and raw trajectory archives, which are not redistributed here. They are included for transparency and do not run from this repository alone. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for the exact boundary and the snapshot inventory.

The one raw-data check shipped here covers a single cleaning result. `data/tb2_identity_projection.csv.gz` is a 13-column projection of all 52,104 TB2 rows (the free-text `steps` column is omitted). To recompute the 4,952 duplicated `trial_name` rows and the 47,152 unique names from those rows:

```bash
python reproduce_tb2_headline.py
```

## Running the Standalone 6-Gate Audit & Distribution Estimation CLI

```bash
python agent_reliability_audit.py \
  --input path/to/trials.parquet \
  --model-col model_norm \
  --task-col task_name \
  --scaffold-col scaffold \
  --resolved-col resolved \
  --dedup-cols duration_seconds,n_input_tokens,n_output_tokens \
  --primary-scaffold terminus-2 \
  --extrapolate-k 5 \
  --rho-mode auto \
  --target-mode completion \
  --bootstrap-ci 200 \
  --card-md leaderboard_card.md \
  --recommend-retest 0.3 \
  --retest-csv retest_queue.csv \
  --out-json audit_report.json
```

The CLI executes six modular gates (100% backward-compatible with `--extrapolate-k 0 --recommend-retest 0` to run Gates 1–4 only):
- **Gate 1 (Variance Preservation):** Detects exact physical duplicate trials and epoch-mean overwrite defects ($\hat{v}_{m,t} \equiv 0$ on non-binary scores).
- **Gate 2 (Additive Identifiability):** Computes model–scaffold bipartite Fiedler connectivity $\lambda_2(G_{\text{MS}})$, connected components, and additive Fisher rank / condition number $\kappa$.
- **Gate 3 (Unbiased Flip Decomposition):** Decomposes single-trial cross-harness disagreement into within-harness randomness, unbiased excess flip rate $\mathbb{E}[(p_A - p_B)^2]$, and RMS item-level shift in percentage points.
- **Gate 4 (Beta-Binomial Overdispersion & Task Flakiness):** Fits Binomial vs. single-scalar Beta-Binomial Rasch ($\hat{\rho}$, $\Delta\text{BIC}$) and ranks tasks by difficulty-corrected flakiness ($1 - \text{ICC}$).
- **Gate 5 (`n=2 -> k` Extrapolation & Minimal Distribution Leaderboard Card):** Fits conjugate Beta-Binomial IRT on multi-trial logs starting at `n >= 2` (`--rho-mode auto` uses per-model `IRT_BB_Model_Post` for $M \ge 5$ and falls back to `ModelOnly_BB_Post` for $M < 5$; never pools across harnesses), extrapolates `pass@k` and `pass^k` (`completion` or independent `future`), optionally computes zero-extra-rollout offline CPU task-cluster bootstrap 95% CIs (`--bootstrap-ci`), and outputs a Markdown leaderboard card (`--card-md`).
- **Gate 6 (Posterior-Guided Adaptive Retest Queue):** Ranks all `(model, task)` cells by `BB_Joint_Uncert` (`completion`) or `BB_FutureRel` variance (`future`), flags the top $q$ fraction (`--recommend-retest`), and optionally exports the full queue to `--retest-csv`.

Sample Minimal Distribution Leaderboard Card output (real `SWE-Py` `n=2 -> 5` slice, `--bootstrap-ci 100`, 60% compute saved; `pass@5` MAE `2.19 pp`, `pass^5` MAE `2.22 pp` vs. real `n=5` truth):

```markdown
| Model | Cells (n_obs) | pass@1 | pass^5 (Floor, 95% CI) | pass@5 (Ceiling, 95% CI) | Spread | rho_hat | Method / Hygiene |
|---|---:|---:|---:|---:|---:|---:|---|
| gpt-5.6-sol | 95 (n=2) | 56.8% | 53.8% [41.7, 65.4] | 59.9% [47.7, 71.4] | 6.1 pp | 0.756 | IRT-BB-Model / Pass |
| glm-5.2 | 95 (n=2) | 55.3% | 36.5% [27.0, 47.9] | 72.0% [61.0, 81.1] | 35.4 pp | 0.221 | IRT-BB-Model / Pass |
| minimax-m3 | 95 (n=2) | 48.4% | 24.8% [16.4, 35.0] | 67.6% [56.6, 76.7] | 42.8 pp | 0.220 | IRT-BB-Model / Pass |
```

## Repository Layout

```text
.
├── agent_reliability_audit.py    # Standalone six-gate audit & distribution-estimation CLI
├── verify_release.py           # Offline CLI + artifact + figure verification script
├── reproduce_tb2_headline.py   # Recompute the TB2 duplicate count from the shipped projection
├── requirements.txt            # Python dependencies
├── DATA_PROVENANCE.md          # Verification boundary and snapshot provenance
├── data/
│   ├── tb2_identity_projection.csv.gz  # 52,104 TB2 rows minus the free-text steps column
│   └── provenance_manifest.json        # Snapshot inventory and per-file SHA-256
├── artifacts/                  # Compact JSON outputs for all manuscript tables & figures (14 files)
│   ├── m14b_betabinomial_stability_results.json
│   ├── m16b_v2b_latest_snapshot_audit.json
│   ├── m20_v4_validation_trilogy.json
│   ├── m21_v4_polish_experiments.json
│   ├── m22_model_only_bb_ablation.json
│   ├── m23_v4_reviewer_lock.json
│   ├── m24_adaptive_retesting_pareto.json
│   ├── m25_bb_vs_binomial_bug_detection.json
│   ├── m26_tail_calibration_curves.json
│   ├── m27_final_tmlr_polish.json
│   ├── m28_reviewer2_lock.json
│   ├── m29_reviewer_lock_v2.json
│   ├── m29b_cost_curve.json
│   └── m30_cross_harness_pooling.json
├── scripts/
│   ├── make_tmlr_*.py          # Portable TMLR figure generators
│   └── m20–m30_*.py            # Full-archive experiment snapshots (archival)
├── figures/                    # All 10 manuscript figures (PDF & PNG)
└── paper/
    ├── main_tmlr.tex           # Preprint source (TMLR style, preprint option)
    ├── paper1_tmlr.pdf         # Compiled 28-page preprint PDF
    ├── references_v2.bib       # Complete BibTeX references
    ├── tmlr.sty / tmlr.bst     # Official TMLR style files (see TMLR_STYLE_SOURCE.md)
    ├── TMLR_STYLE_SOURCE.md    # Provenance of the TMLR style files
    └── TMLR_STYLE_LICENSE      # Apache-2.0 license for the TMLR style files
```

## Public Upstream Data Snapshots (December 11–13, 2026)

Raw trajectory archives are redistributed directly by their upstream maintainers (not mirrored here due to size):
- **Terminal-Bench 2.0**: `yoonholee/terminalbench-trajectories`, `harborframework/terminal-bench-2-leaderboard`
- **SWE-rebench**: `nebius/SWE-rebench-leaderboard-trajectories` (`python_spring2026`, `multilingual_2026_07`)
- **Exgentic v2**: `Exgentic/agent-llm-traces-v2`
- **SWE-Verified 500**: `github.com/SWE-bench/experiments`
- **Every Eval Ever**: `evaleval/EEE_datastore`
- **Pinned infrastructure checkouts**: `evaleval/every_eval_ever@8ac62fb`, `meridianlabs-ai/inspect_scout@4ca60fb2`

The snapshot paths, captured dates, upstream revisions where recorded, file counts, sizes, and SHA-256 values are listed in [DATA_PROVENANCE.md](DATA_PROVENANCE.md) and its machine-readable companion [data/provenance_manifest.json](data/provenance_manifest.json).

## Recompiling the Paper

```bash
cd paper
pdflatex main_tmlr.tex
bibtex main_tmlr
pdflatex main_tmlr.tex
pdflatex main_tmlr.tex
```

This repository ships only the author-identified preprint. The anonymous review variant is maintained separately and is not part of this public repository.

## License and Third-Party Files

The repository's original code is released under the MIT License (see `LICENSE`). The TMLR style files are redistributed from the official TMLR style repository; see `paper/TMLR_STYLE_SOURCE.md` and `paper/TMLR_STYLE_LICENSE`.
