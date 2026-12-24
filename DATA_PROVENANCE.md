# Data provenance and verification boundary

This file records what the release checks, what it does not check, and how the December 2026 data snapshots were collected.

## What `verify_release.py` proves

`verify_release.py` is an **offline release-consistency check**:

- It tests the standalone six-gate CLI on synthetic inputs, including controlled fault injections and near-miss negative controls.
- It compares fields in the 14 bundled JSON artifacts against headline values asserted in the manuscript. Those checks necessarily use the artifacts themselves.
- It regenerates selected TMLR figures from the bundled JSON artifacts.

A passing run means the CLI is executable and the bundled artifacts, figures, and manuscript numbers are internally consistent.

## What it does not prove

It **does not** download or read the raw trajectory archives, run the `m20`–`m30` experiments, or independently recompute the paper's effect sizes from raw trials. The `scripts/m20`–`m30` files are archival snapshots of full-archive experiments. They need the author's full research tree, experiment-only helper modules, and raw trajectory archives; those are not in this repository. The scripts do not run here as standalone experiments.

The distinction matters: self-consistency is not independent replication. A reader who wants to verify a headline statistical result must obtain the upstream snapshots below and re-run the corresponding full-archive pipeline.

## The one shipped raw-data check

`data/tb2_identity_projection.csv.gz` is a row-complete projection of the Terminal-Bench 2.0 (TB2) trajectory snapshot: all 52,104 rows, 13 of the 14 source columns, with the large free-text `steps` column omitted. It is 2,567,177 bytes, SHA-256 `4349ef9f1e4570bb50dfcf5f8e529f52dc14def5bc5549498b74f97cb263268c`.

Run `python reproduce_tb2_headline.py` to recompute:

- rows: **52,104**
- unique `trial_name` values: **47,152**
- duplicate-name rows: **4,952** (4,952 groups; 9,904 rows in those groups)

This verifies one cleaning count from real rows. It is not a re-analysis of the reliability model, the extrapolation results, or any other headline effect.

## Snapshot inventory

The snapshots were collected for a manuscript stated to use December 11–13, 2026 snapshots; local file mtimes are 2026-12-13. Paths below are relative to the author's research workspace and are provided for provenance only. The raw archives are not redistributed in this repository.

| Source | Files hashed | Size (MiB) | Upstream revision evidence |
|---|---:|---:|---|
| TB2 trajectories (`agent_lab/raw_rebench/terminalbench2`) | 2 | 210.8 | `yoonholee/terminalbench-trajectories`; HF API reported `04e8940f5b6736a7ce8d22224fe2f2af74163ed2` on 2026-12-24 |
| SWE-rebench python_spring2026 | 37 | 456.6 | `nebius/SWE-rebench-leaderboard-trajectories`; HF API reported `ed7fa382d5a6bbdd1524a0fde184f76fc88982e8` on 2026-12-24 |
| SWE-rebench multilingual_2026_07 | 9 | 185.1 | same trajectory repository and reported revision |
| SWE-rebench leaderboard metadata | 1 | 4.6 | `nebius/SWE-rebench-leaderboard`; revision not recorded |
| Exgentic v2 | 9 | 221.0 | `Exgentic/agent-llm-traces-v2`; HF API reported `a66623128fe567c67c3cc467642c671a465f8fc2` on 2026-12-24 |
| SWE-bench experiments | 387 | 4.4 | `SWE-bench/experiments` checkout at `40f164d5b8f1d249bf95a6df8b74b577fd8e519d` |
| LiveBench judgment (auxiliary) | 1 | 0.7 | HF cache metadata: `9704e5da7bfbefe75ac1482a13de827127295993` |
| Every Eval Ever — parquet snapshot | 195 | 386.9 | `evaleval/EEE_datastore`; revision not recorded |
| Every Eval Ever — extra samples | 249 | 168.8 | same dataset; revision not recorded |
| Every Eval Ever — sample files | 160 | 189.3 | same dataset; revision not recorded |

The code snapshots with recorded Git commits are:

- `raw_data/repos/every_eval_ever` — `8ac62fb11398acd584b9a43b7db38746b1c8ee33`
- `raw_data/repos/inspect_scout` — `4ca60fb22a9f302fdb7db41905093c516408ff94`

**Revision caveat.** The Hugging Face downloader did not store a dataset revision at download time. The Hugging Face hashes above were reported by the dataset API when checked on 2026-12-24, after the snapshot; they are clues, not proof of the exact captured revision. The per-file SHA-256 values are the authoritative pin for the local snapshot contents.

## Machine-readable manifest

`data/provenance_manifest.json` contains:

- source-level metadata: local path, upstream repository, revision evidence, file count, byte count, `tree_sha256`;
- per-file SHA-256 for the 1,050 data files whose names and contents were hashed (about 1.8 GiB);
- the fixed note that these hashed files are the author's local snapshots, not files distributed in this repository.

`tree_sha256` is the SHA-256 of the concatenation of sorted lines of the form `<file sha256>  <repo-relative path>\n`. It is a convenience digest for comparing snapshots, not an upstream-published checksum.
