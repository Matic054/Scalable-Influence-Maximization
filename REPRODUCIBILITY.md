# arXiv v1 reproducibility

Preparation source: the standalone paper_benchmark snapshot at
5ce6d103bbc438c96ed980080c1e89e80487c525. Core Python algorithm modules are
intentionally unchanged. The active benchmark is 263 graph/budget cases,
19 method configurations and three repetitions (14,991 slots). NetHEPT
is not part of the release grid. The old 267-case publication.json is
retained solely to interpret historical manifests, not as an instruction
to rerun the excluded cases.

## Install and check

Run from the standalone benchmark directory. Install requirements in an
isolated Python 3.11+ environment, set numerical thread counts to one, build
the pinned native baseline as in README.md, then:

    python -m pytest -q tests/test_pipeline.py tests/test_mc_capped_policy.py tests/test_mc_slicing.py tests/test_summary_regression.py tests/test_release_grid.py
    python benchmark.py all --config configs/smoke.json --out smoke_output
    python summarize.py --out smoke_output

The smoke grid uses 64 trials, not the publication protocol. Do not report
smoke times as benchmark measurements.

## Reproduce fresh experiments

    python benchmark.py plan --config configs/publication_v1.json --out new_run

Download the nine original datasets listed in DATASETS.md into data/.
The audited downloader can be used one dataset at a time:

    python audits/fetch_snap_case.py WikiVote --data-dir data

Prepare the selected graph IDs and run selection, then all 40 MC batches
per graph/K. See README.md for commands and resource limits. Use a new
output directory for any changed configuration or source fingerprint.
The two run_v1 scripts support individual graph/K cases.

The publication_timing.json config selects the 13 main timing methods on
the same graph grid. Use plan, prepare and select only, on one idle
machine, with the same thread and resource settings throughout; do not
run the all stage for a timing-only campaign. These are fresh timings,
not guaranteed equal to the historical measurements. The historical
November timing driver uses original archived graph arrays and an
explicit hash-verifying catalog; it is preserved in the historical research archive, not distributed in this snapshot. It still requires accessible
original manifests and the original inventory (paths may need relocating).

The dmp_horizons.json config is a fresh reproduction grid with five
ordinary DMP horizons on the 51 real cases. The historical additional
horizon experiment's exact archive and runner must be verified separately
before claiming byte-identical reproduction.

## Reproduce from archived observations

The historical analysis ZIP and separate final local timing summary
are inputs to the release staging program:

    python release/prepare_results.py --archive publication_analysis_results.zip --timing local_timing_method_summary.csv --out release_results

It validates the full original 19-method grid and the 13-method timing
grid, removes private source path fields from staged CSVs, writes an input
checksum manifest, joins local timing to original influence measurements
without overwriting either, and generates the batching ablation (including
per-case ratios and representative budget summaries). Batching uses original
historical timing ratios with all three repetitions complete and matching
recorded host classification. The local timing campaign does not include
sequential methods. Matching host class is not proof of identical hardware.
Capped runs must remain separately labeled. Conditional MC uncertainty
does not measure variation across stochastic selection runs or independent
network draws.

The original publication plotting scripts are now under release/. Regenerate
the analyses with:

    python release/reproduce_paper.py --data release_results --out reproduced_paper

The completed release data archive includes analysis/horizon_results.csv.
Use --horizons to supply a different explicit path, if needed.
The manuscript_tables.py helper independently generates the pairwise,
horizon and Pareto tables. Its best-observed accurate-method reference
includes the extra horizons on real-network configurations, unlike the
original plotting script's seven-method reference. Horizon T1/T3/T4
selection timings are single local runs, not three-repetition medians.
Use --lightweight-only to regenerate the ALE comparisons and batching
ablation before obtaining the horizon archive. The higher-accuracy
script requires exactly 255 original horizon records; it distinguishes
capped IMM from completed executions. The wrapper also computes the
combined Pareto table across lightweight and higher-accuracy methods.
All three main figure types are produced by the transferred scripts;
visual and numerical agreement with the final manuscript remains a
release check, not a claim that the historical horizon file is available.

## Export a clean source-only snapshot

    python release/export_public.py --out ../scalable-im-release

The allowlist excludes unrelated research and operational recovery scripts.
The export has no private Git history, no datasets, and no original archive
paths. It preserves the actual core code and records SHA256 for each
copied file. The historical config is included as provenance. The public snapshot excludes private Git history and historical recovery workflows. Verify the actual publication figures against the manuscript after staging the release archive. Do not redistribute raw SNAP inputs without checking
their terms.
