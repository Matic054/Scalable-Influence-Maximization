# Provenance and modifications

## Initial stand-alone package, 2026-10-20

The following validated research modules were copied from branch
`experiment/deepim-cora-native-audit` into this self-contained directory:

`base_engine.py`, `base_datasets.py`, `scaling_graphs.py`,
`wc_probability_models.py`, `common.py`, `optimized_dmp.py`,
`optimization_methods.py`, `fast_selections.py`, `ipl_im.py`,
`ale_im.py`, `irie_mioa.py`, `scale_rr.py`, `skim_numba.py`,
`wc_rr_variants.py`, `native_opim.py`.

The new files `benchmark.py`, `worker.py`, `graph_prep.py`,
`mc_batches.py` implement stage orchestration, reproducible graph
preparation, isolated workers, and 10,000-trial paired MC batching.
The original research repository's `scale_benchmark.py` and
`scale_evaluate.py` are **not** runtime dependencies.

Adaptations of vendored sources:
1. `base_datasets.py`: removed optional dynamic import of a sibling
   `GraphIC.py`; always use the bundled MinimalICGraph canonical arcs.
2. `irie_mioa.py`: added optional atomic after-each-seed checkpoint.
   The original IRIE ranking and MIOA update equations are unchanged.
3. Comments at file heads document algorithm provenance. Other algorithm
   kernels intentionally preserved pending mathematical/baseline review.

No native C++ source is bundled. The Actions smoke checks out the pinned
authors' revision and applies the **explicitly verified minimal patch** in
`audits/patch_native_seed.py` for reproducible RNG seeding and reporting
algorithm-specific constructor time. Sampling, greedy selection, certification
and stopping rules are unchanged. The external code remains GPL-3.0.

The proposed publication grid is in `configs/publication.json`. Treat it
as **proposed, not approved final data freeze**.

## Reporting and scheduling additions

- `summarize.py` generates per-selection and grouped CSV tables plus absolute
  spread-versus-K, selection-time-versus-K, and relative-quality PNG figures.
- `benchmark.py` uses conservative optional IRIE pilot extrapolation; a
  predicted infeasible run is visibly not an observed timeout.
- IRIE checkpoint writes are throttled after the first 20 seeds to avoid
  quadratic checkpoint I/O on very large seed budgets.
- GitHub Actions provides a source tarball excluding results and unbundled
  native C++ software, suitable for direct independent review.

## Final benchmark readiness changes (2026-10-22)

- Split DMP/IPL batching into ordinary stale-gradient selection and corrected
  one-hop-overlap selection at matched doubling schedules and batch caps.
  Existing `*_propc8` methods remain corrected; `*_propc8_ordinary` is new.
- Change worker IRIE to compiled MIOA, retaining the Python MIOA reference.
  Previously validated against 50-seed sequences on four real networks.
- Add independent final RR sampling for IMM after adaptive lower-bound
  exploration (Chen 2018 stopping-time correction); maintain a shared RR budget
  and label all capped or fallback runs as incomplete.
- Measure the pinned native authors' internal algorithm timer **plus** the
  C++ algorithm-specific hypergraph constructor, excluding graph loading,
  native format conversion and process startup. Keep component and wrapper
  timings in metadata.
- Add independent batching reference tests, IMM independent-sampling assertions,
  graph CSR/probability mapping tests, and full repetition-presence smoke checks.
- Expand summaries with mean and IQR runtime, explicit failure counts, and
  conditional paired-MC method comparisons. DeepIM remains excluded.

- Verified both native `WEIGHTS` samplers with 90,000 direct C++ RR sets per
  backend against exhaustive tiny-graph IC probabilities, and verified exact
  repeatability under the patched explicit native RNG seed.
- Native formatting cache keys now include exact directed arcs and probability
  arrays; output files are isolated by stochastic run and removed before reuse
  to reject stale native certification artifacts.
- Removed unnecessary overlap-maintenance costs from sequential DMP/IPL runs.
- Added a fresh-process Numba-specialization warmup audit to the smoke suite.
