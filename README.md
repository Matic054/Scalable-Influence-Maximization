# Highly Scalable Influence Maximization

**All Marginal Gain Estimates for the Cost of One**

Research code and reproducibility material accompanying Matic Požar's manuscript, *Highly Scalable Influence Maximization: All Marginal Gain Estimates for the Cost of One* (arXiv v1 preparation).

We implement gradient-based independent-cascade influence maximization using ALE, IPL and DMP, including sequential greedy and proportional batching, alongside heuristic and sampling-based baselines. The publication benchmark comprises 263 graph/budget cases, 19 algorithm configurations and three repetitions per configuration. Influence is evaluated with 10,000 common-random-number Monte Carlo trials per case.

## Getting started

Python 3.11+ is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

There are two distinct workflows:

- **Archived results:** regenerate manuscript figures and numerical tables without rerunning influence maximization or Monte Carlo. See [results/README.md](results/README.md).
- **Fresh experiments:** reconstruct the networks and run the standalone benchmark. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [DATASETS.md](DATASETS.md) and [METHODS.md](METHODS.md).

For native baseline installation and correctness checks, follow the standalone benchmark guide below. The pinned native dependency is unnecessary for archived-results analysis.

## Repository layout

| Component | Location |
|---|---|
| ALE, IPL, DMP and baseline implementations | Root Python modules |
| Graph preparation and selection/evaluation pipeline | `benchmark.py`, `graph_prep.py`, `worker.py`, `mc_batches.py` |
| Frozen publication configurations | `configs/` |
| Native dependency setup and numerical audits | `audits/` |
| Regression tests | `tests/` |
| Manuscript analysis and results staging | `release/` |
| Archived results and reproduction instructions | `results/` |

## License and citation

The repository retains its existing [MIT license](LICENSE). The SKIM port retains the [upstream MIT notice](THIRD_PARTY_SKIM_LICENSE.txt). The external SUBSIM/OPIM-C-style C++ dependency is separately obtained from its pinned upstream revision under GPL-3.0; its source and binary are not redistributed here. The included instrumentation patch and native RR validation are documented in [audits/README.md](audits/README.md). Obtain datasets from their original providers and observe their terms.

See [CITATION.cff](CITATION.cff) for citation metadata. The manuscript identifier will be added when the preprint is posted.

---

## Standalone benchmark guide

This directory is **self-contained**: use this repository root without needing GraphIC, the surrounding exploratory code, or
previous result folders. It requires Python 3.11+, NumPy, Numba, and psutil.
The native dependency is the authors' C++ SUBSIM/OPIM-C program, compiled
from its pinned source with a **verified, minimal seed-and-timing instrumentation
patch**. The RR sampler, greedy selector, and stopping rule are unchanged.
See [audits/README.md](audits/README.md). No DeepIM is included.

**Status:** arXiv v1 release preparation. The active publication grid is `configs/publication_v1.json` (263 cases). `configs/publication.json` is the unchanged historical 267-case configuration, retained for archive verification only. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the release workflow, inputs, and outstanding checks.

## Quick start (offline synthetic smoke)

From inside this directory:

```bash
python -m pip install -r requirements.txt
# For native C++ baselines, clone and build the pinned original binary:
git clone https://github.com/qtguo/subsim.git third_party/subsim
git -C third_party/subsim checkout acb095f6464c0de28950b3c14a55b303028f0743
python audits/patch_native_seed.py third_party/subsim
make -C third_party/subsim
python -m pytest -q tests
python benchmark.py all --config configs/smoke.json --out smoke_output
```

An Actions workflow does all these steps in a clean Ubuntu runner. To avoid
building the third-party executable locally, make a *copy* of smoke.json that
omits `OPIMC_vanilla_e0.2` and `SUBSIM_native_e0.2`, then run that config
in a fresh `--out` directory. Never edit a frozen output's config mid-run.

## Publication workflow: fully separated stages

```bash
python benchmark.py plan --config configs/publication_v1.json --out results
python benchmark.py prepare --out results
# selection jobs can be split by --graph-id, --K, --method, --rep
python benchmark.py select --out results --graph-id GRAPH_HASH --K 500
# Forty independent, disjoint 250-trial paired MC batches
for batch in $(seq 0 39); do
  python benchmark.py evaluate --out results --graph-id GRAPH_HASH --K 500 --batch "$batch"
done
python benchmark.py aggregate --out results --graph-id GRAPH_HASH --K 500
python summarize.py --out results
```

`plan` lists the graph IDs. For the final experiment, use separate runners for
independent graph/seed-budget cases and for independent MC batches, rather than
a single large GitHub job. **Run `select` on all intended methods and repeats
BEFORE starting any evaluation batch.** The evaluator freezes the exact sorted
seed-set records into a SHA256 fingerprint and refuses to mix changed sets.

The output layout is:

```text
results/
    manifest.json                         frozen inputs + source hashes + environment
    graphs/<id>/graph.npz                  canonical directed CSR probability graph
    graphs/<id>/metadata.json              graph SHA256, n, m, p statistics, source SHA
    graphs/<id>/original_node_labels.npy   only for real SNAP datasets
    selections/<id>/K_<k>/<method>/rep_<r>.json
    selections/<id>/K_<k>/<method>/rep_<r>.process.json
    selections/<id>/K_<k>/<method>/rep_<r>.progress.json   IRIE checkpoints
    selections/<id>/K_<k>/<method>/rep_<r>.log
    evaluation/<id>/K_<k>/batch_0000.json ...
    evaluation/<id>/K_<k>/aggregate.json
    analysis/raw.csv, summary.csv          all runs, failures, median/mean/IQR time
    analysis/paired_method_comparisons.csv conditional paired-MC differences
    analysis/<id>_time_vs_K.png
    analysis/<id>_influence_vs_K.png
    analysis/<id>_relative_quality.png
```

The `graph.npz` file is **not** cached by the source research repository.
It is rebuilt once from a source dataset or the stand-alone synthetic generator
and saved for all methods. Immutable case IDs exclude K, so graph preparation
is shared across K. Input graph SHA256 and probability arrays are preserved.

## Locked-versus-supplementary experiment grids

All configurations are explicit JSON files; they generate **separate manifests
and require separate output directories**, never mixing final and sensitivity
results.

- `configs/publication_v1.json`: final 263 graph/budget cases, 19 methods, four synthetic families and nine real networks; excludes NetHEPT.
- `configs/publication.json`: historical 267-case manifest specification; do not use for new publication runs.
- `configs/publication_timing.json`: same 263 cases, 13 methods for selection-only timing.
- `configs/dmp_horizons.json`: fresh five-horizon real-network reproduction grid (51 cases); historical horizon records require separate verification.
- `configs/diffusion_strength.json`: separate lambda={0.5,1.2,2,3}
  sensitivity on ER/BA/WS/SBM, Epinions, Pokec, preserving topology and
  source activities across strength values.
- `configs/accuracy_tradeoff.json`: predefined horizon, IMM epsilon,
  SKIM sketch, and native OPIM-C/SUBSIM epsilon variants.
- `configs/batching_confirmation.json`: sequential DMP/IPL gradient
  selection versus ordinary batching (`*_propc8_ordinary`) versus
  corrected one-hop-overlap batching (`*_propc8`), at identical horizons,
  doubling schedules and maximum batch sizes.
- `configs/smoke.json`: two 80-vertex graphs, complete method
  integration including native baselines, only 64 MC trials for testing.

The method execution order is seeded and permuted by graph/K. There is no
post hoc per-dataset hyperparameter selection from final influence results.

## Methodology and design decisions

1. Every method receives the exact same directed graph and independent
   per-edge IC probabilities. All nodes are indexed in `[0,n-1]`.
2. The graph representation is CSR-compatible, with arcs sorted by source,
   destination; `rev` maps each edge to its reverse edge or -1.
3. **Primary influence target: eventual IC spread.** DMP/IPL/ALE optimize
   *finite-horizon surrogates* but evaluation never truncates cascades.
4. DMP `T=2` means two cavity message iterations PLUS terminal marginal,
   structural tree-path horizon approximately three. IPL `T=3` has three
   explicit accumulation steps. The ordinary (`_ordinary`) and corrected (default) variants use matched
   doubling batches with cap `max(2,ceil(K/8))`. ONLY corrected applies the
   incremental one-hop overlap correction. Sequential variants select one
   seed per fresh gradient. The `propc8` token denotes a K-dependent CAP,
   not proportional/linear batch growth.
5. SKIM 64/64 is the original default; 128/128 is a separate sensitivity
   configuration. `skim_numba.py` is a faithful Numba port, **not** the
   authors' C++ binary.
6. IMM is a Numba reimplementation of an adaptive RR stopping procedure;
   the lower-bound exploration stage and final greedy stage use INDEPENDENT
   RR collections to avoid data-dependent stopping reuse (see Chen, 2018,
   arXiv:1808.09363). Both stages count toward one shared resource budget;
   reaching a membership/time cap means **not certified**. It must not be
   called a completed IMM run. A separate, independently validated native
   alternative may be used in a future baseline audit.
7. `OPIMC_vanilla_e*` and `SUBSIM_native_e*` invoke the original native
   qtguo/subsim program with a shared adaptive controller. Native HIST+SUBSIM
   is excluded due to an unvalidated heterogeneous-probability assumption.
8. IRIE uses the parity-tested Numba-compiled MIOA backend, retains the
   original Python Dijkstra as reference, and writes per-seed
   checkpoints so a large-K run that times out leaves auditable shorter
   prefixes, **not** fabricated large-K timings.
9. Weighted degree equals ALE-1 and must not count as an independent
   algorithm in comparisons. Probability-weighted degree discount is our
   simple heuristic, not the original uniform-p DegreeDiscountIC method.
10. Each selection runs in a separate worker with explicit wall and
    process-tree RSS caps; stdout/stderr and error status are retained.
    Numba JIT compilation is warmed outside selection timing. Native OPIM-C
    and SUBSIM use the authors' internal `Alg::subsimOnly` timer **plus**
    the measured algorithm-specific `TAlg` constructor, which initializes
    its RR structures after graph loading. Wrapper wall time is separately
    retained for diagnostics.
11. Stochastic methods use reproducible independently derived selection seeds.
    The pinned C++ program is patched *only* to accept
    `SUBSIM_BENCHMARK_SEED` (the authors' same dSFMT RNG) and to report its
    constructor time. Its patched source is verified against the pinned
    upstream revision and the binary hash is recorded. Native stochastic
    repetitions are now reproducibly seeded.
12. MC uses 10,000 live-edge trials per published main point (40 batches of 250 trials). Hashing each (trial, edge) coin makes samples paired across all
    seed sets. Batch raw sums and cross-products are merged using the unbiased
    sample covariance. Ranges are checked for overlap and missing intervals.
13. Large-K runtime curves use separate DMP/IPL runs for every K because
    batching cap depends on requested K. IRIE prefixes are inherently
    K-independent, but each K is timed independently, with a conservative optional
    forecast from earlier K prefixes that labels unattempted cases explicitly.
14. No estimator should tune its own hyperparameters by looking at the final
    MC results. Use the frozen release configuration; any changed settings require a separate output directory.

## What to record and report

Report raw expected influence (not log-scale influence alone), absolute and
relative differences, paired 95% intervals for close method comparisons,
selection-only seconds, total worker seconds, native graph formatting,
peak worker-tree RSS, status including capped RR, and all used K budgets.
Provide time-versus-K and influence-versus-K plots with linear influence axes,
zoomed-in regions, and exact numerical tables. Stochastic method repetitions
should be visible as separate selected sets, not silently selected by highest
MC estimate.

**Do not compare a completed certified result against a capped IMM result
without prominently disclosing the cap.** Different hardware environments
need separate timing labels.

## Source graph details

See [DATASETS.md](DATASETS.md) for SNAP URLs, directedness, historical
`NetHEHT.txt` filename, expected preprocessing, and original-ID mapping.

See [METHODS.md](METHODS.md) for the exact algorithm semantics, citations and
where the authoritative implementations reside.

See [CHANGELOG.md](CHANGELOG.md) for vendored-code provenance and adaptations.

## Known implementation limitations

- Do not confuse 10,000 MC trials with a universal 0.1% accuracy guarantee;
  paired standard errors are still reported.
- Graph files are self-contained but SNAP raw input is not redistributed.
  Download original sources separately, respecting SNAP dataset terms.
- The publication config enables conservative IRIE feasibility forecasts:
  only after at least 10 actually completed pilot seeds, a larger-K job may be
  labeled `predicted_infeasible` when projected time exceeds 3x the common
  limit. These are NOT measured timeouts; inspect source checkpoints.
- `summarize.py` creates individual-run CSV tables and K-curve PNGs. The
  relative-quality plot is a detail view, not an approximation guarantee.
- The smoke workflow also publishes an extractable source tarball artifact.
- Only the current byte-identical source fingerprint may append results.
  Revise config or source => **new output directory**.
- Standalone means *not dependent on the original research repository*;
  this does not mean the native C++ executable is redistributable under any
  arbitrary license. Preserve its GPL-3.0 license and provenance.

## Ordinary versus corrected gradient batching

For each (DMP/IPL, T, K) pair, ordinary and corrected methods use the SAME
initial gradient, doubling schedule (2, 4, 8, ...), and batch cap. In ordinary
batching, scores of remaining candidates remain the batch-start gradients.
The corrected variant rescales each stale gradient by
`clip(one_hop_gain(current_S)/one_hop_gain(batch_start_S), 0, 1)`.
Only the corrected variant maintains these extra scores, so both reported
runtimes include the work unique to the corresponding selection policy.
A batch-size-one regression checks identical seeds between both variants.

## Native runtime measurement

The authors' timer starts in `Alg::subsimOnly`, after C++ graph loading **and
`TAlg` construction**. The verified build-time patch measures the latter's
method-specific initialization separately. The reported `selection_seconds`
adds this initialization to the authors' `Time (sec)`, while excluding graph
loading, subprocess startup, and input-format conversion. Both timer
components and wrapper wall time are preserved. The native binary uses
float32 edge probabilities rather than Python/Numba's float64. Native RNG
seeding is controlled explicitly for independent, reproducible repetitions.

## Paired comparisons

`analysis/paired_method_comparisons.csv` uses common MC trials to estimate
mean-influence differences between methods and their **conditional MC standard
errors**, averaging all completed selection repetitions of a method. This
uncertainty conditions on the observed seed sets, and is NOT the uncertainty
from rerunning a stochastic selection algorithm. The latter is described by
the across-selection variation in `analysis/summary.csv`.

## Pinned SUBSIM/OPIM-C weighted-edge source audit

The pinned authors' revision routes `-pdist=weights` to the
`WEIGHTS` branch in `graphBase.h`, which loads a separate floating-point
probability for every directed edge and sorts each reverse adjacency by
**decreasing edge probability** (`greater_first`). In `hyperGraph.h`:

- Native vanilla sampling calls `BuildOneRRset`, which draws each explored
  edge with its own `nbr.second` probability.
- Native SUBSIM with `WEIGHTS` calls `BuildOneRRsetSkewed`, which samples
  high-probability edges directly and uses geometric skipping with an
  upper-probability bucket followed by acceptance `p_edge / p_bucket` for
  low-probability edges. This is the standard thinning construction for
  unequal Bernoulli probabilities, provided adjacency is sorted descending.
- The HIST+SUBSIM early-stop implementation uses the **first incoming** edge
  probability as if it were shared across neighbors, so that variant remains
  excluded for heterogeneous edge probabilities.

This source-level mapping was inspected at commit
`acb095f6464c0de28950b3c14a55b303028f0743`. An independent empirical RR-distribution audit now runs in the standalone
smoke workflow: on a seven-node weighted directed graph, exhaustive IC
enumeration supplies exact conditional RR membership probabilities, while
**90,000 samples per native backend** verify them statistically. The audit
also checks seeded repeatability through the native executable. Details,
limitations, and build instructions are in [audits/README.md](audits/README.md).
