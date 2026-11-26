# Native SUBSIM/OPIM-C probability and selection-timing audit

**Upstream:** qtguo/subsim, pinned at
`acb095f6464c0de28950b3c14a55b303028f0743`.

This directory contains our original **test harness** and a **minimal,
verified build-time patch**. The original authors' algorithm files are cloned,
not redistributed or silently rewritten. The patched compiler output is
identified by a SHA-256 checksum for each benchmark run.

## Why use WEIGHTS?

In the authors' `graphBase.h`, `FormatGraph(..., WEIGHTS, ...)` parses a
floating-point weight for each input directed arc `src -> dst`, inserts
`(src, weight)` in the *reverse* adjacency at `dst`, and sorts each incoming
list by descending probability. The graph is serialized to
`benchmark_graph.vec.rvs.graph` and the `WEIGHTS` distribution metadata.

`hyperGraph.h` dispatches:

- `vanilla=1`: `BuildOneRRset`. Every as-yet-unseen incoming edge is
  independently tested against its own `nbr.second` probability.
- `vanilla=0`: `BuildOneRRsetSkewed`. Probabilities at least 0.1 are
  sampled directly. Remaining edges, sorted by descending probability,
  are sampled via geometric skips at an upper bound `p_bucket`, then
  accepted with probability `p_edge/p_bucket`. This implements Bernoulli
  thinning for unequal edge probabilities.

Both are valid under heterogeneous IC probabilities, apart from ordinary
floating-point rounding and pathological zero-probability edge handling.
The separately implemented *HIST+SUBSIM* early-stop sampler is excluded
because it assumes a common incoming-edge probability and evaluates
`adjacency[0]` before checking whether the adjacency is empty.

### Independent empirical check

`native_rr_probe.cpp` is compiled against the actual pinned original
`HyperGraph` implementation and runs **both real sampling paths** without
modifying their code.

`native_rr_distribution.py` creates a seven-node directed graph including
asymmetric probabilities, a cycle, a probability-one edge, and probabilities
on both sides of the 0.1 threshold. It enumerates all `2^11` live-edge
realizations, obtaining the exact matrix

```text
P(u belongs to RR(root)) = P(u reaches root in the live-edge IC graph).
```

It then draws 90,000 independent native RR samples for *each* sampler.
First, each root-conditioned vertex membership frequency is checked against
its exact value using a six-standard-deviation-plus-0.007 criterion.
**More strongly, the probe also records the entire RR-set bitmask**, and
the Python oracle computes the exact probability of every (root, subset)
event. The root-conditioned *joint distributions* must have total variation
distance below 0.06. Thus this audit tests dependencies among members of
the same RR set, not only their marginal inclusion probabilities.
It is still a statistical test on a small graph, not a universal proof.

The audit additionally runs each **actual native IM executable** twice with
the same explicitly supplied RNG seed, requiring identical ordered seeds,
sample counts, native influence estimates, and certification ratios.

Run in the standalone benchmark root:

```sh
git clone https://github.com/qtguo/subsim.git third_party/subsim
git -C third_party/subsim checkout acb095f6464c0de28950b3c14a55b303028f0743
python audits/patch_native_seed.py third_party/subsim
make -C third_party/subsim
g++ -std=c++14 -O3 -I third_party/subsim audits/native_rr_probe.cpp -o audits/native_rr_probe
python audits/native_rr_distribution.py
```

## Why patch the authors' executable?

The pinned `subsim.cpp` calls `dsfmt_gv_init_gen_rand(time(nullptr))`,
so two benchmark repetitions within one second can reuse exactly the same
random stream. This is incompatible with independently seeded replications.

`patch_native_seed.py` verifies the entire source file against `git show
HEAD:subsim.cpp` and applies only two localized changes:

1. If `SUBSIM_BENCHMARK_SEED` is supplied, use its unsigned 32-bit value
   to initialize the **original dSFMT** random-number generator, otherwise
   preserve the upstream wall-clock behavior.
2. Use `std::chrono::steady_clock` to measure the authors' `TAlg`
   constructor, after `GraphBase::LoadGraph` and before the existing
   `Alg::subsimOnly` timer. This constructor creates two hypergraphs,
   initializes per-vertex bookkeeping, and scans the arc list.

The patch does **not** change RR sampling, selection, validation, or any
algorithmic stopping rule. The wrapper checks that the working-tree changes
are exactly this documented patch, checks the source commit, and records
the source and compiled-binary hashes. An unpatched executable is refused
when explicit RNG seeding is requested.

## Comparable timing boundaries

| Operation | Python/Numba IM | Native C++ IM |
|---|---|---|
| Dataset acquisition and graph construction | Excluded | Excluded |
| Loading common graph from disk | Excluded | Excluded |
| Import or process startup | Excluded | Excluded |
| JIT compilation | Warmed beforehand | Precompiled |
| Conversion to native graph format | Not applicable | Excluded |
| Construction of method-specific data structures | Included | Included, measured separately |
| RR-set generation and RR coverage index | Included | Included |
| Greedy selection and adaptive certification | Included | Included |
| Independent 10,000-trial MC evaluation | Excluded | Excluded |

`worker.py` reports `selection_seconds` for native methods as

```text
native_reported_seconds + native_algorithm_initialization_seconds
```

where the first term comes from the original authors' internal timer.
The unmodified internal timer and the full Python wrapper wall time are
also retained. The ordinary/overlap-corrected DMP/IPL implementations both
include their own score-management work.

### Remaining limitations, to disclose in the paper

- C++ stores each probability as **float32** whereas Python/Numba uses
  float64. The exact-distribution audit uses C++-rounded probabilities.
- The native source patch improves reproducibility but means the executable
  is *the pinned authors' algorithm with a disclosed benchmarking patch*,
  not a byte-for-byte identical upstream binary.
- Time and RSS depend on the runner, CPU, compilation flags and operating
  system. The benchmark records environment metadata and process-tree peak
  RSS; close timing differences on short jobs still require care.
- Six-sigma statistical validation on a small graph is not a proof that
  every edge-case of upstream RR sampling is correct. Zero-probability
  edges in particular are not part of the current heterogeneous/WC
  publication graph generator's support and merit a separate guard if
  introduced in future experiments.
