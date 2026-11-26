# Algorithms, exact settings, and citations

All implementations are in this directory and use the same PreparedGraph
directed CSR arrays. `p_uv` is stored in source-sorted `g.prob[e]` and the
corresponding destination-sorted incoming `g.in_prob`.

| Method | Authoritative implementation in this package | Source/methodology |
|---|---|---|
| DMP_T2_propc8_ordinary / DMP_T5_propc8_ordinary | `base_engine.py`, `optimized_dmp.py`, `fast_selections.py` | Cavity dynamic message passing for IC; Lokhov and Saad, **Phys. Rev. E** (2019), and graph-specific benchmark recurrence documented in source |
| IPL_T3_propc8_ordinary | `ipl_im.py` and `fast_selections.py` | Paper-specific clipped modified-ALE survival recurrence and reverse gradient; **not** a named published IRIE/RR method |
| ALE_T3 / ALE_T1 | `ale_im.py` | Paper-specific finite-horizon linear walk-sum surrogate; exact top-K surrogate solution |
| One-hop greedy | `fast_selections.py` | Exact one-step noisy-OR coverage surrogate, with incremental updates |
| Weighted degree | `worker.py` | `sum_v p_uv`, identical ranking to `ALE_T1` |
| Discounted weighted degree | `fast_selections.py` | `product_{u in S ->v}(1-p_uv) * (1+sum_{v->w}p_vw)`. Our heterogeneous-probability approximation, **not** original DegreeDiscountIC |
| IMM_e0.1 | `scale_rr.py`, `base_engine.py` | Tang, Shi, Xiao. **Influence Maximization in Near-Linear Time: A Martingale Approach**, SIGMOD (2015). Numba reimplementation; sample/member caps remove theoretical guarantee. |
| SKIM_l64_k64 | `skim_numba.py` | Cohen, Delling, Pajor, Werneck. **Sketch-based Influence Maximization and Computation: Scaling up with Guarantees**, CIKM (2014), https://arxiv.org/abs/1408.6282. Numba translation of original implementation. |
| IRIE_MIOA | `irie_mioa.py` | Jung, Heo, Chen. **IRIE: Scalable and Robust Influence Maximization in Social Networks**, ICDM (2012), https://arxiv.org/abs/1111.4795. `alpha=.7`, threshold `1/320`, iteration limits 20/5. |
| OPIMC_vanilla_e0.1 | `native_opim.py` plus pinned qtguo/subsim with audited RNG/timing patch | OPIM-C-style native vanilla-RR sampler/controller from Guo et al., **SUBSIM: A Unified Framework for Fast Sampling and Influence Maximization**, SIGMOD (2020). **Not** an independently sourced OPIM-C binary. |
| SUBSIM_native_e0.1 | `native_opim.py` plus same patched binary | Native SUBSIM-RR sampling with same controller, original C++ pinned at `acb095f6464c0de28950b3c14a55b303028f0743`. |
| Random | `worker.py` | Uniform K-subset without replacement, seeded NumPy PCG64. |

Core IC/influence-maximization model: Kempe, Kleinberg, Tardos,
**Maximizing the Spread of Influence through a Social Network**, KDD 2003.

The DMP implementation does `T` cavity iterations followed by one terminal
activation probability evaluation. It does not optimize the exact IC function.
The IPL update sums incoming activity then clips to [0,1], and multiplies
survival factors over T steps; this is distinct from noisy-OR DMP.

When `propc8` is selected, double batch target after each gradient pass:
2, 4, 8, ... up to `max(2,ceil(K/8))`; `_propc8_ordinary` leaves scores unchanged within a batch and is the main published method; `_propc8` (without `_ordinary`) uses incremental one-hop overlap correction. `_sequential` recomputes scores after every seed. DMP/IPL comparisons must share the same batching procedure.

The original authors' SKIM C++ is attributed in
`THIRD_PARTY_SKIM_LICENSE.txt`. The native SUBSIM program is obtained
separately under its own GPL-3.0 license.

**Native weighted-edge audit:** both original C++ RR sampling paths now pass
a direct 90,000-sample-per-method conditional-membership test against exact
IC enumeration on a heterogeneous seven-vertex graph. Two identical seeded
native runs also produce identical seeds, RR counts and certificates.
The audit is statistical on a small graph, not a theorem for all graphs.
The authors' C++ source is patched at build time only for reproducible dSFMT
seeding and timing its method-specific hypergraph constructor; see
[audits/README.md](audits/README.md).
