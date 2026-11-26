# Publication results

The complete archived results are intended to be stored here as `dmp_im_v1_complete_results.zip`. Until that archive is uploaded, the archived-results workflow is not available from a clean clone.

Once present, extract it and regenerate the manuscript analysis from the repository root:

```bash
sha256sum -c results/SHA256SUMS --ignore-missing
python -m zipfile -e results/dmp_im_v1_complete_results.zip release_results
python release/reproduce_paper.py --data release_results --out reproduced_paper
```

The archive includes 14,991 original per-repetition slots (14,907 with influence evaluations), 3,419 local timing summaries, paired Monte Carlo comparisons, 255 real-network DMP horizon records, provenance and the batching ablation. Capped IMM results remain explicitly labeled. The timing rerun and original quality measurements are separate executions.

The numerical tables have been independently checked against the manuscript. Fresh benchmark timings are hardware-dependent. Original selected seed sets and exact prepared graph arrays are not contained in this summary archive; fresh experiments require the original network inputs and the frozen configuration.

The checksum is for the complete, sanitized publication archive, including horizon data. Run the commands above from the repository root.
