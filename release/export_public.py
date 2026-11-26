#!/usr/bin/env python3
"""Copy only the release allowlist to a NEW standalone repository directory.
No private Git history, original data, or historical Actions queues are copied.
"""
from pathlib import Path
import argparse
import shutil
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
CORE=("ale_im.py","base_datasets.py","base_engine.py","benchmark.py","common.py",
      "fast_selections.py","graph_prep.py","ipl_im.py","irie_mioa.py","mc_batches.py",
      "native_opim.py","optimization_methods.py","optimized_dmp.py","scale_rr.py",
      "scaling_graphs.py","skim_numba.py","summarize.py","wc_probability_models.py",
      "wc_rr_variants.py","worker.py","requirements.txt","README.md","DATASETS.md",
      "METHODS.md","CHANGELOG.md","REPRODUCIBILITY.md","THIRD_PARTY_SKIM_LICENSE.txt")
CONFIGS=("publication.json","publication_v1.json","publication_timing.json","dmp_horizons.json","smoke.json","batching_confirmation.json","accuracy_tradeoff.json")
AUDITS=("README.md","patch_native_seed.py","native_rr_distribution.py","native_rr_probe.cpp",
        "timing_warmup_probe.py","fetch_snap_case.py","run_mc_slice.py","run_v1_queue_case.py",
        "run_v1_selection_case.py")
TESTS=("test_pipeline.py","test_mc_capped_policy.py","test_mc_slicing.py","test_summary_regression.py","test_release_grid.py")
RELEASE=("__init__.py","prepare_results.py","export_public.py","reproduce_paper.py","manuscript_tables.py",
         "plot_publication_lightweights_2026_11_23.py",
         "plot_publication_accurate_methods_with_capped_imm_clean.py")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("--out must not exist")
    if args.out.resolve().is_relative_to(ROOT.resolve()):
        p.error("export outside the source benchmark directory")
    paths=[Path(x) for x in CORE]
    for folder,names in (("configs",CONFIGS),("audits",AUDITS),("tests",TESTS),("release",RELEASE)):
        paths.extend(Path(folder)/name for name in names)
    missing=[str(x) for x in paths if not (ROOT/x).is_file()]
    if missing:
        raise RuntimeError(f"missing release files: {missing}")
    args.out.mkdir(parents=True)
    hashes={}
    for relative in paths:
        target=args.out/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,target)
        hashes[str(relative)]=hashlib.sha256(target.read_bytes()).hexdigest()
    # A fresh repository must not accidentally track raw networks or caches.
    ignore="__pycache__/\n.pytest_cache/\n.venv/\n*.pyc\n*.nbc\n*.nbi\n/data/\n/third_party/\n/smoke_output/\n/native_rr_audit_tmp/\n/audits/native_rr_probe\n/new_run/\n"
    (args.out/".gitignore").write_text(ignore)
    hashes[".gitignore"]=hashlib.sha256(ignore.encode()).hexdigest()
    (args.out/"export_manifest.json").write_text(json.dumps(hashes,indent=2)+"\n")
    print(f"Exported {len(paths)} allowlisted files to {args.out}. Results, licensing review, and CI remain separate release steps.")
if __name__=="__main__":
    main()
