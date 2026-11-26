#!/usr/bin/env python3
"""Fetch published SNAP source data for an explicitly selected real case.

Original downloaded archives are hashed in graph_prep metadata. NetHEPT is
excluded: the benchmark's historical NetHEHT.txt input is not the SNAP
archive and needs the research project's original source file supplied
separately. Never substitute an unrelated dataset merely to make a job pass.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

# Executed as python audits/fetch_snap_case.py from the package root.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

SOURCES={
    "WikiVote":("wiki-Vote.txt.gz","https://snap.stanford.edu/data/wiki-Vote.txt.gz"),
    "Enron":("email-Enron.txt.gz","https://snap.stanford.edu/data/email-Enron.txt.gz"),
    "Epinions":("soc-Epinions1.txt.gz","https://snap.stanford.edu/data/soc-Epinions1.txt.gz"),
    "Slashdot":("soc-Slashdot0902.txt.gz","https://snap.stanford.edu/data/soc-Slashdot0902.txt.gz"),
    "CondMat":("ca-CondMat.txt.gz","https://snap.stanford.edu/data/ca-CondMat.txt.gz"),
    "citHepTh":("cit-HepTh.txt.gz","https://snap.stanford.edu/data/cit-HepTh.txt.gz"),
    "YouTube":("com-youtube.ungraph.txt.gz",
               "https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz"),
    "WikiTalk":("wiki-Talk.txt.gz","https://snap.stanford.edu/data/wiki-Talk.txt.gz"),
    "Pokec":("soc-pokec-relationships.txt.gz",
             "https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz"),
}


def get(name,data_dir):
    if name in ("ER","BA","WS","SBM"):
        print("SNAP_DOWNLOAD_SKIPPED",name,"synthetic",flush=True)
        return None
    if name not in SOURCES:
        raise ValueError(
            f"{name}: no verified original SNAP URL; provide NetHEHT.txt "
            "or another original source before publication")
    filename,url=SOURCES[name]
    from base_datasets import DATASETS
    if DATASETS[name][0]!=filename:
        raise AssertionError("SNAP source filename mismatches parser expectations")
    data_dir=Path(data_dir)
    data_dir.mkdir(parents=True,exist_ok=True)
    dest=data_dir/filename
    if dest.exists():
        with gzip.open(dest,"rb") as f:
            if not f.read(1):
                raise RuntimeError("Existing SNAP compressed input is empty")
    else:
        partial=dest.with_suffix(dest.suffix+".partial")
        # Stanford's SNAP host can be intermittently unreachable. Retry
        # only the ORIGINAL authoritative URL with bounded network timeouts.
        # Never replace the dataset with an unverified mirror or a graph
        # generated with different probability assignments.
        for attempt in range(1,4):
            if partial.exists():
                partial.unlink()
            try:
                request=urllib.request.Request(
                    url,headers={"User-Agent":"IM-publication-reproduction/1.0"})
                with urllib.request.urlopen(request,timeout=18) as source, partial.open("wb") as output:
                    while True:
                        block=source.read(2**20)
                        if not block:
                            break
                        output.write(block)
                # Verify the ENTIRE archive before atomic publication.
                with gzip.open(partial,"rb") as data:
                    while data.read(4*2**20):
                        pass
                partial.rename(dest)
                break
            except (urllib.error.URLError,TimeoutError,EOFError,gzip.BadGzipFile) as exc:
                print("SNAP_FETCH_ATTEMPT_FAILED",name,attempt,
                      type(exc).__name__,str(exc),flush=True)
                if attempt==3:
                    raise RuntimeError(
                        f"Cannot download original SNAP archive for {name} "
                        "after three attempts. No substitute was used.") from exc
                time.sleep(2*attempt)
            finally:
                if partial.exists():
                    partial.unlink()
    with dest.open("rb") as data:
        hash_value=hashlib.file_digest(data,"sha256").hexdigest()
    print("SNAP_INPUT_READY",name,dest,"sha256",hash_value,flush=True)
    return dest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--data-dir",default="data")
    args=parser.parse_args()
    get(args.name,args.data_dir)


if __name__=="__main__":
    main()
