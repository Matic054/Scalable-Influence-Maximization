#!/usr/bin/env python3
"""Apply the ONLY allowed local changes to pinned qtguo/subsim.

Upstream seeds the global dSFMT RNG with time(nullptr), so two separately
executed repetitions in the same second reuse the SAME random stream.
We allow an explicit seed via SUBSIM_BENCHMARK_SEED, while retaining the
original behavior when unset. We also separately time the authors' Alg
constructor, which initializes two hypergraphs and scans adjacency lists,
so benchmark selection includes algorithm-specific data-structure setup.
RR sampling, certification and greedy selection remain unchanged.

The transformation is checked against upstream commit content so it fails
closed when the pinned repository changes.
"""
import argparse
from pathlib import Path
import subprocess

COMMIT="acb095f6464c0de28950b3c14a55b303028f0743"
OLD='''    dsfmt_gv_init_gen_rand(static_cast<uint32_t>(time(nullptr)));
'''
NEW='''    // Benchmark-only change: explicit independent, reproducible run seed.
    // Retain the authors' original time-based behavior when unset.
    const char* forced_seed = std::getenv("SUBSIM_BENCHMARK_SEED");
    if (forced_seed && *forced_seed)
    {
        char* end = nullptr;
        const unsigned long value = std::strtoul(forced_seed, &end, 10);
        if (end == forced_seed || *end != '\\0' || value > 0xffffffffUL)
        {
            std::cerr << "Invalid SUBSIM_BENCHMARK_SEED\\n";
            std::exit(2);
        }
        dsfmt_gv_init_gen_rand(static_cast<uint32_t>(value));
    }
    else
    {
        dsfmt_gv_init_gen_rand(static_cast<uint32_t>(time(nullptr)));
    }
'''
OLD_INIT='''    TAlg tAlg(graph, tRes);
'''
NEW_INIT='''    // Benchmark-only diagnostic: Alg allocates two hypergraphs and scans
    // all arcs to initialize its own degree and selection data structures.
    const auto benchmark_init_start = std::chrono::steady_clock::now();
    TAlg tAlg(graph, tRes);
    const auto benchmark_init_end = std::chrono::steady_clock::now();
    std::cout << "Benchmark algorithm initialization (sec): "
              << std::chrono::duration<double>(
                     benchmark_init_end - benchmark_init_start).count()
              << std::endl;
'''


def expected_source(checkout):
    checkout=Path(checkout)
    commit=subprocess.check_output(
        ["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    if commit!=COMMIT:
        raise ValueError(f"Unexpected native upstream revision: {commit}")
    original=subprocess.check_output(
        ["git","-C",str(checkout),"show","HEAD:subsim.cpp"],text=True)
    if original.count(OLD)!=1 or original.count(OLD_INIT)!=1:
        raise ValueError("Pinned source no longer has expected instrumentation hooks")
    patched=original.replace(OLD,NEW).replace(OLD_INIT,NEW_INIT)
    patched=patched.replace('#include "stdafx.h"',
        '#include "stdafx.h"\n#include <chrono>',1)
    return original,patched


def apply(checkout):
    checkout=Path(checkout)
    original,patched=expected_source(checkout)
    source=checkout/"subsim.cpp"
    current=source.read_text()
    if current==patched:
        return "already_patched"
    if current!=original:
        raise ValueError("Refusing unexpected preexisting modifications to subsim.cpp")
    source.write_text(patched)
    return "patched"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkout")
    a=parser.parse_args()
    print("NATIVE_SEED_PATCH",apply(a.checkout))
