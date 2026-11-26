# Standalone paper benchmark vendored code. PROVENANCE: native SUBSIM original qtguo/subsim SIGMOD 2020.
# Source: research branch experiment/deepim-cora-native-audit.
"""Adapter for the authors' original SUBSIM/HIST C++ program.

Source: https://github.com/qtguo/subsim (SIGMOD 2020, GPL-3.0).
The authors' native program implements OPIM-C's sample/validate controller:
 -vanilla=1 -hist=0 -> vanilla RR / OPIM-C-style controller
 -vanilla=0 -hist=0 -> native SUBSIM RR / same controller
 -vanilla=1 -hist=1 -> native HIST / vanilla RR
 -vanilla=0 -hist=1 -> native HIST + SUBSIM.
No reimplementation of their stopping logic is performed here. WARNING:\nThe published HIST+SUBSIM combined early-stop routine assumes constant\nper-vertex incoming edge probabilities and is unsafe for heterogeneous IC;\nwe currently refuse to execute that mode rather than produce invalid data.

The authors' code accepts arbitrary per-edge probabilities under -pdist=weights.
The common benchmark's saved PreparedGraph is exported exactly once, then
formatted by the author's own C++ -func=format command outside the timed IM
selection. The native C++ binary is compiled separately; source is not vendored.

Native output files are parsed, seed cardinality and IDs checked, and the
reported lower-bound ratio is preserved. Incomplete results are NOT treated
as completed OPIM-C/HIST runs.
"""
from pathlib import Path
import hashlib
import math
import os
import re
import subprocess
import time

import numpy as np

NATIVE = {
    'OPIMC_vanilla': (True, False),
    'SUBSIM_native': (False, False),
    'HIST_vanilla': (True, True),
    'HIST_SUBSIM_native': (False, True),
}


def parse_method(method):
    for prefix,(vanilla,hist) in NATIVE.items():
        tag = prefix + '_e'
        if method.startswith(tag):
            eps = float(method[len(tag):])
            if not math.isfinite(eps) or not 0 < eps < 1-1/math.e:
                raise ValueError('Native epsilon must lie in (0,1-1/e)')
            return vanilla,hist,eps
    raise ValueError(f'Unknown native method: {method}')


def _run_command(cmd, *, timeout=300, log=None, env=None):
    r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     text=True,timeout=timeout,check=False,env=env)
    if log is not None:
        Path(log).write_text(r.stdout)
    if r.returncode!=0:
        raise RuntimeError(
            f'Authors native SUBSIM executable failed (exit {r.returncode}): '
            +r.stdout[-3000:]
        )
    return r.stdout


def _binary(binary):
    b=Path(binary).expanduser().resolve()
    if not b.is_file() or not os.access(b,os.X_OK):
        raise FileNotFoundError(
            f'Expected compiled authors SUBSIM binary at {b}. '
            'Clone https://github.com/qtguo/subsim and compile with make.'
        )
    return str(b)


PINNED_SUBSIM_COMMIT = 'acb095f6464c0de28950b3c14a55b303028f0743'


def native_source_commit(binary):
    """Verify the exact upstream revision when the binary resides in a checkout.

    A standalone copied executable has no source checkout to inspect; record
    source revision as unknown rather than falsely asserting the pinned commit.
    The binary SHA256 is recorded separately by worker.py in either case.
    """
    folder=Path(binary).expanduser().resolve().parent
    if not (folder/'.git').exists():
        return None
    result=subprocess.run(['git','-C',str(folder),'rev-parse','HEAD'],
                          text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,check=True)
    commit=result.stdout.strip()
    if commit!=PINNED_SUBSIM_COMMIT:
        raise RuntimeError('Native SUBSIM checkout does not match expected '
                           'source commit: '+commit)
    return commit


def verify_seed_patch(binary):
    """Fail closed if reproducible native sampling is requested without patch.

    The only permitted upstream source modification is the documented
    SUBSIM_BENCHMARK_SEED hook. Git HEAD alone is insufficient because the
    working tree may contain unverified changes.
    """
    import sys
    from audits.patch_native_seed import expected_source
    folder=Path(binary).expanduser().resolve().parent
    if not (folder/'.git').exists():
        raise RuntimeError("Seeded SUBSIM benchmark requires a pinned source checkout")
    _,expected=expected_source(folder)
    actual=(folder/'subsim.cpp').read_text()
    if actual!=expected:
        raise RuntimeError("Native binary checkout is missing the verified RNG seed patch")
    changed=subprocess.check_output(
        ['git','-C',str(folder),'diff','--name-only','HEAD'],text=True).splitlines()
    if changed!=['subsim.cpp']:
        raise RuntimeError("Unexpected native source modifications: "+repr(changed))
    return hashlib.sha256(actual.encode()).hexdigest()


def prepare_native_graph(g,graph_path,binary,timeout=500):
    """Precompute native serialized representation, excluding it from selection.

    Because method workers execute one at a time for a fixed case, the
    existence check does not require an inter-process synchronization lock.
    Native representation is keyed by the immutable per-case saved graph.
    """
    b=_binary(binary)
    case_folder=Path(graph_path).resolve().parent
    # Original C++ Argument parser splits on EVERY '=', not only the first.
    # Benchmark real-network case IDs contain '_real=True', so passing such
    # paths as -dir=... silently truncates them. Use a flat '='-free native
    # cache rooted ABOVE the 'cases/<case_id>' directory.
    if case_folder.parent.name == 'cases':
        root=case_folder.parent.parent
    else:
        root=case_folder
    # Include the ACTUAL edge list and propagation probabilities in the
    # cache key. A force-rebuilt graph at the same path cannot silently reuse
    # an old native graph with stale weights.
    h=hashlib.sha256()
    h.update(np.asarray([g.n],np.int64).tobytes())
    for values in (g.src,g.dst,g.prob):
        h.update(np.ascontiguousarray(values).view(np.uint8))
    digest=hashlib.sha256(str(case_folder).encode()).hexdigest()[:12]
    folder=root/'native_subsim_inputs'/(digest+'_'+h.hexdigest()[:20])
    if '=' in str(folder):
        raise ValueError('Original SUBSIM executable cannot parse paths containing =')
    folder.mkdir(parents=True,exist_ok=True)
    name='benchmark_graph'
    source=folder/name
    encoded=folder/(name+'.vec.rvs.graph')
    distfile=folder/(name+'.probdist')
    if encoded.exists() and distfile.exists():
        return folder,name,0.0
    start=time.perf_counter()
    if not (np.all(np.isfinite(g.prob)) and
            np.all((g.prob>=0)&(g.prob<=1))):
        raise ValueError('Invalid IC edge probabilities')
    # C++ represents edge probabilities with float, while our graph carries
    # float64. This source-of-discrepancy is declared in metadata.
    with source.open('w') as f:
        f.write(f'{g.n} {len(g.src)}\n')
        for u,v,p in zip(g.src,g.dst,g.prob):
            f.write(f'{int(u)} {int(v)} {float(p):.17g}\n')
    _run_command([b,'-func=format','-gname='+name,
                  '-dir='+str(folder),'-pdist=weights'],
                 timeout=timeout,log=folder/'format.log')
    if not encoded.exists() or not distfile.exists():
        raise RuntimeError('Native formatting did not produce serialized graph; '
                           + (folder/'format.log').read_text()[-2000:])
    return folder,name,time.perf_counter()-start


def run_native(g,graph_path,method,K,eps_override=None,
               binary='third_party/subsim/subsim',timeout=1200,seed=None):
    vanilla,hist,epsilon=parse_method(method)
    if hist and not vanilla:
        raise NotImplementedError(
            'Upstream BuildOneRRsetEarlyStopBySubsim assumes the first incoming '
            'arc probability applies to every incoming arc (and accesses '
            'adjacency[0] before the emptiness test). It is not correct or '
            'memory-safe for the heterogeneous graphs in this study. '
            'Use HIST_vanilla or SUBSIM_native without HIST until patched.'
        )
    if eps_override is not None:
        epsilon=eps_override
    if not 1 <= K <= g.n:
        raise ValueError('Invalid K')
    folder,name,prep=prepare_native_graph(g,graph_path,binary,timeout=min(timeout,500))
    b=_binary(binary)
    checked_source_commit=native_source_commit(b)
    patch_sha=verify_seed_patch(b) if seed is not None else None
    native_seed=int(seed)%(2**32) if seed is not None else None
    # Distinct random repetitions must have distinct output directories,
    # rather than overwriting or accidentally reading previous native runs.
    outdir=folder/'native_outputs'/method/(
        'seed_'+str(native_seed) if native_seed is not None else 'unseeded')
    outdir.mkdir(parents=True,exist_ok=True)
    # Output seed file: seed_<graphname>_subsim_k<K>_weights
    filetag=f'{name}_subsim_k{K}_weights'
    seedfile=outdir/'seed'/('seed_'+filetag)
    reportfile=outdir/filetag
    # The upstream program can exit successfully even if its adaptive loop
    # never reaches certification. Never accept stale files as a new run.
    for stale in (seedfile,reportfile):
        if stale.exists():
            stale.unlink()
    cmd=[b,'-func=im','-gname='+name,'-dir='+str(folder),
         '-outpath='+str(outdir),'-seedsize='+str(K),
         '-eps='+format(epsilon,'.17g'),
         '-delta='+format(1/g.n,'.17g'),
         '-vanilla='+str(int(vanilla)),'-hist='+str(int(hist))]
    begin=time.perf_counter()
    native_env=({**os.environ,'SUBSIM_BENCHMARK_SEED':str(native_seed)}
                if native_seed is not None else None)
    output=_run_command(cmd,timeout=timeout,log=outdir/'native.log',
                        env=native_env)
    elapsed=time.perf_counter()-begin
    # The authors' timer starts inside Alg::subsimOnly, AFTER construction of
    # its two hypergraphs and degree-index arrays. The minimal audit patch
    # reports that setup separately, so selection includes method-specific
    # initialization without counting C++ graph parsing or process startup.
    init_match=re.search(
        r'Benchmark algorithm initialization \(sec\):\s*([0-9.eE+-]+)',output)
    if seed is not None and init_match is None:
        raise RuntimeError("Patched native executable did not report Alg initialization")
    init_seconds=float(init_match.group(1)) if init_match else 0.
    if not np.isfinite(init_seconds) or init_seconds<0:
        raise ValueError("Invalid native Alg initialization timer")
    if not seedfile.is_file() or not reportfile.is_file():
        raise RuntimeError('Native executable produced no seed/report files')
    seeds=[int(t) for t in seedfile.read_text().split()]
    report=reportfile.read_text()
    fields={}
    for key,value in re.findall(r'^([^:\n]+):\s*([^\n]+)',report,re.MULTILINE):
        fields[key.strip()]=value.strip()
    claimed_k=int(fields.get('#Seeds','0'))
    if claimed_k!=K or len(seeds)!=K or len(set(seeds))!=K or not all(0<=v<g.n for v in seeds):
        raise RuntimeError(
            f'Native run incomplete: K={K}, reported={claimed_k}, '
            f'actual={len(seeds)}, log_tail={output[-1200:]}'
        )
    approx=float(fields.get('Approx.','nan'))
    if not np.isfinite(approx) or approx<=0:
        raise RuntimeError('Native controller did not certify an approximation')
    metadata={
        'status':'complete',
        'algorithm':method,
        'source':'qtguo/subsim (SIGMOD 2020, GPL-3.0)',
        'native_source_commit':checked_source_commit,
        'native_source_commit_verified':checked_source_commit is not None,
        'native_seed_patch_sha256':patch_sha,
        'native_rng_seed':native_seed,
        'native_rng_reproducible':native_seed is not None,
        'native_expected_source_commit':PINNED_SUBSIM_COMMIT,
        'native_controller':'OPIM-C authors derived adaptive certification',
        'native_rr_sampler':'vanilla' if vanilla else 'authors_SUBSIM',
        'native_hist':hist,
        'epsilon':epsilon,
        'delta':1/g.n,
        'native_reported_approx':approx,
        'native_reported_seconds':float(fields.get('Time (sec)','nan')),
        'native_algorithm_initialization_seconds':init_seconds,
        'native_selection_with_initialization_seconds':
            float(fields.get('Time (sec)','nan'))+init_seconds,
        'native_reported_influence':float(fields.get('Influence','nan')),
        'native_reported_rr_sets':int(fields.get('#RR sets','0')),
        'native_subprocess_seconds':elapsed,
        'native_graph_preparation_seconds_in_run':prep,
        'native_graph_preprocessing_excluded_from_selection':True,
        'native_edge_prob_dtype':'float32 (authors C++ input)',
        'native_seed_file':str(seedfile),
        'native_source_is_external':True,
        'seed_sequence_randomness':('explicit SUBSIM_BENCHMARK_SEED using original dSFMT'
                                   if native_seed is not None else
                                   'original C++ wall-clock time seed'),
    }
    return seeds,metadata
