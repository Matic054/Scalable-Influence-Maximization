#!/usr/bin/env python3
"""Fresh-process JIT timing-boundary smoke.

For representative selection methods, warm up on the five-node micrograph,
then run the actual worker dispatch on a differently-sized graph. No Numba
dispatcher may acquire any additional compiled signature during the timed
selection. This guards against accidentally charging first-use compilation to
one algorithm while excluding it for another.

Python imports, graph generation and all warmup calls are deliberately outside
run_method()'s selection_seconds clock. Native C++ methods are audited
separately against their own instrumented internal timing.
"""
from __future__ import annotations
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from numba.core.registry import CPUDispatcher

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from base_datasets import graph_from_edges
from base_engine import prepare_graph
import worker


HERE=Path(__file__).resolve().parents[1]


def signature_snapshot():
    """Collect signatures of all Numba globals from our own source files."""
    out={}
    for module_name,module in list(sys.modules.items()):
        file=getattr(module,'__file__',None)
        if not file:
            continue
        try:
            Path(file).resolve().relative_to(HERE)
        except ValueError:
            continue
        for attr,value in vars(module).items():
            if isinstance(value,CPUDispatcher):
                out[(module_name,attr)]=tuple(map(str,value.signatures))
    return out


def main():
    # The large toy has heterogeneous probabilities, a reciprocal cycle and
    # a p=1 edge. The p=1 branch exercises DMP's zero-aware gradient kernel.
    n=8
    src=np.array([0,1,2,3,4,5,6,7,0,2,3,5],np.int32)
    dst=np.array([1,2,3,4,5,6,7,0,4,6,0,2],np.int32)
    p=np.array([.12,.24,.51,.9,.18,.02,.42,.31,1.,.11,.72,.08])
    g=prepare_graph(graph_from_edges(n,src,dst,p))
    opts=SimpleNamespace(progress=None,max_rr_sets=6000,
        max_rr_members=100000,rr_timeout=15.,rss_bytes=0,
        native_binary='unused',native_timeout=15.)
    methods=(
        'DMP_T2_sequential','DMP_T2_propc8','DMP_T2_propc8_ordinary',
        'IPL_T3_sequential','IPL_T3_propc8','IPL_T3_propc8_ordinary',
        'ALE_T3','weighted_degree_discount','one_round_coverage',
        'IRIE_MIOA','SKIM_l4_k4','IMM_e0.2',
    )
    for method in methods:
        worker.warmup(g,method,3,123,'unused',opts)
        before=signature_snapshot()
        row=worker.run_method(g,method,3,123,'unused',opts)
        after=signature_snapshot()
        novel={key:signatures for key,signatures in after.items()
               if signatures!=before.get(key,())}
        if novel:
            raise AssertionError(
                f'{method} acquired NEW JIT signatures inside selection: {novel}')
        assert len(row['seed_set'])==3
        assert row['selection_seconds']>=0
        expected_timer=('irie_internal_excluding_checkpoint_io' if method=='IRIE_MIOA'
                        else 'python_perf_counter_after_warmup')
        assert row['metadata']['selection_timing_source']==expected_timer
        print('JIT_WARMUP_BOUNDARY_PASS',method,
              f"selection_seconds={row['selection_seconds']:.6f}",flush=True)


if __name__=='__main__':
    main()
