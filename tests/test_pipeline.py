"""Standalone mathematical correctness and pipeline invariants, <=80 nodes.

Independent exact IC enumeration (not a call to our MC evaluator) verifies
both directions, trial indexing, and paired variance accumulation. See
https://dl.acm.org/doi/10.1145/990308.990377 (Kempe, Kleinberg, Tardos).
"""
import json,sys,math
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from base_datasets import graph_from_edges,read_edges_chunked
from base_engine import prepare_graph
from graph_prep import prepare,load_prepared,canonical_case
from mc_batches import _evaluate,run_batch,aggregate
from fast_selections import weighted_degree_discount,fast_coverage_greedy
from optimized_dmp import gradient as dmp_gradient
from ipl_im import ipl_core
from ale_im import ale_im


def small():
    edge=np.array([(0,1),(0,2),(1,3),(2,3),(3,1),(3,4)],np.int32)
    p=np.array([.2,.6,.9,.15,.4,.3],np.float64)
    return prepare_graph(graph_from_edges(5,edge[:,0],edge[:,1],p))


def exact(g,seeds):
    m=len(g.src);answer=0.
    for mask in range(1<<m):
        probability=1.;live={}
        for e in range(m):
            u=int(g.src[e]);v=int(g.dst[e]);p=float(g.prob[e])
            if mask>>e&1:
                probability*=p
                live.setdefault(u,[]).append(v)
            else:probability*=1.-p
        reach=set(seeds);todo=list(seeds)
        while todo:
            for v in live.get(todo.pop(),[]):
                if v not in reach:
                    reach.add(v);todo.append(v)
        answer+=probability*len(reach)
    return answer


def test_exact_mc_and_common_random_numbers():
    g=small()
    sets=np.array([[0,3],[2,4],[0,3]],np.int32)
    s,x=_evaluate(g.n,g.out_ptr,g.dst,g.prob,sets,0,12000,314159)
    mean=s/12000.
    assert np.allclose(mean,[exact(g,row) for row in sets],atol=.06)
    assert mean[0]==mean[2]
    assert x[0,0]==x[0,2]
    s1,x1=_evaluate(g.n,g.out_ptr,g.dst,g.prob,sets,0,5000,314159)
    s2,x2=_evaluate(g.n,g.out_ptr,g.dst,g.prob,sets,5000,7000,314159)
    assert np.array_equal(s,s1+s2)
    assert np.array_equal(x,x1+x2)


def test_dmp_and_ipl_finite_gradients():
    g=small()
    x=np.array([.11,.12,.13,.09,.08])
    h=1e-6
    for T in (1,2):
        grad,sp=dmp_gradient(g,x,T,"optimized")
        for v in range(g.n):
            lo=x.copy();hi=x.copy();lo[v]-=h;hi[v]+=h
            fl=dmp_gradient(g,lo,T,"optimized")[1]
            fh=dmp_gradient(g,hi,T,"optimized")[1]
            assert abs(grad[v]-(fh-fl)/(2*h))<2e-5
    for T in (1,3):
        grad,sp=ipl_core(g.n,g.src,g.dst,g.prob,g.rev,x,T)
        for v in range(g.n):
            lo=x.copy();hi=x.copy();lo[v]-=h;hi[v]+=h
            fl=ipl_core(g.n,g.src,g.dst,g.prob,g.rev,lo,T)[1]
            fh=ipl_core(g.n,g.src,g.dst,g.prob,g.rev,hi,T)[1]
            assert abs(grad[v]-(fh-fl)/(2*h))<2e-5


def test_heuristics_are_valid_k_subsets():
    g=small()
    for K in (1,2,4):
        scores=np.bincount(g.src,weights=g.prob,minlength=g.n)
        order=np.argsort(-scores,kind="stable")[:K].tolist()
        selected,_=ale_im(g,K,1)
        assert order==selected
        for f in (weighted_degree_discount,fast_coverage_greedy):
            seeds,metadata=f(g,K)
            assert len(seeds)==len(set(seeds))==K


def test_dense_snap_indexing(tmp_path):
    path=tmp_path/"toy.txt"
    path.write_text("# source target\n101 500\n500 101\n500 500\n900 101\n900 101\n")
    n,s,d,original=read_edges_chunked(path,bidirectional=False,chunk_lines=2)
    assert n==3
    assert original.tolist()==[101,500,900]
    assert set(zip(s.tolist(),d.tolist()))=={(0,1),(1,0),(2,0)}
    n2,s2,d2,labels=read_edges_chunked(path,bidirectional=True,chunk_lines=2)
    assert n2==3
    assert set(zip(s2.tolist(),d2.tolist()))=={(0,1),(1,0),(2,0),(0,2)}


def test_immutable_graph_and_batch_aggregate(tmp_path):
    case=dict(kind="synthetic",name="ER",n=60,rep=0,
              model="heterogeneous",**{"lambda":1.2},degree=5)
    gid=canonical_case(case)
    root=tmp_path
    meta=prepare(case,root/"graphs"/gid,20261026,root)
    assert meta["n"]==60 and meta["m"]==60*5
    g=load_prepared(root/"graphs"/gid/"graph.npz")
    assert g.n==60 and len(g.src)==300
    assert (g.src!=g.dst).all()
    assert (np.diff(g.src.astype(np.int64)*g.n+g.dst)>0).all()
    new=prepare(case,root/"graphs"/gid,20261026,root)
    assert meta==new
    K=3
    for method,rep,seeds in [
       ("a",0,[0,1,2]),("b",0,[3,4,5]),("c",0,[0,1,2])]:
        p=root/"selections"/gid/"K_3"/method/("rep_"+str(rep)+".json")
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(method=method,K=K,status="complete",
                                    seed_set=seeds)))
    one=run_batch(root,gid,K,0,50,123)
    two=run_batch(root,gid,K,1,50,123)
    agg=aggregate(root,gid,K,minimum_trials=100)
    assert agg["trials"]==100
    assert agg["complete_protocol"]
    assert agg["influence"][0]==agg["influence"][2]
    assert agg["paired_standard_error"][0][2]==0.
    # Trial overlap must fail, rather than covertly increase sample size.
    source=root/"evaluation"/gid/"K_3"/"batch_0000.json"
    duplicate=root/"evaluation"/gid/"K_3"/"batch_0002.json"
    duplicate.write_text(source.read_text())
    with pytest.raises(ValueError,match="Overlapping"):
        aggregate(root,gid,K,minimum_trials=100)


def test_ir_ie_forecast_is_explicitly_not_a_timeout(tmp_path):
    from benchmark import irie_feasibility_forecast
    pilot=tmp_path/"selections"/"mygraph"/"K_20"/"IRIE_MIOA"
    pilot.mkdir(parents=True)
    (pilot/"rep_0.progress.json").write_text(
         json.dumps(dict(K_requested=20,K_completed=20,
                         selection_seconds=240.,seeds=list(range(20)))))
    f=irie_feasibility_forecast(tmp_path,"mygraph",500,0,500.,3.)
    assert f is not None
    assert f["status"]=="predicted_infeasible"
    assert f["predicted_seconds"]==6000.
    assert "NOT OBSERVED" in f["note"]
    assert irie_feasibility_forecast(tmp_path,"mygraph",25,0,500.,3.) is None


def test_one_round_greedy_matches_independent_objective():
    """At EACH step, recompute all one-round IC marginal gains from scratch.

    This intentionally does not call the optimized gain-maintenance routine.
    It catches stale segment-tree values, missed overlap updates, and wrong
    tie-breaking. One-round influence is exact for a single IC propagation
    step, not the full multi-step IC objective.
    """
    g=small()

    def one_round_objective(seeds):
        selected=set(seeds)
        total=float(len(selected))
        for v in range(g.n):
            if v in selected:
                continue
            survival=1.0
            for e in range(len(g.src)):
                if int(g.dst[e])==v and int(g.src[e]) in selected:
                    survival *= (1.0-float(g.prob[e]))
            total += 1.0-survival
        return total

    for K in (1,2,3,4,5):
        actual,_=fast_coverage_greedy(g,K)
        prefix=[]
        for step in range(K):
            base=one_round_objective(prefix)
            gains=np.full(g.n,-np.inf)
            for candidate in range(g.n):
                if candidate not in prefix:
                    gains[candidate]=one_round_objective(prefix+[candidate])-base
            expected=int(np.argmax(gains))  # match smallest-ID tie rule
            assert actual[step]==expected, (
                f'K={K} step={step}: optimized selected {actual[step]}, '
                f'objective maximizer is {expected}, gains={gains}'
            )
            prefix.append(expected)


@pytest.mark.parametrize('kernel_name,T', [('DMP',1),('DMP',2),
                                          ('IPL',1),('IPL',3)])
def test_sequential_gradient_selection_matches_direct_argmax(kernel_name,T):
    """One-at-a-time DMP/IPL greedy must select current gradient maximizer.

    These procedures greedily rank SURROGATE DERIVATIVES, not necessarily
    exact finite differences of their surrogate objectives. Accordingly this
    checks the actual selection rule, not an unjustified discrete optimum.
    """
    from fast_selections import fast_batched
    from optimization_methods import choose_kernel
    g=small()
    kernel=(choose_kernel(g,'optimized') if kernel_name=='DMP' else ipl_core)
    selected,_,meta=fast_batched(g,4,T,kernel,scheme='fixed',batch=1)
    x=np.zeros(g.n,np.float64)
    for step,u in enumerate(selected):
        if kernel_name=='DMP':
            grad,_=dmp_gradient(g,x,T,'optimized')
        else:
            grad,_=ipl_core(g.n,g.src,g.dst,g.prob,g.rev,x,T)
        grad=np.asarray(grad,dtype=np.float64).copy()
        grad[x>0]=-np.inf
        expected=int(np.argmax(grad))
        assert u==expected, (
            f'{kernel_name} T={T} step={step}: selected {u}; '
            f'direct gradient argmax {expected}'
        )
        x[u]=1.0
    assert meta['gradient_calls']==len(selected)


def _one_round_spread_reference(g, seeds):
    """Direct one-round noisy-OR objective; no score-update implementation."""
    S=set(int(v) for v in seeds)
    result=float(len(S))
    for v in range(g.n):
        if v in S:
            continue
        survival=1.
        for e in range(len(g.src)):
            if int(g.dst[e])==v and int(g.src[e]) in S:
                survival*=1.-float(g.prob[e])
        result+=1.-survival
    return result


def _batch_reference(g,K,T,kernel,corrected,cap):
    """Slow independent reference for the same doubling schedule and tie rule.

    Rather than using update_onehop or segment trees, evaluate the one-step
    marginal directly for every candidate at every selection step.
    """
    from optimization_methods import _gradient
    selected=[]
    x=np.zeros(g.n,np.float64)
    batch=2
    lengths=[]
    while len(selected)<K:
        grad,_=_gradient(g,x,T,kernel)
        start=list(selected)
        initial_base=_one_round_spread_reference(g,start)
        initial=np.array([
            _one_round_spread_reference(g,start+[v])-initial_base
            for v in range(g.n)
        ])
        goal=min(cap,batch,K-len(selected))
        for _ in range(goal):
            base=_one_round_spread_reference(g,selected)
            candidate_scores=np.full(g.n,-np.inf)
            for v in range(g.n):
                if v in selected:
                    continue
                if corrected:
                    current=_one_round_spread_reference(g,selected+[v])-base
                    ratio=max(0.,min(1.,current/max(initial[v],1e-12)))
                    candidate_scores[v]=grad[v]*ratio
                else:
                    candidate_scores[v]=grad[v]
            winner=int(np.argmax(candidate_scores))
            selected.append(winner)
            x[winner]=1.
        lengths.append(goal)
        batch=min(cap,batch*2)
    return selected,lengths


@pytest.mark.parametrize('kernel_name,T', [('DMP',1),('DMP',2),
                                          ('IPL',1),('IPL',3)])
@pytest.mark.parametrize('corrected',[False,True])
def test_batched_selection_matches_independent_reference(kernel_name,T,corrected):
    from fast_selections import fast_batched
    from optimization_methods import choose_kernel
    g=small()
    kernel=choose_kernel(g,'optimized') if kernel_name=='DMP' else ipl_core
    K=4
    actual,_,meta=fast_batched(g,K,T,kernel,scheme='double',cap=3,
                               corrected=corrected)
    expected,lengths=_batch_reference(g,K,T,kernel,corrected,cap=3)
    assert actual==expected, (kernel_name,T,corrected,actual,expected)
    assert meta['batches']==lengths
    assert meta['corrected'] is corrected
    assert meta['correction']==('onehop_ratio' if corrected else 'none')


@pytest.mark.parametrize('kernel_name,T',[('DMP',2),('IPL',3)])
def test_batch_one_correction_identity(kernel_name,T):
    from fast_selections import fast_batched
    from optimization_methods import choose_kernel
    g=small()
    kernel=choose_kernel(g,'optimized') if kernel_name=='DMP' else ipl_core
    sequences=[]
    for corrected in (True,False):
        selected,_,meta=fast_batched(g,4,T,kernel,scheme='fixed',
                                     batch=1,corrected=corrected)
        assert meta['gradient_calls']==4
        sequences.append(selected)
    assert sequences[0]==sequences[1]


def test_corrected_imm_uses_independent_final_rr_collection(monkeypatch):
    """Both RR streams exist; final greedy uses only final-stage samples."""
    import scale_rr
    g=small()
    original_store=scale_rr.ProfiledRRStore
    stores=[]
    class TrackedStore(original_store):
        def __init__(self,g,seed):
            super().__init__(g,seed)
            stores.append(self)
    monkeypatch.setattr(scale_rr,'ProfiledRRStore',TrackedStore)
    seeds,meta=scale_rr.adaptive_rr(
        g,2,.9,1.,12345,50000,500000,10.,0,
        independent_final=True)
    assert meta['status']=='complete',meta
    assert len(stores)==2
    assert stores[0] is not stores[1]
    assert stores[0].rng_seed!=stores[1].rng_seed
    assert meta['final_rr_sets']==stores[1].count
    assert meta['exploration']['rr_sets']==stores[0].count
    assert meta['total_rr_sets_generated']==stores[0].count+stores[1].count
    assert meta['used_exploration_fallback'] is False
    from fast_selections import rr_coverage_fast
    reference,_=rr_coverage_fast(g.n,stores[1],2)
    assert seeds==reference


def test_probability_assignment_survives_sorting_and_csr():
    """After canonicalization, each edge must retain its original probability."""
    # Intentionally shuffled directed arcs and asymmetric weights.
    edges=[(3,1,.17),(0,3,.67),(2,0,.9),(0,1,.31),(1,0,.43)]
    g=prepare_graph(graph_from_edges(4,
        np.array([a for a,_,_ in edges],np.int32),
        np.array([b for _,b,_ in edges],np.int32),
        np.array([p for _,_,p in edges],np.float64)))
    expected={(a,b):p for a,b,p in edges}
    assert len(g.src)==len(expected)
    for a,b,p in zip(g.src,g.dst,g.prob):
        assert float(p)==expected[(int(a),int(b))]
    # Reverse CSR probabilities must correspond to incoming endpoints.
    for v in range(g.n):
        for e in range(g.in_ptr[v],g.in_ptr[v+1]):
            u=int(g.in_src[e])
            assert float(g.in_prob[e])==expected[(u,v)]


def test_probability_models_and_paired_topologies(tmp_path):
    """Changing probability strength must not regenerate the graph topology."""
    from wc_probability_models import assign_probabilities
    n=4
    src=np.array([0,1,2,0],np.int32)
    dst=np.array([1,2,3,3],np.int32)
    indeg=np.bincount(dst,minlength=n)
    latent={'source':np.array([.2,1.8,.2,1.8]),
            'edge':np.array([1.,1.,1.,1.])}
    p=assign_probabilities('exp_source_mixture',1.2,src,dst,indeg,latent)
    expected=-np.expm1(-1.2*latent['source'][src]/indeg[dst])
    np.testing.assert_allclose(p,expected,rtol=0.,atol=0.)

    common=dict(kind='synthetic',name='ER',n=60,rep=7,degree=5)
    variations=[
        dict(common,model='wc'),
        dict(common,model='heterogeneous',**{'lambda':.6}),
        dict(common,model='heterogeneous',**{'lambda':2.}),
    ]
    graphs=[]
    for case in variations:
        gid=canonical_case(case)
        prepare(case,tmp_path/gid,112233,tmp_path)
        graphs.append(load_prepared(tmp_path/gid/'graph.npz'))
    for g in graphs[1:]:
        np.testing.assert_array_equal(graphs[0].src,g.src)
        np.testing.assert_array_equal(graphs[0].dst,g.dst)
    assert not np.array_equal(graphs[1].prob,graphs[2].prob)


def test_rr_maximum_coverage_matches_independent_reference():
    """Exercise the Numba RR coverage priority tree, including tie resolution."""
    from array import array
    from fast_selections import rr_coverage_fast
    import base_engine
    rng=np.random.default_rng(123)
    n=70
    sets=[sorted(set(map(int,rng.choice(n,size=int(rng.integers(1,12)),
                                        replace=False))))
          for _ in range(100)]
    class Store:
        def __init__(self,sets):
            self.count=len(sets)
            self.flat=array('i',[v for row in sets for v in row])
            self.ptr=array('Q',[0])
            for row in sets:self.ptr.append(self.ptr[-1]+len(row))
    store=Store(sets)
    selected,cover=rr_coverage_fast(n,store,70,threshold=0)
    chosen=set()
    covered=set()
    ref=[]
    counts=[]
    for _ in range(70):
        gains=[sum(1 for i,S in enumerate(sets) if i not in covered and v in S)
               if v not in chosen else -1 for v in range(n)]
        winner=int(np.argmax(gains))
        ref.append(winner)
        chosen.add(winner)
        covered.update(i for i,S in enumerate(sets) if winner in S)
        counts.append(len(covered))
    assert selected==ref
    assert cover==counts


def test_corrected_imm_cap_is_not_certified():
    import scale_rr
    g=small()
    seeds,meta=scale_rr.adaptive_rr(
        g,2,.5,1.,777,1,100,2.,0,independent_final=True)
    assert meta['status']!='complete'
    assert not meta['used_exploration_fallback'] or meta['final_rr_sets']==0
    assert meta['total_rr_sets_generated']<=1
    assert len(seeds)==2 and len(set(seeds))==2


def test_summary_paired_method_comparison_exact_duplicate(tmp_path):
    """Identical selected sets must have zero paired MC uncertainty."""
    from summarize import paired_method_comparisons
    case=dict(kind='synthetic',name='ER',n=60,rep=0,model='wc',degree=5)
    gid=canonical_case(case)
    root=tmp_path
    prepare(case,root/'graphs'/gid,1234,root)
    root.joinpath('manifest.json').write_text(json.dumps({
        'graphs':[{'graph_id':gid,'case':case,'budgets':[2]}],
        'methods':['a','b'],
        'runtime':{'deterministic_repetitions':1}
    }))
    for method in ('a','b'):
        path=root/'selections'/gid/'K_2'/method/'rep_0.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(method=method,K=2,status='complete',
                                        seed_set=[0,1])))
    run_batch(root,gid,2,0,100,2345)
    aggregate(root,gid,2,minimum_trials=100)
    rows=paired_method_comparisons(root)
    assert len(rows)==1
    assert rows[0]['influence_difference_a_minus_b']==0.
    assert rows[0]['paired_mc_standard_error']==0.


def test_worker_dispatch_uses_compiled_irie_and_corrected_imm(monkeypatch,tmp_path):
    """The publication worker, not merely the algorithms, must use our fixes."""
    import worker
    from types import SimpleNamespace
    g=small()
    calls=[]
    opts=SimpleNamespace(progress=str(tmp_path/'irie.progress.json'),
        max_rr_sets=10000,max_rr_members=100000,rr_timeout=5.,
        rss_bytes=0,native_binary=str(tmp_path/'native-bin'),
        native_timeout=5.)
    def irie_spy(graph,K,checkpoint_path=None,mioa_backend='python'):
        assert graph is g
        calls.append(('irie',mioa_backend))
        return list(range(K)),dict(status='complete',seconds_internal=.125,
                                  checkpoint_io_seconds=0.)
    def imm_spy(graph,K,epsilon,ell,seed,*args,independent_final=False):
        assert graph is g
        calls.append(('imm',independent_final))
        return list(range(K)),dict(status='complete')
    monkeypatch.setattr(worker,'irie',irie_spy)
    monkeypatch.setattr(worker,'adaptive_rr',imm_spy)
    worker.run_method(g,'IRIE_MIOA',2,123,'unused',opts)
    worker.run_method(g,'IMM_e0.2',2,123,'unused',opts)
    assert calls==[('irie','numba'),('imm',True)]


def test_native_worker_uses_author_internal_timer(monkeypatch,tmp_path):
    """C++ graph-load and subprocess-launch wall time must not be the metric."""
    import worker
    from types import SimpleNamespace
    g=small()
    binary=tmp_path/'binary'
    binary.write_bytes(b'fixed native test binary')
    opts=SimpleNamespace(native_binary=str(binary),native_timeout=5.)
    def fake_native(*args,**kwargs):
        return [0,1],dict(status='complete',native_reported_seconds=.25,
                          native_algorithm_initialization_seconds=.05,
                          native_subprocess_seconds=1.5)
    monkeypatch.setattr(worker,'run_native',fake_native)
    row=worker.run_method(g,'OPIMC_vanilla_e0.2',2,4,'unused',opts)
    assert row['selection_seconds']==.30
    assert row['metadata']['selection_timing_source']=='authors_internal_alg_cpp_plus_initialization'
    assert row['metadata']['native_wrapper_wall_seconds']>=0
    assert row['metadata']['native_binary_sha256']


def test_correction_actually_changes_stale_batch_ranking():
    """A shared target makes naive batching pick an overlapping source.

    The first two sources have a strong common outgoing target. With a
    deliberately fixed batch-start gradient [10,9,8,...], ordinary batching
    selects source 1 second, while the one-hop correction reduces its score
    below the independent source 2. This is a regression against accidentally
    making the two named variants aliases of the same implementation.
    """
    from fast_selections import fast_batched
    g=prepare_graph(graph_from_edges(
        6,np.array([0,1,2],np.int32),np.array([4,4,5],np.int32),
        np.array([.9,.9,.3],np.float64)))
    def fixed_gradient(n,src,dst,prob,rev,x,T):
        return np.array([10.,9.,8.,1.,1.,1.]),0.
    plain,_,pmeta=fast_batched(g,2,1,fixed_gradient,
                              scheme='fixed',batch=2,corrected=False)
    corrected,_,cmeta=fast_batched(g,2,1,fixed_gradient,
                                  scheme='fixed',batch=2,corrected=True)
    assert plain==[0,1],plain
    assert corrected==[0,2],corrected
    assert pmeta['gradient_calls']==cmeta['gradient_calls']==1


@pytest.mark.parametrize('family',['ER','BA','WS','SBM'])
def test_synthetic_graph_family_invariants(family,tmp_path):
    """Generated graphs must be simple directed graphs with expected metadata.

    ER is sampled with exactly n*degree distinct arcs. BA and WS begin as
    undirected families and must therefore contain reciprocal directed arcs.
    All graphs are canonicalized and valid before algorithm execution.
    """
    n=80;degree=8
    case=dict(kind='synthetic',name=family,n=n,rep=0,model='wc',degree=degree)
    directory=tmp_path/family
    meta=prepare(case,directory,552211,tmp_path)
    g=load_prepared(directory/'graph.npz')
    assert g.n==n
    assert len(g.src)==len(g.dst)==len(g.prob)
    assert 0<len(g.src)<n*n
    assert np.all((g.src>=0)&(g.src<n))
    assert np.all((g.dst>=0)&(g.dst<n))
    assert np.all(g.src!=g.dst)
    assert np.all(np.diff(g.src.astype(np.int64)*n+g.dst)>0)
    assert np.all((g.prob>=0)&(g.prob<=1))
    assert meta['m']==len(g.src)
    assert 0.<=meta['reciprocal_arc_fraction']<=1.
    if family=='ER':
        assert len(g.src)==n*degree
    if family in ('BA','WS'):
        assert np.all(g.rev>=0)
        assert meta['reciprocal_arc_fraction']==1.


def test_mc_refuses_unattempted_methods_before_freezing(tmp_path):
    """An incomplete selection grid is not a valid final evaluation cohort."""
    from mc_batches import verify_selection_attempts
    gid='toy'
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps({
        'graphs':[{'graph_id':gid,'budgets':[2]}],
        'methods':['a','b'],
        'runtime':{'deterministic_repetitions':2}
    }))
    a=tmp_path/'selections'/gid/'K_2'/'a'
    b=tmp_path/'selections'/gid/'K_2'/'b'
    a.mkdir(parents=True);b.mkdir(parents=True)
    for rep in (0,1):
        (a/f'rep_{rep}.json').write_text(json.dumps({'status':'complete'}))
    (b/'rep_0.process.json').write_text(json.dumps({'stop_reason':'timeout'}))
    with pytest.raises(RuntimeError,match='grid incomplete'):
        verify_selection_attempts(tmp_path,gid,2)
    (b/'rep_1.process.json').write_text(json.dumps({
        'stop_reason':'predicted_infeasible'
    }))
    verify_selection_attempts(tmp_path,gid,2)


@pytest.mark.parametrize('method,T', [('DMP_T2_sequential',2),
                                      ('IPL_T3_sequential',3)])
def test_sequential_worker_skips_unused_overlap_updates(method,T):
    """Batch-one sequential greedy must not pay for an unused correction."""
    import worker
    from types import SimpleNamespace
    from fast_selections import fast_batched
    from optimization_methods import choose_kernel
    g=small()
    opts=SimpleNamespace()
    row=worker.run_method(g,method,4,123,'unused',opts)
    kernel=choose_kernel(g,'optimized') if method.startswith('DMP') else ipl_core
    direct,_,_=fast_batched(g,4,T,kernel,scheme='fixed',batch=1,
                            corrected=False)
    assert row['seed_set']==direct
    assert row['metadata']['corrected'] is False
    assert row['metadata']['gradient_calls']==4


def test_irie_worker_timer_excludes_checkpoint_overhead(monkeypatch,tmp_path):
    """The benchmark's primary IRIE time excludes fault-tolerance disk I/O."""
    import worker
    from types import SimpleNamespace
    g=small()
    opts=SimpleNamespace(progress=str(tmp_path/'progress.json'))
    def fake_irie(graph,K,checkpoint_path,mioa_backend):
        assert mioa_backend=='numba'
        return list(range(K)),dict(status='complete',seconds_internal=.125,
                                   checkpoint_io_seconds=.5)
    monkeypatch.setattr(worker,'irie',fake_irie)
    row=worker.run_method(g,'IRIE_MIOA',2,4,'unused',opts)
    assert row['selection_seconds']==.125
    assert row['metadata']['selection_timing_source']==(
        'irie_internal_excluding_checkpoint_io')
    assert 'selection_wrapper_seconds' in row['metadata']


def test_irie_checkpoint_reports_algorithm_time_separately(tmp_path):
    from irie_mioa import irie
    g=small()
    path=tmp_path/'progress.json'
    seeds,meta=irie(g,3,checkpoint_path=path,mioa_backend='numba')
    progress=json.loads(path.read_text())
    assert progress['K_completed']==3
    assert progress['seeds']==seeds
    assert meta['checkpoint_io_seconds']>=0
    assert meta['seconds_internal']>=0
    assert abs(progress['selection_seconds']-meta['seconds_internal'])<.02


def test_short_worker_timeouts_remain_positive_for_native_and_imm():
    """15-second pilots must not pass -15 seconds to RR native/IMM methods."""
    from benchmark import _child_time_budget
    assert 0.0 < _child_time_budget(15) < 15
    assert 0.0 < _child_time_budget(90) < 90
    assert _child_time_budget(1800) == 1770
    import pytest
    with pytest.raises(ValueError):
        _child_time_budget(0)
    with pytest.raises(ValueError):
        _child_time_budget(float("nan"))


def test_mc_unique_sets_exactly_restore_original_cross_products():
    """Optimization cannot change the trial-level paired estimators.

    Test duplicate seeds with DIFFERENT orderings as well as distinct sets.
    Compare the optimized unique-set evaluation, expanded back to all
    method labels, against the original direct evaluation on all labels.
    The comparison is exact (same CRN trials, integer cascade counts).
    """
    from mc_batches import unique_seed_sets
    g=small()
    original=[
        {"seeds":[0,3], "label":"a/rep_0"},
        {"seeds":[2,4], "label":"b/rep_0"},
        {"seeds":[3,0], "label":"c/rep_0"},
        {"seeds":[4,2], "label":"d/rep_0"},
        {"seeds":[1,4], "label":"e/rep_0"},
    ]
    unique,index=unique_seed_sets(original)
    assert unique.tolist()==[[0,3],[2,4],[1,4]]
    assert index.tolist()==[0,1,0,1,2]
    original_sets=np.asarray([r["seeds"] for r in original],np.int32)
    for first,trials in [(0,250),(250,120),(470,60)]:
        direct_sum,direct_cross=_evaluate(
            g.n,g.out_ptr,g.dst,g.prob,original_sets,first,trials,251)
        unique_sum,unique_cross=_evaluate(
            g.n,g.out_ptr,g.dst,g.prob,unique,first,trials,251)
        assert np.array_equal(unique_sum[index],direct_sum)
        assert np.array_equal(
            np.triu((unique_cross+np.triu(unique_cross,1).T)[np.ix_(index,index)]),
            direct_cross)


def test_mc_batch_dedup_metadata_and_resumption(tmp_path):
    """Batch has original labels and paired covariance, but fewer cascades."""
    from mc_batches import selection_records,unique_seed_sets
    from graph_prep import canonical_case
    case=dict(kind="synthetic",name="ER",n=40,rep=0,
              model="heterogeneous",**{"lambda":1.2},degree=4)
    gid=canonical_case(case)
    prepare(case,tmp_path/"graphs"/gid,20261026,tmp_path)
    for method,rep,seeds in [
        ("alpha",0,[3,9]),("alpha",1,[9,3]),
        ("beta",0,[1,3]),("beta",1,[3,1]),("gamma",0,[2,5])]:
        p=tmp_path/"selections"/gid/"K_2"/method/f"rep_{rep}.json"
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(method=method,K=2,status="complete",
                                    seed_set=seeds)))
    first=run_batch(tmp_path,gid,2,0,100,123)
    second=run_batch(tmp_path,gid,2,1,100,123)
    assert first["count"]==5
    assert first["unique_seed_sets"]==3
    assert first["duplicate_seed_sets_eliminated"]==2
    assert first["labels"]==[
        "alpha/rep_0","alpha/rep_1","beta/rep_0","beta/rep_1","gamma/rep_0"]
    assert np.array_equal(np.asarray(first["sum"])[[0,2]],
                          np.asarray(first["sum"])[[1,3]])
    assert first==run_batch(tmp_path,gid,2,0,100,123)
    aggregate_result=aggregate(tmp_path,gid,2,minimum_trials=200)
    assert aggregate_result["trials"]==200
    assert aggregate_result["complete_protocol"]
    assert aggregate_result["influence"][0]==aggregate_result["influence"][1]
    assert aggregate_result["paired_standard_error"][0][1]==0
    assert aggregate_result["paired_standard_error"][2][3]==0
    # A second batch must cover new trial indices, not repeat the first.
    assert second["first_trial"]==100
    with pytest.raises(RuntimeError,match="Different trial range"):
        run_batch(tmp_path,gid,2,0,101,123)


def test_publication_mc_small_batches_cover_exactly_10000_trials():
    """40 x 250 retains publication-level sample size and CRN pairings."""
    settings=json.loads((ROOT/"configs"/"publication.json").read_text())["evaluation"]
    assert settings["batch_size"]*settings["batches"]==10000
    assert settings["min_trials"]==10000
    assert settings["batch_size"]<=250
