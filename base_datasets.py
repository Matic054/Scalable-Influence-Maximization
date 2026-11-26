# Standalone paper benchmark vendored module.
# PROVENANCE: SNAP loader and directed/reciprocal conversion. Public SNAP datasets by Leskovec and Krevl, 2014.
# Exact inherited source: research branch experiment/deepim-cora-native-audit.
# Any changes relative to upstream are documented in CHANGELOG.md.
"""GraphIC.ICGraph-compatible dataset adapter.

Matches the directed/bidirectional choices in the user's utilities.load_dataset,
and produces exactly GraphIC's canonical edge arrays. Requires user's GraphIC.py
on PYTHONPATH or in --ic-repo; also supports a minimal standalone graph class.
"""
from dataclasses import dataclass
from pathlib import Path
import gzip
import sys
import numpy as np

DATASETS={
    'NetHEPT':('NetHEHT.txt',True,True),
    'WikiVote':('wiki-Vote.txt.gz',False,False),
    'Enron':('email-Enron.txt.gz',True,False),
    'Epinions':('soc-Epinions1.txt.gz',False,False),
    'Slashdot':('soc-Slashdot0902.txt.gz',False,False),
    'CondMat':('ca-CondMat.txt.gz',True,False),
    'citHepTh':('cit-HepTh.txt.gz',False,False),
    'WikiTalk':('wiki-Talk.txt.gz',False,False),
    'YouTube':('com-youtube.ungraph.txt.gz',True,False),
    'Pokec':('soc-pokec-relationships.txt.gz',False,False),
}

@dataclass
class MinimalICGraph:
    n:int
    src:np.ndarray
    dst:np.ndarray
    prob:np.ndarray
    out_indptr:np.ndarray
    def ensure_reverse(self):
        key=self.src.astype(np.int64)*self.n+self.dst.astype(np.int64)
        reverse_key=self.dst.astype(np.int64)*self.n+self.src.astype(np.int64)
        pos=np.searchsorted(key,reverse_key)
        ok=pos<len(key)
        rev=np.full(len(key),-1,dtype=np.int64)
        rev[ok]=np.where(key[pos[ok]]==reverse_key[ok],pos[ok],-1)
        return rev
    @property
    def m(self):return len(self.src)


def graph_from_edges(n,src,dst,prob,ic_repo=None,labels=None):
    """Convert arbitrary labeled edges into the package's canonical sparse representation.

    For a standalone paper artifact we *never* dynamically import GraphIC.
    graph_prep handles sparse original labels using numpy.unique(...,
    return_inverse=True) before passing these arrays. Here lexsort sorts
    edges by (source,destination). Source CSR is created by prefix sums.
    """
    if ic_repo is not None:
        raise ValueError("Standalone paper benchmark forbids external GraphIC checkouts")
    order=np.lexsort((dst,src))
    s=np.asarray(src,dtype=np.int32)[order]
    d=np.asarray(dst,dtype=np.int32)[order]
    p=np.asarray(prob,dtype=np.float64)[order]
    degree=np.bincount(s,minlength=n)
    out=np.zeros(n+1,np.int64)
    out[1:]=np.cumsum(degree)
    return MinimalICGraph(n,s,d,p,out)



def read_edges_chunked(path,bidirectional=False,plain_header=False,
                       keep_original_ids=False,chunk_lines=100000):
    """Memory-aware SNAP loader: arrays rather than millions of Python tuples.

    Exactly two integer columns per non-comment line are required. Drops loops
    and duplicates, compresses labels just like read_edges, and for undirected
    sources creates two directed arcs per undirected edge.
    """
    import itertools
    path=Path(path)
    opener=gzip.open if str(path).endswith('.gz') else open
    chunks=[];first=True
    with opener(path,'rt') as stream:
        while True:
            batch=list(itertools.islice(stream,chunk_lines))
            if not batch:break
            clean=[]
            for line in batch:
                line=line.strip()
                if not line or line.startswith('#'):continue
                if first and plain_header:
                    first=False
                    continue
                first=False
                clean.append(line)
            if not clean:continue
            # NumPy parses integer arrays in C. Avoid per-edge Python tuples.
            values=np.fromstring('\n'.join(clean),sep=' ',dtype=np.int64)
            if len(values)!=2*len(clean):
                raise ValueError('Expected two integer columns in '+str(path))
            arr=values.reshape((-1,2))
            arr=arr[arr[:,0]!=arr[:,1]]
            if len(arr):chunks.append(arr)
    if not chunks:raise ValueError('No edges found in '+str(path))
    raw=np.concatenate(chunks,axis=0)
    del chunks
    if keep_original_ids:
        n=int(raw.max())+1
        labels=np.arange(n,dtype=np.int64)
        edges=raw.astype(np.int32)
    else:
        labels,inverse=np.unique(raw,return_inverse=True)
        n=len(labels)
        if n>=2**31:raise ValueError('More nodes than int32 IDs support')
        edges=inverse.reshape((-1,2)).astype(np.int32)
    del raw
    if bidirectional:
        edges=np.column_stack((np.minimum(edges[:,0],edges[:,1]),
                               np.maximum(edges[:,0],edges[:,1])))
    edges=np.unique(edges,axis=0)
    if bidirectional:
        edges=np.concatenate((edges,edges[:,::-1]),axis=0)
    return n,edges[:,0].copy(),edges[:,1].copy(),labels


def read_edges(path,bidirectional=False,plain_header=False,keep_original_ids=False):
    """Equivalent parsing and directedness to utilities.load_dataset.
    Node labels are remapped densely, self-loops and duplicate pairs removed.
    """
    path=Path(path)
    op=gzip.open if str(path).endswith('.gz') else open
    rows=[]; first=True
    with op(path,'rt') as f:
        for line in f:
            st=line.strip()
            if not st or st.startswith('#'):continue
            parts=st.split()
            if len(parts)<2:continue
            if first and plain_header:
                first=False; continue
            first=False
            try:u,v=int(parts[0]),int(parts[1])
            except ValueError:continue
            if u!=v:rows.append((u,v))
    if not rows:raise ValueError(f'No edges found in {path}')
    raw=np.asarray(rows,dtype=np.int64)
    if keep_original_ids:
        n=int(raw.max())+1
        labels=np.arange(n,dtype=np.int64)
        edges=raw.astype(np.int32)
    else:
        labels, remapped=np.unique(raw,return_inverse=True)
        edges=remapped.reshape((-1,2)).astype(np.int32)
    if bidirectional:
        edges=np.column_stack((np.minimum(edges[:,0],edges[:,1]),np.maximum(edges[:,0],edges[:,1])))
        edges=np.unique(edges,axis=0)
        edges=np.concatenate((edges,edges[:,::-1]),axis=0)
    edges=np.unique(edges,axis=0)
    return len(labels),edges[:,0],edges[:,1],labels


def synthetic_graph(name,n,seed,mean_degree=8):
    """Compatibility function; delegate to the package's array generators.

    Avoid external NetworkX: Python-object graphs have prohibitive overhead
    at millions of nodes and would violate standalone dependencies.
    """
    from scaling_graphs import synthetic_scaling_graph
    g=synthetic_scaling_graph(name,n,seed,mean_degree,"WC")
    return g.n,g.src,g.dst


def add_probabilities(n,src,dst,prob_name):
    if prob_name=='WC':
        indeg=np.bincount(dst,minlength=n)
        return 1.0/indeg[dst]  # indegree of destination (consistent with edge_probabilities.py)
    if prob_name.startswith('C'):
        p=float(prob_name[1:]);assert 0<=p<=1
        return np.full(len(src),p,dtype=np.float64)
    raise ValueError(f'Unknown probability model {prob_name}')

def load_instance(family,dataset,n,seed,prob_name,data_dir='data',ic_repo=None,mean_degree=8):
    if family=='synthetic':
        n,s,d=synthetic_graph(dataset,n,seed,mean_degree)
        labels=None
    else:
        filename,bidir,header=DATASETS[dataset]
        file=Path(data_dir)/filename
        if not file.exists():raise FileNotFoundError(str(file))
        reader=read_edges_chunked if dataset in ('WikiTalk','YouTube','Pokec') else read_edges
        n,s,d,labels=reader(file,bidir,header,keep_original_ids=(dataset=='NetHEPT'))
    p=add_probabilities(n,s,d,prob_name)
    return graph_from_edges(n,s,d,p,ic_repo,labels=labels)


def characteristics(graph):
    n=graph.n;m=graph.m
    indegree=np.bincount(graph.dst,minlength=n)
    outdegree=np.bincount(graph.src,minlength=n)
    return dict(n=n,m=m,mean_degree=m/n,max_indegree=int(indegree.max()),
                max_outdegree=int(outdegree.max()),std_outdegree=float(outdegree.std()),
                zero_indegree=int(np.count_nonzero(indegree==0)),
                zero_outdegree=int(np.count_nonzero(outdegree==0)),
                p_mean=float(np.mean(graph.prob)),p_median=float(np.median(graph.prob)),
                p_min=float(np.min(graph.prob)),p_max=float(np.max(graph.prob)),
                expected_live_edges=float(graph.prob.sum()))
