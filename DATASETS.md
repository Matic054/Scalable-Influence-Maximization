# Real-network data and preprocessing

Source: Stanford Network Analysis Project (SNAP),
https://snap.stanford.edu/data/index.html (Leskovec and Krevl, 2014).

The program does NOT download third-party dataset files at benchmark time:
place the original files under `data/`. Record their SHA256 hashes from
the automatically produced `graphs/<id>/metadata.json`. No published
result should rely on a mutable URL without a saved source hash.

| Benchmark key | Filename (in data/) | Directed input? | Transformation |
|---|---|---|---|
| WikiVote | `wiki-Vote.txt.gz` | Yes | Preserve orientation |
| Enron | `email-Enron.txt.gz` | Treated as undirected in existing IC benchmark | Reciprocal arcs |
| Epinions | `soc-Epinions1.txt.gz` | Yes | Preserve orientation |
| Slashdot | `soc-Slashdot0902.txt.gz` | Yes | Preserve orientation |
| CondMat | `ca-CondMat.txt.gz` | Undirected | Reciprocal arcs |
| citHepTh | `cit-HepTh.txt.gz` | Yes | Preserve orientation |
| YouTube | `com-youtube.ungraph.txt.gz` | Undirected | Reciprocal arcs |
| WikiTalk | `wiki-Talk.txt.gz` | Yes | Preserve orientation |
| Pokec | `soc-pokec-relationships.txt.gz` | Yes | Preserve orientation |

Source file URLs for large graphs:
- YouTube: https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz
- WikiTalk: https://snap.stanford.edu/data/wiki-Talk.txt.gz
- Pokec: https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz
- Epinions: https://snap.stanford.edu/data/soc-Epinions1.txt.gz

## Dense indexing and sorted edges

SNAP vertices are often numbered sparsely, e.g. [17, 121, 305].
Numerical algorithms use arrays indexed `0,...,n-1`, so the loader uses

```python
labels, inverse = np.unique(raw_edges, return_inverse=True)
edges = inverse.reshape(-1, 2)
```

`np.unique` sorts the original integer labels; `return_inverse`
provides the corresponding **rank in that sorted list** for every endpoint.
This is equivalent to constructing a sorted label index via `argsort` and
mapping each original ID to its position, but is safer for repeated labels.
Keep `original_node_labels.npy` for reverse translation.

After mapping IDs, remove loops/duplicates. For undirected input,
canonicalize each unordered pair, deduplicate, then expand to two directed
arcs. The canonical outgoing arc list uses
`np.lexsort((dst, src))`, i.e. primary source, secondary destination;
the incoming CSR uses `np.argsort(dst,kind='stable')` so edge probability
ordering follows the corresponding incoming arc array.

## Probability models

Primary: source-heterogeneous, independently sampled source activity,
`a_u in {0.2,1.8}` with equal probability, assigned **once per vertex**:

```
p(u,v) = 1 - exp(-lambda * a[u] / indegree[v])
lambda = 1.2
```

Control: classical weighted cascade `p(u,v)=1/indegree[v]`.

The topology RNG key and source-activity RNG key exclude diffusion lambda,
so changing lambda does not change the graph or vertex activities.

## Synthetic generator references

- Erdős and Rényi (1959): directed fixed-`m` random graph (ER), mean degree 8.
- Barabási and Albert (1999): undirected preferential attachment, expanded to
  reciprocal arcs.
- Watts and Strogatz (1998): ring lattice degree 8 and rewiring 0.15, expanded
  to reciprocal arcs.
- Holland, Laskey, Leinhardt (1983): blockmodel (SBM), four blocks and
  expected within/between connection probability ratio 10:1.

Generators are array-based; the exact process is defined in
`scaling_graphs.py`, including how duplicates/loops are discarded.
