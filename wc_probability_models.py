# Standalone paper benchmark vendored module.
# PROVENANCE: Weighted cascade (Kempe, Kleinberg and Tardos, KDD 2003); source-heterogeneous exponential IC probabilities are paper-specific.
# Exact inherited source: research branch experiment/deepim-cora-native-audit.
# Any changes relative to upstream are documented in CHANGELOG.md.
"""Paired lambda sweeps on fixed graph topology, with source-correlated weights.

Uses the graph's canonical directed edge order.  Each latent random draw is
assigned once per realization and reused at every lambda.
"""
import numpy as np
from common import stable_seed

STRENGTH_MODELS = ('scaled_wc', 'exp_wc', 'exp_edge_mixture', 'exp_source_mixture')


def make_latents(n, src, seed, low=0.2, high=1.8, high_fraction=0.5):
    if not (0 < low < high and 0 < high_fraction < 1):
        raise ValueError('Require 0 < low < high and 0 < high_fraction < 1')
    rng_edges = np.random.default_rng(stable_seed(seed, 'edge_classes'))
    rng_nodes = np.random.default_rng(stable_seed(seed, 'source_classes'))
    edge = np.where(rng_edges.random(len(src)) < high_fraction, high, low)
    source = np.where(rng_nodes.random(n) < high_fraction, high, low)
    return {'edge': edge, 'source': source}


def assign_probabilities(model, lam, src, dst, indegree, latents):
    if model not in STRENGTH_MODELS:
        raise ValueError(f'Unknown probability model: {model}')
    if not lam > 0 or not np.isfinite(lam):
        raise ValueError('lambda must be finite and strictly positive')
    # Destination of an existing arc always has at least one incoming arc.
    d = indegree[dst].astype(np.float64)
    if np.any(d <= 0):
        raise AssertionError('Zero destination indegree for an existing edge')
    if model == 'scaled_wc':
        p = np.minimum(1., lam / d)
    elif model == 'exp_wc':
        p = -np.expm1(-lam / d)
    elif model == 'exp_edge_mixture':
        p = -np.expm1(-lam * latents['edge'] / d)
    else:
        p = -np.expm1(-lam * latents['source'][src] / d)
    return np.ascontiguousarray(p, dtype=np.float64)


def graph_probability_stats(n, src, dst, p):
    incoming = np.bincount(dst, weights=p, minlength=n)
    outgoing = np.bincount(src, weights=p, minlength=n)
    return {
        'p_mean': float(p.mean()), 'p_median': float(np.median(p)),
        'p_max': float(p.max()), 'p_eq_one': int(np.count_nonzero(p == 1.)),
        'live_edge_expectation': float(p.sum()),
        'incoming_weight_mean': float(incoming.mean()),
        'incoming_weight_max': float(incoming.max()),
        'incoming_weight_p95': float(np.percentile(incoming, 95)),
        'outgoing_weight_max': float(outgoing.max()),
        'outgoing_weight_p95': float(np.percentile(outgoing, 95)),
        'reciprocity_fraction': None,
    }
