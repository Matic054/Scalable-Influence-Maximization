// Standalone RR-distribution audit harness for the pinned authors' SUBSIM source.
//
// Compiles against qtguo/subsim at acb095f6464c0de28950b3c14a55b303028f0743.
// No upstream code is modified. Uses its own HyperGraph::BuildRRsets entry
// point, so both "vanilla" and "skewed" dispatch paths are exercised.
// Usage: native_rr_probe <serialized_graph_stem> <vanilla_0_or_1> <samples> <seed>
#include "stdafx.h"
#include "SFMT/dSFMT/dSFMT.c"
#include <cstdlib>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: native_rr_probe graph_stem vanilla samples seed\n";
        return 2;
    }
    const int vanilla = std::atoi(argv[2]);
    const size_t samples = static_cast<size_t>(std::strtoull(argv[3], nullptr, 10));
    const uint32_t seed = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
    if ((vanilla != 0 && vanilla != 1) || samples == 0) return 2;
    Graph graph;
    GraphBase::LoadGraph(graph, argv[1]);
    if (graph.empty()) throw std::runtime_error("Empty native graph");
    dsfmt_gv_init_gen_rand(seed);
    HyperGraph hyper(graph);
    hyper.set_prob_dist(WEIGHTS);
    hyper.set_vanilla_sample(vanilla == 1);
    hyper.BuildRRsets(samples);
    const size_t n = graph.size();
    std::vector<uint64_t> conditional(n*n, 0);
    std::vector<uint64_t> roots(n, 0);
    if (n>12) throw std::runtime_error("Audit histogram supports n<=12");
    const size_t states=(size_t(1)<<n);
    std::vector<uint64_t> histogram(n*states, 0);
    for (const auto& rr : hyper._RRsets) {
        if (rr.empty()) throw std::runtime_error("An RR sample is empty");
        uint32_t root = rr[0]; // the native BuildOneRRset appends the root first
        if (root >= n) throw std::runtime_error("Invalid sampled root");
        roots[root]++;
        size_t mask=0;
        for (uint32_t u : rr) {
            if (u >= n) throw std::runtime_error("Invalid RR vertex");
            mask |= (size_t(1)<<u);
            conditional[static_cast<size_t>(root)*n + u]++;
        }
        histogram[static_cast<size_t>(root)*states+mask]++;
    }
    std::cout << n << " " << samples << "\n";
    for (size_t r=0; r<n; r++) {
        std::cout << roots[r];
        for (size_t u=0; u<n; u++)
            std::cout << " " << conditional[r*n+u];
        std::cout << "\n";
    }
    // Entire RR-set distribution (root, subset), not merely marginals.
    // Sparse records avoid printing most of the n*2^n empty cells.
    for (size_t r=0; r<n; r++)
        for (size_t mask=0; mask<states; mask++)
            if (histogram[r*states+mask])
                std::cout << "H " << r << " " << mask << " "
                          << histogram[r*states+mask] << "\n";
    return 0;
}
