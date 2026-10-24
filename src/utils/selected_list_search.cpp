#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options {
    fs::path index, queries;
    size_t count = 100, nprobe = 8, k = 10;
};

size_t positive(const std::string& s) {
    size_t used = 0;
    const auto v = std::stoull(s, &used);
    if (used != s.size() || v == 0) throw std::runtime_error("Expected positive integer: " + s);
    return static_cast<size_t>(v);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error("Missing argument value");
        const std::string key = argv[i], val = argv[i + 1];
        if (key == "--index") o.index = val;
        else if (key == "--queries") o.queries = val;
        else if (key == "--count") o.count = positive(val);
        else if (key == "--nprobe") o.nprobe = positive(val);
        else if (key == "--k") o.k = positive(val);
        else throw std::runtime_error("Unknown argument: " + key);
    }
    if (o.index.empty() || o.queries.empty())
        throw std::runtime_error("Usage: selected_list_search --index PATH --queries PATH [--count 100] [--nprobe 8] [--k 10]");
    return o;
}

std::vector<float> read_fvecs(const fs::path& path, size_t d, size_t max_rows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    const auto bytes = fs::file_size(path);
    const auto stride = sizeof(int32_t) + d * sizeof(float);
    if (bytes == 0 || bytes % stride) throw std::runtime_error("Invalid fvecs length");
    const size_t n = std::min(max_rows, static_cast<size_t>(bytes / stride));
    std::vector<float> result(n * d);
    for (size_t i = 0; i < n; ++i) {
        int32_t actual = 0;
        in.read(reinterpret_cast<char*>(&actual), sizeof(actual));
        if (!in || actual != static_cast<int32_t>(d)) throw std::runtime_error("Invalid query dimension");
        in.read(reinterpret_cast<char*>(result.data() + i * d), static_cast<std::streamsize>(d * sizeof(float)));
        if (!in) throw std::runtime_error("Truncated query file");
    }
    return result;
}

struct SearchResults {
    std::vector<float> distances;
    std::vector<faiss::idx_t> ids;
};

// Router output uses global IVF-list numbers and their aligned coarse distances.
struct RoutedLists {
    std::vector<float> coarse_distances;
    std::vector<faiss::idx_t> list_ids;
};

RoutedLists route(const faiss::IndexIVFPQ& index, const float* queries, size_t nq, size_t nprobe) {
    RoutedLists out;
    out.coarse_distances.resize(nq * nprobe);
    out.list_ids.resize(nq * nprobe);
    index.quantizer->search(static_cast<faiss::idx_t>(nq), queries,
                            static_cast<faiss::idx_t>(nprobe),
                            out.coarse_distances.data(), out.list_ids.data());
    return out;
}

// Faiss search_preassigned consumes exactly the caller-provided IVF lists.
// Internally, Faiss uses its own inverted-list scanner and stored PQ codes.
// This is a safe first adapter and a reference for the explicit scanner in T06/T07.
SearchResults selected_list_search(const faiss::IndexIVFPQ& index, const float* queries,
                                   size_t nq, size_t k, const RoutedLists& routed) {
    SearchResults out;
    out.distances.resize(nq * k);
    out.ids.resize(nq * k);
    index.search_preassigned(static_cast<faiss::idx_t>(nq), queries,
                             static_cast<faiss::idx_t>(k),
                             routed.list_ids.data(), routed.coarse_distances.data(),
                             out.distances.data(), out.ids.data(), false);
    return out;
}

bool equivalent(const SearchResults& a, const SearchResults& b, size_t nq, size_t k) {
    for (size_t q = 0; q < nq; ++q) {
        std::vector<std::pair<faiss::idx_t, float>> left, right;
        for (size_t j = 0; j < k; ++j) {
            const auto at = q * k + j;
            if (a.ids[at] >= 0) left.emplace_back(a.ids[at], a.distances[at]);
            if (b.ids[at] >= 0) right.emplace_back(b.ids[at], b.distances[at]);
        }
        auto sort_by_id = [](auto& x, auto& y) { return x.first < y.first; };
        std::sort(left.begin(), left.end(), sort_by_id);
        std::sort(right.begin(), right.end(), sort_by_id);
        if (left.size() != right.size()) return false;
        for (size_t j = 0; j < left.size(); ++j) {
            if (left[j].first != right[j].first) return false;
            const float x = left[j].second, y = right[j].second;
            if (!std::isfinite(x) || !std::isfinite(y) ||
                std::abs(x - y) > 1e-5f * std::max({1.0f, std::abs(x), std::abs(y)})) return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    try {
        const auto opt = parse(argc, argv);
        std::unique_ptr<faiss::Index> loaded(faiss::read_index(opt.index.string().c_str()));
        auto* index = dynamic_cast<faiss::IndexIVFPQ*>(loaded.get());
        if (!index || !index->is_trained || index->metric_type != faiss::METRIC_L2)
            throw std::runtime_error("Expected trained squared-L2 IndexIVFPQ");
        if (opt.nprobe > index->nlist) throw std::runtime_error("nprobe exceeds nlist");
        index->nprobe = opt.nprobe;
        const size_t d = static_cast<size_t>(index->d);
        auto queries = read_fvecs(opt.queries, d, opt.count);
        const size_t nq = queries.size() / d;
        const auto routed = route(*index, queries.data(), nq, opt.nprobe);
        const auto selected = selected_list_search(*index, queries.data(), nq, opt.k, routed);
        SearchResults native;
        native.ids.resize(nq * opt.k);
        native.distances.resize(nq * opt.k);
        index->search(static_cast<faiss::idx_t>(nq), queries.data(),
                      static_cast<faiss::idx_t>(opt.k), native.distances.data(), native.ids.data());
        if (!equivalent(selected, native, nq, opt.k))
            throw std::runtime_error("Selected-list results differ from native Faiss");
        std::cout << "PASS: " << nq << " queries, nprobe=" << opt.nprobe
                  << ", k=" << opt.k << ", dimension=" << d << "\n";
        for (size_t j = 0; j < std::min(opt.k, size_t{10}); ++j)
            std::cout << "  rank " << j + 1 << ": id=" << selected.ids[j]
                      << " squared_L2=" << selected.distances[j] << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
