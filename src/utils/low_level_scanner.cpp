#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexIVF.h>
#include <faiss/index_io.h>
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
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Id = faiss::idx_t;

struct Options {
    std::string index, queries;
    size_t count = 100, nprobe = 8, k = 10;
};

size_t positive(const std::string& text) {
    size_t used = 0;
    auto value = std::stoull(text, &used);
    if (used != text.size() || value == 0) throw std::runtime_error("Invalid positive integer: " + text);
    return static_cast<size_t>(value);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + std::string(argv[i]));
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--index") o.index = value;
        else if (key == "--queries") o.queries = value;
        else if (key == "--count") o.count = positive(value);
        else if (key == "--nprobe") o.nprobe = positive(value);
        else if (key == "--k") o.k = positive(value);
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (o.index.empty() || o.queries.empty())
        throw std::runtime_error("Usage: low_level_scanner --index FILE --queries FILE [--count 100] [--nprobe 8] [--k 10]");
    return o;
}

std::vector<float> read_fvecs(const std::string& path, size_t dim, size_t limit) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    const auto stride = sizeof(int32_t) + dim * sizeof(float);
    const auto bytes = fs::file_size(path);
    if (bytes == 0 || bytes % stride != 0) throw std::runtime_error("Invalid fvecs file length");
    const size_t n = std::min(limit, static_cast<size_t>(bytes / stride));
    std::vector<float> vectors(n * dim);
    for (size_t i = 0; i < n; ++i) {
        int32_t file_dim = 0;
        in.read(reinterpret_cast<char*>(&file_dim), sizeof(file_dim));
        if (!in || file_dim != static_cast<int32_t>(dim)) throw std::runtime_error("Unexpected fvecs dimension");
        in.read(reinterpret_cast<char*>(vectors.data() + i * dim), static_cast<std::streamsize>(dim * sizeof(float)));
        if (!in) throw std::runtime_error("Truncated fvecs data");
    }
    return vectors;
}

struct Route {
    std::vector<Id> lists;
    std::vector<float> coarse_distances;
};

Route route(const faiss::IndexIVFPQ& index, const float* query, size_t nprobe) {
    Route r;
    r.lists.resize(nprobe);
    r.coarse_distances.resize(nprobe);
    index.quantizer->search(1, query, static_cast<Id>(nprobe), r.coarse_distances.data(), r.lists.data());
    return r;
}

struct Candidate {
    float distance;
    Id id;
};

bool better(const Candidate& a, const Candidate& b) {
    if (a.distance != b.distance) return a.distance < b.distance;
    return a.id < b.id;
}

// One scanner per query. The same function can later be called on a subset of
// lists owned by one worker, without changing PQ codes or global list IDs.
std::vector<Candidate> scan_lists(const faiss::IndexIVFPQ& index, const float* query,
                                  const Route& routed, size_t k) {
    auto scanner = std::unique_ptr<faiss::InvertedListScanner>(index.get_InvertedListScanner(false, nullptr, nullptr));
    scanner->set_query(query);
    std::vector<Candidate> best;
    best.reserve(k + 1);
    for (size_t j = 0; j < routed.lists.size(); ++j) {
        const Id list_id = routed.lists[j];
        if (list_id < 0) continue;
        if (list_id >= index.nlist) throw std::runtime_error("Invalid global IVF list ID");
        scanner->set_list(list_id, routed.coarse_distances[j]);
        const size_t count = index.invlists->list_size(list_id);
        // Scoped access is important for future on-disk or custom inverted lists.
        const uint8_t* codes = index.invlists->get_codes(list_id);
        const Id* ids = index.invlists->get_ids(list_id);
        for (size_t t = 0; t < count; ++t) {
            const float distance = scanner->distance_to_code(codes + t * index.code_size);
            if (!std::isfinite(distance)) continue;
            const Candidate candidate{distance, ids[t]};
            if (best.size() < k) {
                best.push_back(candidate);
                std::push_heap(best.begin(), best.end(), better);
            } else if (better(candidate, best.front())) {
                std::pop_heap(best.begin(), best.end(), better);
                best.back() = candidate;
                std::push_heap(best.begin(), best.end(), better);
            }
        }
        index.invlists->release_ids(list_id, ids);
        index.invlists->release_codes(list_id, codes);
    }
    std::sort(best.begin(), best.end(), better);
    return best;
}

// Distances must match. At the k-boundary, equal-distance candidates may
// legitimately have different IDs due to tie ordering.
void validate(const std::vector<Candidate>& actual, const std::vector<Id>& ids,
              const std::vector<float>& distances, size_t k, size_t query_number) {
    const size_t expected_count = static_cast<size_t>(std::count_if(ids.begin(), ids.end(), [](Id id) { return id >= 0; }));
    if (actual.size() != expected_count) throw std::runtime_error("Candidate count mismatch at query " + std::to_string(query_number));
    constexpr float tolerance = 1e-4f;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float scale = std::max({1.0f, std::abs(actual[i].distance), std::abs(distances[i])});
        if (std::abs(actual[i].distance - distances[i]) > tolerance * scale)
            throw std::runtime_error("Distance mismatch at query " + std::to_string(query_number));
        if (actual[i].id != ids[i]) {
            // Permit ID differences only when the corresponding distance is tied
            // with a neighboring candidate or the k-th cutoff.
            const bool tied_before = i > 0 && std::abs(distances[i] - distances[i - 1]) <= tolerance * scale;
            const bool tied_after = i + 1 < expected_count && std::abs(distances[i] - distances[i + 1]) <= tolerance * scale;
            if (!tied_before && !tied_after)
                throw std::runtime_error("ID mismatch without a distance tie at query " + std::to_string(query_number));
        }
    }
    (void)k;
}

int main(int argc, char** argv) {
    try {
        const Options opt = parse(argc, argv);
        std::unique_ptr<faiss::Index> loaded(faiss::read_index(opt.index.c_str()));
        auto* index = dynamic_cast<faiss::IndexIVFPQ*>(loaded.get());
        if (!index || !index->is_trained || index->metric_type != faiss::METRIC_L2)
            throw std::runtime_error("Expected a trained L2 IndexIVFPQ");
        if (opt.nprobe > static_cast<size_t>(index->nlist)) throw std::runtime_error("nprobe exceeds nlist");
        index->nprobe = opt.nprobe;
        const size_t dim = static_cast<size_t>(index->d);
        const auto queries = read_fvecs(opt.queries, dim, opt.count);
        const size_t nq = queries.size() / dim;
        for (size_t q = 0; q < nq; ++q) {
            const float* query = queries.data() + q * dim;
            const Route selected = route(*index, query, opt.nprobe);
            const auto actual = scan_lists(*index, query, selected, opt.k);
            std::vector<Id> expected_ids(opt.k);
            std::vector<float> expected_distances(opt.k);
            index->search(1, query, static_cast<Id>(opt.k), expected_distances.data(), expected_ids.data());
            validate(actual, expected_ids, expected_distances, opt.k, q);
            if (q == 0) {
                std::cout << "First query top results:\n";
                for (size_t j = 0; j < actual.size(); ++j)
                    std::cout << "  " << j + 1 << ": id=" << actual[j].id
                              << " squared_L2=" << actual[j].distance << '\n';
            }
        }
        std::cout << "PASS: " << nq << " queries; nprobe=" << opt.nprobe
                  << "; k=" << opt.k << "; scanner agrees with native Faiss\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
