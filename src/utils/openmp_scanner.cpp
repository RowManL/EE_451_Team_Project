#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Id = faiss::idx_t;
namespace fs = std::filesystem;

struct Config {
    std::string index;
    std::string queries;
    std::string manifest;
    std::string split = "validation";
    std::string output = "artifacts/ivfpq/ownership.csv";
    size_t count = 100;
    size_t nprobe = 8;
    size_t k = 100;
    size_t threads = 4;
};

size_t number(const std::string& s) {
    size_t p = 0;
    auto n = std::stoull(s, &p);
    if (p != s.size() || !n) {
        throw std::runtime_error("invalid positive number: " + s);
    }
    return n;
}

Config parse(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) {
            throw std::runtime_error("missing option value");
        }
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--index") c.index = v;
        else if (a == "--queries") c.queries = v;
        else if (a == "--manifest") c.manifest = v;
        else if (a == "--split") c.split = v;
        else if (a == "--count") c.count = number(v);
        else if (a == "--nprobe") c.nprobe = number(v);
        else if (a == "--k") c.k = number(v);
        else if (a == "--threads") c.threads = number(v);
        else if (a == "--output") c.output = v;
        else throw std::runtime_error("unknown option " + a);
    }
    if (c.index.empty() || c.queries.empty() || c.manifest.empty()) {
        throw std::runtime_error("required: --index FILE --queries FILE --manifest FILE");
    }
    if (c.split != "profiling" && c.split != "validation" && c.split != "evaluation") {
        throw std::runtime_error("invalid split");
    }
    return c;
}

std::vector<size_t> split_ids(const std::string& path, const std::string& split) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read manifest");

    std::string s((std::istreambuf_iterator<char>(in)), {});
    auto root = s.find("\"query_splits\"");
    if (root == std::string::npos) throw std::runtime_error("missing query_splits");

    auto pos = s.find("\"" + split + "\"", root);
    if (pos == std::string::npos) throw std::runtime_error("missing split");

    auto a = s.find('[', pos), b = s.find(']', a);
    if (a == std::string::npos || b == std::string::npos) {
        throw std::runtime_error("bad split array");
    }

    std::string payload = s.substr(a + 1, b - a - 1);
    std::stringstream ss(payload);
    std::vector<size_t> ids;
    while (true) {
        ss >> std::ws;
        if (ss.eof()) break;
        size_t id;
        if (!(ss >> id)) throw std::runtime_error("bad query ID");
        ids.push_back(id);
        ss >> std::ws;
        if (ss.eof()) break;
        char comma;
        if (!(ss >> comma) || comma != ',') {
            throw std::runtime_error("bad query separator");
        }
    }
    if (ids.empty() || !std::is_sorted(ids.begin(), ids.end()) ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
        throw std::runtime_error("query IDs must be sorted and unique");
    }
    return ids;
}

std::vector<float> read_queries(
    const std::string& path, size_t dim, const std::vector<size_t>& ids) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read queries");

    const uint64_t stride = 4 + 4 * dim;
    auto bytes = fs::file_size(path);
    if (bytes % stride) throw std::runtime_error("invalid fvecs length");

    std::vector<float> out(ids.size() * dim);
    for (size_t j = 0; j < ids.size(); ++j) {
        if (ids[j] >= bytes / stride) throw std::runtime_error("query ID out of bounds");
        in.seekg(static_cast<std::streamoff>(ids[j] * stride));
        int32_t d;
        in.read(reinterpret_cast<char*>(&d), 4);
        if (!in || d != static_cast<int32_t>(dim)) {
            throw std::runtime_error("bad query dimension");
        }
        in.read(reinterpret_cast<char*>(out.data() + j * dim), 4 * dim);
        if (!in) throw std::runtime_error("truncated query");
    }
    return out;
}

struct Candidate {
    float distance;
    Id id;
};

bool better(const Candidate& a, const Candidate& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
}

using Heap = std::priority_queue<Candidate, std::vector<Candidate>, decltype(&better)>;

void add(Heap& heap, Candidate x, size_t k) {
    if (!std::isfinite(x.distance)) {
        throw std::runtime_error("nonfinite PQ distance");
    }
    if (heap.size() < k) {
        heap.push(x);
    } else if (better(x, heap.top())) {
        heap.pop();
        heap.push(x);
    }
}

std::vector<Candidate> sorted(Heap& heap) {
    std::vector<Candidate> r;
    while (!heap.empty()) {
        r.push_back(heap.top());
        heap.pop();
    }
    std::sort(r.begin(), r.end(), better);
    return r;
}

struct Route {
    std::vector<Id> lists;
    std::vector<float> distances;
};

Route route(const faiss::IndexIVFPQ& idx, const float* q, size_t n) {
    Route r;
    r.lists.resize(n);
    r.distances.resize(n);
    idx.quantizer->search(1, q, static_cast<Id>(n),
                          r.distances.data(), r.lists.data());
    return r;
}

std::vector<Candidate> scan(
    const faiss::IndexIVFPQ& idx,
    const float* q,
    const Route& r,
    size_t k,
    const std::vector<int>* owners = nullptr,
    int worker = -1) {
    auto scanner = std::unique_ptr<faiss::InvertedListScanner>(
        idx.get_InvertedListScanner(
            false, nullptr, static_cast<const faiss::IVFSearchParameters*>(nullptr)));
    scanner->set_query(q);
    Heap heap(&better);

    for (size_t j = 0; j < r.lists.size(); ++j) {
        Id list = r.lists[j];
        if (list < 0) continue;
        if (list >= idx.nlist) throw std::runtime_error("invalid routed list");
        if (owners && (*owners)[list] != worker) continue;

        scanner->set_list(list, r.distances[j]);
        size_t n = idx.invlists->list_size(list);
        if (!n) continue;

        const auto* codes = idx.invlists->get_codes(list);
        const auto* ids = idx.invlists->get_ids(list);
        for (size_t t = 0; t < n; ++t) {
            add(heap, {scanner->distance_to_code(codes + t * idx.code_size), ids[t]}, k);
        }
        idx.invlists->release_ids(list, ids);
        idx.invlists->release_codes(list, codes);
    }
    return sorted(heap);
}

std::vector<Candidate> merge(
    const std::vector<Candidate>& a, const std::vector<Candidate>& b, size_t k) {
    Heap heap(&better);
    std::set<Id> seen;
    for (const auto& x : a) {
        if (seen.insert(x.id).second) add(heap, x, k);
    }
    for (const auto& x : b) {
        if (seen.insert(x.id).second) add(heap, x, k);
    }
    return sorted(heap);
}

// Each OpenMP thread owns its scanner and candidate heap. Faiss scanner state is mutable.
std::vector<Candidate> scan_parallel(
    const faiss::IndexIVFPQ& idx, const float* q, const Route& r,
    size_t k, int requested_threads, int& actual_threads) {
    std::vector<std::vector<Candidate>> partial(requested_threads);
    actual_threads = 0;
    #pragma omp parallel num_threads(requested_threads)
    {
        const int tid = omp_get_thread_num();
        #pragma omp single
        actual_threads = omp_get_num_threads();
        auto scanner = std::unique_ptr<faiss::InvertedListScanner>(
            idx.get_InvertedListScanner(false, nullptr,
                static_cast<const faiss::IVFSearchParameters*>(nullptr)));
        scanner->set_query(q);
        Heap heap(&better);
        #pragma omp for schedule(static)
        for (size_t j = 0; j < r.lists.size(); ++j) {
            const Id list = r.lists[j];
            if (list < 0) continue;
            scanner->set_list(list, r.distances[j]);
            const size_t n = idx.invlists->list_size(list);
            if (!n) continue;
            const auto* codes = idx.invlists->get_codes(list);
            const auto* ids = idx.invlists->get_ids(list);
            for (size_t t = 0; t < n; ++t) {
                add(heap, {scanner->distance_to_code(codes + t * idx.code_size), ids[t]}, k);
            }
            idx.invlists->release_ids(list, ids);
            idx.invlists->release_codes(list, codes);
        }
        partial[tid] = sorted(heap);
    }
    Heap global(&better);
    for (const auto& candidates : partial)
        for (const auto& x : candidates) add(global, x, k);
    return sorted(global);
}

std::vector<int> ownership(const faiss::IndexIVFPQ& idx,
                           std::vector<uint64_t>& bytes) {
    const size_t n = idx.nlist;
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);

    std::vector<uint64_t> sizes(n);
    for (size_t i = 0; i < n; ++i) {
        sizes[i] = idx.invlists->list_size(i) * (idx.code_size + sizeof(Id));
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return sizes[a] != sizes[b] ? sizes[a] > sizes[b] : a < b;
    });

    std::vector<int> owner(n, -1);
    bytes = {0, 0};
    for (auto l : order) {
        int w = bytes[0] <= bytes[1] ? 0 : 1;
        owner[l] = w;
        bytes[w] += sizes[l];
    }
    return owner;
}

int main(int argc, char** argv) {
    try {
        auto c = parse(argc, argv);
        omp_set_dynamic(0);
        omp_set_num_threads(static_cast<int>(c.threads));
        omp_set_max_active_levels(1);

        std::unique_ptr<faiss::Index> base(faiss::read_index(c.index.c_str()));
        auto* idx = dynamic_cast<faiss::IndexIVFPQ*>(base.get());
        if (!idx || !idx->is_trained || idx->metric_type != faiss::METRIC_L2) {
            throw std::runtime_error("requires trained L2 IndexIVFPQ");
        }
        if (c.nprobe > static_cast<size_t>(idx->nlist)) {
            throw std::runtime_error("nprobe > nlist");
        }

        std::vector<uint64_t> bytes;
        auto owner = ownership(*idx, bytes);
        size_t total = 0;
        for (size_t l = 0; l < owner.size(); ++l) {
            if (owner[l] < 0 || owner[l] > 1) {
                throw std::runtime_error("unassigned list");
            }
            total += idx->invlists->list_size(l);
        }
        if (total != static_cast<size_t>(idx->ntotal)) {
            throw std::runtime_error("list counts mismatch");
        }

        auto ids = split_ids(c.manifest, c.split);
        if (ids.size() > c.count) ids.resize(c.count);
        auto queries = read_queries(c.queries, idx->d, ids);

        size_t both = 0, local = 0, remote = 0;
        int actual_threads = 0;
        double serial_seconds = 0, parallel_seconds = 0;
        for (size_t qi = 0; qi < ids.size(); ++qi) {
            const float* q = queries.data() + qi * idx->d;
            auto r = route(*idx, q, c.nprobe);
            auto t0 = std::chrono::steady_clock::now();
            auto reference = scan(*idx, q, r, c.k);
            auto t1 = std::chrono::steady_clock::now();
            int observed = 0;
            auto parallel = scan_parallel(*idx, q, r, c.k,
                                          static_cast<int>(c.threads), observed);
            auto t2 = std::chrono::steady_clock::now();
            actual_threads = observed;
            serial_seconds += std::chrono::duration<double>(t1 - t0).count();
            parallel_seconds += std::chrono::duration<double>(t2 - t1).count();
            if (reference.size() != parallel.size())
                throw std::runtime_error("OpenMP result count mismatch");
            for (size_t j = 0; j < reference.size(); ++j) {
                if (reference[j].id != parallel[j].id ||
                    std::abs(reference[j].distance - parallel[j].distance) >
                    1e-4f * std::max(1.f, std::abs(reference[j].distance)))
                    throw std::runtime_error("OpenMP mismatch at query " +
                                             std::to_string(ids[qi]));
            }
            auto a = scan(*idx, q, r, c.k, &owner, 0);
            auto b = scan(*idx, q, r, c.k, &owner, 1);
            auto combined = merge(a, b, c.k);

            if (reference.size() != combined.size()) {
                throw std::runtime_error("result count mismatch at query " +
                                         std::to_string(ids[qi]));
            }
            for (size_t j = 0; j < reference.size(); ++j) {
                if (reference[j].id != combined[j].id ||
                    std::abs(reference[j].distance - combined[j].distance) >
                        1e-4f * std::max(1.f, std::abs(reference[j].distance))) {
                    throw std::runtime_error("serial/shard mismatch at query " +
                                             std::to_string(ids[qi]) + " rank " +
                                             std::to_string(j));
                }
            }

            if (!a.empty() && !b.empty()) ++both;
            else if (!a.empty()) ++local;
            else ++remote;
        }

        if (actual_threads > static_cast<int>(c.threads))
            throw std::runtime_error("thread allocation exceeded");
        fs::path p(c.output);
        if (!p.parent_path().empty()) fs::create_directories(p.parent_path());
        std::ofstream out(p);
        if (!out) throw std::runtime_error("cannot write ownership map");
        out << "list_id,owner,list_size,encoded_bytes\n";
        for (size_t l = 0; l < owner.size(); ++l) {
            out << l << ',' << owner[l] << ',' << idx->invlists->list_size(l)
                << ',' << idx->invlists->list_size(l) *
                           (idx->code_size + sizeof(Id)) << '\n';
        }
        if (!out) throw std::runtime_error("failed writing ownership map");

        std::cout << "PASS: " << ids.size() << " queries, top-" << c.k
                  << ", nprobe=" << c.nprobe << "\n"
                  << "worker bytes: " << bytes[0] << ", " << bytes[1] << "\n"
                  << "queries: both=" << both << " worker0_only=" << local
                  << " worker1_only=" << remote << "\n"
                  << "ownership map: " << c.output << '\n'
                  << "OpenMP threads: " << actual_threads << '\n'
                  << "serial scan seconds: " << serial_seconds << '\n'
                  << "parallel scan seconds: " << parallel_seconds << '\n';
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
