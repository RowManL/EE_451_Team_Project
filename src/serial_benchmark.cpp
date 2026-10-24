#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexIVF.h>
#include <faiss/index_io.h>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <omp.h>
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
#include <sstream>
#include <set>

namespace fs = std::filesystem;
using Id = faiss::idx_t;

struct Options {
    std::string index, queries, output, manifest, split, run_id = "run1";
    size_t count = 0, nprobe = 8, k = 100;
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
        else if (key == "--run-id") o.run_id = value;
        else if (key == "--output") o.output = value;
        else if (key == "--manifest") o.manifest = value;
        else if (key == "--split") o.split = value;
        else if (key == "--count") o.count = positive(value);
        else if (key == "--nprobe") o.nprobe = positive(value);
        else if (key == "--k") o.k = positive(value);
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (o.index.empty() || o.queries.empty()  || o.output.empty())
        throw std::runtime_error("Usage: serial_benchmark --index FILE --queries FILE --output FILE [--count 100] [--nprobe 8] [--k 50]");
    if (o.run_id.empty() || o.run_id.find_first_of(",\"\n\r") != std::string::npos) throw std::runtime_error("Invalid run ID");
    if (o.manifest.empty() != o.split.empty()) throw std::runtime_error("--manifest and --split must be provided together");
    if (!o.split.empty() && o.split != "profiling" && o.split != "validation" && o.split != "evaluation")
        throw std::runtime_error("Invalid split name");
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

// BigANN u8bin: uint32 row count, uint32 dimension, then packed uint8 vectors.
std::vector<float> read_u8bin(const std::string& path, size_t dim) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    uint32_t count = 0, file_dim = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    in.read(reinterpret_cast<char*>(&file_dim), sizeof(file_dim));
    if (!in || count == 0 || file_dim != dim)
        throw std::runtime_error("Invalid u8bin header or dimension: " + path);
    const uint64_t expected = 8ULL + uint64_t(count) * file_dim;
    if (fs::file_size(path) != expected)
        throw std::runtime_error("Invalid u8bin file length: " + path);
    std::vector<uint8_t> bytes(size_t(count) * dim);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("Truncated u8bin query data");
    std::vector<float> vectors(bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i) vectors[i] = float(bytes[i]);
    return vectors;
}

std::vector<float> read_queries(const std::string& path, size_t dim) {
    const std::string ext = fs::path(path).extension().string();
    if (ext == ".u8bin") return read_u8bin(path, dim);
    if (ext == ".fvecs") return read_fvecs(path, dim, std::numeric_limits<size_t>::max());
    throw std::runtime_error("Unsupported query format: " + ext + " (expected .fvecs or .u8bin)");
}

// Parse the integer arrays in prepare_data.py's preparation.json without adding a JSON library.
// Only the three named query_splits are accepted; all split IDs are validated.
std::vector<size_t> parse_split(const std::string& text, const std::string& name) {
    const std::string marker = "\"" + name + "\"";
    const auto start = text.find(marker);
    if (start == std::string::npos) throw std::runtime_error("Missing split: " + name);
    const auto begin = text.find('[', start + marker.size());
    const auto end = text.find(']', begin);
    if (begin == std::string::npos || end == std::string::npos) throw std::runtime_error("Malformed split: " + name);
    std::vector<size_t> ids;
    std::string payload = text.substr(begin + 1, end - begin - 1);
    std::stringstream ss(payload);
    while (true) {
        ss >> std::ws;
        if (ss.eof()) break;
        if (ss.peek() < '0' || ss.peek() > '9') throw std::runtime_error("Invalid query ID in " + name);
        size_t id;
        if (!(ss >> id)) throw std::runtime_error("Invalid query ID in " + name);
        ids.push_back(id);
        ss >> std::ws;
        if (ss.eof()) break;
        char comma;
        if (!(ss >> comma) || comma != ',') throw std::runtime_error("Invalid split separator");
        ss >> std::ws;
        if (ss.eof()) throw std::runtime_error("Trailing comma in split");
    }
    if (ids.empty()) throw std::runtime_error("Empty split: " + name);
    return ids;
}

std::vector<size_t> select_query_ids(const Options& opt, size_t total) {
    std::vector<size_t> selected;
    if (opt.manifest.empty()) {
        const size_t n = opt.count ? std::min(opt.count, total) : total;
        for (size_t i = 0; i < n; ++i) selected.push_back(i);
        return selected;
    }
    std::ifstream file(opt.manifest);
    if (!file) throw std::runtime_error("Cannot open manifest: " + opt.manifest);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto split_pos = text.find("\"query_splits\"");
    if (split_pos == std::string::npos) throw std::runtime_error("Missing query_splits object");
    std::set<size_t> all;
    for (const auto& name : {"profiling", "validation", "evaluation"}) {
        auto ids = parse_split(text.substr(split_pos), name);
        for (size_t id : ids) {
            if (id >= total || !all.insert(id).second) throw std::runtime_error("Out-of-range or duplicated query ID in manifest");
        }
        if (name == opt.split) selected = std::move(ids);
    }
    if (all.size() != total) throw std::runtime_error("Manifest splits do not cover all queries");
    if (opt.count && opt.count < selected.size()) selected.resize(opt.count);
    return selected;
}

std::vector<float> gather_queries(const std::vector<float>& all, size_t dim, const std::vector<size_t>& ids) {
    std::vector<float> result(ids.size() * dim);
    for (size_t i = 0; i < ids.size(); ++i)
        std::copy_n(all.data() + ids[i] * dim, dim, result.data() + i * dim);
    return result;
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
    auto scanner = std::unique_ptr<faiss::InvertedListScanner>(index.get_InvertedListScanner(false, nullptr, static_cast<const faiss::IVFSearchParameters*>(nullptr)));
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

int main(int argc, char** argv) {
    try {
        const Options opt = parse(argc, argv);
        omp_set_dynamic(0);
        omp_set_num_threads(1);
        std::unique_ptr<faiss::Index> loaded(faiss::read_index(opt.index.c_str()));
        auto* index = dynamic_cast<faiss::IndexIVFPQ*>(loaded.get());
        if (!index || !index->is_trained || index->metric_type != faiss::METRIC_L2)
            throw std::runtime_error("Expected trained L2 IndexIVFPQ");
        if (opt.nprobe > static_cast<size_t>(index->nlist)) throw std::runtime_error("nprobe exceeds nlist");
        if (opt.k < 100) throw std::runtime_error("Use --k 100 or greater for Recall@100");
        const size_t dim = static_cast<size_t>(index->d);
        const auto all_queries = read_queries(opt.queries, dim);
        const auto query_ids = select_query_ids(opt, all_queries.size() / dim);
        const auto queries = gather_queries(all_queries, dim, query_ids);
        const size_t nq = query_ids.size();
        if (!nq) throw std::runtime_error("No queries loaded");
        // Warm-up excluded from measured execution.
        const auto warm_route = route(*index, queries.data(), opt.nprobe);
        (void)scan_lists(*index, queries.data(), warm_route, opt.k);
        fs::path output(opt.output);
        if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
        if (fs::exists(output) && fs::file_size(output) != 0)
            throw std::runtime_error("Output already exists; use a unique raw file per run: " + opt.output);
        std::ofstream csv(output);
        if (!csv) throw std::runtime_error("Cannot write CSV: " + opt.output);
        csv << "run_id,mode,placement,split,manifest,index,query_id,nprobe,k,threads,ranks,nodes,batch_size,run_elapsed_seconds,query_seconds,scan_seconds,selected_lists,selected_coarse_distances,result_ids,result_distances\n";
        csv << std::setprecision(12);
        std::vector<std::string> raw_rows;
        raw_rows.reserve(nq);
        const auto begin = std::chrono::steady_clock::now();
        for (size_t q = 0; q < nq; ++q) {
            const float* query = queries.data() + q * dim;
            const auto query_begin = std::chrono::steady_clock::now();
            const auto selected = route(*index, query, opt.nprobe);
            const auto scan_begin = std::chrono::steady_clock::now();
            const auto actual = scan_lists(*index, query, selected, opt.k);
            const double scan_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - scan_begin).count();
            const double query_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - query_begin).count();
            auto join = [](auto n, auto get) {
                std::ostringstream ss;
                ss << std::setprecision(12);
                for (size_t i = 0; i < n; ++i) { if (i) ss << ';'; ss << get(i); }
                return ss.str();
            };
            std::ostringstream record;
            record << std::setprecision(12);
            record << opt.run_id << ",serial,none," << (opt.split.empty() ? "unspecified" : opt.split)
                << ",\"" << opt.manifest << "\",\"" << opt.index << "\"," << query_ids[q]
                << ',' << opt.nprobe << ',' << opt.k << ",1,1,1,1," << "RUN_SECONDS_PLACEHOLDER," << query_seconds << ',' << scan_seconds
                << ",\"" << join(selected.lists.size(), [&](size_t i){return selected.lists[i];})
                << "\",\"" << join(selected.coarse_distances.size(), [&](size_t i){return selected.coarse_distances[i];})
                << "\",\"" << join(actual.size(), [&](size_t i){return actual[i].id;})
                << "\",\"" << join(actual.size(), [&](size_t i){return actual[i].distance;}) << "\"\n";
            raw_rows.push_back(record.str());
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        for (auto& row : raw_rows) {
            const auto pos = row.find("RUN_SECONDS_PLACEHOLDER");
            row.replace(pos, sizeof("RUN_SECONDS_PLACEHOLDER") - 1, std::to_string(seconds));
            csv << row;
        }
        csv.close();
        std::cout << "Saved " << nq << " raw query records to " << opt.output
                  << "\nSearch wall seconds (excludes CSV writing): " << seconds << '\n';
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
