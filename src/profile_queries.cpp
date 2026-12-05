// T11: deterministic coarse-routing traces; no PQ scanning or index mutation.
#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Id = faiss::idx_t;

struct Config {
    std::string index, queries, manifest, output, metadata;
    std::string split = "profiling", format = "auto";
    size_t nprobe = 64, count = std::numeric_limits<size_t>::max();
};

size_t positive(const std::string& value) {
    size_t used = 0;
    auto result = std::stoull(value, &used);
    if (used != value.size() || result == 0) throw std::runtime_error("invalid positive integer: " + value);
    return static_cast<size_t>(result);
}

Config parse(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error("missing value for argument");
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--index") c.index = v;
        else if (a == "--queries") c.queries = v;
        else if (a == "--manifest") c.manifest = v;
        else if (a == "--output") c.output = v;
        else if (a == "--metadata") c.metadata = v;
        else if (a == "--split") c.split = v;
        else if (a == "--query-format") c.format = v;
        else if (a == "--nprobe") c.nprobe = positive(v);
        else if (a == "--count") c.count = positive(v);
        else throw std::runtime_error("unknown option: " + a);
    }
    if (c.index.empty() || c.queries.empty() || c.manifest.empty() || c.output.empty())
        throw std::runtime_error("required: --index --queries --manifest --output");
    if (c.split != "profiling" &&
    c.split != "validation" &&
    c.split != "evaluation") {
    throw std::runtime_error(
        "Invalid query split. Expected profiling, validation, or evaluation."
    );
}
    if (c.format != "auto" && c.format != "fvecs" && c.format != "bvecs" && c.format != "u8bin")
        throw std::runtime_error("query format must be auto, fvecs, bvecs or u8bin");
    if (c.metadata.empty()) c.metadata = (fs::path(c.output).parent_path() / "list_metadata.csv").string();
    return c;
}

// Compatible with the query_splits arrays emitted by the existing preparation scripts.
std::vector<size_t> split_ids(const std::string& path, const std::string& name) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open manifest: " + path);
    std::string s((std::istreambuf_iterator<char>(f)), {});
    auto root = s.find("\"query_splits\"");
    if (root == std::string::npos) throw std::runtime_error("manifest has no query_splits");
    auto pos = s.find("\"" + name + "\"", root);
    if (pos == std::string::npos) throw std::runtime_error("profiling split not found");
    auto a = s.find('[', pos), b = s.find(']', a);
    if (a == std::string::npos || b == std::string::npos) throw std::runtime_error("malformed split array");
    std::stringstream ss(s.substr(a + 1, b - a - 1));
    std::vector<size_t> ids;
    while (true) {
        ss >> std::ws;
        if (ss.eof()) break;
        size_t id;
        if (!(ss >> id)) throw std::runtime_error("invalid query ID");
        ids.push_back(id);
        ss >> std::ws;
        if (ss.eof()) break;
        char comma;
        if (!(ss >> comma) || comma != ',') throw std::runtime_error("invalid split separator");
    }
    if (ids.empty() || !std::is_sorted(ids.begin(), ids.end()) ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end())
        throw std::runtime_error("profiling query IDs must be sorted and unique");
    return ids;
}

std::vector<float> read_queries(const std::string& path, size_t dim,
                                const std::vector<size_t>& ids, std::string format) {
    if (format == "auto") {
        if (path.ends_with(".u8bin")) format = "u8bin";
        else if (path.ends_with(".bvecs")) format = "bvecs";
        else if (path.ends_with(".fvecs")) format = "fvecs";
        else throw std::runtime_error("unknown query extension; specify --query-format");
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open queries: " + path);
    const uint64_t bytes = fs::file_size(path);
    uint64_t rows = 0, stride = 0, offset = 0;
    if (format == "u8bin") {
        uint32_t header[2] = {};
        f.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!f || header[1] != dim || header[0] == 0)
            throw std::runtime_error("invalid u8bin header or dimension mismatch");
        rows = header[0];
        stride = dim;
        offset = 8;
        if (bytes != offset + rows * stride) throw std::runtime_error("u8bin file size mismatch");
    } else {
        uint64_t value_bytes = format == "bvecs" ? 1 : 4;
        stride = 4 + dim * value_bytes;
        if (bytes % stride) throw std::runtime_error("invalid fvecs/bvecs file size");
        rows = bytes / stride;
    }
    std::vector<float> out(ids.size() * dim);
    std::vector<uint8_t> tmp(dim);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] >= rows) throw std::runtime_error("query ID outside query file");
        f.seekg(static_cast<std::streamoff>(offset + ids[i] * stride));
        if (!f) throw std::runtime_error("query seek failed");
        if (format != "u8bin") {
            int32_t d = 0;
            f.read(reinterpret_cast<char*>(&d), sizeof(d));
            if (!f || d != static_cast<int32_t>(dim)) throw std::runtime_error("query dimension mismatch");
        }
        if (format == "fvecs") {
            f.read(reinterpret_cast<char*>(out.data() + i * dim),
                   static_cast<std::streamsize>(dim * sizeof(float)));
        } else {
            f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(dim));
            for (size_t j = 0; j < dim; ++j) out[i * dim + j] = static_cast<float>(tmp[j]);
        }
        if (!f) throw std::runtime_error("truncated query data");
    }
    return out;
}

void export_metadata(const faiss::IndexIVFPQ& index, const std::string& path) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot create metadata: " + path);
    f << "list_id,list_size,encoded_bytes\n";
    uint64_t total = 0;
    for (size_t l = 0; l < static_cast<size_t>(index.nlist); ++l) {
        auto n = index.invlists->list_size(l);
        total += n;
        f << l << ',' << n << ',' << n * (index.code_size + sizeof(Id)) << '\n';
    }
    if (total != static_cast<uint64_t>(index.ntotal))
        throw std::runtime_error("sum of list sizes does not equal ntotal");
}

void run(const Config& c) {
    std::unique_ptr<faiss::Index> base(faiss::read_index(c.index.c_str()));
    auto* index = dynamic_cast<faiss::IndexIVFPQ*>(base.get());
    if (!index || !index->is_trained || !index->quantizer || !index->invlists)
        throw std::runtime_error("index must be a trained IndexIVFPQ with inverted lists");
    if (c.nprobe > static_cast<size_t>(index->nlist)) throw std::runtime_error("nprobe exceeds nlist");
    auto ids = split_ids(c.manifest, c.split);
    if (ids.size() > c.count) ids.resize(c.count);
    auto queries = read_queries(c.queries, static_cast<size_t>(index->d), ids, c.format);
    fs::create_directories(fs::path(c.output).parent_path());
    std::ofstream f(c.output);
    if (!f) throw std::runtime_error("cannot create traces: " + c.output);
    f << "query_id,nprobe,list_ids\n";
    std::vector<Id> lists(c.nprobe);
    std::vector<float> coarse(c.nprobe);
    for (size_t q = 0; q < ids.size(); ++q) {
        index->quantizer->search(1, queries.data() + q * index->d,
                                 static_cast<Id>(c.nprobe), coarse.data(), lists.data());
        f << ids[q] << ',' << c.nprobe << ',';
        for (size_t j = 0; j < c.nprobe; ++j) {
            if (lists[j] < 0 || lists[j] >= index->nlist)
                throw std::runtime_error("invalid coarse list ID");
            if (j) f << ';';
            f << lists[j];
        }
        f << '\n';
    }
    if (!f) throw std::runtime_error("failed writing traces");
    export_metadata(*index, c.metadata);
    std::cout << "PASS: profiled " << ids.size() << " queries, nprobe=" << c.nprobe
              << ", nlist=" << index->nlist << ", dimension=" << index->d << '\n'
              << "Traces: " << c.output << "\nMetadata: " << c.metadata << '\n';
}

int main(int argc, char** argv) {
    try { run(parse(argc, argv)); }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
