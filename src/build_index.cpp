#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>
#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using Id = faiss::idx_t;

struct Options {
    fs::path database, train, output;
    uint64_t count = 0, train_count = 0;
    size_t batch_size = 50000;
    int nlist = 1024, pq_m = 16, pq_bits = 8, threads = 4, seed = 451;
};

uint64_t unsigned_value(const std::string& s, const std::string& key, bool allow_zero = false) {
    if (s.empty() || s[0] == '-') throw std::runtime_error("Invalid " + key + ": " + s);
    size_t pos = 0;
    const auto value = std::stoull(s, &pos);
    if (pos != s.size() || (!allow_zero && value == 0))
        throw std::runtime_error("Invalid " + key + ": " + s);
    return value;
}

int int_value(const std::string& s, const std::string& key, bool allow_zero = false) {
    auto v = unsigned_value(s, key, allow_zero);
    if (v > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Out of range " + key);
    return static_cast<int>(v);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + std::string(argv[i]));
        const std::string key = argv[i], val = argv[i + 1];
        if (key == "--database" || key == "--base") o.database = val;
        else if (key == "--train" || key == "--learn") o.train = val;
        else if (key == "--output") o.output = val;
        else if (key == "--count") o.count = unsigned_value(val, key);
        else if (key == "--train-count") o.train_count = unsigned_value(val, key);
        else if (key == "--batch-size") o.batch_size = unsigned_value(val, key);
        else if (key == "--nlist") o.nlist = int_value(val, key);
        else if (key == "--pq-m") o.pq_m = int_value(val, key);
        else if (key == "--pq-bits") o.pq_bits = int_value(val, key);
        else if (key == "--threads") o.threads = int_value(val, key);
        else if (key == "--seed") o.seed = int_value(val, key, true);
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (o.database.empty() || o.output.empty())
        throw std::runtime_error("Required: --database FILE --output DIR");
    if (o.nlist < 2 || o.pq_m < 1 || o.pq_bits < 1 || o.pq_bits > 8 || o.threads < 1)
        throw std::runtime_error("Invalid index parameters");
    return o;
}

uint32_t read_u32(std::ifstream& file) {
    uint32_t value = 0;
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!file) throw std::runtime_error("Cannot read vector header");
    return value;
}

class VectorReader {
public:
    explicit VectorReader(const fs::path& path) : path_(path), file_(path, std::ios::binary) {
        if (!file_) throw std::runtime_error("Cannot open: " + path.string());
        const auto ext = path.extension().string();
        if (ext == ".u8bin") {
            format_ = Format::U8Bin;
            count_ = read_u32(file_);
            dimension_ = read_u32(file_);
            if (dimension_ == 0 || count_ == 0 ||
                fs::file_size(path) != 8ULL + count_ * dimension_)
                throw std::runtime_error("Invalid u8bin dimensions or size: " + path.string());
        } else if (ext == ".fvecs") {
            format_ = Format::Fvecs;
            dimension_ = read_u32(file_);
            if (dimension_ == 0 || dimension_ > 65536)
                throw std::runtime_error("Invalid fvecs dimension");
            const uint64_t stride = 4ULL * (dimension_ + 1ULL);
            if (fs::file_size(path) % stride != 0)
                throw std::runtime_error("Invalid fvecs file size: " + path.string());
            count_ = fs::file_size(path) / stride;
            if (count_ == 0) throw std::runtime_error("Empty fvecs file");
        } else {
            throw std::runtime_error("Unsupported format: " + ext + " (use .fvecs or .u8bin)");
        }
    }

    uint64_t count() const { return count_; }
    uint32_t dimension() const { return dimension_; }

    void read(uint64_t first, size_t n, std::vector<float>& output) {
        if (first > count_ || n > count_ - first) throw std::runtime_error("Vector read out of bounds");
        output.resize(n * static_cast<size_t>(dimension_));
        file_.clear();
        if (format_ == Format::U8Bin) {
            file_.seekg(static_cast<std::streamoff>(8ULL + first * dimension_));
            std::vector<uint8_t> bytes(output.size());
            file_.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!file_) throw std::runtime_error("Truncated u8bin data");
            for (size_t i = 0; i < bytes.size(); ++i) output[i] = static_cast<float>(bytes[i]);
        } else {
            const uint64_t stride = 4ULL * (dimension_ + 1ULL);
            file_.seekg(static_cast<std::streamoff>(first * stride));
            for (size_t i = 0; i < n; ++i) {
                const auto d = read_u32(file_);
                if (d != dimension_) throw std::runtime_error("Inconsistent fvecs row dimension");
                file_.read(reinterpret_cast<char*>(output.data() + i * dimension_),
                           static_cast<std::streamsize>(dimension_ * sizeof(float)));
                if (!file_) throw std::runtime_error("Truncated fvecs data");
            }
        }
    }

private:
    enum class Format { Fvecs, U8Bin };
    fs::path path_;
    std::ifstream file_;
    Format format_{};
    uint64_t count_ = 0;
    uint32_t dimension_ = 0;
};

std::vector<uint64_t> sample_ids(uint64_t count, uint64_t take, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::unordered_set<uint64_t> selected;
    selected.reserve(static_cast<size_t>(take * 1.4) + 1);
    for (uint64_t j = count - take; j < count; ++j) {
        std::uniform_int_distribution<uint64_t> dist(0, j);
        uint64_t x = dist(rng);
        if (!selected.insert(x).second) selected.insert(j);
    }
    std::vector<uint64_t> ids(selected.begin(), selected.end());
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<float> load_training(VectorReader& reader, uint64_t available,
                                 uint64_t take, uint64_t seed) {
    auto ids = sample_ids(available, take, seed);
    const size_t d = reader.dimension();
    std::vector<float> training(static_cast<size_t>(take) * d);
    std::vector<float> row;
    for (size_t i = 0; i < ids.size(); ++i) {
        reader.read(ids[i], 1, row);
        std::copy(row.begin(), row.end(), training.begin() + i * d);
    }
    return training;
}

void write_list_metadata(const faiss::IndexIVFPQ& index, const fs::path& folder) {
    std::ofstream csv(folder / "list_metadata.csv");
    if (!csv) throw std::runtime_error("Cannot create list_metadata.csv");
    csv << "list_id,list_size,encoded_bytes\n";
    uint64_t total = 0;
    for (size_t l = 0; l < index.nlist; ++l) {
        const auto n = index.invlists->list_size(l);
        total += n;
        csv << l << ',' << n << ',' << n * (index.code_size + sizeof(Id)) << '\n';
    }
    if (total != static_cast<uint64_t>(index.ntotal))
        throw std::runtime_error("Inverted list counts differ from index.ntotal");
}

void verify_reloaded(const faiss::IndexIVFPQ& original,
                     const faiss::IndexIVFPQ& reloaded, uint64_t expected_count) {
    if (original.d != reloaded.d || original.nlist != reloaded.nlist ||
        original.code_size != reloaded.code_size || original.ntotal != reloaded.ntotal ||
        static_cast<uint64_t>(reloaded.ntotal) != expected_count)
        throw std::runtime_error("Reloaded index metadata mismatch");
    std::vector<uint8_t> seen((expected_count + 7) / 8, 0);
    uint64_t total = 0;
    for (size_t l = 0; l < original.nlist; ++l) {
        const size_t n = original.invlists->list_size(l);
        if (n != reloaded.invlists->list_size(l))
            throw std::runtime_error("Reloaded list size mismatch");
        total += n;
        if (!n) continue;
        const auto* ids_a = original.invlists->get_ids(l);
        const auto* ids_b = reloaded.invlists->get_ids(l);
        const auto* codes_a = original.invlists->get_codes(l);
        const auto* codes_b = reloaded.invlists->get_codes(l);
        const bool equal = std::memcmp(ids_a, ids_b, n * sizeof(Id)) == 0 &&
                           std::memcmp(codes_a, codes_b, n * original.code_size) == 0;
        if (equal) {
            for (size_t i = 0; i < n; ++i) {
                const auto id = ids_a[i];
                if (id < 0 || static_cast<uint64_t>(id) >= expected_count)
                    throw std::runtime_error("Invalid stored database ID");
                const uint64_t uid = static_cast<uint64_t>(id);
                const auto bit = static_cast<uint8_t>(1u << (uid % 8));
                if (seen[uid / 8] & bit) throw std::runtime_error("Duplicate database ID");
                seen[uid / 8] |= bit;
            }
        }
        original.invlists->release_ids(l, ids_a);
        reloaded.invlists->release_ids(l, ids_b);
        original.invlists->release_codes(l, codes_a);
        reloaded.invlists->release_codes(l, codes_b);
        if (!equal) throw std::runtime_error("Reloaded IDs or PQ codes differ");
    }
    if (total != expected_count) throw std::runtime_error("Missing stored vectors");
}

int main(int argc, char** argv) {
    try {
        Options o = parse_args(argc, argv);
        VectorReader database(o.database);
        std::unique_ptr<VectorReader> separate_training;
        if (!o.train.empty()) separate_training = std::make_unique<VectorReader>(o.train);
        VectorReader& training_reader = separate_training ? *separate_training : database;
        if (training_reader.dimension() != database.dimension())
            throw std::runtime_error("Training/database dimension mismatch");
        if (o.count == 0) o.count = database.count();
        if (o.count > database.count()) throw std::runtime_error("--count exceeds database size");
        const uint64_t training_pool = separate_training ? training_reader.count() : o.count;
        if (o.train_count == 0) o.train_count = training_pool;
        if (o.train_count > training_pool || o.train_count < static_cast<uint64_t>(o.nlist) * 10)
            throw std::runtime_error("Training count must be between 10*nlist and available training vectors");
        if (database.dimension() % o.pq_m != 0)
            throw std::runtime_error("Dimension must be divisible by pq-m");
        if (o.count > static_cast<uint64_t>(std::numeric_limits<Id>::max()))
            throw std::runtime_error("Too many vectors for faiss::idx_t");

        const fs::path index_path = o.output / "global_ivfpq.faiss";
        if (fs::exists(index_path))
            throw std::runtime_error("Index already exists; refusing to overwrite: " + index_path.string());
        fs::create_directories(o.output);
        omp_set_dynamic(0);
        omp_set_num_threads(o.threads);
        const int d = static_cast<int>(database.dimension());
        std::cout << "Database: " << o.count << " vectors, dimension " << d << '\n';
        std::cout << "Training on " << o.train_count << " vectors\n" << std::flush;
        auto train = load_training(training_reader, training_pool, o.train_count, o.seed);
        faiss::IndexFlatL2 quantizer(d);
        faiss::IndexIVFPQ index(&quantizer, d, o.nlist, o.pq_m, o.pq_bits, faiss::METRIC_L2);
        index.cp.seed = o.seed;
        index.train(static_cast<Id>(o.train_count), train.data());
        std::vector<float>().swap(train);

        std::vector<float> vectors;
        std::vector<Id> ids;
        for (uint64_t start = 0; start < o.count; start += o.batch_size) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(o.batch_size, o.count - start));
            database.read(start, n, vectors);
            ids.resize(n);
            for (size_t i = 0; i < n; ++i) ids[i] = static_cast<Id>(start + i);
            index.add_with_ids(static_cast<Id>(n), vectors.data(), ids.data());
            if ((start / o.batch_size) % 20 == 0 || start + n == o.count)
                std::cout << "Encoded " << (start + n) << '/' << o.count << '\n' << std::flush;
        }
        if (static_cast<uint64_t>(index.ntotal) != o.count)
            throw std::runtime_error("Index vector count mismatch");
        write_list_metadata(index, o.output);
        faiss::write_index(&index, index_path.string().c_str());
        std::unique_ptr<faiss::Index> loaded(faiss::read_index(index_path.string().c_str()));
        auto* saved = dynamic_cast<faiss::IndexIVFPQ*>(loaded.get());
        if (!saved) throw std::runtime_error("Saved index is not IndexIVFPQ");
        verify_reloaded(index, *saved, o.count);
        std::ofstream manifest(o.output / "index_manifest.txt");
        manifest << "database=" << fs::absolute(o.database).string() << '\n'
                 << "training_source=" << (o.train.empty() ? "database_sample" : fs::absolute(o.train).string()) << '\n'
                 << "count=" << o.count << "\ndimension=" << d << "\nmetric=squared_l2\n"
                 << "nlist=" << o.nlist << "\npq_m=" << o.pq_m << "\npq_bits=" << o.pq_bits
                 << "\ntrain_count=" << o.train_count << "\nbatch_size=" << o.batch_size
                 << "\nseed=" << o.seed << "\nthreads=" << o.threads << '\n';
        if (!manifest) throw std::runtime_error("Could not write index manifest");
        std::cout << "PASS: " << o.count << " vectors; " << o.nlist
                  << " IVF lists; saved/reloaded IDs and PQ codes match\n";
        std::cout << "Index: " << index_path << '\n';
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
