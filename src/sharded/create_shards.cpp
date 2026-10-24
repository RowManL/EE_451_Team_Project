#include <faiss/IndexIVFPQ.h>
#include <faiss/clone_index.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Id = faiss::idx_t;

struct Config {
    std::string index, ownership, output;
    int workers = 0;
};

Config parse(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::runtime_error("missing option value");
        std::string key = argv[i], value = argv[i + 1];
        if (key == "--index") c.index = value;
        else if (key == "--ownership") c.ownership = value;
        else if (key == "--output") c.output = value;
        else if (key == "--workers") c.workers = std::stoi(value);
        else throw std::runtime_error("unknown option: " + key);
    }
    if (c.workers < 1) throw std::runtime_error("--workers must be positive");
    if (c.index.empty() || c.ownership.empty() || c.output.empty()) {
        throw std::runtime_error("required: --index FILE --ownership FILE --output DIR");
    }
    return c;
}

struct ListInfo {
    int owner = -1;
    size_t size = 0;
    uint64_t bytes = 0;
};

std::vector<ListInfo> load_ownership(const fs::path& path, const faiss::IndexIVFPQ& master, int workers) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open ownership CSV");
    std::string line;
    if (!std::getline(in, line) || line != "list_id,owner,list_size,encoded_bytes") {
        throw std::runtime_error("unexpected ownership CSV header");
    }
    std::vector<ListInfo> lists(static_cast<size_t>(master.nlist));
    std::vector<bool> seen(lists.size(), false);
    size_t rows = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string fields[4];
        for (int i = 0; i < 4; ++i) {
            if (!std::getline(ss, fields[i], ',')) throw std::runtime_error("bad CSV row");
        }
        std::string extra;
        if (std::getline(ss, extra, ',')) throw std::runtime_error("extra CSV field");
        auto parse_unsigned = [](const std::string& s) -> uint64_t {
            size_t used = 0;
            uint64_t v = std::stoull(s, &used);
            if (used != s.size()) throw std::runtime_error("invalid CSV number");
            return v;
        };
        const uint64_t list = parse_unsigned(fields[0]);
        const uint64_t worker = parse_unsigned(fields[1]);
        const uint64_t size = parse_unsigned(fields[2]);
        const uint64_t bytes = parse_unsigned(fields[3]);
        if (list >= lists.size() || worker >= static_cast<uint64_t>(workers) || seen[list]) {
            throw std::runtime_error("invalid or duplicate ownership entry");
        }
        const auto actual = master.invlists->list_size(list);
        const uint64_t expected_bytes = actual * (master.code_size + sizeof(Id));
        if (size != actual || bytes != expected_bytes) {
            throw std::runtime_error("ownership metadata disagrees with global index");
        }
        lists[list] = {static_cast<int>(worker), static_cast<size_t>(size), bytes};
        seen[list] = true;
        ++rows;
    }
    if (rows != lists.size()) throw std::runtime_error("missing ownership entries");
    return lists;
}

using IndexPtr = std::unique_ptr<faiss::Index>;

IndexPtr make_empty_shard(const faiss::IndexIVFPQ& master) {
    IndexPtr clone(faiss::clone_index(&master));
    auto* shard = dynamic_cast<faiss::IndexIVFPQ*>(clone.get());
    if (!shard) throw std::runtime_error("cloning IVF-PQ index failed");
    shard->replace_invlists(new faiss::ArrayInvertedLists(master.nlist, master.code_size), true);
    shard->ntotal = 0;
    return clone;
}

void copy_list(const faiss::IndexIVFPQ& master, faiss::IndexIVFPQ& shard, size_t list) {
    const size_t count = master.invlists->list_size(list);
    if (!count) return;
    const uint8_t* codes = master.invlists->get_codes(list);
    const Id* ids = master.invlists->get_ids(list);
    try {
        shard.invlists->add_entries(list, count, ids, codes);
    } catch (...) {
        master.invlists->release_ids(list, ids);
        master.invlists->release_codes(list, codes);
        throw;
    }
    master.invlists->release_ids(list, ids);
    master.invlists->release_codes(list, codes);
    shard.ntotal += static_cast<Id>(count);
}

void verify(const faiss::IndexIVFPQ& master, const faiss::IndexIVFPQ& shard,
            const std::vector<ListInfo>& ownership, int worker) {
    if (!shard.is_trained || shard.d != master.d || shard.nlist != master.nlist ||
        shard.code_size != master.code_size || shard.metric_type != master.metric_type) {
        throw std::runtime_error("shard index metadata mismatch");
    }
    size_t total = 0;
    for (size_t list = 0; list < ownership.size(); ++list) {
        const size_t expected = ownership[list].owner == worker ? ownership[list].size : 0;
        if (shard.invlists->list_size(list) != expected) {
            throw std::runtime_error("incorrect shard list size: " + std::to_string(list));
        }
        if (!expected) continue;
        const Id* a_ids = master.invlists->get_ids(list);
        const Id* b_ids = shard.invlists->get_ids(list);
        const uint8_t* a_codes = master.invlists->get_codes(list);
        const uint8_t* b_codes = shard.invlists->get_codes(list);
        bool equal = std::equal(a_ids, a_ids + expected, b_ids) &&
            std::equal(a_codes, a_codes + expected * master.code_size, b_codes);
        master.invlists->release_ids(list, a_ids);
        shard.invlists->release_ids(list, b_ids);
        master.invlists->release_codes(list, a_codes);
        shard.invlists->release_codes(list, b_codes);
        if (!equal) throw std::runtime_error("shard contents mismatch at list " + std::to_string(list));
        total += expected;
    }
    if (static_cast<size_t>(shard.ntotal) != total) {
        throw std::runtime_error("shard ntotal mismatch");
    }
}

int main(int argc, char** argv) {
    try {
        const auto config = parse(argc, argv);
        IndexPtr master_ptr(faiss::read_index(config.index.c_str()));
        auto* master = dynamic_cast<faiss::IndexIVFPQ*>(master_ptr.get());
        if (!master || !master->is_trained || master->metric_type != faiss::METRIC_L2) {
            throw std::runtime_error("expected trained squared-L2 IndexIVFPQ");
        }
        auto ownership = load_ownership(config.ownership, *master, config.workers);
        fs::create_directories(config.output);
        size_t grand_total = 0;
        for (int worker = 0; worker < config.workers; ++worker) {
            IndexPtr shard_ptr = make_empty_shard(*master);
            auto& shard = *dynamic_cast<faiss::IndexIVFPQ*>(shard_ptr.get());
            for (size_t list = 0; list < ownership.size(); ++list) {
                if (ownership[list].owner == worker) copy_list(*master, shard, list);
            }
            verify(*master, shard, ownership, worker);
            const auto path = fs::path(config.output) / ("shard_" + std::to_string(worker) + ".faiss");
            faiss::write_index(&shard, path.string().c_str());
            IndexPtr reloaded_ptr(faiss::read_index(path.string().c_str()));
            auto* reloaded = dynamic_cast<faiss::IndexIVFPQ*>(reloaded_ptr.get());
            if (!reloaded) throw std::runtime_error("reloaded shard is not IVF-PQ");
            verify(*master, *reloaded, ownership, worker);
            grand_total += static_cast<size_t>(reloaded->ntotal);
            std::cout << "worker " << worker << ": " << reloaded->ntotal
                      << " vectors; saved " << path << '\n';
        }
        if (grand_total != static_cast<size_t>(master->ntotal)) {
            throw std::runtime_error("combined shard entries != global index entries");
        }
        std::cout << "PASS: all shards reload with identical owned IDs and PQ codes; "
                  << grand_total << " total entries\n";
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
