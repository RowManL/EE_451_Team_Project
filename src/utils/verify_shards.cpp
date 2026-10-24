#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using Id = faiss::idx_t;
using Ptr = std::unique_ptr<faiss::Index>;
struct Args { std::string index, shards, queries; int count=100, nprobe=8, k=100; };
Args parse(int argc, char** argv) {
    Args a;
    for (int i=1;i<argc;i+=2) {
        if (i+1==argc) throw std::runtime_error("missing argument value");
        std::string key=argv[i], val=argv[i+1];
        if(key=="--index") a.index=val;
        else if(key=="--shards") a.shards=val;
        else if(key=="--queries") a.queries=val;
        else if(key=="--count") a.count=std::stoi(val);
        else if(key=="--nprobe") a.nprobe=std::stoi(val);
        else if(key=="--k") a.k=std::stoi(val);
        else throw std::runtime_error("unknown option: "+key);
    }
    if(a.index.empty()||a.shards.empty()||a.queries.empty()||a.count<=0||a.nprobe<=0||a.k<=0)
        throw std::runtime_error("required: --index FILE --shards DIR --queries FILE [--count N --nprobe N --k N]");
    return a;
}
faiss::IndexIVFPQ& ivfpq(Ptr& ptr, const std::string& path) {
    ptr.reset(faiss::read_index(path.c_str()));
    auto* idx=dynamic_cast<faiss::IndexIVFPQ*>(ptr.get());
    if(!idx || !idx->is_trained || idx->metric_type!=faiss::METRIC_L2)
        throw std::runtime_error("expected trained L2 IVF-PQ: "+path);
    return *idx;
}
std::vector<float> queries(const std::string& path, int count, int d) {
    std::ifstream in(path,std::ios::binary);
    if(!in) throw std::runtime_error("cannot open query file");
    std::vector<float> out(static_cast<size_t>(count)*d);
    for(int i=0;i<count;++i) {
        int32_t dim=0;
        if(!in.read(reinterpret_cast<char*>(&dim),4)||dim!=d ||
           !in.read(reinterpret_cast<char*>(out.data()+static_cast<size_t>(i)*d),4*d))
            throw std::runtime_error("truncated query file or wrong dimension");
    }
    return out;
}
struct Candidate { Id id; float distance; };
std::vector<Candidate> search(faiss::IndexIVFPQ& index,const float* query,
                              const std::vector<Id>& lists,const std::vector<float>& coarse,int k) {
    std::vector<Id> ids(k);
    std::vector<float> dist(k);
    index.search_preassigned(1,query,k,lists.data(),coarse.data(),dist.data(),ids.data(),false,nullptr,nullptr);
    std::vector<Candidate> out;
    for(int i=0;i<k;++i) if(ids[i]>=0) out.push_back({ids[i],dist[i]});
    return out;
}
bool less(const Candidate& a,const Candidate& b) {
    if(a.distance!=b.distance) return a.distance<b.distance;
    return a.id<b.id;
}
int main(int argc,char** argv) {
    try {
        auto a=parse(argc,argv);
        Ptr p0,p1,pm;
        auto& master=ivfpq(pm,a.index);
        auto& s0=ivfpq(p0,(fs::path(a.shards)/"shard_0.faiss").string());
        auto& s1=ivfpq(p1,(fs::path(a.shards)/"shard_1.faiss").string());
        if(a.nprobe>master.nlist || s0.nlist!=master.nlist || s1.nlist!=master.nlist ||
           s0.d!=master.d || s1.d!=master.d || s0.code_size!=master.code_size || s1.code_size!=master.code_size)
            throw std::runtime_error("index metadata mismatch");
        size_t total=0;
        for(size_t l=0;l<static_cast<size_t>(master.nlist);++l) {
            auto n=master.invlists->list_size(l), x=s0.invlists->list_size(l), y=s1.invlists->list_size(l);
            if(x+y!=n || (x && y)) throw std::runtime_error("shard ownership mismatch at list "+std::to_string(l));
            total+=x+y;
        }
        if(total!=static_cast<size_t>(master.ntotal)) throw std::runtime_error("vector count mismatch");
        auto qs=queries(a.queries,a.count,master.d);
        // Faiss IVF-PQ search_preassigned consumes exactly the same coarse routing for all indexes.
        master.nprobe=s0.nprobe=s1.nprobe=a.nprobe;
        for(int qi=0;qi<a.count;++qi) {
            const float* q=qs.data()+static_cast<size_t>(qi)*master.d;
            std::vector<Id> lists(a.nprobe);
            std::vector<float> coarse(a.nprobe);
            master.quantizer->search(1,q,a.nprobe,coarse.data(),lists.data());
            auto reference=search(master,q,lists,coarse,a.k);
            auto left=search(s0,q,lists,coarse,a.k);
            auto right=search(s1,q,lists,coarse,a.k);
            left.insert(left.end(),right.begin(),right.end());
            std::sort(left.begin(),left.end(),less);
            if(left.size()>static_cast<size_t>(a.k)) left.resize(a.k);
            if(left.size()!=reference.size()) throw std::runtime_error("candidate count mismatch at query "+std::to_string(qi));
            // Sort reference consistently to avoid false failures on distance ties.
            std::sort(reference.begin(),reference.end(),less);
            for(size_t j=0;j<reference.size();++j) {
                const float tolerance=1e-4f*std::max(1.0f,std::abs(reference[j].distance));
                if(reference[j].id!=left[j].id || std::abs(reference[j].distance-left[j].distance)>tolerance)
                    throw std::runtime_error("result mismatch at query "+std::to_string(qi)+", rank "+std::to_string(j));
            }
        }
        std::cout<<"PASS: "<<a.count<<" queries, nprobe="<<a.nprobe<<", top-"<<a.k
                 <<", reloaded shard results match global IVF-PQ\n";
    } catch(const std::exception& e) { std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1; }
}
