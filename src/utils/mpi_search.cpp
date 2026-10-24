#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Id = faiss::idx_t;
struct Candidate { float distance; Id id; };
bool better(const Candidate& a, const Candidate& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
}
using Heap = std::priority_queue<Candidate, std::vector<Candidate>, decltype(&better)>;
void insert(Heap& h, Candidate c, size_t k) {
    if (!std::isfinite(c.distance)) throw std::runtime_error("nonfinite distance");
    if (h.size() < k) h.push(c);
    else if (better(c, h.top())) { h.pop(); h.push(c); }
}
std::vector<Candidate> ordered(Heap& h) {
    std::vector<Candidate> v;
    while (!h.empty()) { v.push_back(h.top()); h.pop(); }
    std::sort(v.begin(), v.end(), better);
    return v;
}
struct Config {
    std::string global, shards, ownership, queries, manifest, split="validation", output="results/mpi.csv", run_id="mpi1";
    size_t count=100, nprobe=8, k=100;
    bool verify=true;
};
size_t positive(const std::string& s) {
    size_t used=0; auto n=std::stoull(s,&used);
    if (used!=s.size() || !n) throw std::runtime_error("invalid positive number: "+s);
    return static_cast<size_t>(n);
}
Config parse(int argc,char** argv) {
    Config c;
    for(int i=1;i<argc;i+=2) {
        if(i+1==argc) throw std::runtime_error("missing argument value");
        std::string a=argv[i],v=argv[i+1];
        if(a=="--index") c.global=v;
        else if(a=="--shards") c.shards=v;
        else if(a=="--ownership") c.ownership=v;
        else if(a=="--queries") c.queries=v;
        else if(a=="--manifest") c.manifest=v;
        else if(a=="--split") c.split=v;
        else if(a=="--output") c.output=v;
        else if(a=="--run-id") c.run_id=v;
        else if(a=="--count") c.count=positive(v);
        else if(a=="--nprobe") c.nprobe=positive(v);
        else if(a=="--k") c.k=positive(v);
        else if(a=="--verify") { if(v!="0" && v!="1") throw std::runtime_error("--verify must be 0 or 1"); c.verify=(v=="1"); }
        else throw std::runtime_error("unknown argument: "+a);
    }
    if(c.global.empty() || c.shards.empty() || c.ownership.empty() || c.queries.empty() || c.manifest.empty())
        throw std::runtime_error("required: --index --shards --ownership --queries --manifest");
    if(c.split!="profiling" && c.split!="validation" && c.split!="evaluation") throw std::runtime_error("invalid split");
    if(c.run_id.find_first_of(",\"\n\r")!=std::string::npos) throw std::runtime_error("invalid run ID");
    return c;
}
std::vector<size_t> split_ids(const std::string& path,const std::string& name) {
    std::ifstream f(path); if(!f) throw std::runtime_error("cannot open manifest");
    std::string s((std::istreambuf_iterator<char>(f)),{});
    auto root=s.find("\"query_splits\"");
    if(root==std::string::npos) throw std::runtime_error("query_splits missing");
    auto pos=s.find("\""+name+"\"",root);
    if(pos==std::string::npos) throw std::runtime_error("split missing");
    auto a=s.find('[',pos), b=s.find(']',a);
    if(a==std::string::npos || b==std::string::npos) throw std::runtime_error("invalid split array");
    std::stringstream ss(s.substr(a+1,b-a-1)); std::vector<size_t> ids;
    while(true) {
        ss>>std::ws; if(ss.eof()) break;
        size_t id; if(!(ss>>id)) throw std::runtime_error("invalid query ID");
        ids.push_back(id); ss>>std::ws; if(ss.eof()) break;
        char comma; if(!(ss>>comma) || comma!=',') throw std::runtime_error("invalid split separator");
    }
    if(ids.empty() || !std::is_sorted(ids.begin(),ids.end()) ||
       std::adjacent_find(ids.begin(),ids.end())!=ids.end()) throw std::runtime_error("split must be sorted and unique");
    return ids;
}
std::vector<float> read_queries(const std::string& path,size_t dim,const std::vector<size_t>& ids) {
    std::ifstream f(path,std::ios::binary); if(!f) throw std::runtime_error("cannot open queries");
    uint64_t stride=4+4*dim, bytes=fs::file_size(path);
    if(bytes%stride) throw std::runtime_error("invalid fvecs length");
    std::vector<float> out(ids.size()*dim);
    for(size_t i=0;i<ids.size();++i) {
        if(ids[i]>=bytes/stride) throw std::runtime_error("query out of range");
        f.seekg(static_cast<std::streamoff>(ids[i]*stride));
        int32_t d=0; f.read(reinterpret_cast<char*>(&d),4);
        if(!f || d!=static_cast<int32_t>(dim)) throw std::runtime_error("query dimension mismatch");
        f.read(reinterpret_cast<char*>(out.data()+i*dim),static_cast<std::streamsize>(4*dim));
        if(!f) throw std::runtime_error("truncated query");
    }
    return out;
}
std::vector<int> read_ownership(const std::string& path,const faiss::IndexIVFPQ& idx) {
    std::ifstream f(path); if(!f) throw std::runtime_error("cannot open ownership");
    std::string line;
    if(!std::getline(f,line) || line!="list_id,owner,list_size,encoded_bytes") throw std::runtime_error("bad ownership header");
    std::vector<int> owner(idx.nlist,-1); size_t rows=0;
    while(std::getline(f,line)) {
        if(line.empty()) continue;
        std::stringstream ss(line); std::string a,b,c,d,extra;
        if(!std::getline(ss,a,',') || !std::getline(ss,b,',') || !std::getline(ss,c,',') || !std::getline(ss,d,',') || std::getline(ss,extra,','))
            throw std::runtime_error("bad ownership row");
        size_t l=std::stoull(a), w=std::stoull(b), n=std::stoull(c), bytes=std::stoull(d);
        if(l>=owner.size() || w>1 || owner[l]!=-1 || n!=idx.invlists->list_size(l) || bytes!=n*(idx.code_size+sizeof(Id)))
            throw std::runtime_error("ownership disagrees with global index");
        owner[l]=static_cast<int>(w); ++rows;
    }
    if(rows!=owner.size()) throw std::runtime_error("incomplete ownership");
    return owner;
}
struct Route { std::vector<Id> lists; std::vector<float> coarse; };
Route route(const faiss::IndexIVFPQ& idx,const float* q,size_t nprobe) {
    Route r; r.lists.resize(nprobe); r.coarse.resize(nprobe);
    idx.quantizer->search(1,q,static_cast<Id>(nprobe),r.coarse.data(),r.lists.data());
    return r;
}
std::vector<Candidate> scan(const faiss::IndexIVFPQ& idx,const float* q,const Route& r,size_t k) {
    std::unique_ptr<faiss::InvertedListScanner> scanner(idx.get_InvertedListScanner(false,nullptr,static_cast<const faiss::IVFSearchParameters*>(nullptr)));
    scanner->set_query(q); Heap h(&better);
    for(size_t j=0;j<r.lists.size();++j) {
        Id l=r.lists[j]; if(l<0) continue;
        if(l>=idx.nlist) throw std::runtime_error("invalid list");
        scanner->set_list(l,r.coarse[j]);
        size_t n=idx.invlists->list_size(l); if(!n) continue;
        const auto* codes=idx.invlists->get_codes(l);
        const auto* ids=idx.invlists->get_ids(l);
        for(size_t t=0;t<n;++t) insert(h,{scanner->distance_to_code(codes+t*idx.code_size),ids[t]},k);
        idx.invlists->release_ids(l,ids);
        idx.invlists->release_codes(l,codes);
    }
    return ordered(h);
}
Route select_owner(const Route& r,const std::vector<int>& owner,int worker) {
    Route out;
    for(size_t j=0;j<r.lists.size();++j) if(r.lists[j]>=0 && owner.at(static_cast<size_t>(r.lists[j]))==worker) {
        out.lists.push_back(r.lists[j]); out.coarse.push_back(r.coarse[j]);
    }
    return out;
}
std::vector<Candidate> merge(const std::vector<Candidate>& a,const std::vector<Candidate>& b,size_t k) {
    Heap h(&better);
    for(const auto& x:a) insert(h,x,k);
    for(const auto& x:b) insert(h,x,k);
    return ordered(h);
}
void check_equal(const std::vector<Candidate>& a,const std::vector<Candidate>& b,size_t query_id) {
    if(a.size()!=b.size()) throw std::runtime_error("candidate count mismatch query "+std::to_string(query_id));
    for(size_t i=0;i<a.size();++i)
        if(a[i].id!=b[i].id || std::abs(a[i].distance-b[i].distance)>1e-4f*std::max(1.f,std::abs(a[i].distance)))
            throw std::runtime_error("serial/MPI mismatch query "+std::to_string(query_id)+" rank "+std::to_string(i));
}
void send_request(int query_id,const float* q,int dim,const Route& r,size_t requested_k) {
    int header[3]={query_id,static_cast<int>(r.lists.size()),static_cast<int>(requested_k)};
    MPI_Send(header,3,MPI_INT,1,10,MPI_COMM_WORLD);
    if(r.lists.empty()) return;
    MPI_Send(q,dim,MPI_FLOAT,1,11,MPI_COMM_WORLD);
    MPI_Send(r.lists.data(),header[1],MPI_INT64_T,1,12,MPI_COMM_WORLD);
    MPI_Send(r.coarse.data(),header[1],MPI_FLOAT,1,13,MPI_COMM_WORLD);
}
void send_candidates(const std::vector<Candidate>& v) {
    int n=static_cast<int>(v.size()); MPI_Send(&n,1,MPI_INT,0,20,MPI_COMM_WORLD);
    if(!n) return;
    std::vector<int64_t> ids(n); std::vector<float> dist(n);
    for(int i=0;i<n;++i) { ids[i]=v[i].id; dist[i]=v[i].distance; }
    MPI_Send(ids.data(),n,MPI_INT64_T,0,21,MPI_COMM_WORLD);
    MPI_Send(dist.data(),n,MPI_FLOAT,0,22,MPI_COMM_WORLD);
}
std::vector<Candidate> receive_candidates() {
    int n=0; MPI_Recv(&n,1,MPI_INT,1,20,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    if(n<0) throw std::runtime_error("negative candidate count");
    std::vector<int64_t> ids(n); std::vector<float> dist(n);
    if(n) {
        MPI_Recv(ids.data(),n,MPI_INT64_T,1,21,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        MPI_Recv(dist.data(),n,MPI_FLOAT,1,22,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
    }
    std::vector<Candidate> out(n);
    for(int i=0;i<n;++i) out[i]={dist[i],static_cast<Id>(ids[i])};
    return out;
}
void worker_loop(const faiss::IndexIVFPQ& shard) {
    while(true) {
        int header[3]; MPI_Recv(header,3,MPI_INT,0,10,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        if(header[0]<0) return;
        int n=header[1]; if(n<=0 || n>shard.nlist) throw std::runtime_error("bad request length");
        std::vector<float> q(shard.d); Route r;
        r.lists.resize(n); r.coarse.resize(n);
        MPI_Recv(q.data(),shard.d,MPI_FLOAT,0,11,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        MPI_Recv(r.lists.data(),n,MPI_INT64_T,0,12,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        MPI_Recv(r.coarse.data(),n,MPI_FLOAT,0,13,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        send_candidates(scan(shard,q.data(),r,static_cast<size_t>(header[2])));
    }
}
std::string ids_field(const std::vector<Candidate>& v,bool distances) {
    std::ostringstream os; os<<std::setprecision(9);
    for(size_t i=0;i<v.size();++i) { if(i) os<<';'; if(distances) os<<v[i].distance; else os<<v[i].id; }
    return os.str();
}
int main(int argc,char** argv) {
    int provided=0; MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    int rank=0,size=0; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        if(provided<MPI_THREAD_FUNNELED || size!=2) throw std::runtime_error("requires exactly two MPI ranks and MPI_THREAD_FUNNELED");
        auto c=parse(argc,argv);
        omp_set_num_threads(1);
        std::string shard_path=(fs::path(c.shards)/("shard_"+std::to_string(rank)+".faiss")).string();
        std::unique_ptr<faiss::Index> local_base(faiss::read_index(shard_path.c_str()));
        auto* local=dynamic_cast<faiss::IndexIVFPQ*>(local_base.get());
        if(!local || local->metric_type!=faiss::METRIC_L2 || !local->is_trained) throw std::runtime_error("invalid shard index");
        if(rank==1) { worker_loop(*local); MPI_Finalize(); return 0; }
        std::unique_ptr<faiss::Index> global_base(faiss::read_index(c.global.c_str()));
        auto* global=dynamic_cast<faiss::IndexIVFPQ*>(global_base.get());
        if(!global || global->metric_type!=faiss::METRIC_L2 || !global->is_trained || global->d!=local->d || global->nlist!=local->nlist)
            throw std::runtime_error("global/shard metadata mismatch");
        if(c.nprobe>static_cast<size_t>(global->nlist)) throw std::runtime_error("nprobe exceeds nlist");
        auto owner=read_ownership(c.ownership,*global);
        for(size_t l=0;l<owner.size();++l) {
            size_t expected=owner[l]==0?global->invlists->list_size(l):0;
            if(local->invlists->list_size(l)!=expected) throw std::runtime_error("shard 0 ownership mismatch");
        }
        auto ids=split_ids(c.manifest,c.split); if(ids.size()>c.count) ids.resize(c.count);
        auto queries=read_queries(c.queries,global->d,ids);
        fs::path output(c.output); if(!output.parent_path().empty()) fs::create_directories(output.parent_path());
        std::ofstream out(output); if(!out) throw std::runtime_error("cannot write results");
        out<<"run_id,mode,placement,split,query_id,nprobe,k,workers,threads,batch_size,elapsed_seconds,route_seconds,local_scan_seconds,remote_wait_seconds,merge_seconds,fanout,remote_participants,result_ids,distances\n";
        size_t remote_queries=0; double total=0;
        for(size_t i=0;i<ids.size();++i) {
            const float* q=queries.data()+i*global->d;
            double start=MPI_Wtime();
            Route r=route(*global,q,c.nprobe);
            Route r0=select_owner(r,owner,0),r1=select_owner(r,owner,1);
            double routed=MPI_Wtime();
            if(!r1.lists.empty()) { send_request(static_cast<int>(ids[i]),q,global->d,r1,c.k); ++remote_queries; }
            auto a=scan(*local,q,r0,c.k);
            double scanned=MPI_Wtime();
            std::vector<Candidate> b;
            if(!r1.lists.empty()) b=receive_candidates();
            double received=MPI_Wtime();
            auto merged=merge(a,b,c.k);
            double done=MPI_Wtime();
            if(c.verify) check_equal(scan(*global,q,r,c.k),merged,ids[i]);
            double elapsed=done-start; total+=elapsed;
            int fanout=static_cast<int>(!r0.lists.empty())+static_cast<int>(!r1.lists.empty());
            out<<c.run_id<<",mpi,size_balanced,"<<c.split<<','<<ids[i]<<','<<c.nprobe<<','<<c.k
               <<",2,1,1,"<<std::setprecision(12)<<elapsed<<','<<(routed-start)<<','<<(scanned-routed)
               <<','<<(received-scanned)<<','<<(done-received)<<','<<fanout<<','<<static_cast<int>(!r1.lists.empty())
               <<','<<ids_field(merged,false)<<','<<ids_field(merged,true)<<'\n';
        }
        out.close();
        int stop[3]={-1,0,0}; MPI_Send(stop,3,MPI_INT,1,10,MPI_COMM_WORLD);
        std::cout<<"PASS: "<<ids.size()<<" queries, top-"<<c.k<<", nprobe="<<c.nprobe
                 <<", remote requests="<<remote_queries<<", measured query seconds="<<total
                 <<", QPS="<<ids.size()/total<<"\nResults: "<<c.output<<'\n';
        MPI_Finalize(); return 0;
    } catch(const std::exception& e) {
        std::cerr<<"rank "<<rank<<" ERROR: "<<e.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,1); return 1;
    }
}
