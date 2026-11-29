#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <mpi.h>
#include <omp.h>
#include<algorithm>
#include<numeric>
#include <chrono>
#include <limits>
#include <cstring>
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
struct Candidate
{
    float distance; Id id;
};

// Chooses better candidate based on their distance
bool better(const Candidate& a, const Candidate& b){
    return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
}
// set up the heap to use the "better" booleand function to decide which candidate is better
using Heap = std::priority_queue<Candidate, std::vector<Candidate>, decltype(&better)>;

// inserts into heap based on candidate and k
void insert(Heap& h, Candidate c, size_t k){
    if(!std::isfinite(c.distance)) {
        throw std::runtime_error("nonfinite distance");
    }
    if(h.size() < k){
        h.push(c);
    }
    else if(better(c, h.top())){
        h.pop();
        h.push(c);
    }
}
// Return a vector of candidates in an orderly fashion based on the heap
std::vector<Candidate> ordered(Heap& h){
    std::vector<Candidate> v;
    while(!h.empty()){
        v.push_back(h.top());
        h.pop();
    }
    std::sort(v.begin(),v.end(), better);
    return v;
}

struct Config{
    std::string global, shards, ownership, queries, manifest, split="validation", output="results/mpi.csv", run_id="mpi1";
    size_t count=100, nprobe=8, k=100, threads=1;
    std::string query_format="auto", placement="size_balanced", timing_output, schedule="static";
    bool verify= true; 
};
// Determines if number in string is positive number or not
size_t positive(const std::string& s){
    size_t used = 0; auto n=std::stoull(s,&used);
    if(used!=s.size() || !n){
        throw std::runtime_error("Invalid Positive Number:"+s);
    }
    return static_cast<size_t>(n);
}
// set up the parser and determine if correct arguments were given.
Config parse(int argc, char** argv){
    Config c;
    //determine if # of arguments is correct or no and whether the user have provided everything 
    // for the correct behavior of our program
    for(int i = 1; i < argc; i+=2){
        if(i+1 == argc){throw std::runtime_error("Missing argument value");}
        std::string a=argv[i], v=argv[i+1];
        if (a=="--index") c.global=v;
        else if (a=="--shards") c.shards = v;
        else if (a=="--ownership") c.ownership = v;
        else if (a=="--queries") c.queries = v;
        else if (a=="--manifest") c.manifest = v;
        else if (a=="--split") c.split = v;
        else if (a=="--output") c.output = v;
        else if (a=="--timing-output") c.timing_output = v;
        else if (a=="--schedule") c.schedule = v;
        else if (a=="--query-format") c.query_format = v;
        else if (a=="--placement") c.placement = v;
        else if (a=="--run-id") c.run_id = v;
        else if (a=="--count") c.count = positive(v);
        else if (a=="--nprobe") c.nprobe = positive(v);
        else if (a=="--k") c.k = positive(v);
        else if (a=="--threads") c.threads = positive(v);
        else if (a=="--verify") {if(v!="0" && v!="1") throw std::runtime_error("--verify must be 0 or 1"); c.verify=(v=="1");}
        else throw std::runtime_error("unknown argument: "+a);
    }
    // if missing argument throw error
    if(c.global.empty() || c.shards.empty() || c.ownership.empty() || c.queries.empty() || c.manifest.empty()){
        throw std::runtime_error("Required --index -shards --ownership --queries --manifest");
    }
    if(c.query_format!="auto" && c.query_format!="fvecs" && c.query_format!="bvecs" && c.query_format!="u8bin" ) throw std::runtime_error("query format must be auto, fvecs, bvecs, or u8bin");
    if(c.placement.find_first_of(",\"\n\r")!=std::string::npos) throw std::runtime_error("invalid placement name");
    if(c.schedule!="static" && c.schedule!="dynamic" && c.schedule!="lpt") throw std::runtime_error("--schedule must be static, dynamic, or lpt");
    if(c.split!="profiling" && c.split !="validation" && c.split!="evaluation") throw std::runtime_error("invalid split must be profiling, validation, or evaluation");
    if(c.run_id.find_first_of(",\"\n\r")!=std::string::npos) throw std::runtime_error("invalid run ID");
    if(c.timing_output.empty() && fs::path(c.timing_output).lexically_normal()==fs::path(c.output).lexically_normal())
        throw std::runtime_error("timing output must difer from results output");
    return c;
}

// This function help us to split ids
std::vector<size_t> split_ids(const std::string& path, const std::string& name){
    std::ifstream f(path); if(!f) throw std::runtime_error("Cannot open mainifest");
    std::string s((std::istreambuf_iterator<char>(f)),{});
    auto root = s.find("\"query_splits\"");
    if(root == std::string::npos) throw std::runtime_error("query_splits missing ");
    auto pos = s.find("\""+name+"\"", root);
    if(pos ==std::string::npos) throw std::runtime_error("split missing");
    auto a=s.find('[', pos), b=s.find(']',a);
    if(a==std::string::npos || b==std::string::npos) throw std::runtime_error("invalid split array");
    std::stringstream ss(s.substr(a+1,b-a-1));
    std::vector<size_t> ids;
    while(true){
        ss>>std::ws; 
        if(ss.eof()) break;
        size_t id; if(!(ss>>id)) throw std::runtime_error("Invalid query id");
        ids.push_back(id); ss>>std::ws; if(ss.eof()) break;
        char comma; if(!(ss>>comma) or comma!=',') throw std::runtime_error("invalid split separator");
    }
    if(ids.empty() || !std::is_sorted(ids.begin(),ids.end()) || std::adjacent_find(ids.begin(), ids.end())!=ids.end()) throw std::runtime_error("split must be sorted and unique");
    return ids;
}


// query vectore converted to float32 no normalization
// .u8bin: uint32 rc, dimension and contiguous uint8 vectors
// .fvecs/.bvecs: int 32 dim before each vector
std::vector<float> read_queries(const std::string& path, size_t dim, const std::vector<size_t>& ids,std::string format){
    //detemine format 
    if(format == "auto"){
        if(path.ends_with(".u8bin")) format = "u8bin";
        else if (path.ends_with(".bvecs"))format = "bvecs";
        else if (path.ends_with(".fvecs"))format = "fvecs";
        else throw std::runtime_error("Unknown query extension; specify --query-format");
    }
    std::ifstream f(path, std::ios::binary);
    if(!f) throw std::runtime_error("cannot open queries: "+path);
    const uint64_t bytes = fs::file_size(path);
    uint64_t rows = 0, stride = 0, offset = 0;
    if (format == "u8bin"){
        uint32_t header[2] = {};
        f.read(reinterpret_cast<char*>(header), sizeof(header));
        if(!f || header[1]!=dim || header[0] == 0){ throw std::runtime_error("Invalid u8bin header or dimension mismatch");}
        rows = header[0];
        stride = dim;
        offset = 8;
        if (bytes != offset + rows * stride){ throw std::runtime_error("uu8bin file size does not");}
    }else{
        const uint64_t value_bytes = format == "bvecs" ? 1 : 4;
        stride = 4 + dim * value_bytes;
        if(stride == 0 || bytes %stride !=0) throw std::runtime_error("invalid query file length");
        rows = bytes /stride;
    }
    std::vector<float> out(ids.size() * dim);
    std::vector<uint8_t> tmp(dim);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] >= rows) throw std::runtime_error("query ID out of range");
        const uint64_t position = offset + ids[i] * stride;
        f.seekg(static_cast<std::streamoff>(position), std::ios::beg);
        if (!f) throw std::runtime_error("cannot seek to query");
        if (format != "u8bin") {
            int32_t d = 0;
            f.read(reinterpret_cast<char*>(&d), sizeof(d));
            if (!f || d != static_cast<int32_t>(dim))
                throw std::runtime_error("query dimension mismatch");
        }
        if (format == "fvecs") {
            f.read(reinterpret_cast<char*>(out.data() + i * dim),
                   static_cast<std::streamsize>(dim * sizeof(float)));
        } else {
            f.read(reinterpret_cast<char*>(tmp.data()),
                   static_cast<std::streamsize>(dim));
            for (size_t j = 0; j < dim; ++j)
                out[i * dim + j] = static_cast<float>(tmp[j]);
        }
        if (!f) throw std::runtime_error("truncated query");
    }
    return out;
}
std::vector<int> read_ownership(const std::string& path,const faiss::IndexIVFPQ& idx, int workers) {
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
        if(l>=owner.size() || w>=static_cast<size_t>(workers) || owner[l]!=-1 || n!=idx.invlists->list_size(l) || bytes!=n*(idx.code_size+sizeof(Id)))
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
/**
 * ///////////////////////////////////////////////////
 * DIFFERENTCE HERE ---> Intra-rank list Scheduling (set from --schedule on every rank);
 * 0 ==> static : original behavior
 * 1 ==> dynamoc: thread pull nect list when done
 * 2 ==> lpt    :dynamic + longest list first
 * 
 * each openMP thread owns independent scanner and heap of candidates
 * if thread_imbalance given it receives min/max busy time across threads
 */
int g_schedule = 0;
std::vector<Candidate> scan(const faiss::IndexIVFPQ& idx, const float* q, const Route& r, size_t k, size_t threads, double* thread_imbalance = nullptr){
    if(thread_imbalance) *thread_imbalance = 0.0;
    if(r.lists.empty()) return {};
    const int team = static_cast<int>(std::min(threads,r.lists.size()));
    std::vector<size_t> order(r.lists.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if(g_schedule == 2){
        auto len = [&](size_t j) {return r.lists[j] < 0 ? size_t{0} : idx.invlists->list_size(r.lists[j]);};
        std::stable_sort(order.begin(), order.end(),
                        [&](size_t a, size_t b){return len(a) > len(b);});
    }
    std::vector<std::vector<Candidate>> partial(static_cast<size_t>(team));
    std::vector<double> busy(static_cast<size_t>(team),0.0);
    // OPEN MP part 
    #pragma omp parallel num_threads(team)
    {
        const int tid = omp_get_thread_num();
        std::unique_ptr<faiss::InvertedListScanner> scanner(idx.get_InvertedListScanner(false,nullptr,static_cast<const faiss::IVFSearchParameters*>(nullptr)));
        scanner->set_query(q);
        Heap heap(&better);
        const double t0 = omp_get_wtime();
        #pragma omp for schedule(runtime) nowait
        for(size_t jj = 0; jj <order.size(); ++jj){
            const size_t j = order[jj];
            Id list = r.lists[j];
            if(list < 0) continue;
            scanner->set_list(list, r.coarse[j]);
            size_t n = idx.invlists->list_size(list);
            if(!n) continue;
            const auto* codes = idx.invlists->get_codes(list);
            const auto* ids   = idx.invlists->get_ids(list);
            for(size_t t = 0; t< n; ++t){
                insert(heap, {scanner->distance_to_code(codes+t * idx.code_size), ids[t]}, k);
            }
            idx.invlists->release_ids(list, ids);
            idx.invlists->release_codes(list,codes);
        }
        busy[static_cast<size_t>(tid)] = omp_get_wtime() - t0;
        partial[static_cast<size_t>(tid)] = ordered(heap);
    }
    if(thread_imbalance){
        const double mean = std::accumulate(busy.begin(), busy.end(), 0.0) / busy.size();
        *thread_imbalance = mean > 0 ? *std::max_element(busy.begin(),busy.end()) / mean: 1.0;
    }
    Heap merged(&better);
    for( const auto& candidates : partial){
        for(const auto& candidate: candidates){
            insert(merged,candidate,k);
        }
    }
    return ordered(merged);
}


Route select_owner(const Route& r,const std::vector<int>& owner,int worker) {
    Route out;
    for(size_t j=0;j<r.lists.size();++j) if(r.lists[j]>=0 && owner.at(static_cast<size_t>(r.lists[j]))==worker) {
        out.lists.push_back(r.lists[j]); out.coarse.push_back(r.coarse[j]);
    }
    return out;
}
std::vector<Candidate> merge(const std::vector<std::vector<Candidate>>& parts, size_t k) {
    Heap h(&better);
    for (const auto& part : parts)
        for (const auto& x : part) insert(h, x, k);
    return ordered(h);
}
void check_equal(const std::vector<Candidate>& a,const std::vector<Candidate>& b,size_t query_id) {
    if(a.size()!=b.size()) throw std::runtime_error("candidate count mismatch query "+std::to_string(query_id));
    for(size_t i=0;i<a.size();++i)
        if(a[i].id!=b[i].id || std::abs(a[i].distance-b[i].distance)>1e-4f*std::max(1.f,std::abs(a[i].distance)))
            throw std::runtime_error("serial/MPI mismatch query "+std::to_string(query_id)+" rank "+std::to_string(i));
}
// All MPI operations occur on the main thread (MPI_THREAD_FUNNELED).
// A request consists of a fixed header followed by query, global list IDs,
// and aligned coarse distances. Only selected remote ranks are contacted.
constexpr int TAG_REQUEST=10, TAG_QUERY=11, TAG_LISTS=12, TAG_COARSE=13;
constexpr int TAG_COUNT=20, TAG_IDS=21, TAG_DIST=22, TAG_SCAN_TIME=23;
void send_request(int dest, int query_id, const float* q, int dim,
                  const Route& r, size_t requested_k) {
    if (r.lists.empty()) return;
    int header[3] = {query_id, static_cast<int>(r.lists.size()), static_cast<int>(requested_k)};
    MPI_Send(header, 3, MPI_INT, dest, TAG_REQUEST, MPI_COMM_WORLD);
    MPI_Send(q, dim, MPI_FLOAT, dest, TAG_QUERY, MPI_COMM_WORLD);
    MPI_Send(r.lists.data(), header[1], MPI_INT64_T, dest, TAG_LISTS, MPI_COMM_WORLD);
    MPI_Send(r.coarse.data(), header[1], MPI_FLOAT, dest, TAG_COARSE, MPI_COMM_WORLD);
}
void send_candidates(const std::vector<Candidate>& v) {
    int n = static_cast<int>(v.size());
    MPI_Send(&n, 1, MPI_INT, 0, TAG_COUNT, MPI_COMM_WORLD);
    if (!n) return;
    std::vector<int64_t> ids(n);
    std::vector<float> dist(n);
    for (int i=0; i<n; ++i) { ids[i]=v[i].id; dist[i]=v[i].distance; }
    MPI_Send(ids.data(), n, MPI_INT64_T, 0, TAG_IDS, MPI_COMM_WORLD);
    MPI_Send(dist.data(), n, MPI_FLOAT, 0, TAG_DIST, MPI_COMM_WORLD);
}
std::vector<Candidate> receive_candidates(int source, size_t k) {
    int n=0;
    MPI_Recv(&n, 1, MPI_INT, source, TAG_COUNT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (n<0 || static_cast<size_t>(n)>k) throw std::runtime_error("invalid candidate count");
    std::vector<int64_t> ids(n);
    std::vector<float> dist(n);
    if (n) {
        MPI_Recv(ids.data(), n, MPI_INT64_T, source, TAG_IDS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(dist.data(), n, MPI_FLOAT, source, TAG_DIST, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    std::vector<Candidate> out(n);
    for (int i=0; i<n; ++i) out[i]={dist[i], static_cast<Id>(ids[i])};
    return out;
}
// CHANGED WORKER LOOP TO WORK WITH MPI threads and include stats such as thread imalance and scan seconds
void worker_loop(const faiss::IndexIVFPQ& shard, size_t threads, bool timing_enabled) {
    while (true) {
        int header[3];
        MPI_Recv(header, 3, MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (header[0]<0) return;
        const int n=header[1];
        if (n<=0 || n>shard.nlist || header[2]<=0) throw std::runtime_error("bad request header");
        std::vector<float> q(shard.d);
        Route r;
        r.lists.resize(n); r.coarse.resize(n);
        MPI_Recv(q.data(), shard.d, MPI_FLOAT, 0, TAG_QUERY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(r.lists.data(), n, MPI_INT64_T, 0, TAG_LISTS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(r.coarse.data(), n, MPI_FLOAT, 0, TAG_COARSE, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (Id list : r.lists)
            if (list<0 || list>=shard.nlist || shard.invlists->list_size(list)==0)
                throw std::runtime_error("requested list not stored on worker");
        const double scan_start = MPI_Wtime();
        // New compared to Noman's work --> we now use candidates
        double thread_imb = 0.0;
        auto candidates = scan(shard, q.data(), r, static_cast<size_t>(header[2]), threads, &thread_imb);
        const double scan_seconds = MPI_Wtime() - scan_start;
        send_candidates(candidates);
        if(timing_enabled){
            const double stats[2] = {scan_seconds, thread_imb};
            MPI_Send(stats, 2, MPI_DOUBLE, 0, TAG_SCAN_TIME, MPI_COMM_WORLD);
        }
    }
}

std::string ids_field(const std::vector<Candidate>& v,bool distances) {
    std::ostringstream os; os<<std::setprecision(9);
    for(size_t i=0;i<v.size();++i) { if(i) os<<';'; if(distances) os<<v[i].distance; else os<<v[i].id; }
    return os.str();
}

//CHANGED TO ACCOMODATE SCHEDULING 
int main(int argc,char** argv) {
    int provided=0; MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    int rank=0,size=0; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        if(provided<MPI_THREAD_FUNNELED || size<2) throw std::runtime_error("requires at least two MPI ranks and MPI_THREAD_FUNNELED");
        auto c=parse(argc,argv);
        if(c.threads>static_cast<size_t>(omp_get_num_procs()))
            throw std::runtime_error("--threads exceeds available processors");
        omp_set_dynamic(0);
        omp_set_num_threads(static_cast<int>(c.threads));
        g_schedule = c.schedule=="static" ? 0 : (c.schedule=="dynamic"? 1: 2);
        if(g_schedule == 0) omp_set_schedule(omp_sched_static,0);
        else omp_set_schedule(omp_sched_dynamic,1);
        std::string shard_path=(fs::path(c.shards)/("shard_"+std::to_string(rank)+".faiss")).string();
        std::unique_ptr<faiss::Index> local_base(faiss::read_index(shard_path.c_str()));
        auto* local = dynamic_cast<faiss::IndexIVFPQ*>(local_base.get());
        if(!local || local->metric_type!=faiss::METRIC_L2 || !local->is_trained) throw std::runtime_error("Invalid shard Index");

        if(rank != 0){
            //Rank 1 vlidates assigned list mem against onership mpa
            //cordinator validates exact size
            std::ifstream own(c.ownership);
            if (!own) throw std::runtime_error("worker cannot open ownership map");
            worker_loop(*local,c.threads,!c.timing_output.empty());
            MPI_Finalize(); return 0;
        }
        std::unique_ptr<faiss::Index> global_base(faiss::read_index(c.global.c_str()));
        auto* global=dynamic_cast<faiss::IndexIVFPQ*>(global_base.get());
        if(!global || global->metric_type!=faiss::METRIC_L2 || !global->is_trained || global->d!=local->d || global->nlist!=local->nlist)
            throw std::runtime_error("global/shard metadata mismatch");
        if(c.k>100000 || c.nprobe>static_cast<size_t>(std::numeric_limits<int>::max())) throw std::runtime_error("unsupported k/nprobe");
        if(c.nprobe>static_cast<size_t>(global->nlist)) throw std::runtime_error("nprobe exceeds nlist");
        auto owner=read_ownership(c.ownership,*global,size);
        for(size_t l=0;l<owner.size();++l) {
            size_t expected=owner[l]==0?global->invlists->list_size(l):0;
            if(local->invlists->list_size(l)!=expected) throw std::runtime_error("shard 0 ownership mismatch");
        }
        auto ids=split_ids(c.manifest,c.split); if(ids.size()>c.count) ids.resize(c.count);
        auto queries=read_queries(c.queries,global->d,ids,c.query_format);
        fs::path output(c.output); if(!output.parent_path().empty()) fs::create_directories(output.parent_path());
        std::ofstream out(output); if(!out) throw std::runtime_error("cannot write results");
        out<<"run_id,mode,placement,split,query_id,nprobe,k,workers,threads,batch_size,elapsed_seconds,route_seconds,local_scan_seconds,remote_wait_seconds,merge_seconds,fanout,remote_participants,result_ids,distances\n";
        std::ofstream timing;
        if(!c.timing_output.empty()){
            fs::path timing_path(c.timing_output);
            if (!timing_path.parent_path().empty()) fs::create_directories(timing_path.parent_path());
            timing.open(timing_path);
            if (!timing) throw std::runtime_error("cannot write timing output");
            timing << "run_id,placement,split,query_id,nprobe,workers,threads,rank,selected_lists,scanned_vectors,scan_seconds,thread_imbalance,routing_seconds,request_send_seconds,remote_wait_seconds,merge_seconds,total_query_seconds\n";
            timing << std::setprecision(12);
        }
        size_t remote_requests=0;
        double total=0;
        std::vector<std::string> records; records.reserve(ids.size());
        for (size_t i=0; i<ids.size(); ++i) {
            const float* q=queries.data()+i*global->d;
            const double start=MPI_Wtime();
            Route r=route(*global,q,c.nprobe);
            std::vector<Route> assigned(static_cast<size_t>(size));
            for (size_t j=0; j<r.lists.size(); ++j) {
                if (r.lists[j]<0) continue;
                const int dest=owner.at(static_cast<size_t>(r.lists[j]));
                assigned[dest].lists.push_back(r.lists[j]);
                assigned[dest].coarse.push_back(r.coarse[j]);
            }
            const double routed=MPI_Wtime();
            int fanout=0, remote=0;
            std::vector<double> worker_scan_seconds(static_cast<size_t>(size), 0.0);
            std::vector<double> worker_thread_imb(static_cast<size_t>(size), 0.0);
            for (int worker=0; worker<size; ++worker) {
                if (assigned[worker].lists.empty()) continue;
                ++fanout;
                if (worker!=0) {
                    send_request(worker,static_cast<int>(ids[i]),q,global->d,assigned[worker],c.k);
                    ++remote; ++remote_requests;
                }
            }
            const double requests_sent = MPI_Wtime();
            std::vector<std::vector<Candidate>> parts;
            const double local_scan_start = MPI_Wtime();
            parts.push_back(scan(*local,q,assigned[0],c.k,c.threads,&worker_thread_imb[0]));
            worker_scan_seconds[0] = MPI_Wtime() - local_scan_start;
            const double scanned=MPI_Wtime();
            for (int worker=1; worker<size; ++worker) {
                if(assigned[worker].lists.empty()) continue;
                parts.push_back(receive_candidates(worker,c.k));
                if(timing.is_open()) {
                    double stats[2] = {0.0, 0.0};
                    MPI_Recv(stats,2, MPI_DOUBLE, worker,
                             TAG_SCAN_TIME, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    worker_scan_seconds[worker] = stats[0];
                    worker_thread_imb[worker] = stats[1];
                }
            }
                        const double received=MPI_Wtime();
            auto merged=merge(parts,c.k);
            const double done=MPI_Wtime();
            if (c.verify) check_equal(scan(*global,q,r,c.k,1),merged,ids[i]);
            const double elapsed=done-start;
            total+=elapsed;
            std::ostringstream row;
            row<<c.run_id<<","<<(c.threads==1?"mpi":"hybrid")<<","<<c.placement<<","<<c.split<<','<<ids[i]<<','<<c.nprobe<<','<<c.k
               <<','<<size<<','<<c.threads<<",1,"<<std::setprecision(12)<<elapsed<<','<<(routed-start)<<','<<(scanned-routed)
               <<','<<(received-scanned)<<','<<(done-received)<<','<<fanout<<','<<remote
               <<','<<ids_field(merged,false)<<','<<ids_field(merged,true)<<'\n';
            records.push_back(row.str());
            if (timing.is_open()) {
                for (int worker=0; worker<size; ++worker) {
                    uint64_t vectors=0;
                    for (Id list : assigned[worker].lists)
                        vectors += static_cast<uint64_t>(global->invlists->list_size(list));
                    timing << c.run_id << ',' << c.placement << ',' << c.split << ',' << ids[i]
                           << ',' << c.nprobe << ',' << size << ',' << c.threads << ',' << worker
                           << ',' << assigned[worker].lists.size() << ',' << vectors << ','
                           << worker_scan_seconds[worker] << ',' << worker_thread_imb[worker] << ',';
                                        if (worker == 0)
                        timing << (routed-start) << ',' << (requests_sent-routed) << ','
                               << (received-scanned) << ',' << (done-received) << ',' << elapsed;
                    else
                        timing << ",,,,";
                    timing << '\n';
                }
            }
        }
        for(const auto& row : records)  out << row;
        out.close();
                if (timing.is_open()) { timing.close(); if (!timing) throw std::runtime_error("timing CSV write failed"); }
        int stop[3]={-1,0,0};
        for (int worker=1; worker<size; ++worker)
            MPI_Send(stop,3,MPI_INT,worker,TAG_REQUEST,MPI_COMM_WORLD);
                std::cout<<"PASS: "<<ids.size()<<" queries, top-"<<c.k<<", nprobe="<<c.nprobe
                 <<", workers="<<size<<", threads/rank="<<c.threads
                 <<", remote requests="<<remote_requests<<", measured query seconds="<<total
                 <<", QPS="<<ids.size()/total<<"\nResults: "<<c.output<<'\n';
        MPI_Finalize(); return 0;
    } catch(const std::exception& e) {
        std::cerr<<"rank "<<rank<<" ERROR: "<<e.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,1); return 1;
    }
}