#include <faiss/IndexIVFPQ.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedLists.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
int main(int argc, char** argv) {
    try {
        std::string index, output; int workers=0;
        for (int i=1; i<argc; i+=2) {
            if (i+1>=argc) throw std::runtime_error("missing argument");
            std::string k=argv[i], v=argv[i+1];
            if (k=="--index") index=v;
            else if (k=="--output") output=v;
            else if (k=="--workers") workers=std::stoi(v);
            else throw std::runtime_error("unknown option: "+k);
        }
        if (index.empty() || output.empty() || workers<1) throw std::runtime_error("required: --index FILE --workers N --output FILE");
        std::unique_ptr<faiss::Index> base(faiss::read_index(index.c_str()));
        auto* idx=dynamic_cast<faiss::IndexIVFPQ*>(base.get());
        if (!idx || !idx->is_trained) throw std::runtime_error("expected trained IVF-PQ index");
        const size_t nlist=static_cast<size_t>(idx->nlist);
        std::vector<uint64_t> bytes(nlist);
        std::vector<size_t> order(nlist);
        std::iota(order.begin(),order.end(),0);
        for (size_t l=0;l<nlist;++l)
            bytes[l]=idx->invlists->list_size(l)*(idx->code_size+sizeof(faiss::idx_t));
        std::sort(order.begin(),order.end(),[&](size_t a,size_t b) {
            return bytes[a]!=bytes[b]?bytes[a]>bytes[b]:a<b;
        });
        std::vector<int> owner(nlist,-1);
        std::vector<uint64_t> loads(static_cast<size_t>(workers),0);
        for (size_t l:order) {
            int w=static_cast<int>(std::min_element(loads.begin(),loads.end())-loads.begin());
            owner[l]=w; loads[w]+=bytes[l];
        }
        fs::path p(output);
        if (!p.parent_path().empty()) fs::create_directories(p.parent_path());
        std::ofstream out(output);
        if (!out) throw std::runtime_error("cannot write output");
        out<<"list_id,owner,list_size,encoded_bytes\n";
        for (size_t l=0;l<nlist;++l)
            out<<l<<','<<owner[l]<<','<<idx->invlists->list_size(l)<<','<<bytes[l]<<'\n';
        for (int w=0;w<workers;++w) std::cout<<"worker "<<w<<" bytes="<<loads[w]<<'\n';
        std::cout<<"PASS: "<<nlist<<" lists assigned to "<<workers<<" workers\n";
    } catch(const std::exception& e) { std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1; }
}
