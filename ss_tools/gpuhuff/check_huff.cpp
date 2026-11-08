#include "gpu_huff.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

extern "C" int ss_decode_coef(const unsigned char*, unsigned long, short*, size_t, int*, int*);
#define CUDA(x) do { auto e=(x); if(e!=cudaSuccess) { std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(2); } } while(0)
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
static double median(std::vector<double> x) { std::sort(x.begin(),x.end()); return x[x.size()/2]; }
template<class F> static void parallel(int n, F fn) {
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    for(int w=0;w<10;++w) threads.emplace_back([&]{ for(int i;(i=next++)<n;) fn(i); });
    for(auto& t:threads) t.join();
}
int main(int argc, char** argv) {
    if(argc<2) { std::fprintf(stderr,"Usage: check_huff IMAGE_DIR [segment_bits=8192] [rounds=5] [max_images=all]\n"); return 2; }
    int segbits=argc>2?std::atoi(argv[2]):8192, rounds=argc>3?std::atoi(argv[3]):5;
    if(segbits<32 || rounds<1) return 2;
    std::vector<std::string> names;
    for(const auto& e:std::filesystem::directory_iterator(argv[1])) {
        auto ext=e.path().extension().string();
        if(ext==".jpg" || ext==".jpeg" || ext==".JPG") names.push_back(e.path().string());
    }
    std::sort(names.begin(),names.end());
    if(argc>4 && std::atoi(argv[4])>0 && size_t(std::atoi(argv[4]))<names.size()) names.resize(std::atoi(argv[4]));
    int n=names.size();
    if(!n) return 2;
    std::vector<std::vector<uint8_t>> jpeg(n), packed(n);
    std::vector<HuffImage> images(n);
    auto read_start=Clock::now();
    parallel(n,[&](int i){std::ifstream f(names[i],std::ios::binary); jpeg[i]={std::istreambuf_iterator<char>(f),{}}; packed[i].resize(jpeg[i].size()+8);});
    double read_ms=ms(read_start);
    std::vector<int> supported(n);
    parallel(n,[&](int i){supported[i]=huff_prepare(jpeg[i].data(),jpeg[i].size(),packed[i].data(),packed[i].size(),&images[i]);});
    int keep=0, unsupported=0;
    for(int i=0;i<n;++i) {
        if(supported[i]<0) {std::fprintf(stderr,"invalid JPEG: %s\n",names[i].c_str());return 3;}
        if(supported[i]) {++unsupported;continue;}
        if(keep!=i) {names[keep]=std::move(names[i]);jpeg[keep]=std::move(jpeg[i]);packed[keep]=std::move(packed[i]);images[keep]=images[i];}
        ++keep;
    }
    n=keep; names.resize(n);jpeg.resize(n);packed.resize(n);images.resize(n);
    if(!n) {std::fprintf(stderr,"no supported JPEGs (%d require fallback)\n",unsupported);return 3;}
    auto prepare=[&]{ parallel(n,[&](int i){
        int rc=huff_prepare(jpeg[i].data(),jpeg[i].size(),packed[i].data(),packed[i].size(),&images[i]);
        if(rc) {std::fprintf(stderr,"prepare %d: %s\n",rc,names[i].c_str()); std::exit(3);}
    });};
    prepare();
    std::vector<double> prep;
    for(int r=0;r<rounds;++r) {auto t=Clock::now();prepare();prep.push_back(ms(t));}
    std::vector<uint8_t> entropy;
    int segments=0; size_t stride=0;
    for(int i=0;i<n;++i) {
        auto& im=images[i]; im.offset=entropy.size();
        im.segment0=segments; im.segments=(im.bytes*8+segbits-1)/segbits; segments+=im.segments;
        entropy.insert(entropy.end(),packed[i].begin(),packed[i].begin()+im.bytes+8);
        stride=std::max(stride,size_t(256+im.width*im.height*3/2));
    }
    uint8_t* d_entropy; HuffImage* d_images; int16_t* d_out;
    CUDA(cudaMalloc(&d_entropy,entropy.size())); CUDA(cudaMalloc(&d_images,n*sizeof(HuffImage)));
    CUDA(cudaMalloc(&d_out,size_t(n)*stride*2));
    CUDA(cudaMemcpy(d_entropy,entropy.data(),entropy.size(),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_images,images.data(),n*sizeof(HuffImage),cudaMemcpyHostToDevice));
    HuffScratch scratch; CUDA(huff_alloc(&scratch,n,segments));
    auto run=[&]{CUDA(huff_decode(d_entropy,d_images,n,segbits,d_out,stride,&scratch,0));};
    run(); CUDA(cudaDeviceSynchronize());
    std::vector<int> passes(n); CUDA(cudaMemcpy(passes.data(),scratch.passes,n*sizeof(int),cudaMemcpyDeviceToHost));
    if(*std::min_element(passes.begin(),passes.end())<0) {std::fprintf(stderr,"convergence failure\n");return 4;}
    std::vector<int16_t> got(stride), reference(stride);
    size_t compared=0;
    for(int i=0;i<n;++i) {
        std::fill(reference.begin(),reference.end(),0);
        int w,h; int rc=ss_decode_coef(jpeg[i].data(),jpeg[i].size(),reference.data(),stride*2,&w,&h);
        if(rc) {std::fprintf(stderr,"CPU decoder %d: %s\n",rc,names[i].c_str());return 5;}
        CUDA(cudaMemcpy(got.data(),d_out+size_t(i)*stride,stride*2,cudaMemcpyDeviceToHost));
        size_t count=256+size_t(w)*h*3/2;
        int errors=0;
        for(size_t k=0;k<count;++k) if(got[k]!=reference[k]) {
            if(errors++<8) std::fprintf(stderr,"%s index %zu CPU=%d GPU=%d passes=%d\n",names[i].c_str(),k,reference[k],got[k],passes[i]);
        }
        if(errors) {std::fprintf(stderr,"mismatches=%d\n",errors);return 6;}
        compared+=count-256;
    }
    cudaEvent_t start,end; CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&end));
    std::vector<double> device, transfer;
    for(int r=0;r<rounds+2;++r) {
        CUDA(cudaEventRecord(start));run();CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));
        float t;CUDA(cudaEventElapsedTime(&t,start,end));if(r>=2)device.push_back(t);
    }
    uint8_t* pinned; CUDA(cudaMallocHost(&pinned,entropy.size()));std::copy(entropy.begin(),entropy.end(),pinned);
    // Cached compressed inputs, 10 CPU threads, same coefficient decoder as worker.
    std::vector<std::vector<short>> cpu_buffers(10,std::vector<short>(stride));
    std::vector<double> cpu;
    auto cpu_run=[&]{
        auto t=Clock::now(); std::atomic<int> next{0}; std::vector<std::thread> threads;
        for(int j=0;j<10;++j) threads.emplace_back([&,j]{for(int i;(i=next++)<n;){int w,h;
            if(ss_decode_coef(jpeg[i].data(),jpeg[i].size(),cpu_buffers[j].data(),stride*2,&w,&h))std::exit(7);}});
        for(auto& th:threads)th.join();return ms(t);
    };
    auto gpu_run=[&]{
        CUDA(cudaEventRecord(start));
        CUDA(cudaMemcpyAsync(d_entropy,pinned,entropy.size(),cudaMemcpyHostToDevice));run();
        CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));
        float t;CUDA(cudaEventElapsedTime(&t,start,end));return double(t);
    };
    // Alternate A/B order on the same idle node; discard one warm-up pair.
    for(int r=0;r<rounds+1;++r) {
        double a,b;
        if(r%2) {a=cpu_run();b=gpu_run();} else {b=gpu_run();a=cpu_run();}
        if(r) {cpu.push_back(a);transfer.push_back(b);}
    }
    std::printf("{\"images\":%d,\"unsupported_fallback\":%d,\"coefficients_equal\":%zu,\"segment_bits\":%d,\"segments\":%d,\"max_passes\":%d,\"mean_passes\":%.2f,\"read_ms\":%.3f,\"prepare_10threads_ms\":%.3f,\"gpu_ms\":%.3f,\"transfer_gpu_ms\":%.3f,\"cpu_10threads_ms\":%.3f}\n",
        n,unsupported,compared,segbits,segments,*std::max_element(passes.begin(),passes.end()),
        double(std::accumulate(passes.begin(),passes.end(),0))/n,read_ms,median(prep),median(device),median(transfer),median(cpu));
    CUDA(cudaFreeHost(pinned));huff_free(&scratch);cudaFree(d_entropy);cudaFree(d_images);cudaFree(d_out);
    cudaEventDestroy(start);cudaEventDestroy(end);
}
