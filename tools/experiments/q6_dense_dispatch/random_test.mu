// /tmp/r52_probe.cu - R52: per-VALUE speed of Q6_K in the engine's own MoE gate/up launch (8 experts,
// one launch a layer, 32-row blocks), against IQ3_S at the same geometry and against bigger launches.
//
// Nothing is reimplemented: the probe calls strata::kernels::glmf::moe_gate_up() - the public entry the engine's
// token path calls - on a fake expert pool laid out the way the engine's blobs are ([gate | up] rows per expert).
// The launch, its grid (n_ff/32, k), its block shape and its template dispatch are the engine's own binary
// (libstrata_kernels.a, src/kernels/cuda/glm_fast.cu).  Timing is one cudaEvent pair around each launch, median
// of N reps - the same method as R51's launch-timed table.
//
// Modes:
//   moe   : k=8 experts, production shape n_embd=4096, n_ff=2048 (the layer's launch, 110 MB Q6_K / 57.7 MB IQ3_S)
//   sweep : k=8, n_ff = 2048..32768, i.e. launch sizes 57.7 MB .. 1.76 GB, both formats, same kernel family
//   dense : one Q6_K mv() job of ~660 MB - R51's dense number (265 G values/s), re-measured by this harness
// Env: MAYA_HIP_EXPERTS_LEGACY=1 forces every type onto the legacy kernel (the same-kernel A/B of IQ3_S).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include "strata/kernels/glm_fast.hpp"

using namespace strata::kernels::glmf;

static const int kNIn = 4096;   // n_embd
static const int kK = 8;        // experts a token routes to = the launch's grid.y

static const char* tname(int t) {
    switch (t) {
        case 14: return "Q6_K  ";
        case 21: return "IQ3_S ";
        case 23: return "IQ4_XS ";
        case 13: return "Q5_K   ";
        case 12: return "Q4_K   ";
        case 8: return "Q8_0   ";
        default: return "?      ";
    }
}

static void ck(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "!! CUDA error after %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- weights: the same bytes the engine's blob holds, filled with a constant pattern (bandwidth does not care)
// Block sizes come from the engine's own row_bytes(); d is the super-block scale, a half.  We set it to 2^-5 so the
// dequantised values are ordinary numbers instead of whatever a constant byte pattern would read as.
static void fill_weights(uint8_t* h, int type, size_t bytes) {
    std::memset(h, 0x3c, bytes);
    const size_t bs = row_bytes(type, 256);
    const size_t off = (type == 14) ? bs - 2 : 0;   // Q6_K: d last; IQ3_S: d first
    const size_t nblk = bytes / bs;
    for (size_t i = 0; i < nblk; ++i) {
        h[i * bs + off] = 0x00;
        h[i * bs + off + 1] = 0x28;   // 0x2800 = 2^-5
    }
}

// a Q6_K pattern whose every 6-bit code is 63 (> 32), scale 1: the gate sum is strongly POSITIVE, so the
// swiglu cannot underflow to 0 and h must be nonzero if the kernel really computed its dot
static void fill_pos_q6k(uint8_t* h, size_t bytes) {
    std::memset(h, 0, bytes);
    const size_t bs = row_bytes(14, 256);   // 210
    for (size_t i = 0; i + bs <= bytes; i += bs) {
        std::memset(h + i, 0xFF, 192);      // ql[128] + qh[64]
        std::memset(h + i + 192, 0x01, 16); // scales = 1
        h[i + 208] = 0x00; h[i + 209] = 0x28;
    }
}

__global__ void nop_kernel(int* sink) { if (threadIdx.x == 0xffffff) *sink = 1; }

struct NopCase { int blocks, threads; int* sink; };
static void nop_body(void* p) {
    NopCase* c = (NopCase*) p;
    nop_kernel<<<c->blocks, c->threads>>>(c->sink);
}

static void fill_act(uint8_t* h, size_t bytes) {
    std::memset(h, 0x10, bytes);
    for (size_t i = 0; i + 36 <= bytes; i += 36) {   // block_q8_1: d, s, 32 int8
        h[i] = 0x00; h[i + 1] = 0x28;                 // d = 2^-5
        h[i + 2] = 0x00; h[i + 3] = 0x4c;             // s = 1
    }
}

// L2 eviction between reps: read a 1 GB buffer, keep one value alive so nothing is dropped
__global__ void flush_kernel(const int4* p, size_t n, int* sink) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) blockDim.x * gridDim.x;
    int acc = 0;
    for (; i < n; i += stride) {
        int4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345) *sink = acc;
}

struct Stat { double med, mn, sum; int n; };
static Stat timeit(void (*body)(void*), void* arg, int reps, int warm, bool flush, int4* fbuf, size_t fn, int* sink) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < warm; ++i) body(arg);
    cudaDeviceSynchronize();
    std::vector<double> v;
    v.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        if (flush) {   // evict L2 outside the timed interval
            flush_kernel<<<1024, 256>>>(fbuf, fn, sink);
        }
        cudaEventRecord(a);
        body(arg);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        v.push_back((double) ms); printf("sample,%.9g\n",ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(v.begin(), v.end());
    Stat s;
    s.med = v[v.size() / 2];
    s.mn = v.front();
    double t = 0;
    for (double x : v) t += x;
    s.sum = t / (double) v.size();
    s.n = (int) v.size();
    return s;
}

struct MoeCase {
    int type = 14;
    int n_ff = 2048;
    void* pool = nullptr;
    void* plan_ptr = nullptr;
    void* xq = nullptr;
    void* hq = nullptr;
    size_t bytes = 0;
};

static void moe_body(void* p) {
    MoeCase* c = (MoeCase*) p;
    MoeDev d{};
    d.plan_ptr = (unsigned long long*) c->plan_ptr;
    moe_gate_up(c->type, d, kK, kNIn, c->n_ff, 10.0f, c->xq, c->hq, nullptr, 0, nullptr, 0, nullptr, nullptr);
}

static MoeCase make_case(int type, int n_ff) {
    MoeCase c;
    c.type = type;
    c.n_ff = n_ff;
    const size_t rb = row_bytes(type, kNIn);
    const size_t per = 2ull * (size_t) n_ff * rb;      // gate rows then up rows of one expert
    c.bytes = per * (size_t) kK;
    uint8_t* host = (uint8_t*) std::malloc(c.bytes);
    fill_weights(host, type, c.bytes);
    void* pool = nullptr;
    if (cudaMalloc(&pool, c.bytes) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc %zu failed\n", c.bytes); std::exit(1); }
    cudaMemcpy(pool, host, c.bytes, cudaMemcpyHostToDevice);
    std::free(host);
    c.pool = pool;
    unsigned long long* ph = (unsigned long long*) std::malloc(sizeof(unsigned long long) * kK);
    for (int e = 0; e < kK; ++e) ph[e] = (unsigned long long) ((uint8_t*) pool + (size_t) e * per);
    cudaMalloc(&c.plan_ptr, sizeof(unsigned long long) * kK);
    cudaMemcpy(c.plan_ptr, ph, sizeof(unsigned long long) * kK, cudaMemcpyHostToDevice);
    std::free(ph);
    const size_t xq_bytes = (size_t) (kNIn / 32) * 36;
    uint8_t* xh = (uint8_t*) std::malloc(xq_bytes);
    fill_act(xh, xq_bytes);
    cudaMalloc(&c.xq, xq_bytes);
    cudaMemcpy(c.xq, xh, xq_bytes, cudaMemcpyHostToDevice);
    std::free(xh);
    // h holds n_ff values an expert, as q8_1 blocks
    const size_t hq_bytes = (size_t) kK * (size_t) (n_ff / 32) * 36;
    cudaMalloc(&c.hq, hq_bytes);
    cudaMemset(c.hq, 0, hq_bytes);
    ck("make_case");
    return c;
}

static void free_case(MoeCase& c) {
    cudaFree(c.pool);
    cudaFree(c.plan_ptr);
    cudaFree(c.xq);
    cudaFree(c.hq);
}

static void moe_row(int type, int n_ff, int reps, bool flush, int4* fbuf, size_t fn, int* sink) {
    MoeCase c = make_case(type, n_ff);
    Stat s = timeit(moe_body, &c, reps, 5, flush, fbuf, fn, sink);
    const double vals = 2.0 * (double) n_ff * (double) kNIn * (double) kK;
    const double gbs = (double) c.bytes / (s.med * 1e6);
    const double gval = vals / (s.med * 1e6);
    // the launch must have written h (a launch that never ran would pass for a fast one)
    std::vector<uint8_t> hbuf((size_t) kK * (size_t) (n_ff / 32) * 36);
    cudaMemcpy(hbuf.data(), c.hq, hbuf.size(), cudaMemcpyDeviceToHost);
    size_t nz = 0;
    for (uint8_t b : hbuf) nz += (b != 0);
    std::printf("moe,%-6s,%6d,%8.1f,%8.3f,%8.3f,%8.1f,%8.1f,%6zu\n",
                tname(type), n_ff, (double) c.bytes / 1e6, s.med, s.mn, gbs, gval, nz);
    std::fflush(stdout);
    free_case(c);
}

// a launch whose plan points at nothing: the launch floor (no weight read at all)
static void moe_null(int type, int n_ff, int reps) {
    MoeCase c = make_case(type, n_ff);
    cudaMemset(c.plan_ptr, 0, sizeof(unsigned long long) * kK);
    Stat s = timeit(moe_body, &c, reps, 5, false, nullptr, 0, nullptr);
    std::printf("null,%-6s,%6d,%8.1f,%8.4f,%8.4f,%8.1f,%8.1f,%6d\n",
                tname(type), n_ff, (double) c.bytes / 1e6, s.med, s.mn,
                (double) c.bytes / (s.med * 1e6), 0.0, 0);
    std::fflush(stdout);
    free_case(c);
}

// ---- dense: one Q6_K mv() job over ~660 MB (R51's dense projection number, same harness)
struct MvCase {
    void* w = nullptr;
    void* xq = nullptr;
    float* y = nullptr;
    int n_out = 0;
    int n_in = 0;
    size_t bytes = 0;
};
static void mv_body(void* p) {
    MvCase* c = (MvCase*) p;
    MvJob j{};
    j.w = c->w;
    j.xq = c->xq;
    j.y = c->y;
    j.type = 14;
    j.n_in = c->n_in;
    j.n_out = c->n_out;
    j.ncol = 1;
    mv(&j, 1, nullptr);
}

static void dense_row(int type, double target_bytes, int reps) {
    const size_t rb = row_bytes(type, kNIn);
    MvCase c;
    c.n_in = kNIn;
    c.n_out = (int) (target_bytes / (double) rb);
    c.bytes = rb * (size_t) c.n_out;
    uint8_t* host = (uint8_t*) std::malloc(c.bytes);
    fill_weights(host, type, c.bytes);
    cudaMalloc(&c.w, c.bytes);
    cudaMemcpy(c.w, host, c.bytes, cudaMemcpyHostToDevice);
    std::free(host);
    const size_t xq_bytes = (size_t) (kNIn / 32) * 36;
    uint8_t* xh = (uint8_t*) std::malloc(xq_bytes);
    fill_act(xh, xq_bytes);
    cudaMalloc(&c.xq, xq_bytes);
    cudaMemcpy(c.xq, xh, xq_bytes, cudaMemcpyHostToDevice);
    std::free(xh);
    cudaMalloc((void**)&c.y, sizeof(float) * (size_t) c.n_out);
    ck("dense alloc");
    Stat s = timeit(mv_body, &c, reps, 5, false, nullptr, 0, nullptr);
    const double vals = (double) c.n_out * (double) c.n_in;
    std::printf("dense,%-6s,%6d,%8.1f,%8.3f,%8.3f,%8.1f,%8.1f,%6d\n",
                tname(type), c.n_out, (double) c.bytes / 1e6, s.med, s.mn,
                (double) c.bytes / (s.med * 1e6), vals / (s.med * 1e6), c.n_out);
    std::fflush(stdout);
    cudaFree(c.w);
    cudaFree(c.xq);
    cudaFree(c.y);
}




static float hf(unsigned h){int e=(h>>10)&31,m=h&1023;float x=e?ldexpf(1.f+m/1024.f,e-15):ldexpf(m/1024.f,-14);return h&32768?-x:x;}
static float weight(const unsigned char* b,int i){
 int n=i/128,l=i%32,q=(i%128)/32;const unsigned char* lo=b+n*64;const unsigned char* hi=b+128+n*32;
 int low=q==0?(lo[l]&15):q==1?(lo[l+32]&15):q==2?(lo[l]>>4):(lo[l+32]>>4);
 int code=(low|(((hi[l]>>(q*2))&3)<<4))-32;
 int scale=(signed char)b[192+n*8+l/16+q*2];return hf(b[208]|(b[209]<<8))*scale*code;
}
int main(){
 auto c=make_case(14,2048);cudaFree(c.pool);c.bytes=c.bytes*3/2;cudaMalloc(&c.pool,c.bytes);float* scratch;cudaMalloc((void**)&scratch,8*4096*4);
 std::vector<unsigned char>w(c.bytes);unsigned seed=173;
 auto rnd=[&](){seed=1664525*seed+1013904223;return seed;};
 // All Q6 code bytes and signed per-group scales are legal. Finite positive superblock scales.
 for(auto& b:w)b=rnd()>>24;
 for(size_t off=0;off<w.size();off+=210){w[off+208]=0;w[off+209]=0x18;}
 cudaMemcpy(c.pool,w.data(),w.size(),cudaMemcpyHostToDevice);
 std::vector<float>x(4096);float* xf;cudaMalloc((void**)&xf,4096*4);
 void *a,*b;cudaMalloc(&a,8*64*36);cudaMalloc(&b,8*64*36);
 unsigned long long plans[8];size_t per=c.bytes/8;
 std::vector<unsigned char>ha(8*64*36),hb(ha.size());
 float rw[8]={0.01f,0.04f,0.08f,0.12f,0.15f,0.17f,0.19f,0.24f};float *dpw,*oa,*ob;int *cf;
 cudaMalloc((void**)&dpw,sizeof(rw));cudaMemcpy(dpw,rw,sizeof(rw),cudaMemcpyHostToDevice);
 cudaMalloc((void**)&oa,4096*4);cudaMalloc((void**)&ob,4096*4);cudaMalloc((void**)&cf,4);cudaMemset(cf,0,4);

 int* skip;cudaMalloc((void**)&skip,4);
 for(float amp:{0.f,0.001f,0.1f,10.f})for(float limit:{0.1f,1.f,10.f})for(int mask:{0,85,255}) {
 for(int i=0;i<4096;i++)x[i]=amp*(int(rnd()%2001)-1000)/1000.f;
 cudaMemcpy(xf,x.data(),4096*4,cudaMemcpyHostToDevice);quantize_q8_1(xf,c.xq,4096,nullptr);
 for(int e=0;e<8;e++)plans[e]=(mask&(1<<e))?0:(unsigned long long)((char*)c.pool+e*per);
 cudaMemcpy(c.plan_ptr,plans,sizeof(plans),cudaMemcpyHostToDevice);
 for(int sk:{0,1}){
 cudaMemcpy(skip,&sk,4,cudaMemcpyHostToDevice);set_skip(skip);
 MoeDev md{};md.plan_ptr=(unsigned long long*)c.plan_ptr;md.q6_gu=scratch;md.plan_w=dpw;md.cpu_flag=cf;
 cudaMemset(a,0x5a,ha.size());cudaMemset(b,0x5a,hb.size());
 setenv("MAYA_GLM_Q6_DENSE_GU","0",1);moe_gate_up(14,md,8,4096,2048,limit,c.xq,a,nullptr,0,nullptr,0,nullptr,nullptr);
 setenv("MAYA_GLM_Q6_DENSE_GU","1",1);moe_gate_up(14,md,8,4096,2048,limit,c.xq,b,nullptr,0,nullptr,0,nullptr,nullptr);
 cudaDeviceSynchronize();ck("random compare");cudaMemcpy(ha.data(),a,ha.size(),cudaMemcpyDeviceToHost);cudaMemcpy(hb.data(),b,hb.size(),cudaMemcpyDeviceToHost);
 size_t mismatch=0; if(sk)for(size_t i=0;i<ha.size();i++)if(ha[i]!=0x5a || hb[i]!=0x5a){printf("skip wrote hq\n");return 7;}for(size_t i=0;i<ha.size();i++){int e=i/(64*36);mismatch+=ha[i]!=hb[i];}
 if(!sk){
 std::vector<unsigned char> xh(128*36);std::vector<float> gh(8*4096);
 cudaMemcpy(xh.data(),c.xq,xh.size(),cudaMemcpyDeviceToHost);cudaMemcpy(gh.data(),scratch,gh.size()*4,cudaMemcpyDeviceToHost);
 for(int e=0;e<8;e++)for(int row:{0,17,2048,4095}) {
 double sum=0;
 if(plans[e])for(int i=0;i<4096;i++){
 const auto* ab=xh.data()+(i/32)*36;float xv=hf(ab[0]|(ab[1]<<8))*(signed char)ab[4+i%32];
 const auto* wb=w.data()+e*per+row*3360+(i/256)*210;
 sum+=weight(wb,i%256)*xv;
 }
 float got=gh[e*4096+row];if(!std::isfinite(got)||fabs(sum-got)>1e-4*(1+fabs(sum))){printf("CPU mismatch e=%d row=%d ref=%g got=%g\n",e,row,sum,got);return 5;}
 }
 }

 cudaMemset(oa,0x5a,4096*4);cudaMemset(ob,0x5a,4096*4);
 moe_down(14,md,8,4096,2048,2ull*2048*3360,a,nullptr,oa,nullptr);
 moe_down(14,md,8,4096,2048,2ull*2048*3360,b,nullptr,ob,nullptr);
 cudaDeviceSynchronize();std::vector<float>ya(4096),yb(4096);
 cudaMemcpy(ya.data(),oa,4096*4,cudaMemcpyDeviceToHost);cudaMemcpy(yb.data(),ob,4096*4,cudaMemcpyDeviceToHost);
 if(sk){const auto* aa=(unsigned char*)ya.data();const auto* bb=(unsigned char*)yb.data();for(int i=0;i<4096*4;i++)if(aa[i]!=0x5a || bb[i]!=0x5a){printf("skip wrote ffn\n");return 8;}} size_t final_diff=0;for(int i=0;i<4096;i++)final_diff+=memcmp(&ya[i],&yb[i],4)!=0;
 if(final_diff){printf("ffn_mismatch=%zu\n",final_diff);return 6;}
 printf("amp=%g limit=%g null_mask=%d skip=%d mismatch=%zu\n",amp,limit,mask,sk,mismatch);fflush(stdout);if(mismatch)return 3;
 }}
 
 set_skip(nullptr);
 for(int e=0;e<8;e++)plans[e]=(unsigned long long)((char*)c.pool+e*per);
 cudaMemcpy(c.plan_ptr,plans,sizeof(plans),cudaMemcpyHostToDevice);
 MoeDev bench{};bench.plan_ptr=(unsigned long long*)c.plan_ptr;bench.q6_gu=scratch;
 for(int mode:{0,1,1,0}){
 setenv("MAYA_GLM_Q6_DENSE_GU",mode?"1":"0",1);
 std::vector<float> times;cudaEvent_t ev0,ev1;cudaEventCreate(&ev0);cudaEventCreate(&ev1);
 for(int rep=-5;rep<30;rep++){
 cudaEventRecord(ev0);moe_gate_up(14,bench,8,4096,2048,10.f,c.xq,b,nullptr,0,nullptr,0,nullptr,nullptr);
 cudaEventRecord(ev1);cudaEventSynchronize(ev1);float ms;cudaEventElapsedTime(&ms,ev0,ev1);if(rep>=0){times.push_back(ms);printf("timing mode=%d sample=%d ms=%.9g\n",mode,rep,ms);}}
 std::sort(times.begin(),times.end());printf("benchmark mode=%d med_ms=%.9g\n",mode,times[15]);cudaEventDestroy(ev0);cudaEventDestroy(ev1);
 }
 printf("launch_errors=%d\n",launch_errors());return launch_errors()!=0;
}
