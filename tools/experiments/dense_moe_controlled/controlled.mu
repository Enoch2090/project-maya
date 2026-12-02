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


struct Controlled { MoeCase c; float* gu; void* dense_h; MvJob jobs[8]; };
static void dots(void* p) {
 auto& z=*(Controlled*)p;
 if(!mv(z.jobs,8,nullptr)) {fprintf(stderr,"mv rejected\n");exit(2);}
}
static void post(void* p) {
 auto& z=*(Controlled*)p;
 for(int e=0;e<8;e++) swiglu_q8(z.gu+e*4096,z.gu+e*4096+2048,10.f,2048,(char*)z.dense_h+e*64*36,nullptr);
}
static void dense_full(void* p) {dots(p);post(p);}
static float half_float(unsigned short h) {
 int sign=h>>15, exp=(h>>10)&31, m=h&1023;
 float v=exp?ldexpf(1.f+m/1024.f,exp-15):ldexpf(m/1024.f,-14);
 return sign?-v:v;
}
int main() {
 for(int type: {14,21}) {
 Controlled z{}; z.c=make_case(type,2048);
 std::vector<float> act(4096);for(int i=0;i<4096;i++)act[i]=sinf(i*0.127f)*0.03f+cosf(i*0.019f)*0.01f;
 float* ax;cudaMalloc((void**)&ax,4096*sizeof(float));cudaMemcpy(ax,act.data(),4096*sizeof(float),cudaMemcpyHostToDevice);quantize_q8_1(ax,z.c.xq,4096,nullptr);cudaFree(ax);
 cudaMalloc((void**)&z.gu,8*4096*sizeof(float));cudaMalloc(&z.dense_h,8*64*36);
 size_t per=2ull*2048*row_bytes(type,4096);
 for(int e=0;e<8;e++) {auto& j=z.jobs[e];j.w=(char*)z.c.pool+e*per;j.xq=z.c.xq;j.y=z.gu+e*4096;j.type=type;j.n_in=4096;j.n_out=4096;}
 moe_body(&z.c);dense_full(&z);cudaDeviceSynchronize();ck("controlled outputs");
 std::vector<unsigned char>a(8*64*36),b(a.size());
 cudaMemcpy(a.data(),z.c.hq,a.size(),cudaMemcpyDeviceToHost);cudaMemcpy(b.data(),z.dense_h,b.size(),cudaMemcpyDeviceToHost);
 size_t mismatch=0;double maxerr=0,maxval=0;size_t nonzero=0;
 for(size_t i=0;i<a.size();i++)mismatch+=a[i]!=b[i];
 for(size_t i=0;i<a.size();i+=36) {
 float da=half_float(a[i]|(a[i+1]<<8)),db=half_float(b[i]|(b[i+1]<<8));
 for(int j=0;j<32;j++){float va=da*(signed char)a[i+4+j],vb=db*(signed char)b[i+4+j];nonzero+=va!=0;maxerr=std::max(maxerr,(double)fabsf(va-vb));maxval=std::max(maxval,(double)fabsf(va));}
 }
 printf("check type=%d byte_mismatch=%zu max_abs=%g max_value=%g nonzero=%zu\n",type,mismatch,maxerr,maxval,nonzero);
 if(!nonzero || !std::isfinite(maxerr) || maxerr>0.02*(1+maxval))return 3;
 for(int order: {0,1,1,0,2,3}) { int mode=order;
 auto fn=mode==0?moe_body:mode==1?dense_full:mode==2?dots:post;
 void* arg=mode==0?(void*)&z.c:(void*)&z;
 printf("begin type=%d mode=%d\n",type,mode);
 Stat t=timeit(fn,arg,30,5,false,nullptr,0,nullptr);
 moe_body(&z.c);dense_full(&z);cudaDeviceSynchronize();
 cudaMemcpy(a.data(),z.c.hq,a.size(),cudaMemcpyDeviceToHost);cudaMemcpy(b.data(),z.dense_h,b.size(),cudaMemcpyDeviceToHost);
 size_t changed=0;for(size_t ii=0;ii<a.size();ii++)changed+=a[ii]!=b[ii];
 printf("repeat_check type=%d mismatch=%zu\n",type,changed);if(changed)return 4;
 printf("controlled type=%d mode=%s med_ms=%.6f min_ms=%.6f Gval_s=%.3f weight_MB=%.6f\n",type,mode==0?"moe_full":mode==1?"dense_full":mode==2?"dense_dot":"post_only",t.med,t.mn,mode==3?0:134217728./(t.med*1e6),z.c.bytes/1e6);
 }
 cudaFree(z.gu);cudaFree(z.dense_h);free_case(z.c);
 }
 printf("launch_errors=%d\n",launch_errors());return launch_errors()!=0;
}
