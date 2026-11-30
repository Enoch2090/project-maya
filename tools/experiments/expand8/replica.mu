// replica.mu -- engine's rows_dot_exp21 layout/loop, outside the engine.
// Data: 262-byte blocks, row = 16 blocks x 262 = 4192 B, per expert gate rows then up rows
// (real110.bin already has expert-gate-then-up order), tiled to a 288-expert pool.
// Variants:
//   A  literal engine form: p = rows[r] + (size_t)(k/8)*262 ; ib = k%8 ; read p+2+ib*32+j*4
//   B  my probe form:       sb = g/8, ib = g%8, p = base + sb*262 (loop var g)
//   C  hoisted pointers:    base2 = base + sb*262; q = base2 + 2 + ib*32; read q + j*4
// All three do 8 dp4a + one int scale mul + one fp16 d mul + one activation-scale mul per 32 weights.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <chrono>
#include <algorithm>
#define CK(x) do { auto z=(x); if(z!=musaSuccess){fprintf(stderr,"runtime %s:%d %s\n",__FILE__,__LINE__,musaGetErrorString(z));exit(2);} } while(0)

static const int kBlock = 262, kRow = 4192;

__global__ void flushk(unsigned* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0x5a5a5a5au;
}

__device__ __forceinline__ unsigned ldu32(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8) | ((unsigned) p[2] << 16) | ((unsigned) p[3] << 24);
}

// one warp per row; each lane handles 4 of the 128 32-value groups
template <int VAR>
__global__ void dot_exp(const unsigned char* w, const unsigned int* xq, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const unsigned char* base = w + (size_t) row * kRow;
    const unsigned char* rows1[1] = {base};
    float acc = 0.0f;
    if (VAR == 0) {   // literal engine form
        for (int k = lane; k < 128; k += 32) {
            const int ib = k % 8;
            const unsigned char* p = rows1[0] + (size_t) (k / 8) * 262;
            const unsigned int* xv = xq + (size_t) k * 8;
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi = __dp4a((int) ldu32(p + 2 + ib * 32 + j * 4), (int) xv[j], sumi);
            sumi *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
            half d;
            memcpy(&d, &bits, 2);
            acc += __half2float(d) * (1.0f / 256.0f) * (float) sumi;
        }
    } else if (VAR == 1) {   // my probe form
        for (int g = lane; g < 128; g += 32) {
            const int sb = g / 8, ib = g % 8;
            const unsigned char* p = base + (size_t) sb * 262;
            const unsigned int* xv = xq + (size_t) g * 8;
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi = __dp4a((int) ldu32(p + 2 + ib * 32 + j * 4), (int) xv[j], sumi);
            sumi *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
            half d;
            memcpy(&d, &bits, 2);
            acc += __half2float(d) * (1.0f / 256.0f) * (float) sumi;
        }
    } else {   // hoisted pointers
        for (int g = lane; g < 128; g += 32) {
            const int sb = g / 8, ib = g % 8;
            const unsigned char* pb = base + sb * 262;
            const unsigned char* q = pb + 2 + ib * 32;
            const unsigned int* xv = xq + (size_t) g * 8;
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi = __dp4a((int) ldu32(q + j * 4), (int) xv[j], sumi);
            sumi *= 1 + 2 * ((pb[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            unsigned short bits = (unsigned short) (pb[0] | (pb[1] << 8));
            half d;
            memcpy(&d, &bits, 2);
            acc += __half2float(d) * (1.0f / 256.0f) * (float) sumi;
        }
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}


__device__ __forceinline__ unsigned ld32b(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8) | ((unsigned) p[2] << 16) | ((unsigned) p[3] << 24);
}
// var 3: literal copy of expand8.mu's FMT=3 branch (the 539 GB/s measurement)
__global__ void dot_probe(const unsigned char* w, const signed char* x, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = w + ((size_t) row * 16 + sb) * 262;
        int sum = 0;
        for (int k = 0; k < 8; ++k)
            sum = __dp4a((int) ld32b(p + 2 + ib * 32 + k * 4), (int) ld32b((const unsigned char*) x + g * 32 + k * 4), sum);
        sum *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib % 2))) & 15);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * 0.00390625f * (float) sum;
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}


// var 4: same as var1 but the row base is NOT hoisted out of the loop
__global__ void dot_v4(const unsigned char* w, const unsigned int* xq, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        const int sb = g / 8, ib = g % 8;
        const unsigned char* p = w + ((size_t) row * 16 + sb) * 262;
        const unsigned int* xv = xq + (size_t) g * 8;
        int sumi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sumi = __dp4a((int) ldu32(p + 2 + ib * 32 + j * 4), (int) xv[j], sumi);
        sumi *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * (1.0f / 256.0f) * (float) sumi;
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}
// var 5: row base hoisted (like var1) but the inner loop is NOT unrolled
__global__ void dot_v5(const unsigned char* w, const unsigned int* xq, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const unsigned char* base = w + (size_t) row * 4192;
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        const int sb = g / 8, ib = g % 8;
        const unsigned char* p = base + (size_t) sb * 262;
        const unsigned int* xv = xq + (size_t) g * 8;
        int sumi = 0;
        for (int j = 0; j < 8; ++j) sumi = __dp4a((int) ldu32(p + 2 + ib * 32 + j * 4), (int) xv[j], sumi);
        sumi *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * (1.0f / 256.0f) * (float) sumi;
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
    CK(musaSetDevice(0));
    auto raw = load(argv[1]), tab = load(argv[2]);
    int tile = argc > 3 ? atoi(argv[3]) : 36;
    if (tab.size() != 2048 || raw.size() % 1760) return 2;
    const int baseRows = (int) (raw.size() / 1760);
    const int rows = baseRows * tile;
    std::vector<unsigned char> host((size_t) rows * kRow);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rows; ++r) {
        const unsigned char* src = raw.data() + (size_t) (r % baseRows) * 1760;
        unsigned char* o = host.data() + (size_t) r * kRow;
        for (int sb = 0; sb < 16; ++sb) {
            const unsigned char* bp = src + sb * 110;
            unsigned char* bq = o + sb * kBlock;
            bq[0] = bp[0]; bq[1] = bp[1];
            for (int i = 0; i < 4; ++i) bq[258 + i] = bp[106 + i];
            for (int pos = 0; pos < 256; ++pos) {
                int k = pos / 4, j = pos % 4;
                int idx = bp[2 + k] | (((bp[66 + k / 8] >> (k % 8)) & 1) << 8);
                int v = tab[4 * idx + j];
                if (bp[74 + pos / 8] & (1u << (pos % 8))) v = -v;
                bq[2 + pos] = (unsigned char) (signed char) v;
            }
        }
    }
    printf("host_build rows=%d bytes=%.2fGB ms=%.1f\n", rows, (double) host.size() / 1e9,
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    unsigned char* dw; float* dy;
    CK(musaMalloc(&dw, host.size()));
    CK(musaMemcpy(dw, host.data(), host.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&dy, (size_t) rows * 4));
    std::vector<unsigned int> hx((size_t) 128 * 8);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0x01020304u * (unsigned int) ((i * 37 + 11) & 0xff);
    unsigned int* dx;
    CK(musaMalloc(&dx, hx.size() * 4));
    CK(musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice));
    const int fwords = 8 * 1024 * 1024;
    unsigned* dbuf;
    CK(musaMalloc(&dbuf, (size_t) fwords * 4));
    musaEvent_t a, b;
    CK(musaEventCreate(&a)); CK(musaEventCreate(&b));
    const int blk = 128;
    for (int var : {0, 6, 7, 3}) {
        auto launch = [&] {
            if (var == 0) dot_exp<0><<<(rows + 3) / 4, blk>>>(dw, dx, dy, rows);
            if (var == 1) dot_exp<1><<<(rows + 3) / 4, blk>>>(dw, dx, dy, rows);
            if (var == 2) dot_exp<2><<<(rows + 3) / 4, blk>>>(dw, dx, dy, rows);
            if (var == 3) dot_probe<<<(rows + 3) / 4, blk>>>(dw, (const signed char*) dx, dy, rows);
            if (var == 6) dot_v4<<<(rows + 3) / 4, blk>>>(dw, dx, dy, rows);
            if (var == 7) dot_v5<<<(rows + 3) / 4, blk>>>(dw, dx, dy, rows);
            CK(musaGetLastError());
        };
        launch(); CK(musaDeviceSynchronize());
        std::vector<double> ms;
        for (int it = 0; it < 9; ++it) {
            flushk<<<(fwords + 1023) / 1024 / 8, 256>>>(dbuf, fwords);
            CK(musaDeviceSynchronize());
            CK(musaEventRecord(a)); launch(); CK(musaEventRecord(b));
            CK(musaEventSynchronize(b));
            float v = 0; CK(musaEventElapsedTime(&v, a, b));
            if (it >= 2) ms.push_back(v);
        }
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        size_t bytes = (size_t) rows * kRow;
        printf("replica var=%d rows=%d bytes=%zu ms=%.4f gbps=%.1f\n", var, rows, bytes, med, bytes / med / 1e6);
        fflush(stdout);
    }
    return 0;
}
