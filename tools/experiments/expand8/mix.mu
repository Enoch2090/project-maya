// mix.mu -- pure vs mixed dispatch: how much does putting the expanded and the packed
// decode in ONE kernel (runtime branch, both paths compiled in) cost, versus two pure launches?
// Same total work: N/2 rows of expanded (262B, 4192 B/row) + N/2 rows of packed (110B, 1760 B/row).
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

__device__ unsigned grid[512];
__device__ __forceinline__ unsigned ldb32(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8) | ((unsigned) p[2] << 16) | ((unsigned) p[3] << 24);
}
__global__ void flushk(unsigned* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0x5a5a5a5au;
}

__device__ __forceinline__ float dot_exp_row(const unsigned char* e, int row, const unsigned char* x, int lane) {
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = e + ((size_t) row * 16 + sb) * 262;
        int sum = 0;
        for (int k = 0; k < 8; ++k)
            sum = __dp4a((int) ldb32(p + 2 + ib * 32 + k * 4), (int) ldb32(x + g * 32 + k * 4), sum);
        sum *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib % 2))) & 15);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * 0.00390625f * (float) sum;
    }
    return acc;
}

__device__ __forceinline__ float dot_pack_row(const unsigned char* c, int row, const unsigned char* x, int lane) {
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = c + ((size_t) row * 16 + sb) * 110;
        int sum = 0;
        for (int k = 0; k < 8; ++k) {
            int idx = p[2 + ib * 8 + k] | (((p[66 + ib] >> k) & 1) << 8);
            unsigned q = grid[idx];
            unsigned sg = p[74 + ib * 4 + k / 2] >> (4 * (k % 2));
            unsigned v = 0;
            for (int j = 0; j < 4; ++j) { int a = (q >> (8 * j)) & 255; if (sg & (1u << j)) a = -a; v |= unsigned(a & 255) << (8 * j); }
            sum = __dp4a((int) v, (int) ldb32(x + g * 32 + k * 4), sum);
        }
        sum *= 1 + 2 * ((p[106 + ib / 2] >> (4 * (ib % 2))) & 15);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * 0.00390625f * (float) sum;
    }
    return acc;
}

__device__ __forceinline__ void red(float acc, float* y, int row, int lane) {
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// pure expanded
__global__ void k_exp(const unsigned char* e, const unsigned char* x, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    red(dot_exp_row(e, row, x, lane), y, row, lane);
}
// pure packed
__global__ void k_pack(const unsigned char* c, const unsigned char* x, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    red(dot_pack_row(c, row, x, lane), y, row, lane);
}
// mixed: one kernel, both paths compiled in, runtime per-row choice
__global__ void k_mix(const unsigned char* e, const unsigned char* c, const unsigned char* x, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc;
    if (row & 1) acc = dot_pack_row(c, row / 2, x, lane);      // packed source has rows/2 rows
    else acc = dot_exp_row(e, row / 2, x, lane);               // expanded source has rows/2 rows
    red(acc, y, row, lane);
}

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
    CK(musaSetDevice(0));
    auto raw = load(argv[1]), tab = load(argv[2]);
    int tile = argc > 3 ? atoi(argv[3]) : 6;      // multiple of the 32768-row real batch
    if (tab.size() != 2048 || raw.size() % 1760) return 2;
    const int baseRows = (int) (raw.size() / 1760);
    const int rows = baseRows * tile;             // expanded rows available
    const int half = rows / 2;
    std::vector<unsigned char> e((size_t) rows * 4192);
    for (int r = 0; r < rows; ++r) {
        const unsigned char* src = raw.data() + (size_t) (r % baseRows) * 1760;
        unsigned char* o = e.data() + (size_t) r * 4192;
        for (int sb = 0; sb < 16; ++sb) {
            const unsigned char* p = src + sb * 110;
            unsigned char* q = o + sb * 262;
            q[0] = p[0]; q[1] = p[1];
            for (int i = 0; i < 4; ++i) q[258 + i] = p[106 + i];
            for (int k = 0; k < 64; ++k) {
                int idx = p[2 + k] | (((p[66 + k / 8] >> (k % 8)) & 1) << 8);
                unsigned g = ((const unsigned*) tab.data())[idx];
                for (int j = 0; j < 4; ++j) {
                    int pos = 4 * k + j;
                    int val = (int) ((g >> (8 * j)) & 0xffu);
                    q[2 + pos] = (p[74 + pos / 8] & (1 << (pos % 8))) ? (unsigned char) (-val) : (unsigned char) val;
                }
            }
        }
    }
    // packed source with the same rows (only `half` used)
    std::vector<unsigned char> c((size_t) half * 1760);
    for (int r = 0; r < half; ++r)
        memcpy(c.data() + (size_t) r * 1760, raw.data() + (size_t) (r % baseRows) * 1760, 1760);

    unsigned char *de, *dc, *dx; float* dy;
    CK(musaMalloc(&de, e.size())); CK(musaMemcpy(de, e.data(), e.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&dc, c.size())); CK(musaMemcpy(dc, c.data(), c.size(), musaMemcpyHostToDevice));
    signed char act[4096];
    for (int i = 0; i < 4096; ++i) act[i] = (signed char) ((i * 73 + 19) % 256 - 128);
    CK(musaMalloc(&dx, 4096)); CK(musaMemcpy(dx, act, 4096, musaMemcpyHostToDevice));
    CK(musaMalloc(&dy, (size_t) rows * 4));
    CK(musaMemcpyToSymbol(grid, tab.data(), 2048));
    const int fwords = 8 * 1024 * 1024;
    unsigned* dbuf; CK(musaMalloc(&dbuf, (size_t) fwords * 4));
    musaEvent_t a, b; CK(musaEventCreate(&a)); CK(musaEventCreate(&b));

    auto bench = [&](const char* name, auto&& fn, size_t bytes) {
        fn(); CK(musaDeviceSynchronize());
        std::vector<double> ms;
        for (int it = 0; it < 9; ++it) {
            flushk<<<(fwords + 1023) / 1024 / 8, 256>>>(dbuf, fwords);
            CK(musaDeviceSynchronize());
            CK(musaEventRecord(a)); fn(); CK(musaEventRecord(b));
            CK(musaEventSynchronize(b));
            float v = 0; CK(musaEventElapsedTime(&v, a, b));
            if (it >= 2) ms.push_back(v);
        }
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        printf("%-14s ms=%.4f bytes=%zu real_gbps=%.1f\n", name, med, bytes, bytes / med / 1e6);
        fflush(stdout);
    };
    const size_t bytes = (size_t) half * 4192 + (size_t) half * 1760;
    bench("two_launch", [&] {
        k_exp<<<(half + 3) / 4, 128>>>(de, (const unsigned char*) dx, dy, half);
        k_pack<<<(half + 3) / 4, 128>>>(dc, (const unsigned char*) dx, dy, half);
        CK(musaGetLastError());
    }, bytes);
    bench("mixed_1kern", [&] {
        k_mix<<<(rows + 3) / 4, 128>>>(de, dc, (const unsigned char*) dx, dy, rows);
        CK(musaGetLastError());
    }, bytes);
    bench("exp_only", [&] {   // reference: the expanded half alone
        k_exp<<<(half + 3) / 4, 128>>>(de, (const unsigned char*) dx, dy, half);
        CK(musaGetLastError());
    }, (size_t) half * 4192);
    bench("pack_only", [&] {
        k_pack<<<(half + 3) / 4, 128>>>(dc, (const unsigned char*) dx, dy, half);
        CK(musaGetLastError());
    }, (size_t) half * 1760);
    return 0;
}
