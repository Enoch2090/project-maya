// expand8.mu -- independent probe for 8-card expansion formats (no engine code).
// Formats (per 256-weight block):
//   0 F110  shipped IQ3_S: d(2) + idx(64) + idxhi(8) + sign(32) + scale(4) = 110, stride 1760
//   1 F262a expanded:      d(2) + pad(2) + int8(256) + scale(4) = 264, stride 4224
//   2 F134a 4-bit align:   d(2) + pad(2) + scale(4) + nibble(128) = 136, stride 2176
//   3 F262u expanded raw:  d(2) + int8(256) + scale(4) = 262, stride 4192
//   4 F134u 4-bit raw:     d(2) + scale(4) + nibble(128) = 134, stride 2144
// 4-bit code: u = (v+15)/2 in 0..15, so v = 2u-15 exactly (v = signed grid value, odd).
// Unpack: byte holds two u; (w & 0x0F0F0F0F) and ((w>>4)&0x0F0F0F0F) are two dp4a operands.
// v = 2u-15 makes the block sum need 2*sum(a*u) - 15*sum(a); sum(a) per 32-group is
// precomputed once per token (same activation vector for every row), so 2 extra ALU ops
// per 32 weights and the integer sum is bit-identical to the 110B path.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>

#define CK(x) do { auto z=(x); if(z!=musaSuccess){fprintf(stderr,"runtime %s:%d %s\n",__FILE__,__LINE__,musaGetErrorString(z));exit(2);} } while(0)

static const int kBlockBytes[5]  = {110, 264, 136, 262, 134};
static const int kRowBytes[5]    = {1760, 4224, 2176, 4192, 2144};
static const int kWeightOff[5]   = {2, 4, 0, 2, 0};   // int8 payload offset (0 = special)
static const int kScaleOff[5]    = {106, 260, 4, 258, 2};
static const int kNibOff[5]      = {0, 0, 8, 0, 6};

__device__ unsigned grid[512];   // IQ3_S grid: 4 packed int8 magnitudes per 9-bit index
__device__ int sa[128];          // activation sum per 32-weight group

__device__ __forceinline__ unsigned ld32(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8) | ((unsigned) p[2] << 16) | ((unsigned) p[3] << 24);
}
__device__ __forceinline__ int dot4(unsigned a, unsigned b, int s) { return __dp4a((int) a, (int) b, s); }

template <int FMT, bool DEBUG>
__global__ void calc(const unsigned char* w, const signed char* x, float* y, int* groups, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = w + ((size_t) row * 16 + sb) * (FMT==1?264:FMT==2?136:FMT==3?262:110);
        int sum = 0;
        if (FMT == 0) {
            for (int k = 0; k < 8; ++k) {
                int idx = p[2 + ib * 8 + k] | (((p[66 + ib] >> k) & 1) << 8);
                unsigned q = grid[idx];
                unsigned sg = p[74 + ib * 4 + k / 2] >> (4 * (k % 2));
                unsigned v = 0;
                for (int j = 0; j < 4; ++j) { int a = (q >> (8 * j)) & 255; if (sg & (1u << j)) a = -a; v |= unsigned(a & 255) << (8 * j); }
                sum = dot4(v, ld32((const unsigned char*) x + g * 32 + k * 4), sum);
            }
        } else if (FMT == 1 || FMT == 3) {
            for (int k = 0; k < 8; ++k)
                sum = dot4(ld32(p + (FMT==1?4:2) + ib * 32 + k * 4), ld32((const unsigned char*) x + g * 32 + k * 4), sum);
        } else {
            for (int kk = 0; kk < 4; ++kk) {
                unsigned ww = ld32(p + (FMT==2?8:6) + ib * 16 + kk * 4);
                sum = dot4(ww & 0x0F0F0F0Fu, ld32((const unsigned char*) x + g * 32 + kk * 8), sum);
                sum = dot4((ww >> 4) & 0x0F0F0F0Fu, ld32((const unsigned char*) x + g * 32 + kk * 8 + 4), sum);
            }
            sum = 2 * sum - 15 * sa[g];
        }
        sum *= 1 + 2 * ((p[(FMT==0?106:FMT==1?260:FMT==2?4:FMT==3?258:2) + ib / 2] >> (4 * (ib % 2))) & 15);
        if (DEBUG) groups[(size_t) row * 128 + g] = sum;
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * 0.00390625f * (float) sum;
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

__global__ void flushk(unsigned* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0x5a5a5a5au;
}

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// host conversion from one 110-byte block to every layout
static void convert(const unsigned char* p, const unsigned char* tab, unsigned char* out[5]) {
    memcpy(out[0], p, 110);
    for (int t = 1; t < 5; ++t) { out[t][0] = p[0]; out[t][1] = p[1]; }
    memset(out[1] + 2, 0, 2);
    memset(out[2] + 2, 0, 2);
    memcpy(out[1] + 260, p + 106, 4);
    memcpy(out[2] + 4,   p + 106, 4);
    memcpy(out[3] + 258, p + 106, 4);
    memcpy(out[4] + 2,   p + 106, 4);
    for (int pos = 0; pos < 256; ++pos) {
        int k = pos / 4, j = pos % 4;
        int idx = p[2 + k] | (((p[66 + k / 8] >> (k % 8)) & 1) << 8);
        int mag = tab[4 * idx + j];
        int v = (p[74 + pos / 8] & (1u << (pos % 8))) ? -mag : mag;
        out[1][4 + pos] = (unsigned char) (signed char) v;
        out[3][2 + pos] = (unsigned char) (signed char) v;
        int u = (v + 15) / 2;
        int byte = (pos / 8) * 4 + (pos % 4), sh = ((pos % 8) < 4) ? 0 : 4;
        out[2][8 + byte] = (unsigned char) ((out[2][8 + byte] & ~(15u << sh)) | (unsigned) (u << sh));
        out[4][6 + byte] = (unsigned char) ((out[4][6 + byte] & ~(15u << sh)) | (unsigned) (u << sh));
    }
}

struct Bench { int fmt, rows, launches; };

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "bench";
    const char* rawpath = argc > 2 ? argv[2] : "../iq3_lossless/real110.bin";
    const char* gridpath = argc > 3 ? argv[3] : "../iq3_lossless/grid.bin";
    int tile = argc > 4 ? atoi(argv[4]) : 6;
    CK(musaSetDevice(0));
    auto raw = load(rawpath), tab = load(gridpath);
    if (tab.size() != 2048 || raw.size() % 1760 != 0) { fprintf(stderr, "bad inputs\n"); return 2; }
    const int baseRows = (int) (raw.size() / 1760);
    const int rows = baseRows * tile;
    std::vector<unsigned char> host[5];
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < 5; ++t) host[t].resize((size_t) rows * kRowBytes[t]);
    for (int r = 0; r < rows; ++r) {
        const unsigned char* p = raw.data() + (size_t) (r % baseRows) * 1760;
        unsigned char* o[5];
        for (int t = 0; t < 5; ++t) o[t] = host[t].data() + (size_t) r * kRowBytes[t];
        convert(p, tab.data(), o);
    }
    double conv_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("host_build rows=%d tile=%d ms=%.1f f262=%.1fMB f134=%.1fMB\n", rows, tile, conv_ms,
           (double) rows * 4192 / 1e6, (double) rows * 2144 / 1e6);

    signed char act[4096];
    for (int i = 0; i < 4096; ++i) act[i] = (signed char) ((i * 73 + 19) % 256 - 128);
    int hsa[128];
    for (int g = 0; g < 128; ++g) { int s = 0; for (int j = 0; j < 32; ++j) s += act[g * 32 + j]; hsa[g] = s; }
    CK(musaMemcpyToSymbol(grid, tab.data(), 2048));
    CK(musaMemcpyToSymbol(sa, hsa, sizeof hsa));
    signed char* dx; float* dy; int* dg;
    CK(musaMalloc(&dx, 4096)); CK(musaMemcpy(dx, act, 4096, musaMemcpyHostToDevice));
    CK(musaMalloc(&dy, (size_t) rows * 4));
    const int checkRows = std::min(rows, baseRows);
    CK(musaMalloc(&dg, (size_t) checkRows * 128 * 4));
    unsigned char* dev[5];
    for (int t = 0; t < 5; ++t) {
        CK(musaMalloc(&dev[t], host[t].size()));
        CK(musaMemcpy(dev[t], host[t].data(), host[t].size(), musaMemcpyHostToDevice));
    }
    musaEvent_t e0, e1;
    CK(musaEventCreate(&e0)); CK(musaEventCreate(&e1));
    auto launch = [&](int fmt, int nrows, bool debug) {
        dim3 g((nrows + 3) / 4);
        if (debug) {
            if (fmt == 0) calc<0, true><<<g, 128>>>(dev[0], dx, dy, dg, nrows);
            if (fmt == 1) calc<1, true><<<g, 128>>>(dev[1], dx, dy, dg, nrows);
            if (fmt == 2) calc<2, true><<<g, 128>>>(dev[2], dx, dy, dg, nrows);
            if (fmt == 3) calc<3, true><<<g, 128>>>(dev[3], dx, dy, dg, nrows);
            if (fmt == 4) calc<4, true><<<g, 128>>>(dev[4], dx, dy, dg, nrows);
        } else {
            if (fmt == 0) calc<0, false><<<g, 128>>>(dev[0], dx, dy, nullptr, nrows);
            if (fmt == 1) calc<1, false><<<g, 128>>>(dev[1], dx, dy, nullptr, nrows);
            if (fmt == 2) calc<2, false><<<g, 128>>>(dev[2], dx, dy, nullptr, nrows);
            if (fmt == 3) calc<3, false><<<g, 128>>>(dev[3], dx, dy, nullptr, nrows);
            if (fmt == 4) calc<4, false><<<g, 128>>>(dev[4], dx, dy, nullptr, nrows);
        }
        CK(musaGetLastError());
    };

    if (strcmp(mode, "check") == 0) {
        std::vector<int> ref((size_t) checkRows * 128), cur(ref.size());
        std::vector<float> out(checkRows), refout;
        launch(0, checkRows, true);
        CK(musaDeviceSynchronize());
        CK(musaMemcpy(ref.data(), dg, ref.size() * 4, musaMemcpyDeviceToHost));
        CK(musaMemcpy(out.data(), dy, checkRows * 4, musaMemcpyDeviceToHost));
        refout = out;
        { size_t nz = 0; double s0 = 0; for (int i = 0; i < checkRows; ++i) { if (out[i] != 0.0f) ++nz; s0 += std::fabs(out[i]); }
          printf("  f110_nonzero=%zu/%d sum_abs=%.6g sample=%g %g %g\n", nz, checkRows, s0, out[0], out[1 % checkRows], out[2 % checkRows]); }
        int rc = 0;
        for (int fmt = 1; fmt < 5; ++fmt) {
            launch(fmt, checkRows, true);
            CK(musaDeviceSynchronize());
            CK(musaMemcpy(cur.data(), dg, cur.size() * 4, musaMemcpyDeviceToHost));
            CK(musaMemcpy(out.data(), dy, checkRows * 4, musaMemcpyDeviceToHost));
            size_t ni = 0, nf = 0;
            int shown = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (ref[i] != cur[i]) { ++ni; if (shown < 6) { printf("  mm row=%zu g=%zu ref=%d cur=%d\n", i / 128, i % 128, ref[i], cur[i]); ++shown; } }
            }
            for (int i = 0; i < checkRows; ++i) { nf += memcmp(&refout[i], &out[i], 4) != 0; if (!std::isfinite(out[i])) return 3; }
            printf("check fmt=%d rows=%d groups=%zu int_mismatch=%zu float_bit_mismatch=%zu\n",
                   fmt, checkRows, ref.size(), ni, nf);
            if (ni || nf) rc = 3;
        }
        return rc;
    }

    const int fwords = 8 * 1024 * 1024;
    unsigned* dbuf; CK(musaMalloc(&dbuf, (size_t) fwords * 4));
    Bench cases[] = {
        {0, 4096, 1}, {1, 4096, 1}, {2, 4096, 1}, {3, 4096, 1}, {4, 4096, 1},
        {0, 32768, 1}, {1, 32768, 1}, {2, 32768, 1}, {3, 32768, 1}, {4, 32768, 1},
        {0, 32768, 6}, {1, 32768, 6}, {2, 32768, 6}, {3, 32768, 6}, {4, 32768, 6},
        {0, 196608, 6}, {1, 196608, 6}, {2, 196608, 6}, {3, 196608, 6}, {4, 196608, 6},
    };
    printf("bench_note: rows=32768 is one layer's 8 experts gate+up; launches=6 is 6 layers of one card\n");
    for (auto& c : cases) {
        if ((size_t) c.rows * c.launches > (size_t) rows) { printf("skip fmt=%d rows=%d launches=%d\n", c.fmt, c.rows, c.launches); continue; }
        std::vector<double> ms;
        for (int it = 0; it < 9; ++it) {
            if (getenv("NOFLUSH") == nullptr) { flushk<<<(fwords + 1023) / 1024 / 8, 256>>>(dbuf, fwords); CK(musaDeviceSynchronize()); }
            CK(musaEventRecord(e0));
            for (int l = 0; l < c.launches; ++l) launch(c.fmt, c.rows, false);
            CK(musaEventRecord(e1));
            CK(musaEventSynchronize(e1));
            float v = 0; CK(musaEventElapsedTime(&v, e0, e1));
            if (it >= 2) ms.push_back(v);
        }
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        size_t bytes = (size_t) c.rows * c.launches * kRowBytes[c.fmt];
        printf("bench fmt=%d rows=%d launches=%d bytes=%zu ms=%.5f gbps=%.1f\n",
               c.fmt, c.rows, c.launches, bytes, med, bytes / med / 1e6);
        fflush(stdout);
    }
    return 0;
}
