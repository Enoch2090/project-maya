// verify_exp.mu -- equivalence of the engine's new expanded-dot form against the shipped 110B path.
// 1) build the 262B layout with the engine's iq3_expand_kernel logic (d, signed int8, scales copied)
// 2) decode with the engine's NEW rows_dot_exp21 shape: blob + (size_t)((row0+r)*16 + k/8)*262,
//    q8_1 activation (xv.d + 8 words), scale nibble p[258+ib/2], d = fp16 p[0..1]
// 3) decode the packed 110B block with the reference path (grid lookup + sign bits, fixed 1/256)
// 4) compare float bits row by row
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#define CK(x) do { auto z=(x); if(z!=musaSuccess){fprintf(stderr,"runtime %s:%d %s\n",__FILE__,__LINE__,musaGetErrorString(z));exit(2);} } while(0)

__device__ unsigned grid[512];

__device__ __forceinline__ unsigned ldb32(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8) | ((unsigned) p[2] << 16) | ((unsigned) p[3] << 24);
}

// the shipped 110B decode, exactly as tools/experiments/iq3_lossless/layout.mu's calc<110>
__global__ void ref110(const unsigned char* w, const signed char* x, float* y, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = w + ((size_t) row * 16 + sb) * 110;
        int sum = 0;
        for (int k = 0; k < 8; ++k) {
            int idx = p[2 + ib * 8 + k] | (((p[66 + ib] >> k) & 1) << 8);
            unsigned q = grid[idx];
            unsigned sg = p[74 + ib * 4 + k / 2] >> (4 * (k % 2));
            unsigned v = 0;
            for (int j = 0; j < 4; ++j) { int a = (q >> (8 * j)) & 255; if (sg & (1u << j)) a = -a; v |= unsigned(a & 255) << (8 * j); }
            sum = __dp4a((int) v, (int) ldb32((const unsigned char*) x + g * 32 + k * 4), sum);
        }
        sum *= 1 + 2 * ((p[106 + ib / 2] >> (4 * (ib % 2))) & 15);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * 0.00390625f * (float) sum;
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// the lead's new rows_dot_exp21 shape: blob + integer row, q8_1 activation, 8 dp4a per 32 weights
__global__ void exp_new(const unsigned char* blob, int row0, const unsigned int* xq, const float* xd,
                        float* y, int nrows, int yoff) {
    int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= nrows) return;
    float acc = 0.0f;
    for (int k = lane; k < 128; k += 32) {
        const int ib = k % 8;
        const unsigned int* xv = xq + (size_t) k * 8;      // 8 words = 32 int8 activation values
        const uint8_t* p = blob + (size_t) ((row0 + r) * 16 + k / 8) * 262;   // <-- the new form
        int sumi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sumi = __dp4a((int) ldb32(p + 2 + ib * 32 + j * 4), (int) xv[j], sumi);
        sumi *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
        unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
        half d;
        memcpy(&d, &bits, 2);
        acc += __half2float(d) * xd[k] * (float) sumi;
    }
    for (int off = 16; off; off /= 2) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[yoff + r] = acc;
}

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
    CK(musaSetDevice(0));
    auto raw = load(argv[1]), tab = load(argv[2]);
    if (tab.size() != 2048 || raw.size() % 1760) return 2;
    const int rows = (int) (raw.size() / 1760);
    // 262B layout, built with the engine's iq3_expand_kernel logic
    std::vector<unsigned char> e((size_t) rows * 4192);
    for (int r = 0; r < rows; ++r) {
        const unsigned char* src = raw.data() + (size_t) r * 1760;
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
    // activation: same int8 vector the probes use; q8_1 words and per-32-group scale d = 1/256 exactly
    signed char act[4096];
    for (int i = 0; i < 4096; ++i) act[i] = (signed char) ((i * 73 + 19) % 256 - 128);
    std::vector<unsigned int> xq((size_t) 128 * 8);
    memcpy(xq.data(), act, 4096);
    std::vector<float> xd(128);
    for (int k = 0; k < 128; ++k) xd[k] = 1.0f / 256.0f;

    unsigned char *dc, *de;
    CK(musaMalloc(&dc, raw.size())); CK(musaMemcpy(dc, raw.data(), raw.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&de, e.size())); CK(musaMemcpy(de, e.data(), e.size(), musaMemcpyHostToDevice));
    unsigned int* dxq; float* dxd; float* dy;
    CK(musaMalloc(&dxq, xq.size() * 4)); CK(musaMemcpy(dxq, xq.data(), xq.size() * 4, musaMemcpyHostToDevice));
    CK(musaMalloc(&dxd, xd.size() * 4)); CK(musaMemcpy(dxd, xd.data(), xd.size() * 4, musaMemcpyHostToDevice));
    CK(musaMalloc(&dy, (size_t) rows * 4));
    CK(musaMemcpyToSymbol(grid, tab.data(), 2048));
    signed char* dact;
    CK(musaMalloc(&dact, 4096)); CK(musaMemcpy(dact, act, 4096, musaMemcpyHostToDevice));

    std::vector<float> yref(rows), yexp(rows, -12345.0f);
    ref110<<<(rows + 3) / 4, 128>>>(dc, dact, dy, rows);
    CK(musaDeviceSynchronize());
    CK(musaMemcpy(yref.data(), dy, rows * 4, musaMemcpyDeviceToHost));

    // the engine hands one expert's blob at a time: expert e occupies rows e*4096 .. e*4096+4095
    // gate rows 0..2047 (row0 = 0), up rows 2048..4095 (row0 = n_ff = 2048)
    for (int ex = 0; ex < rows / 4096; ++ex) {
        const unsigned char* blob = de + (size_t) ex * 4096 * 4192;
        exp_new<<<(2048 + 3) / 4, 128>>>(blob, 0, dxq, dxd, dy, 2048, ex * 4096);
        exp_new<<<(2048 + 3) / 4, 128>>>(blob, 2048, dxq, dxd, dy, 2048, ex * 4096 + 2048);
    }
    CK(musaDeviceSynchronize());
    CK(musaMemcpy(yexp.data(), dy, rows * 4, musaMemcpyDeviceToHost));
    size_t nz = 0, bad = 0;
    for (int i = 0; i < rows; ++i) {
        if (yexp[i] != 0.0f) ++nz;
        if (memcmp(&yref[i], &yexp[i], 4) != 0) {
            if (bad < 6) printf("  mismatch row=%d ref=%g exp=%g\n", i, yref[i], yexp[i]);
            ++bad;
        }
    }
    printf("verify rows=%d nonzero=%zu float_bit_mismatch=%zu\n", rows, nz, bad);
    return bad == 0 ? 0 : 3;
}
