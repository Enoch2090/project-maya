// Standalone bit-exactness check for the 136-byte IQ3_S layout and its dot.
//
//   verify_exp4 <real110.bin> <grid.bin>
//
// Compares every row's value through (a) the packed 110 B path and (b) 136 B expand -> dot, on the FLOAT BITS.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <algorithm>

#define CK(x) do { auto z = (x); if (z != musaSuccess) { \
    fprintf(stderr, "runtime %s:%d %s\n", __FILE__, __LINE__, musaGetErrorString(z)); exit(2); } } while (0)

__device__ unsigned g_grid[512];

__device__ __forceinline__ unsigned ld32(const signed char* p) {
    unsigned w;
    memcpy(&w, p, 4);
    return w;
}

// packed 110 B block, group ib (0..7) inside it, activation words xg[0..31]
__device__ __forceinline__ float dot110(const unsigned char* p, const signed char* xg, int ib) {
    int sum = 0;
    for (int k = 0; k < 8; ++k) {
        const int idx = int(p[2 + ib * 8 + k]) | ((int(p[66 + ib] >> k) & 1) << 8);
        unsigned q = g_grid[idx];
        unsigned signs = p[74 + ib * 4 + k / 2] >> (4 * (k % 2));
        unsigned v = 0;
        for (int j = 0; j < 4; ++j) {
            int a = int((q >> (8 * j)) & 255);
            if (signs & (1u << j)) a = -a;
            v |= unsigned(a & 255) << (8 * j);
        }
        sum = __dp4a(int(v), int(ld32(xg + k * 4)), sum);
    }
    sum *= 1 + 2 * ((p[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);   // the block scale, as the probe applies it
    unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
    half d;
    memcpy(&d, &bits, 2);
    return __half2float(d) * (1.0f / 256.0f) * float(sum);
}

// 136 B expander, same code as the engine's iq3_expand4_kernel
__global__ void expand4(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, int nb) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const unsigned char* p = src + (size_t) b * 110;
    unsigned char* q = dst + (size_t) b * 136;
    q[0] = p[0];
    q[1] = p[1];
    q[2] = 0;
    q[3] = 0;
    for (int i = 0; i < 4; ++i) q[4 + i] = p[106 + i];
    // value `pos` of the 256: byte (pos/8)*4 + (pos%4), low nibble when (pos%8) < 4
    for (int pos = 0; pos < 256; ++pos) {
        const int k = pos / 4, j = pos % 4;
        const int idx = int(p[2 + k]) | ((int(p[66 + k / 8] >> (k % 8)) & 1) << 8);
        const int val = int((g_grid[idx] >> (8 * j)) & 0xffu);
        const int sval = (p[74 + pos / 8] & (1 << (pos % 8))) ? -val : val;
        const unsigned nib = unsigned((sval + 15) / 2);
        const int off = 8 + (pos / 8) * 4 + (pos % 4);
        if ((pos % 8) < 4) q[off] = (unsigned char) (nib & 0x0fu);
        else q[off] = (unsigned char) ((q[off] & 0x0fu) | (unsigned char) (nib << 4));
    }
}

__device__ __forceinline__ float dot136(const unsigned char* p, const signed char* xg, int ib) {
    int sumi = 0, sax = 0;
    const unsigned char* base = p + 8 + ib * 16;
    for (int j = 0; j < 4; ++j) {
        const unsigned ww = *(const unsigned*) (base + j * 4);
        sumi = __dp4a(int(ww & 0x0F0F0F0Fu), int(ld32(xg + j * 8)), sumi);
        sumi = __dp4a(int((ww >> 4) & 0x0F0F0F0Fu), int(ld32(xg + j * 8 + 4)), sumi);
    }
    for (int j = 0; j < 32; ++j) sax += int(xg[j]);
    sumi = 2 * sumi - 15 * sax;
    sumi *= 1 + 2 * ((p[4 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
    unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
    half d;
    memcpy(&d, &bits, 2);
    return __half2float(d) * (1.0f / 256.0f) * float(sumi);
}

__global__ void run(const unsigned char* __restrict__ packed, const unsigned char* __restrict__ expanded,
                    const signed char* __restrict__ x, float* __restrict__ y110, float* __restrict__ y136,
                    int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float a = 0.0f, b = 0.0f;
    for (int sb = 0; sb < 16; ++sb)
        for (int ib = 0; ib < 8; ++ib) {
            const signed char* xg = x + (size_t) (sb * 8 + ib) * 32;   // THIS group's 32 values
            a += dot110(packed + (size_t) row * 1760 + (size_t) sb * 110, xg, ib);
            b += dot136(expanded + (size_t) row * 2176 + (size_t) sb * 136, xg, ib);
        }
    y110[row] = a;
    y136[row] = b;
}

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: verify_exp4 real110.bin grid.bin\n"); return 2; }
    CK(musaSetDevice(0));
    auto raw = load(argv[1]);
    auto grid = load(argv[2]);
    if (grid.size() != 2048) { fprintf(stderr, "grid.bin is %zu bytes, want 2048\n", grid.size()); return 2; }
    if (raw.size() % 1760) { fprintf(stderr, "raw is %zu bytes, not whole rows\n", raw.size()); return 2; }
    const int rows = int(raw.size() / 1760);
    CK(musaMemcpyToSymbol(g_grid, grid.data(), 2048));

    signed char act[4096];
    for (int i = 0; i < 4096; ++i) act[i] = (signed char) ((i * 73 + 19) % 256 - 128);

    unsigned char *d_packed = nullptr, *d_exp = nullptr;
    signed char* d_x = nullptr;
    float *d_y110 = nullptr, *d_y136 = nullptr;
    CK(musaMalloc(&d_packed, raw.size()));
    CK(musaMemcpy(d_packed, raw.data(), raw.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&d_exp, size_t(rows) * 16 * 136));
    const int nb = int(raw.size() / 110);
    expand4<<<(nb + 255) / 256, 256>>>(d_packed, d_exp, nb);
    CK(musaGetLastError());
    CK(musaMalloc(&d_x, 4096));
    CK(musaMemcpy(d_x, act, 4096, musaMemcpyHostToDevice));
    CK(musaMalloc(&d_y110, size_t(rows) * 4));
    CK(musaMalloc(&d_y136, size_t(rows) * 4));
    run<<<(rows + 127) / 128, 128>>>(d_packed, d_exp, d_x, d_y110, d_y136, rows);
    CK(musaGetLastError());
    CK(musaDeviceSynchronize());

    std::vector<float> h110(rows), h136(rows);
    CK(musaMemcpy(h110.data(), d_y110, size_t(rows) * 4, musaMemcpyDeviceToHost));
    CK(musaMemcpy(h136.data(), d_y136, size_t(rows) * 4, musaMemcpyDeviceToHost));

    long long bit_diff = 0;
    double worst = 0.0;
    int first = -1;
    for (int i = 0; i < rows; ++i) {
        unsigned ua, ub;
        memcpy(&ua, &h110[i], 4);
        memcpy(&ub, &h136[i], 4);
        if (ua != ub) {
            ++bit_diff;
            if (first < 0) first = i;
            const double rel = std::fabs(double(h110[i]) - double(h136[i])) /
                               std::max(1e-9, std::fabs(double(h110[i])));
            worst = std::max(worst, rel);
        }
    }
    printf("verify_exp4 rows=%d bit_mismatch=%lld worst_rel=%.3e first=%d\n", rows, bit_diff, worst, first);
    if (first >= 0) printf("  row %d: 110 %.9g   136 %.9g\n", first, h110[first], h136[first]);
    return bit_diff == 0 ? 0 : 1;
}
