// Compare the 110 B dot and the 136 B dot on ONE group, printing the integer sums.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>

#define CK(x) do { auto z = (x); if (z != musaSuccess) { \
    fprintf(stderr, "runtime %s:%d %s\n", __FILE__, __LINE__, musaGetErrorString(z)); exit(2); } } while (0)

__device__ unsigned g_grid[512];

__device__ __forceinline__ unsigned ld32(const signed char* p) { unsigned w; memcpy(&w, p, 4); return w; }

__global__ void cmp(const unsigned char* __restrict__ packed, const unsigned char* __restrict__ expanded,
                    const signed char* __restrict__ x, int* __restrict__ s110, int* __restrict__ s136,
                    int* __restrict__ sc136, int groups) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const int sb = g / 8, ib = g % 8;
    const signed char* xg = x + (size_t) g * 32;
    // 110
    int sum = 0;
    const unsigned char* p = packed + (size_t) sb * 110;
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
    s110[g] = sum;
    // 136
    const unsigned char* e = expanded + (size_t) sb * 136;
    int sumi = 0, sax = 0;
    for (int j = 0; j < 4; ++j) {
        const unsigned ww = *(const unsigned*) (e + 8 + ib * 16 + j * 4);
        sumi = __dp4a(int(ww & 0x0F0F0F0Fu), int(ld32(xg + j * 8)), sumi);
        sumi = __dp4a(int((ww >> 4) & 0x0F0F0F0Fu), int(ld32(xg + j * 8 + 4)), sumi);
    }
    for (int j = 0; j < 32; ++j) sax += int(xg[j]);
    s136[g] = 2 * sumi - 15 * sax;
    sc136[g] = 1 + 2 * ((e[4 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
}

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// host 136 expander, identical to dumpexp4's (verified byte for byte against the kernel)
static void hexp(const unsigned char* p, const unsigned* tab, unsigned char* q) {
    memset(q, 0, 136);
    q[0] = p[0]; q[1] = p[1];
    memcpy(q + 4, p + 106, 4);
    for (int pos = 0; pos < 256; ++pos) {
        int k = pos / 4, j = pos % 4;
        int idx = p[2 + k] | (((p[66 + k / 8] >> (k % 8)) & 1) << 8);
        int mag = (int) ((tab[idx] >> (8 * j)) & 0xffu);
        int v = (p[74 + pos / 8] & (1u << (pos % 8))) ? -mag : mag;
        int u = (v + 15) / 2;
        int byte = 8 + (pos / 8) * 4 + (pos % 4);
        int sh = ((pos % 8) < 4) ? 0 : 4;
        q[byte] = (unsigned char) ((q[byte] & ~(15u << sh)) | (unsigned) (u << sh));
    }
}

// host 110 dot for one group
static int h110dot(const unsigned char* p, const unsigned* tab, const signed char* xg, int ib) {
    int sum = 0;
    for (int k = 0; k < 8; ++k) {
        int idx = p[2 + ib * 8 + k] | (((p[66 + ib] >> k) & 1) << 8);
        unsigned q = tab[idx];
        unsigned signs = p[74 + ib * 4 + k / 2] >> (4 * (k % 2));
        unsigned v = 0;
        for (int j = 0; j < 4; ++j) {
            int a = int((q >> (8 * j)) & 255);
            if (signs & (1u << j)) a = -a;
            v |= unsigned(a & 255) << (8 * j);
        }
        const signed char* xx = xg + k * 4;
        for (int j = 0; j < 4; ++j) sum += int(v >> (8 * j) & 0xff) * int(xx[j]);
    }
    return sum;
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: dbgdot real110.bin grid.bin\n"); return 2; }
    CK(musaSetDevice(0));
    auto raw = load(argv[1]);
    auto gridb = load(argv[2]);
    const unsigned* tab = (const unsigned*) gridb.data();
    const int nblocks = int(raw.size() / 110);
    const int ngroups = nblocks * 8;
    CK(musaMemcpyToSymbol(g_grid, gridb.data(), 2048));

    signed char* act = new signed char[(size_t) ngroups * 32];
    for (size_t i = 0; i < (size_t) ngroups * 32; ++i) act[i] = (signed char) ((i * 73 + 19) % 256 - 128);

    // host expansion of every block
    std::vector<unsigned char> hexp_all((size_t) nblocks * 136);
    for (int b = 0; b < nblocks; ++b) hexp(raw.data() + (size_t) b * 110, tab, hexp_all.data() + (size_t) b * 136);

    unsigned char *d_p = nullptr, *d_e = nullptr;
    signed char* d_x = nullptr;
    int *d_s110 = nullptr, *d_s136 = nullptr, *d_sc = nullptr;
    CK(musaMalloc(&d_p, raw.size()));
    CK(musaMemcpy(d_p, raw.data(), raw.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&d_e, hexp_all.size()));
    CK(musaMemcpy(d_e, hexp_all.data(), hexp_all.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&d_x, (size_t) ngroups * 32));
    CK(musaMemcpy(d_x, act, (size_t) ngroups * 32, musaMemcpyHostToDevice));
    CK(musaMalloc(&d_s110, (size_t) ngroups * 4));
    CK(musaMalloc(&d_s136, (size_t) ngroups * 4));
    CK(musaMalloc(&d_sc, (size_t) ngroups * 4));
    cmp<<<(ngroups + 127) / 128, 128>>>(d_p, d_e, d_x, d_s110, d_s136, d_sc, ngroups);
    CK(musaGetLastError());
    CK(musaDeviceSynchronize());
    std::vector<int> s110(ngroups), s136(ngroups), sc(ngroups);
    CK(musaMemcpy(s110.data(), d_s110, (size_t) ngroups * 4, musaMemcpyDeviceToHost));
    CK(musaMemcpy(s136.data(), d_s136, (size_t) ngroups * 4, musaMemcpyDeviceToHost));
    CK(musaMemcpy(sc.data(), d_sc, (size_t) ngroups * 4, musaMemcpyDeviceToHost));

    printf("checking %d groups\n", ngroups);
    int shown = 0;
    for (int g = 0; g < ngroups; ++g) {
        const int sb = g / 8, ib = g % 8;
        const int href = h110dot(raw.data() + (size_t) sb * 110, (const unsigned*) gridb.data(),
                                 act + (size_t) g * 32, ib);
        if (s110[g] != href || s110[g] != s136[g]) {
            if (shown < 5) {
                printf("g=%d sb=%d ib=%d  host110=%d dev110=%d dev136=%d sc=%d\n",
                       g, sb, ib, href, s110[g], s136[g], sc[g]);
                ++shown;
            }
        }
    }
    printf("done\n");
    return 0;
}
