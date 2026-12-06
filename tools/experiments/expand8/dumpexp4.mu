// Dump one 110-byte block's 136-byte expansion from (a) the probe's host formula and (b) our device kernel.
#include <musa_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>

#define CK(x) do { auto z = (x); if (z != musaSuccess) { \
    fprintf(stderr, "runtime %s:%d %s\n", __FILE__, __LINE__, musaGetErrorString(z)); exit(2); } } while (0)

__device__ unsigned g_grid[512];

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

static std::vector<unsigned char> load(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: dumpexp4 real110.bin grid.bin\n"); return 2; }
    CK(musaSetDevice(0));
    auto raw = load(argv[1]);
    auto gridb = load(argv[2]);
    const unsigned* tab = (const unsigned*) gridb.data();
    const int blocks = int(raw.size() / 110);

    unsigned char* d_src = nullptr;
    unsigned char* d_dst = nullptr;
    CK(musaMalloc(&d_src, raw.size()));
    CK(musaMemcpy(d_src, raw.data(), raw.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&d_dst, size_t(blocks) * 136));
    CK(musaMemcpyToSymbol(g_grid, gridb.data(), 2048));
    expand4<<<(blocks + 255) / 256, 256>>>(d_src, d_dst, blocks);
    CK(musaGetLastError());
    CK(musaDeviceSynchronize());
    std::vector<unsigned char> dev(size_t(blocks) * 136);
    CK(musaMemcpy(dev.data(), d_dst, dev.size(), musaMemcpyDeviceToHost));

    // the probe's own host formula (expand8.mu convert(), out[2] = 136 B)
    for (int b = 0; b < 3 && b < blocks; ++b) {
        const unsigned char* p = raw.data() + (size_t) b * 110;
        unsigned char host[136];
        memset(host, 0, sizeof host);
        host[0] = p[0];
        host[1] = p[1];
        memcpy(host + 4, p + 106, 4);
        for (int pos = 0; pos < 256; ++pos) {
            int k = pos / 4, j = pos % 4;
            int idx = p[2 + k] | (((p[66 + k / 8] >> (k % 8)) & 1) << 8);
            int mag = (int) ((tab[idx] >> (8 * j)) & 0xffu);
            int v = (p[74 + pos / 8] & (1u << (pos % 8))) ? -mag : mag;
            int u = (v + 15) / 2;
            int byte = 8 + (pos / 8) * 4 + (pos % 4);
            int sh = ((pos % 8) < 4) ? 0 : 4;
            host[byte] = (unsigned char) ((host[byte] & ~(15u << sh)) | (unsigned) (u << sh));
        }
        int diff = 0, firstd = -1;
        for (int i = 0; i < 136; ++i)
            if (host[i] != dev[(size_t) b * 136 + i]) { ++diff; if (firstd < 0) firstd = i; }
        printf("block %d: host-vs-device byte_diff=%d first=%d\n", b, diff, firstd);
        if (firstd >= 0) {
            printf("  bytes %d..%d\n   host  :", firstd, firstd + 7);
            for (int i = firstd; i < firstd + 8 && i < 136; ++i) printf(" %02x", host[i]);
            printf("\n   device:");
            for (int i = firstd; i < firstd + 8 && i < 136; ++i) printf(" %02x", dev[(size_t) b * 136 + i]);
            printf("\n");
        }
    }
    return 0;
}
