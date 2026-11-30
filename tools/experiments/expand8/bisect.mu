// bisect.mu -- same host program, two kernels on the same 262B buffer.
// Kernel A: tools/experiments/iq3_lossless/layout.mu's calc<262> (the prior round's probe)
// Kernel B: expand8.mu's calc<3> (my probe; 5x slower for the same bytes)
#define main prior_layout_main
#include "../iq3_lossless/layout.mu"
#undef main

__device__ int sa2[128];

template <int FMT, bool DEBUG>
__global__ void mycalc(const unsigned char* w, const signed char* x, float* y, int* groups, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const size_t rs = (size_t) row * (FMT==1?4224:FMT==2?2176:FMT==3?4192:1760);
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = w + rs + (size_t) sb * (FMT==1?264:FMT==2?136:FMT==3?262:110);
        const unsigned char* xa = (const unsigned char*) x + g * 32;
        int sum = 0;
        if (FMT == 0) {
            for (int k = 0; k < 8; ++k) {
                int idx = p[2 + ib * 8 + k] | (((p[66 + ib] >> k) & 1) << 8);
                unsigned q = grid[idx];
                unsigned sg = p[74 + ib * 4 + k / 2] >> (4 * (k % 2));
                unsigned v = 0;
                for (int j = 0; j < 4; ++j) { int a = (q >> (8 * j)) & 255; if (sg & (1u << j)) a = -a; v |= unsigned(a & 255) << (8 * j); }
                sum = dot4(v, ld32(xa + k * 4), sum);
            }
        } else if (FMT == 1 || FMT == 3) {
            const unsigned char* q = p + (FMT==1?4:2) + ib * 32;
            for (int k = 0; k < 8; ++k) sum = dot4(ld32(q + k * 4), ld32(xa + k * 4), sum);
        } else {
            const unsigned char* q = p + (FMT==2?8:6) + ib * 16;
            for (int kk = 0; kk < 4; ++kk) {
                unsigned ww = ld32(q + kk * 4);
                sum = dot4(ww & 0x0F0F0F0Fu, ld32(xa + kk * 8), sum);
                sum = dot4((ww >> 4) & 0x0F0F0F0Fu, ld32(xa + kk * 8 + 4), sum);
            }
            sum = 2 * sum - 15 * sa2[g];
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


// variant: my kernel but with the prior probe's exact address expressions (no precomputed rs/xa/q)
template <int FMT, bool DEBUG>
__global__ void mycalc2(const unsigned char* w, const signed char* x, float* y, int* groups, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int g = lane; g < 128; g += 32) {
        int sb = g / 8, ib = g % 8;
        const unsigned char* p = w + ((size_t) row * 16 + sb) * (FMT==1?264:FMT==2?136:FMT==3?262:110);
        int sum = 0;
        if (FMT == 1 || FMT == 3) {
            for (int k = 0; k < 8; ++k) sum = dot4(ld32(p + (FMT==1?4:2) + ib * 32 + k * 4), ld32((const unsigned char*) x + g * 32 + k * 4), sum);
        } else {
            for (int k = 0; k < 8; ++k) sum = dot4(ld32(p + (FMT==1?4:2) + ib * 32 + k * 4), ld32((const unsigned char*) x + g * 32 + k * 4), sum);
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

int main(int argc, char** argv) {
    CK(musaSetDevice(0));
    auto raw = load(argv[1]), tab = load(argv[2]);
    if (tab.size() != 2048 || raw.size() % 1760) return 2;
    CK(musaMemcpyToSymbol(grid, tab.data(), 2048));
    const int rows = (int) (raw.size() / 1760);
    std::vector<unsigned char> e((size_t) rows * 4192);
    for (int r = 0; r < rows; ++r) {
        const unsigned char* p = raw.data() + (size_t) r * 1760;
        unsigned char* o = e.data() + (size_t) r * 4192;
        for (int sb = 0; sb < 16; ++sb) {
            const unsigned char* bp = p + sb * 110;
            unsigned char* bq = o + sb * 262;
            bq[0] = bp[0]; bq[1] = bp[1];
            for (int j = 0; j < 4; ++j) bq[258 + j] = bp[106 + j];
            for (int pos = 0; pos < 256; ++pos) {
                int k = pos / 4, j = pos % 4;
                int idx = bp[2 + k] | (((bp[66 + k / 8] >> (k % 8)) & 1) << 8);
                int v = tab[4 * idx + j];
                if (bp[74 + pos / 8] & (1u << (pos % 8))) v = -v;
                bq[2 + pos] = (unsigned char) (signed char) v;
            }
        }
    }
    unsigned char *c, *de;
    CK(musaMalloc(&c, raw.size())); CK(musaMemcpy(c, raw.data(), raw.size(), musaMemcpyHostToDevice));
    CK(musaMalloc(&de, e.size())); CK(musaMemcpy(de, e.data(), e.size(), musaMemcpyHostToDevice));
    signed char* dx; float* dy;
    CK(musaMalloc(&dx, 4096)); signed char act[4096];
    for (int i = 0; i < 4096; ++i) act[i] = (signed char) ((i * 73 + 19) % 256 - 128);
    CK(musaMemcpy(dx, act, 4096, musaMemcpyHostToDevice));
    CK(musaMalloc(&dy, (size_t) rows * 4));
    musaEvent_t a, b; CK(musaEventCreate(&a)); CK(musaEventCreate(&b));
    auto go = [&](int mode) {
        if (mode == 0) calc<110, false><<<(rows + 3) / 4, 128>>>(c, dx, dy, nullptr, rows);
        if (mode == 1) calc<262, false><<<(rows + 3) / 4, 128>>>(de, dx, dy, nullptr, rows);
        if (mode == 2) mycalc<3, false><<<(rows + 3) / 4, 128>>>(de, dx, dy, nullptr, rows);
        if (mode == 3) mycalc2<3, false><<<(rows + 3) / 4, 128>>>(de, dx, dy, nullptr, rows);
        CK(musaGetLastError());
    };
    int modes[4] = {0, 1, 2, 3};
    for (int m : modes) {
        go(m); CK(musaDeviceSynchronize());
        std::vector<double> ms;
        for (int rep = 0; rep < 12; ++rep) {
            CK(musaEventRecord(a)); go(m); CK(musaEventRecord(b));
            CK(musaEventSynchronize(b)); float v = 0; CK(musaEventElapsedTime(&v, a, b));
            if (rep >= 2) ms.push_back(v);
        }
        std::sort(ms.begin(), ms.end());
        printf("mode=%d rows=%d bytes=%zu median_ms=%.5f gbps=%.1f\n", m, rows,
               (size_t) rows * (m == 0 ? 1760 : 4192), ms[ms.size() / 2],
               (double) rows * (m == 0 ? 1760 : 4192) / ms[ms.size() / 2] / 1e6);
        fflush(stdout);
    }
    return 0;
}
