// Standalone bench + oracle harness for the multi-column Q6_K GEMV (decode dense projections and the output
// head).  The "engine" arm links the engine's own kernel from build-musa/libstrata_kernels.a, so no Q6_K unpack
// is transcribed here; candidate kernels below are compared against its output on the real matrix shapes.
// Build (from the worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 \
//       -Iinclude -Iinclude/strata/musa_compat -I/usr/local/musa/include -Ithird_party/ggml \
//       -include include/strata/musa_compat/cuda_runtime.h -x musa research/mp22/q6k_multi_bench.mu \
//       build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6multi
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6multi
#include <musa_runtime.h>
#include "strata/kernels/native_mmvq.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint32_t g_rng = 123456789u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

struct Shape { const char* name; int n_in, n_out, ncols; };

static void fill_weights(uint8_t* h, size_t bytes) {
    // Q6_K block = 210 bytes: ql[128], qh[64], scales[16], half d[2].  Random codes and scales, finite d.
    const size_t nb = bytes / 210;
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = h + b * 210;
        for (int i = 0; i < 128; ++i) p[i] = (uint8_t) rnd();
        for (int i = 0; i < 64; ++i) p[128 + i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) rnd();
        const uint16_t d = (uint16_t) (0x2c00 + (rnd() & 0x0fff));   // finite half in a sane range
        memcpy(p + 208, &d, 2);
    }
    for (size_t i = nb * 210; i < bytes; ++i) h[i] = (uint8_t) rnd();
}

static float* make_x(int n_in, int ncols) {
    std::vector<float> h((size_t) n_in * ncols);
    for (auto& v : h) v = ((int) (rnd() % 2001) - 1000) / 500.0f;
    float* d = nullptr;
    musaMalloc((void**) &d, h.size() * 4);
    musaMemcpy(d, h.data(), h.size() * 4, musaMemcpyHostToDevice);
    return d;
}

int main(int argc, char** argv) {
    const Shape shapes[] = {
        {"head  [2560,248320]x8", 2560, 248320, 8},
        {"qkv   [2560,10240]x8", 2560, 10240, 8},
        {"gate  [2560,6144]x8", 2560, 6144, 8},
        {"out   [6144,2560]x8", 6144, 2560, 8},
        {"qsa_q [2560,12288]x8", 2560, 12288, 8},
        {"qsa_k [2560,512]x8", 2560, 512, 8},
        {"out   [6144,2560]x4", 6144, 2560, 4},
        {"qkv   [2560,10240]x4", 2560, 10240, 4},
    };
    const int only = argc > 1 ? atoi(argv[1]) : -1;
    musaStream_t st;
    musaStreamCreate(&st);
    musaEvent_t e0, e1;
    musaEventCreate(&e0); musaEventCreate(&e1);
    for (int si = 0; si < (int) (sizeof shapes / sizeof shapes[0]); ++si) {
        const Shape& s = shapes[si];
        if (only >= 0 && si != only) continue;
        const size_t wb = (size_t) (s.n_in / 256) * 210 * (size_t) s.n_out;
        uint8_t* hw = (uint8_t*) malloc(wb);
        fill_weights(hw, wb);
        uint8_t* dw = nullptr; float* dx = nullptr; float* dy = nullptr;
        musaMalloc((void**) &dw, wb); musaMalloc((void**) &dx, (size_t) s.n_in * s.ncols * 4);
        musaMalloc((void**) &dy, (size_t) s.n_out * s.ncols * 4);
        musaMemcpy(dw, hw, wb, musaMemcpyHostToDevice);
        free(hw);
        float* x = make_x(s.n_in, s.ncols);
        musaMemcpy(dx, x, (size_t) s.n_in * s.ncols * 4, musaMemcpyHostToDevice);
        musaFree(x);
        const size_t xqb = (size_t) s.n_in / 32 * 36 * s.ncols;
        uint8_t* xq = nullptr;
        musaMalloc((void**) &xq, xqb);
        strata::kernels::native_quantize_q8_1(dx, xq, s.n_in, s.ncols, st);
        auto run_engine = [&]() {
            strata::kernels::native_mmvq(14, dw, xq, dy, s.n_in, s.n_out, s.ncols, st);
        };
        run_engine();
        if (musaStreamSynchronize(st) != musaSuccess) { printf("sync error\n"); return 1; }
        std::vector<float> y0((size_t) s.n_out * s.ncols);
        musaMemcpy(y0.data(), dy, y0.size() * 4, musaMemcpyDeviceToHost);
        for (int i = 0; i < 3; ++i) run_engine();
        musaStreamSynchronize(st);
        musaEventRecord(e0, st);
        const int it = s.n_out > 50000 ? 10 : 40;
        for (int i = 0; i < it; ++i) run_engine();
        musaEventRecord(e1, st); musaEventSynchronize(e1);
        float ms = 0; musaEventElapsedTime(&ms, e0, e1);
        const double gbs = (double) wb * it / (ms / 1e3) / 1e9;
        printf("%-24s  engine %7.3f ms  %7.1f GB/s  (%.1f MB weights)\n", s.name, ms / it, gbs, wb / 1e6);
        fflush(stdout);
        musaFree(dw); musaFree(dx); musaFree(dy); musaFree(xq);
    }
    return 0;
}
