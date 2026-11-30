// tools/experiments/nonmoe8/reduce_probe.cu - the collectives a layer-parallel decode needs, measured the way the
// engine actually pays for them: PIPELINED (the host enqueues N of them back to back and syncs once), not one
// host round trip each.  A per-iteration host sync measures the host's latency, not the GPU's cost, and overstates
// it by 2-3x on this machine.
//
//   hop          device 0 -> pinned -> device 1, the engine's 64 KB residual hand-off (D2H + event + H2D)
//   bar          a K-way barrier: each device records an event, device 0 waits on all of them, then a null kernel
//   red_xfer     the K-way 16 KB gather into device 0's accumulator planes (peer access), transfers only
//   red_full     the same plus the K-plane sum kernel on device 0 (what a layer's reduce costs)
//   red_jitter   red_full with device 1's contribution delayed by a ~100 us busy kernel (barrier jitter amplification)
//
//   reduce_probe [n_dev]
// Prints "name,us_median,us_min,us_max" per line.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                       \
    do {                                                                            \
        const cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                                     \
            std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x,         \
                         cudaGetErrorString(e_));                                    \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

namespace {

constexpr int kEmb = 4096;                      // n_embd: one layer's FFN / attention output
constexpr size_t kHopBytes = 4 * kEmb * 4;      // hc(4) x n_embd floats = 64 KB, the engine's residual hop
constexpr int kIters = 500;

__global__ void sum_planes(const float* a, float* out, int k, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int p = 0; p < k; ++p) s += a[(size_t) p * n + i];
    out[i] = s;
}

__global__ void spin_us(long long cycles) {   // burn ~cycles so a device can be made late on purpose
    long long t = clock64();
    while (clock64() - t < cycles) {
    }
}

struct Dev {
    cudaStream_t s{};
    cudaEvent_t ev{};
    float* buf = nullptr;
    float* hop_d = nullptr;
    float* hop_h = nullptr;
};

double med(std::vector<double> v, double* mn, double* mx) {
    std::sort(v.begin(), v.end());
    *mn = v.front();
    *mx = v.back();
    return v[v.size() / 2];
}

void report(const char* name, std::vector<double>& us) {
    double mn = 0, mx = 0;
    const double m = med(us, &mn, &mx);
    std::printf("%s,%.1f,%.1f,%.1f\n", name, m, mn, mx);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    int nvis = 0;
    CK(cudaGetDeviceCount(&nvis));
    const int K = argc > 1 ? std::max(2, std::atoi(argv[1])) : 2;
    std::fprintf(stderr, "reduce_probe: %d visible, K = %d\n", nvis, K);
    if (nvis < K) return 2;
    std::vector<Dev> d((size_t) K);
    for (int i = 0; i < K; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaStreamCreate(&d[(size_t) i].s));
        CK(cudaEventCreateWithFlags(&d[(size_t) i].ev, cudaEventDisableTiming));
        CK(cudaMalloc((void**) &d[(size_t) i].buf, kEmb * sizeof(float)));
        CK(cudaMemsetAsync(d[(size_t) i].buf, i + 1, kEmb * sizeof(float), d[(size_t) i].s));
        CK(cudaMalloc((void**) &d[(size_t) i].hop_d, kHopBytes));
        CK(cudaHostAlloc((void**) &d[(size_t) i].hop_h, kHopBytes, cudaHostAllocPortable));
    }
    bool p2p = true;
    for (int i = 1; i < K; ++i) {
        int can = 0;
        cudaDeviceCanAccessPeer(&can, 0, i);
        if (!can) { p2p = false; continue; }
        CK(cudaSetDevice(i));
        const cudaError_t e = cudaDeviceEnablePeerAccess(0, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            std::fprintf(stderr, "reduce_probe: peer %d->0: %s\n", i, cudaGetErrorString(e));
            cudaGetLastError();
            p2p = false;
        }
    }
    std::fprintf(stderr, "reduce_probe: peer access: %s\n", p2p ? "yes" : "no");

    // ---- 1. the 64 KB hop, pipelined: the host enqueues kIters hop pairs and syncs once
    {
        std::vector<double> us;
        for (int it = 0; it < kIters; ++it) {
            CK(cudaSetDevice(0));
            CK(cudaMemcpyAsync(d[0].hop_h, d[0].hop_d, kHopBytes, cudaMemcpyDeviceToHost, d[0].s));
            CK(cudaEventRecord(d[0].ev, d[0].s));
            CK(cudaSetDevice(1));
            CK(cudaStreamWaitEvent(d[1].s, d[0].ev, 0));
            CK(cudaMemcpyAsync(d[1].hop_d, d[0].hop_h, kHopBytes, cudaMemcpyHostToDevice, d[1].s));
        }
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaSetDevice(1));
        CK(cudaStreamSynchronize(d[1].s));
        const double one = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        us.assign((size_t) kIters, one);
        report("hop64k", us);
    }

    // ---- 2. the K-way barrier, pipelined: K events, device 0 waits on all, a null kernel
    {
        CK(cudaSetDevice(0));
        std::vector<double> us;
        for (int it = 0; it < kIters; ++it) {
            for (int i = 0; i < K; ++i) {
                CK(cudaSetDevice(i));
                CK(cudaEventRecord(d[(size_t) i].ev, d[(size_t) i].s));
            }
            CK(cudaSetDevice(0));
            for (int i = 1; i < K; ++i) CK(cudaStreamWaitEvent(d[0].s, d[(size_t) i].ev, 0));
        }
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaStreamSynchronize(d[0].s));
        us.assign((size_t) kIters,
                  std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters);
        report("bar", us);
    }

    if (!p2p) {
        std::printf("red_xfer,NA,NA,NA\nred_full,NA,NA,NA\nred_jitter,NA,NA,NA\n");
        return 0;
    }
    // ---- 3. the layer reduce: each device writes its 16 KB into device 0's accumulator plane, device 0 sums
    float* acc = nullptr;
    float* out = nullptr;
    CK(cudaSetDevice(0));
    CK(cudaMalloc((void**) &acc, (size_t) K * kEmb * sizeof(float)));
    CK(cudaMalloc((void**) &out, kEmb * sizeof(float)));
    std::vector<double> us;
    for (int it = 0; it < kIters; ++it) {
        for (int i = 0; i < K; ++i) {
            if (i == 0) continue;   // device 0's plane is written by its own copy below
            CK(cudaSetDevice(i));
            CK(cudaMemcpyAsync((char*) acc + (size_t) i * kEmb * sizeof(float), d[(size_t) i].buf,
                               kEmb * sizeof(float), cudaMemcpyDeviceToDevice, d[(size_t) i].s));
            CK(cudaEventRecord(d[(size_t) i].ev, d[(size_t) i].s));
        }
        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(acc, d[0].buf, kEmb * sizeof(float), cudaMemcpyDeviceToDevice, d[0].s));
        for (int i = 1; i < K; ++i) CK(cudaStreamWaitEvent(d[0].s, d[(size_t) i].ev, 0));
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaStreamSynchronize(d[0].s));
        us.assign((size_t) kIters,
                  std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters);
        report("red_xfer", us);
    }
    // ... plus the sum kernel (grid sized for n_embd)
    us.clear();
    for (int it = 0; it < kIters; ++it) {
        for (int i = 1; i < K; ++i) {
            CK(cudaSetDevice(i));
            CK(cudaMemcpyAsync((char*) acc + (size_t) i * kEmb * sizeof(float), d[(size_t) i].buf,
                               kEmb * sizeof(float), cudaMemcpyDeviceToDevice, d[(size_t) i].s));
            CK(cudaEventRecord(d[(size_t) i].ev, d[(size_t) i].s));
        }
        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(acc, d[0].buf, kEmb * sizeof(float), cudaMemcpyDeviceToDevice, d[0].s));
        for (int i = 1; i < K; ++i) CK(cudaStreamWaitEvent(d[0].s, d[(size_t) i].ev, 0));
        sum_planes<<<8, 512, 0, d[0].s>>>(acc, out, K, kEmb);
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaStreamSynchronize(d[0].s));
        us.assign((size_t) kIters,
                  std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters);
        report("red_full", us);
    }
    // ---- 4. jitter: device 1 is made ~100 us late in EVERY iteration (a barrier turns that into a full stall)
    {
        long long cycles = 0;
        {
            CK(cudaSetDevice(1));
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            spin_us<<<1, 1, 0, d[1].s>>>(100000000);   // probe: time 1e8 cycles
            CK(cudaEventRecord(a, d[1].s));
            spin_us<<<1, 1, 0, d[1].s>>>(10000000);
            CK(cudaEventRecord(b, d[1].s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            // 1e7 cycles took ms -> cycles for 0.1 ms
            cycles = (long long) (1e7 * 0.1 / (double) ms);
            std::fprintf(stderr, "reduce_probe: a 100 us spin = %lld cycles\n", cycles);
        }
        us.clear();
        for (int it = 0; it < kIters; ++it) {
            CK(cudaSetDevice(1));
            spin_us<<<1, 1, 0, d[1].s>>>(cycles);
            CK(cudaMemcpyAsync((char*) acc + (size_t) 1 * kEmb * sizeof(float), d[1].buf, kEmb * sizeof(float),
                               cudaMemcpyDeviceToDevice, d[1].s));
            CK(cudaEventRecord(d[1].ev, d[1].s));
            CK(cudaSetDevice(0));
            CK(cudaMemcpyAsync(acc, d[0].buf, kEmb * sizeof(float), cudaMemcpyDeviceToDevice, d[0].s));
            for (int i = 1; i < K; ++i) CK(cudaStreamWaitEvent(d[0].s, d[(size_t) i].ev, 0));
            sum_planes<<<8, 512, 0, d[0].s>>>(acc, out, K, kEmb);
        }
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaStreamSynchronize(d[0].s));
        us.assign((size_t) kIters,
                  std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters);
        report("red_jitter", us);
    }
    for (int i = 0; i < K; ++i) {
        CK(cudaSetDevice(i));
        cudaFree(d[(size_t) i].buf);
        cudaFree(d[(size_t) i].hop_d);
        cudaFreeHost(d[(size_t) i].hop_h);
        cudaEventDestroy(d[(size_t) i].ev);
        cudaStreamDestroy(d[(size_t) i].s);
    }
    CK(cudaSetDevice(0));
    cudaFree(acc);
    cudaFree(out);
    return 0;
}
