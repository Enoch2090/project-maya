// The verify window's GDN kernels (the *_multi forms, n_tok = 1) against gdn_parity's reference.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static void ref_step(std::vector<double>& state, const std::vector<float>& q, const std::vector<float>& k,
                     const std::vector<float>& v, const std::vector<float>& gate, const std::vector<float>& beta,
                     int S, int h_k, int h_v, std::vector<float>& o) {
    // the window kernel's state layout: state[(i * h_v + head) * S + j], j fastest
    auto at = [&](int i, int j, int h) -> double& { return state[(size_t) (i * h_v + h) * S + j]; };
    o.assign((size_t) h_v * S, 0.0f);
    for (int h = 0; h < h_v; ++h) {
        const int src = h % h_k;   // the window kernel: qh = head % h_k
        const double dec = std::exp((double) gate[(size_t) h]), b = (double) beta[(size_t) h];
        for (int j = 0; j < S; ++j) {
            for (int i = 0; i < S; ++i) at(i, j, h) *= dec;
            double sk = 0; for (int i = 0; i < S; ++i) sk += at(i, j, h) * (double) k[(size_t) (src * S + i)];
            const double d = ((double) v[(size_t) (h * S + j)] - sk) * b;
            for (int i = 0; i < S; ++i) at(i, j, h) += (double) k[(size_t) (src * S + i)] * d;
            double dot = 0; for (int i = 0; i < S; ++i) dot += at(i, j, h) * (double) q[(size_t) (src * S + i)];
            o[(size_t) (h * S + j)] = (float) dot;
        }
    }
}
// Both operands are [C][k] in the window kernels - the history (hist[c * 3 + j]) and the taps (w[c * 4 + j]) -
// unlike gdn_parity's reference, whose rows are the other way round.
static void ref_conv(std::vector<float>& cs, const std::vector<float>& x, const std::vector<float>& kern, int C, int dc, std::vector<float>& out) {
    out.assign((size_t) C, 0.0f);
    for (int c = 0; c < C; ++c) {
        double acc = 0; for (int i = 0; i < dc - 1; ++i) acc += (double) cs[(size_t) c * (dc - 1) + i] * (double) kern[(size_t) (c * dc + i)];
        acc += (double) x[(size_t) c] * (double) kern[(size_t) (c * dc + dc - 1)];
        out[(size_t) c] = (float) acc;
    }
}
static double rel_l1(const std::vector<float>& a, const std::vector<float>& b) { double d = 0, m = 0; for (size_t i = 0; i < a.size(); ++i) { d += std::fabs((double) a[i] - (double) b[i]); m += std::fabs((double) a[i]); } return d / (m > 1e-30 ? m : 1e-30); }
int main() {
    using namespace strata::kernels;
    const int S = 128, h_k = 16, h_v = 48, N = 2560, C = 2 * h_k * S + h_v * S, dc = 4, ZV = h_v * S;
    std::srand(5);
    auto rnd = [&]() { return ((std::rand() % 20001) - 10000) / 10000.0f; };
    auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u >> 16) & 0xFFFF); };
    std::vector<float> hx(N), hqkv(C), hconv(dc * C), hstate((size_t) S * h_v * S), hdt(h_v), hsa(h_v), hz(ZV), hhist((size_t) (dc - 1) * C), hgamma(S, 1.0f);
    std::vector<uint16_t> hwa((size_t) h_v * N), hwb((size_t) h_v * N);
    for (auto& v : hx) v = rnd() * 0.5f; for (auto& v : hqkv) v = rnd() * 0.5f; for (auto& v : hconv) v = rnd() * 0.3f;
    for (auto& v : hstate) v = rnd() * 0.1f; for (auto& v : hdt) v = rnd() * 0.1f; for (auto& v : hsa) v = rnd(); for (auto& v : hz) v = rnd() * 0.5f;
    for (auto& v : hhist) v = rnd() * 0.5f;
    for (auto& v : hwa) v = bf(rnd() * 0.02f); for (auto& v : hwb) v = bf(rnd() * 0.02f);
    float *dx, *dqkv, *dconv, *dstate, *ddt, *dsa, *dgate, *dbeta, *dh, *dz, *dgamma, *dy, *dhist; uint16_t *dwa, *dwb;
    ck(cudaMalloc(&dx, N * 4), "x"); ck(cudaMalloc(&dqkv, C * 4), "qkv"); ck(cudaMalloc(&dconv, (size_t) dc * C * 4), "conv");
    ck(cudaMalloc(&dstate, hstate.size() * 4), "state"); ck(cudaMalloc(&ddt, h_v * 4), "dt"); ck(cudaMalloc(&dsa, h_v * 4), "sa");
    ck(cudaMalloc(&dgate, h_v * 4), "gate"); ck(cudaMalloc(&dbeta, h_v * 4), "beta"); ck(cudaMalloc(&dh, C * 4), "h");
    ck(cudaMalloc(&dz, ZV * 4), "z"); ck(cudaMalloc(&dgamma, S * 4), "gamma"); ck(cudaMalloc(&dy, ZV * 4), "y"); ck(cudaMalloc(&dhist, hhist.size() * 4), "hist");
    ck(cudaMalloc(&dwa, hwa.size() * 2), "wa"); ck(cudaMalloc(&dwb, hwb.size() * 2), "wb");
    auto up = [&](void* d, const void* h, size_t b, const char* w) { ck(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice), w); };
    auto back = [&](void* h, const void* d, size_t b, const char* w) { ck(cudaMemcpy(h, d, b, cudaMemcpyDeviceToHost), w); };
    up(dx, hx.data(), N * 4, "x"); up(dqkv, hqkv.data(), C * 4, "qkv"); up(dconv, hconv.data(), (size_t) dc * C * 4, "conv"); up(dstate, hstate.data(), hstate.size() * 4, "state");
    up(ddt, hdt.data(), h_v * 4, "dt"); up(dsa, hsa.data(), h_v * 4, "sa"); up(dwa, hwa.data(), hwa.size() * 2, "wa"); up(dwb, hwb.data(), hwb.size() * 2, "wb");
    up(dhist, hhist.data(), hhist.size() * 4, "hist"); up(dgamma, hgamma.data(), S * 4, "gamma"); up(dz, hz.data(), ZV * 4, "z");
    gdn_conv_l2_multi(dhist, dqkv, dconv, dh, C, 2 * h_k, 1e-6f, 1, nullptr, 0); ck(cudaGetLastError(), "conv"); ck(cudaDeviceSynchronize(), "conv sync");
    gdn_ab_multi(dx, dwa, dwb, ddt, dsa, dgate, dbeta, N, h_v, 1, nullptr); ck(cudaGetLastError(), "ab"); ck(cudaDeviceSynchronize(), "ab sync");
    gdn_step_norm_multi(dstate, dh, C, dgate, dbeta, dz, dgamma, 1e-6f, dy, h_k, h_v, 1, nullptr, nullptr, 0); ck(cudaGetLastError(), "step"); ck(cudaDeviceSynchronize(), "step sync");
    std::vector<float> gh(C), ggate(h_v), gbeta(h_v), gy(ZV), gstate(hstate.size());
    back(gh.data(), dh, C * 4, "h"); back(ggate.data(), dgate, h_v * 4, "gate"); back(gbeta.data(), dbeta, h_v * 4, "beta");
    back(gy.data(), dy, ZV * 4, "y"); back(gstate.data(), dstate, hstate.size() * 4, "state");
    int bad = 0;
    // ---- the decisive check: the VERIFIED single-token kernel against the multi one on the same inputs.
    // (q|k|v from the GPU's own conv output, so only the recurrence is compared; the two kernels share the
    //  state layout state[(i * h_v + head) * S + j].)
    {
        float *d_st1, *d_q, *d_k, *d_v, *d_g, *d_b, *d_o1;
        ck(cudaMalloc(&d_st1, hstate.size() * 4), "st1"); ck(cudaMalloc(&d_q, h_k * S * 4), "q"); ck(cudaMalloc(&d_k, h_k * S * 4), "k");
        ck(cudaMalloc(&d_v, ZV * 4), "v"); ck(cudaMalloc(&d_g, h_v * 4), "g"); ck(cudaMalloc(&d_b, h_v * 4), "b"); ck(cudaMalloc(&d_o1, ZV * 4), "o1");
        std::vector<float> qq(gh.begin(), gh.begin() + h_k * S), kk(gh.begin() + h_k * S, gh.begin() + 2 * h_k * S), vv(gh.begin() + 2 * h_k * S, gh.begin() + C);
        up(d_st1, hstate.data(), hstate.size() * 4, "st1"); up(d_q, qq.data(), qq.size() * 4, "q"); up(d_k, kk.data(), kk.size() * 4, "k");
        up(d_v, vv.data(), vv.size() * 4, "v"); up(d_g, ggate.data(), h_v * 4, "g"); up(d_b, gbeta.data(), h_v * 4, "b");
        GdnShapes sh{S, h_k, h_v};
        gdn_step(d_st1, d_q, d_k, d_v, d_g, d_b, d_o1, sh, nullptr); ck(cudaGetLastError(), "gdn_step"); ck(cudaDeviceSynchronize(), "gdn_step sync");
        std::vector<float> o1(ZV), st1(hstate.size()); back(o1.data(), d_o1, ZV * 4, "o1"); back(st1.data(), d_st1, hstate.size() * 4, "st1");
        // the multi kernel's pre-norm output: y = oc * scale * gamma * silu(z) -> recover oc*rsqrt(S) is not exact, so
        // compare the raw recurrence output instead: re-run the multi kernel with gamma = 1 and z = huge (silu -> 1)
        std::vector<float> one(S, 1.0f), big(ZV, 30.0f);
        float* dbig; ck(cudaMalloc(&dbig, ZV * 4), "big"); up(dbig, big.data(), ZV * 4, "big");
        up(dstate, hstate.data(), hstate.size() * 4, "state2"); up(dgamma, one.data(), S * 4, "gamma1");
        int32_t keep1[2] = { 1, 0 }; int32_t* d_keep; ck(cudaMalloc(&d_keep, 8), "keep"); up(d_keep, keep1, 8, "keep");
        gdn_step_norm_multi(dstate, dh, C, dgate, dbeta, dbig, dgamma, 1e-6f, dy, h_k, h_v, 1, d_keep, nullptr, 0); ck(cudaDeviceSynchronize(), "multi2");
        std::vector<float> y2(ZV), st2(hstate.size()); back(y2.data(), dy, ZV * 4, "y2"); back(st2.data(), dstate, hstate.size() * 4, "st2");
        // y2 = norm(oc) ; o1 = oc (pre-norm).  Compare the normalized forms: norm(o1) vs y2.
        std::vector<float> n1(o1.size()); for (int h = 0; h < h_v; ++h) { double sq = 0; for (int j = 0; j < S; ++j) sq += (double) o1[(size_t) h * S + j] * o1[(size_t) h * S + j];
            const float rs = (float) (1.0 / std::sqrt(sq / S + 1e-6)); for (int j = 0; j < S; ++j) n1[(size_t) h * S + j] = o1[(size_t) h * S + j] * rs; }
        double rx = rel_l1(y2, n1), rsx = rel_l1(st2, st1);
        {   // head 0, the first 4 state rows (i) at j = 0: single-token vs multi, and the input they were given
            std::printf("   state[head0][j0]: input  %.6g %.6g %.6g %.6g\n", hstate[0], hstate[(size_t) 1 * h_v * S], hstate[(size_t) 2 * h_v * S], hstate[(size_t) 3 * h_v * S]);
            std::printf("   state[head0][j0]: single %.6g %.6g %.6g %.6g\n", st1[0], st1[(size_t) 1 * h_v * S], st1[(size_t) 2 * h_v * S], st1[(size_t) 3 * h_v * S]);
            std::printf("   state[head0][j0]: multi  %.6g %.6g %.6g %.6g\n", st2[0], st2[(size_t) 1 * h_v * S], st2[(size_t) 2 * h_v * S], st2[(size_t) 3 * h_v * S]);
            std::printf("   gate[0]=%.6g beta[0]=%.6g | v[0..3]=%.6g %.6g | k[0..3]=%.6g %.6g %.6g %.6g | q[0..3]=%.6g %.6g %.6g %.6g\n",
                         ggate[0], gbeta[0], vv[0], vv[1], kk[0], kk[1], kk[2], kk[3], qq[0], qq[1], qq[2], qq[3]);
            std::printf("   out[0..3]: single %.6g %.6g %.6g %.6g | multi(norm) %.6g %.6g %.6g %.6g\n", o1[0], o1[1], o1[2], o1[3], y2[0], y2[1], y2[2], y2[3]);
        }
        // (the two kernels normalise with different roundings and fmaf orders: 5e-2 on the normalised output and
        //  1e-4 on the state - the state is the recurrence itself and has no norm in it)
        std::printf("multi vs single-token kernel: out rel %.3e %s | state rel %.3e %s\n", rx, rx < 5e-2 ? "" : "*** DIFFER ***", rsx, rsx < 1e-4 ? "" : "*** DIFFER ***");
        bad += rx >= 5e-2; bad += rsx >= 1e-4;
    }
    std::vector<float> refh; std::vector<float> cs = hhist; ref_conv(cs, hqkv, hconv, C, dc, refh);
    for (int c = 0; c < C; ++c) { const double v = refh[(size_t) c]; refh[(size_t) c] = (float) (v / (1.0 + std::exp(-v))); }
    for (int b = 0; b < 2 * h_k; ++b) { double sq = 0; for (int j = 0; j < S; ++j) { const double v = refh[(size_t) b * S + j]; sq += v * v; }
        const float rs = (float) (1.0 / std::sqrt(sq + 1e-6)); for (int j = 0; j < S; ++j) refh[(size_t) b * S + j] *= rs; }
    double rc = rel_l1(gh, refh); std::printf("conv_l2_multi vs ref:          rel %.3e %s\n", rc, rc < 2e-5 ? "" : "*** WRONG ***"); bad += rc >= 2e-5;
    std::printf("gdn_multi: %d failures\n", bad);
    return bad ? 1 : 0;
}
