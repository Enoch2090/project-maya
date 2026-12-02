from pathlib import Path
r=Path('/root/autodl-tmp/project-maya')
p=r/'include/strata/kernels/glm_fast.hpp';s=p.read_text();s=s.replace('struct MoeDev {','struct MoeDev {\n    // Optional caller-owned 8*4096 float scratch; distinct for concurrent positions.\n    float* q6_gu = nullptr;');p.write_text(s)
p=r/'src/kernels/cuda/glm_fast.cu';s=p.read_text();anchor='__global__ void quantize_kernel('
k='''#if defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)
__global__ void q6_plan_dense_kernel(MoeDev d, const block_q8_1* xq) {
    if (d.skip && *d.skip) return;
    const int e = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (blockIdx.x * 8 + wave) * 2;
    const auto base = (const uint8_t*) d.plan_ptr[e];
    float sums[2][1] = {};
    if (base) q6_rows_rdna<2, 1, 1>(base + (size_t)row * 3360, 3360, xq, 128, 16, lane, sums);
    if (lane == 0) for(int j=0;j<2;j++) d.q6_gu[e*4096+row+j] = sums[j][0];
}
__global__ void q6_plan_post_kernel(MoeDev d, float limit, block_q8_1* hq) {
    if (d.skip && *d.skip) return;
    const int e=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    const float g=fminf(d.q6_gu[e*4096+i],limit);
    const float u=fminf(fmaxf(d.q6_gu[e*4096+2048+i],-limit),limit);
    q8_1_store_warp((g/(1.f+expf(-g)))*u,hq+e*64+i/32,threadIdx.x&31);
}
#endif

'''
assert anchor in s;s=s.replace(anchor,k+anchor)
anchor='    // the ledger: the routed experts\' gate and up rows'
idx=s.index(anchor,s.index('void moe_gate_up('))
dispatch='''#if defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)
    const char* q6env = std::getenv("MAYA_GLM_Q6_DENSE_GU");
    if (q6env && std::atoi(q6env) == 1 && gu_type == 14 && n_embd == 4096 && n_ff == 2048 &&
        k > 0 && k <= 8 && d.q6_gu && d.plan_ptr && !sh_down && !sh_out) {
        q6_plan_dense_kernel<<<dim3(256,k),256,0,s>>>(d,(const block_q8_1*)xq);
        q6_plan_post_kernel<<<dim3(8,k),256,0,s>>>(d,limit,(block_q8_1*)hq);
        launch_check("q6_plan_dense_gu");
        return;
    }
#endif
'''
s=s[:idx]+dispatch+s[idx:];p.write_text(s)
# Core intentionally deferred until scratch lifetime review. This first patch exposes a caller-owned scratch field.
