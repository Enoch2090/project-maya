from pathlib import Path
r=Path('/root/autodl-tmp/project-maya')
p=r/'include/strata/kernels/glm_fast.hpp';s=p.read_text();s=s.replace('struct MoeDev {','''struct Q6DenseStats {
    uint64_t requested=0, taken=0, format=0, shape=0, scratch=0, plan=0, shared=0, unsafe=0;
};
bool q6_dense_gu_enabled();
Q6DenseStats q6_dense_stats();
struct MoeDev {''');s=s.replace('float* q6_gu = nullptr;', 'float* q6_gu = nullptr;\n    bool q6_unsafe = false;');p.write_text(s)
p=r/'src/kernels/cuda/glm_fast.cu';s=p.read_text();idx=s.index('void moe_gate_up(')
s=s[:idx]+'''namespace { std::atomic<uint64_t> q6stats[8]{}; }
bool q6_dense_gu_enabled() {
    const char* v=std::getenv("MAYA_GLM_Q6_DENSE_GU");return v && std::atoi(v)==1;
}
Q6DenseStats q6_dense_stats() {
    Q6DenseStats v;
    v.requested=q6stats[0].load();v.taken=q6stats[1].load();v.format=q6stats[2].load();v.shape=q6stats[3].load();
    v.scratch=q6stats[4].load();v.plan=q6stats[5].load();v.shared=q6stats[6].load();v.unsafe=q6stats[7].load();return v;
}
''' +s[idx:]
a='''    const char* q6env = std::getenv("MAYA_GLM_Q6_DENSE_GU");
    if (q6env && std::atoi(q6env) == 1 && gu_type == 14 && n_embd == 4096 && n_ff == 2048 &&
        k > 0 && k <= 8 && d.q6_gu && d.plan_ptr && !sh_down && !sh_out) {'''
b='''    int q6reason=-1;
    if (q6_dense_gu_enabled()) {
        ++q6stats[0];
        q6reason=gu_type!=14?2:(n_embd!=4096 || n_ff!=2048 || k<1 || k>8)?3:
                 d.q6_unsafe?7:(!d.q6_gu)?4:(!d.plan_ptr)?5:(sh_down || sh_out)?6:1;
        ++q6stats[q6reason];
    }
    if (q6reason==1) {'''
assert a in s;s=s.replace(a,b);p.write_text(s)
p=r/'src/core/glm_fast_state.hpp';s=p.read_text();s=s.replace('void *sh_hq = nullptr, *hq = nullptr;', 'void *sh_hq = nullptr, *hq = nullptr;\n    float* q6_gu_baseline = nullptr;');p.write_text(s)
p=r/'src/core/glm_fast_path.cu';s=p.read_text()
# No arena or hq expansion; baseline scratch separate allocation, only direct main layer path gets it.
a='    F->hq = fa_take_b(at, (size_t) 8 * g.n_ff_exp / 32 * q8);'
b=a+'''
    if (gf::q6_dense_gu_enabled() && g.n_embd==4096 && g.n_ff_exp==2048) {
        if (cudaMalloc((void**)&F->q6_gu_baseline,131072)!=cudaSuccess) {
            err="glm fast: Q6 dense scratch allocation";return false;
        }
    }'''
assert a in s;s=s.replace(a,b)
a='    gf::MoeDev md = F->md;'
b=a+'''
    // Only the serial baseline uses this independent buffer. Draft/prefill helpers do not receive it.
    const char* q6mtps=std::getenv("MAYA_GLM_MTP_STREAM");
    md.q6_unsafe = dflash_on_ || d2_rounds() || spec_pipe() || F->scr_depth!=1 ||
                   (q6mtps && std::atoi(q6mtps)!=0);
    md.q6_gu = md.q6_unsafe ? nullptr : F->q6_gu_baseline;'''
assert s.count(a)==1;s=s.replace(a,b)
a='sh_apart ? nullptr : Ly.sh_down.q, Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s);'
b='sh_apart ? nullptr : Ly.sh_down.q, Ly.sh_down.type, F->sh_hq, FFs,\n                    (!sh_apart && Ly.sh_down.q) ? F->sh_out : nullptr, s);'
assert a in s;s=s.replace(a,b)
a='    if (F->mtp_h) cudaFree(F->mtp_h);'
b='''    if (F->q6_gu_baseline) cudaFree(F->q6_gu_baseline);
    if (gf::q6_dense_gu_enabled()) {
        const auto q=gf::q6_dense_stats();
        std::fprintf(stderr,"q6 dense process totals: requested=%llu taken=%llu format=%llu shape=%llu scratch=%llu plan=%llu shared=%llu unsafe=%llu\\n",
         (unsigned long long)q.requested,(unsigned long long)q.taken,(unsigned long long)q.format,(unsigned long long)q.shape,
         (unsigned long long)q.scratch,(unsigned long long)q.plan,(unsigned long long)q.shared,(unsigned long long)q.unsafe);
    }
'''+a
assert a in s;s=s.replace(a,b);p.write_text(s)
