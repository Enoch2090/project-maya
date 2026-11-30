from pathlib import Path
root=Path('/root/autodl-tmp/project-maya')
p=root/'src/core/glm_fast_state.hpp'
s=p.read_text();needle='struct Glm5Model::FastState {\n';assert s.count(needle)==1
s=s if 'struct ExpertTraceContext' in s else s.replace(needle,needle+'''    // Debug trace context: logical position is supplied by the producer, never inferred from arrival order.
    int64_t expert_trace_position = -1;
    const char* expert_trace_phase = "unknown";
    struct ExpertTraceContext {
        FastState* f; int64_t position; const char* phase;
        ExpertTraceContext(FastState* state, int64_t p, const char* name)
            : f(state), position(state->expert_trace_position), phase(state->expert_trace_phase) {
            f->expert_trace_position = p; f->expert_trace_phase = name;
        }
        ~ExpertTraceContext() { f->expert_trace_position = position; f->expert_trace_phase = phase; }
    };
''');p.write_text(s)
p=root/'src/core/glm_fast_path.cu';s=p.read_text()
needle='bool Glm5Model::fast_layers(int64_t p, bool hop_in, std::string& err) {\n';assert s.count(needle)==1
s=s.replace(needle,needle+'''    const FastState::ExpertTraceContext expert_trace_context(
        fast_, p, spec_plain_live_ ? "decode" : "unknown");
''')
needle='    const FastState::ScrBind scr_bind(F, F->scr_depth);';assert s.count(needle)==1
s=s.replace(needle,'''    const FastState::ExpertTraceContext expert_trace_context(F, p, "draft");
'''+needle)
# All trace state is host-only and has no device initialization.
needle='void Glm5Model::fast_moe_route(int il,';at=s.index(needle)
helper='''namespace {
struct ExpertTraceWriter {
    std::mutex mutex;
    std::FILE* file = nullptr;
    uint64_t next = 0;
    bool failed = false;
    ExpertTraceWriter() {
        const char* path = std::getenv("MAYA_GLM_EXPERT_TRACE");
        if (path && *path && std::string(path) != "0") {
            file = std::fopen(path, "wx");
            if (!file) std::fprintf(stderr, "expert trace: cannot exclusively create %s; disabled\\n", path);
        }
    }
    ~ExpertTraceWriter() { if (file) std::fclose(file); }
};
ExpertTraceWriter& expert_trace_writer() { static ExpertTraceWriter writer; return writer; }
}  // namespace

'''
s=s[:at]+helper+s[at:]
needle='    gf::moe_route(io.rlog, Ly.router_bias,';assert s.count(needle)==1
s=s.replace(needle,'''    // When enabled, this lock covers the actual route submission, not just file formatting.
    // It defines a total submission sequence across devices; it does not claim a global GPU execution order.
    auto& trace = expert_trace_writer();
    std::unique_lock<std::mutex> trace_lock(trace.mutex, std::defer_lock);
    uint64_t trace_seq = 0;
    if (trace.file) { trace_lock.lock(); trace_seq = trace.next++; }
'''+needle)
needle='                  g.arch == GlmArch::GlmDsa ? gf::kRouteNormHf : gf::kRouteNormClamp);   // glm-dsa B5.1\n';assert s.count(needle)==1
s=s.replace(needle,needle+'''    if (trace.file && !trace.failed) {
        int ids[8] = {}; float weights[8] = {};
        const int k = (int) g.n_exp_used;
        cudaError_t result = cudaSuccess;
        if (k < 1 || k > 8 || !md.plan_id || !md.plan_w) trace.failed = true;
        else {
            result = cudaMemcpyAsync(ids, md.plan_id, k * sizeof(int), cudaMemcpyDeviceToHost, F->cs);
            if (result == cudaSuccess)
                result = cudaMemcpyAsync(weights, md.plan_w, k * sizeof(float), cudaMemcpyDeviceToHost, F->cs);
            if (result == cudaSuccess) result = cudaStreamSynchronize(F->cs);
            if (result != cudaSuccess) trace.failed = true;
        }
        if (trace.failed) {
            std::fprintf(stderr, "expert trace: readback failed; subsequent records disabled\\n");
        } else {
            std::fprintf(trace.file,
                "{\\"version\\":1,\\"seq\\":%llu,\\"order\\":\\"route_submission\\","
                "\\"request\\":null,\\"token\\":%lld,\\"phase\\":\\"%s\\","
                "\\"device\\":%d,\\"layer\\":%d,\\"topk\\":%d,\\"experts\\":[",
                (unsigned long long) trace_seq, (long long) F->expert_trace_position,
                F->expert_trace_phase, dev_, il, k);
            for (int i = 0; i < k; ++i) std::fprintf(trace.file, "%s%d", i ? "," : "", ids[i]);
            std::fprintf(trace.file, "],\\"weights\\":[");
            for (int i = 0; i < k; ++i) {
                if (std::isfinite(weights[i])) std::fprintf(trace.file, "%s%.9g", i ? "," : "", weights[i]);
                else std::fprintf(trace.file, "%snull", i ? "," : "");
            }
            std::fprintf(trace.file, "],\\"context_complete\\":false,\\"window\\":%d,\\"window_rows\\":%d}\\n", win, win_rows);
            if (std::fflush(trace.file) != 0 || std::ferror(trace.file)) {
                trace.failed = true;
                std::fprintf(stderr, "expert trace: write failed; subsequent records disabled\\n");
            }
        }
    }
''')
p.write_text(s)
