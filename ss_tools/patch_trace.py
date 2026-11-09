"""Diagnostics only (build with TRACE=1): GPU timeline of the Huffman path from timing events.

With SS_TRACE=1 the worker records timing events around each chunk's Huffman decode (stream hs),
each batch's preprocessing (prep stream) and TensorRT graph (inference stream), and prints the
times relative to the request after the output file is closed. Never part of a submission build.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """#ifndef SS_MODEL_WORKERS""", """struct SSTraceEv { cudaEvent_t e; const char* name; int idx; };
static bool ss_trace_on() { static const bool on = std::getenv("SS_TRACE") && std::string(std::getenv("SS_TRACE")) == "1"; return on; }
static std::vector<SSTraceEv>& ss_trace_evs() { static std::vector<SSTraceEv> v; return v; }
static void ss_trace(const char* name, int idx, cudaStream_t s) {
  if (!ss_trace_on()) return;
  cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, s); ss_trace_evs().push_back({e, name, idx});
}
static void ss_trace_dump() {
  if (!ss_trace_on() || ss_trace_evs().empty()) return;
  auto& v = ss_trace_evs(); cudaDeviceSynchronize();
  for (auto& x : v) { float ms = 0; cudaEventElapsedTime(&ms, v[0].e, x.e); std::fprintf(stderr, "TRACE %-12s %3d %8.3f\\n", x.name, x.idx, ms); }
}
#ifndef SS_MODEL_WORKERS""")
# base event at the request, on an idle stream
s = sub(s, """  ss_mark("request");
""", """  ss_mark("request");
  ss_trace("request", 0, engine.stream());
""")
s = sub(s, """    if (c >= 2) cuda_check(cudaStreamWaitEvent(hs, buf_free[b], 0), "wait buffer");
""", """    if (c >= 2) cuda_check(cudaStreamWaitEvent(hs, buf_free[b], 0), "wait buffer");
    ss_trace("huff_begin", int(c), hs);
""")
s = sub(s, """    cuda_check(cudaEventRecord(decoded[b], hs), "record decoded");
    std::copy(h.meta, h.meta + m, meta[b]);""", """    cuda_check(cudaEventRecord(decoded[b], hs), "record decoded");
    ss_trace("huff_end", int(c), hs);
    std::copy(h.meta, h.meta + m, meta[b]);""")
s = sub(s, """    cuda_check(cudaMemcpyAsync(dev_resize_info_slot_[slot], resize_info_[slot], kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, ps), "copy resize metadata");
""", """    ss_trace("prep_begin", slot, ps);
    cuda_check(cudaMemcpyAsync(dev_resize_info_slot_[slot], resize_info_[slot], kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, ps), "copy resize metadata");
""")
s = sub(s, """    cuda_check(cudaGraphLaunch(trt_exec_[slot], stream_), "trt graph launch");
""", """    ss_trace("trt_begin", slot, stream_);
    cuda_check(cudaGraphLaunch(trt_exec_[slot], stream_), "trt graph launch");
    ss_trace("trt_end", slot, stream_);
""")
s = sub(s, """    ss_mark("writer_finished");
    engine.synchronize();""", """    ss_mark("writer_finished");
    ss_trace_dump();
    engine.synchronize();""")
open(p, "w").write(s)
print("trace patched")
