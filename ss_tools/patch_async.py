"""Do not block the launch thread on the next chunk's Huffman decode (run inside runtime/ after patch_nosync).

Before: after queueing the first batch of chunk c, the main thread called decode_chunk(c + 1), which
waited (cudaStreamSynchronize) for that decode and its convergence flag before it could queue the
second batch of chunk c. The single queued batch often finished first, leaving the GPU idle for
~1 ms per chunk.

Now decode_chunk is split: issue_chunk(c + 1) only enqueues the copies and kernels and records the
`decoded` event; finish_chunk(c + 1) runs right before the batches of chunk c + 1 are queued: it
waits for the event (normally long complete), checks convergence (re-running with 256 passes if
needed, exactly as before) and only then releases the host buffer. Three host buffers keep the CPU
file reading one chunk ahead while a host buffer waits for its copies. The inference stream still
waits for `decoded` on the GPU, so results are unchanged.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()

s = sub(s, "static HostChunk g_host[2];", "constexpr int kHostBufs = 3;\nstatic HostChunk g_host[kHostBufs];")
s = sub(s, """  for (int b = 0; b < 2; ++b) {
    cuda_check(cudaHostAlloc((void**)&g_host[b].slots, kChunk * kHostSlot, 0), "huff host slots");
    cuda_check(cudaHostAlloc((void**)&g_host[b].desc, kChunk * sizeof(SSHuffImage), 0), "huff host desc");
    cuda_check(cudaMalloc((void**)&g_dev_raw[b], size_t(kChunk) * SS_RAW_STRIDE), "huff dev raw");""",
        """  for (int b = 0; b < kHostBufs; ++b) {
    cuda_check(cudaHostAlloc((void**)&g_host[b].slots, kChunk * kHostSlot, 0), "huff host slots");
    cuda_check(cudaHostAlloc((void**)&g_host[b].desc, kChunk * sizeof(SSHuffImage), 0), "huff host desc");
    std::memset(g_host[b].slots, 0, kChunk * kHostSlot);
    std::memset(g_host[b].desc, 0, kChunk * sizeof(SSHuffImage));
  }
  for (int b = 0; b < 2; ++b) {
    cuda_check(cudaMalloc((void**)&g_dev_raw[b], size_t(kChunk) * SS_RAW_STRIDE), "huff dev raw");""")
s = sub(s, """    cuda_check(cudaMalloc((void**)&g_dev_desc[b], kChunk * sizeof(SSHuffImage)), "huff dev desc");
    std::memset(g_host[b].slots, 0, kChunk * kHostSlot);
    std::memset(g_host[b].desc, 0, kChunk * sizeof(SSHuffImage));
  }""", """    cuda_check(cudaMalloc((void**)&g_dev_desc[b], kChunk * sizeof(SSHuffImage)), "huff dev desc");
  }""")
s = sub(s, "  for (int b = 0; b < 2; ++b) host[b].done = 0;", "  for (int b = 0; b < kHostBufs; ++b) host[b].done = 0;")
s = sub(s, "size_t c = idx / kChunk; int pos = int(idx % kChunk); HostChunk& h = host[c % 2];",
        "size_t c = idx / kChunk; int pos = int(idx % kChunk); HostChunk& h = host[c % kHostBufs];")
s = sub(s, "cv.wait(lock, [&] { return error || c < 2 || released >= c - 1; });",
        "cv.wait(lock, [&] { return error || c < size_t(kHostBufs) || released >= c - (kHostBufs - 1); });")

old_start = "  auto decode_chunk = [&](size_t c) {\n    int b = int(c % 2); HostChunk& h = host[b];"
new_start = "  auto issue_chunk = [&](size_t c) {\n    int b = int(c % 2); HostChunk& h = host[c % kHostBufs];"
s = sub(s, old_start, new_start)
s = sub(s, """    cuda_check(cudaStreamSynchronize(hs), "huff decode");
    if (*work.flag_host) {  // not converged within 40 passes: run again with more passes
      ss_huff_launch(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                     SS_RAW_STRIDE / 2, &work, 256, hs);
      cuda_check(cudaStreamSynchronize(hs), "huff decode retry");
      if (*work.flag_host) throw std::runtime_error("GPU Huffman decoding did not converge");
    }
    cuda_check(cudaEventRecord(decoded[b], hs), "record decoded");
    std::copy(h.meta, h.meta + m, meta[b]); count_of[b] = m;
    std::lock_guard<std::mutex> lock(mu); released = c + 1; h.done = 0; cv.notify_all();
  };""", """    cuda_check(cudaEventRecord(decoded[b], hs), "record decoded");
    std::copy(h.meta, h.meta + m, meta[b]); count_of[b] = m; total_of[b] = total;
  };
  // Before the batches of chunk c are queued: wait for its decode, check convergence (re-run with more
  // passes if needed) and release its host buffer (its copies are complete once the event is).
  auto finish_chunk = [&](size_t c) {
    int b = int(c % 2); HostChunk& h = host[c % kHostBufs];
    int m = count_of[b], total = total_of[b];
    cuda_check(cudaEventSynchronize(decoded[b]), "huff decode");
    if (*work.flag_host) {  // not converged within 40 passes: run again with more passes
      ss_huff_launch(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                     SS_RAW_STRIDE / 2, &work, 256, hs);
      for (int i = 0; i < m; ++i)
        if (h.meta[i].eligible == 2)
          cuda_check(cudaMemcpyAsync(dev_coef[b] + size_t(i) * SS_RAW_STRIDE, h.slots + size_t(i) * kHostSlot,
                                     SS_COEF_BYTES, cudaMemcpyHostToDevice, hs), "cpu coef copy");
      cuda_check(cudaStreamSynchronize(hs), "huff decode retry");
      if (*work.flag_host) throw std::runtime_error("GPU Huffman decoding did not converge");
      cuda_check(cudaEventRecord(decoded[b], hs), "record decoded");
    }
    std::lock_guard<std::mutex> lock(mu); released = c + 1; h.done = 0; cv.notify_all();
  };""")
s = sub(s, "  int count_of[2] = {0, 0};", "  int count_of[2] = {0, 0}, total_of[2] = {0, 0};")
s = sub(s, """    decode_chunk(0);
    for (size_t c = 0; c < nchunks; ++c) {
      int b = int(c % 2), m = count_of[b];""", """    issue_chunk(0);
    for (size_t c = 0; c < nchunks; ++c) {
      finish_chunk(c);
      int b = int(c % 2), m = count_of[b];""")
s = sub(s, "        if (k == 0 && c + 1 < nchunks) decode_chunk(c + 1);", "        if (k == 0 && c + 1 < nchunks) issue_chunk(c + 1);")
assert "decode_chunk" not in s
open(p, "w").write(s)
print("async patched")
