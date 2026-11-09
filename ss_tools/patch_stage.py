"""Stage split-mode batches on the preprocessing stream (run inside runtime/ after patch_prep).

stage_device uploaded the per-slot input pointer tables on the inference stream and recorded
copy_ready_ there, so the preprocessing of batch k + 1 could not start before the inference of
batch k had finished. In split mode the tables now go on the preprocessing stream, which waits for
the chunk's Huffman decode itself (it used to inherit that wait through the inference stream).
Buffers are reused only after buf_free (inference stream, after the TensorRT graphs that waited
for this preprocessing), so the reuse ordering is unchanged. Results are identical.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """    void** t = static_cast<void**>(table_host_[slot]);
    t[0] = raw; t[1] = coef;
    cuda_check(cudaMemcpyAsync(static_cast<void**>(dev_raw_table_) + slot, &t[0], sizeof(void*), cudaMemcpyHostToDevice, stream_), "raw table");
    cuda_check(cudaMemcpyAsync(static_cast<void**>(dev_coef_table_) + slot, &t[1], sizeof(void*), cudaMemcpyHostToDevice, stream_), "coef table");
    cuda_check(cudaEventRecord(copy_ready_[slot], stream_), "record staged input");""",
"""    void** t = static_cast<void**>(table_host_[slot]);
    t[0] = raw; t[1] = coef;
    cudaStream_t cs = split_staging_ ? prep_stream_ : stream_;
    cuda_check(cudaMemcpyAsync(static_cast<void**>(dev_raw_table_) + slot, &t[0], sizeof(void*), cudaMemcpyHostToDevice, cs), "raw table");
    cuda_check(cudaMemcpyAsync(static_cast<void**>(dev_coef_table_) + slot, &t[1], sizeof(void*), cudaMemcpyHostToDevice, cs), "coef table");
    cuda_check(cudaEventRecord(copy_ready_[slot], cs), "record staged input");""")
s = sub(s, """  cudaStream_t stream() const { return stream_; }""", """  cudaStream_t stream() const { return stream_; }
  cudaStream_t prep_stream() const { return prep_stream_; }
  void set_split_staging(bool on) { split_staging_ = on && prep_stream_; }""")
s = sub(s, """  cudaStream_t prep_stream_ = nullptr;""", """  cudaStream_t prep_stream_ = nullptr;
  bool split_staging_ = false;""")
# main loop: the preprocessing stream waits for the chunk's decode; staging follows the launch mode
s = sub(s, """      cuda_check(cudaStreamWaitEvent(st, decoded[b], 0), "wait decoded");
""", """      cuda_check(cudaStreamWaitEvent(st, decoded[b], 0), "wait decoded");
      static const bool split_mode = !std::getenv("SS_PREP_SPLIT") || std::string(std::getenv("SS_PREP_SPLIT")) != "0";
      engine.set_split_staging(split_mode);
      if (split_mode) cuda_check(cudaStreamWaitEvent(engine.prep_stream(), decoded[b], 0), "prep waits decoded");
""")
open(p, "w").write(s)
print("stage patched")
