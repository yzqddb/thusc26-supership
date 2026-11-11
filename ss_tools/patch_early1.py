"""Issue chunk 1 as soon as its images are prepared (run inside runtime/, last of the patches).

Chunk 1 used to be issued after the first batch was queued, i.e. after chunk 0's decode had finished, although its
CPU preparation is usually complete earlier; its decode then shared the GPU with the first inference and the second
batch waited for it. Now, while waiting for chunk 0's decode, the main thread polls chunk 1's preparation and
issues it as soon as it is ready (SS_EARLY1=0 restores the old order). The decodes stay in order on the Huffman
stream. Each chunk's convergence flag is copied into its own pinned word right after its synchronisation passes,
so chunk 1's passes cannot overwrite the flag chunk 0 is checked with."""
p = "supership_cuda_variable.cpp"
s = open(p).read()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


sub("static SSHuffWork g_work{};", "static SSHuffWork g_work{};\nstatic int* g_flag_chunk = nullptr;  // pinned, one convergence flag per decode buffer")
sub("  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));",
    """  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));
  cuda_check(cudaHostAlloc((void**)&g_flag_chunk, 2 * sizeof(int), 0), "chunk flags");
  g_flag_chunk[0] = g_flag_chunk[1] = 0;""")
sub("""                             SS_RAW_STRIDE / 2, &work, nullptr, nullptr, hs);""",
    """                             SS_RAW_STRIDE / 2, &work, nullptr, nullptr, hs);
      cuda_check(cudaMemcpyAsync(g_flag_chunk + b, work.flag, sizeof(int), cudaMemcpyDeviceToHost, hs), "chunk flag");""")
sub("""                   SS_RAW_STRIDE / 2, &work, huff_passes, hs);""",
    """                   SS_RAW_STRIDE / 2, &work, huff_passes, hs);
    cuda_check(cudaMemcpyAsync(g_flag_chunk + b, work.flag, sizeof(int), cudaMemcpyDeviceToHost, hs), "chunk flag");""")
# finish_chunk: wait for chunk 0 while issuing chunk 1 once prepared; check the chunk's own flag
sub("""    cuda_check(cudaEventSynchronize(decoded[b]), "huff decode");
""",
    """    if (c == 0 && early1 && !issued1 && nchunks > 1) {
      const size_t m1 = std::min<size_t>(chunk_cap(1), n - chunk_begin(1));
      while (cudaEventQuery(decoded[b]) == cudaErrorNotReady) {
        bool ready;
        { std::lock_guard<std::mutex> l(mu); ready = error || host[1 % kHostBufs].done >= int(m1); }
        if (ready) { issue_chunk(1); issued1 = true; break; }
      }
    }
    cuda_check(cudaEventSynchronize(decoded[b]), "huff decode");
""")
sub("""    if (*work.flag_host) {  // not converged within huff_passes passes: run again with more passes""",
    """    if (g_flag_chunk[b]) {  // not converged within huff_passes passes: run again with more passes""")
sub("""    issue_chunk(0);""", """    issue_chunk(0);""")
sub("""        if (k == 0 && c + 1 < nchunks) issue_chunk(c + 1);""",
    """        if (k == 0 && c + 1 < nchunks && !(c + 1 == 1 && issued1)) issue_chunk(c + 1);""")
# state, declared before the lambdas
sub("""  auto issue_chunk = [&](size_t c) {""",
    """  static const bool early1 = !std::getenv("SS_EARLY1") || std::string(std::getenv("SS_EARLY1")) != "0";
  bool issued1 = false;
  auto issue_chunk = [&](size_t c) {""")
open(p, "w").write(s)
print("chunk 1 issued as soon as prepared (SS_EARLY1)")
