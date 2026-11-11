"""Huffman decoding of the first chunks on a high-priority stream (run inside runtime/, last of the patches).

The pipeline's start waits on the first two chunks' decodes: chunk 0 before the first batch, chunk 1 before the
second. Chunk 1 is issued right after the first batch is queued and, on the low-priority Huffman stream, shares the
GPU with that batch's inference, so its decode takes about 1.7 ms instead of about 0.7 ms and the second batch waits.
With SS_HUFF_HI_CHUNKS=k (default 2, 0 = off) chunks 0..k-1 are decoded on a second, high-priority stream; chunk k
(the first one on the ordinary stream) waits for chunk k-1's decode, so the decodes still run one after another on
the shared work buffers. Same kernels and data, so the decoded coefficients are the same."""
import re

p = "supership_cuda_variable.cpp"
s = open(p).read()


def sub(old, new):
    global s
    assert old in s, old[:100]
    s = s.replace(old, new, 1)


sub("static cudaStream_t g_hs = nullptr;", "static cudaStream_t g_hs = nullptr;\nstatic cudaStream_t g_hs_hi = nullptr;")
sub("""  cuda_check(cudaStreamCreateWithPriority(&g_hs, cudaStreamNonBlocking, ss_prio(false)), "huff stream");""",
    """  cuda_check(cudaStreamCreateWithPriority(&g_hs, cudaStreamNonBlocking, ss_prio(false)), "huff stream");
  cuda_check(cudaStreamCreateWithPriority(&g_hs_hi, cudaStreamNonBlocking, ss_prio(true)), "huff stream (first chunks)");""")
sub("""  cudaStream_t hs = g_hs;  // Huffman stream (created in huff_setup): decodes chunk c + 1 while chunk c is inferred""",
    """  cudaStream_t hs = g_hs;  // Huffman stream (created in huff_setup): decodes chunk c + 1 while chunk c is inferred
  cudaStream_t hs_hi = g_hs_hi;  // high-priority Huffman stream for the first chunks (the pipeline waits on them)
  static const size_t hi_chunks = std::getenv("SS_HUFF_HI_CHUNKS") ? size_t(std::max(0, std::atoi(std::getenv("SS_HUFF_HI_CHUNKS")))) : 2;""")

a = s.index("  auto issue_chunk = [&](size_t c) {")
b = s.index("  auto finish_chunk = [&](size_t c) {")
body = s[a:b]
body = re.sub(r"\bhs\b", "hsc", body)
old = """    if (c >= 2) cuda_check(cudaStreamWaitEvent(hsc, buf_free[b], 0), "wait buffer");"""
assert old in body
body = body.replace(old, """    const cudaStream_t hsc = c < hi_chunks ? hs_hi : hs;
    if (c > 0 && c == hi_chunks) cuda_check(cudaStreamWaitEvent(hsc, decoded[(c - 1) % 2], 0), "huff order");
    if (c >= 2) cuda_check(cudaStreamWaitEvent(hsc, buf_free[b], 0), "wait buffer");""", 1)
s = s[:a] + body + s[b:]

a = s.index("  auto finish_chunk = [&](size_t c) {")
b = s.index("  };", a)
body = s[a:b]
body = re.sub(r"\bhs\b", "(c < hi_chunks ? hs_hi : hs)", body)
s = s[:a] + body + s[b:]
open(p, "w").write(s)
print("first chunks on a high-priority Huffman stream")
