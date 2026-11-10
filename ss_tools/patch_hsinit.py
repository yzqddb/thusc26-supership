"""Create the Huffman stream and its events in huff_setup (before READY) instead of on the first request.
Run inside runtime/ after patch_huff / patch_async."""
p = "supership_cuda_variable.cpp"; s = open(p).read()
old = """  static cudaStream_t hs = nullptr;  // Huffman stream: decodes chunk c + 1 while chunk c is inferred
  static cudaEvent_t buf_free[2], decoded[2];
  if (!hs) {
    cuda_check(cudaStreamCreateWithPriority(&hs, cudaStreamNonBlocking, ss_prio(false)), "huff stream");
    for (int b = 0; b < 2; ++b) {
      cuda_check(cudaEventCreateWithFlags(&buf_free[b], cudaEventDisableTiming), "huff event");
      cuda_check(cudaEventCreateWithFlags(&decoded[b], cudaEventDisableTiming), "huff event");
    }
  }"""
new = """  cudaStream_t hs = g_hs;  // Huffman stream (created in huff_setup): decodes chunk c + 1 while chunk c is inferred
  cudaEvent_t* buf_free = g_buf_free; cudaEvent_t* decoded = g_decoded;"""
assert old in s
s = s.replace(old, new)
old2 = "void huff_setup(Engine& engine) {\n"
new2 = """static cudaStream_t g_hs = nullptr;
static cudaEvent_t g_buf_free[2], g_decoded[2];
void huff_setup(Engine& engine) {
  cuda_check(cudaStreamCreateWithPriority(&g_hs, cudaStreamNonBlocking, ss_prio(false)), "huff stream");
  for (int b = 0; b < 2; ++b) {
    cuda_check(cudaEventCreateWithFlags(&g_buf_free[b], cudaEventDisableTiming), "huff event");
    cuda_check(cudaEventCreateWithFlags(&g_decoded[b], cudaEventDisableTiming), "huff event");
  }
"""
assert s.count(old2) == 1
s = s.replace(old2, new2)
open(p, "w").write(s); print("huff stream init patched")
