"""Stream priorities from the environment (run inside runtime/, after the other patches).

SS_PRIO_INFER / SS_PRIO_PREP / SS_PRIO_HUFF: CUDA stream priority of the inference, preprocessing and Huffman
streams as an offset from the lowest priority (0 = lowest; the device range is usually 0..5 levels, larger = higher).
Unset keeps the built-in choice (inference and preprocessing highest, Huffman lowest)."""
p = "supership_cuda_variable.cpp"
s = open(p).read()


def sub(old, new):
    global s
    assert old in s, old[:100]
    s = s.replace(old, new, 1)


sub("""static int ss_prio(bool high) { int lo = 0, hi = 0; cudaDeviceGetStreamPriorityRange(&lo, &hi); return high ? hi : lo; }""",
    """static int ss_prio(bool high) { int lo = 0, hi = 0; cudaDeviceGetStreamPriorityRange(&lo, &hi); return high ? hi : lo; }
// priority `env` levels above the lowest (clamped to the device range), or `fallback` when the variable is unset
static int ss_prio_env(const char* env, int fallback) {
  const char* v = std::getenv(env);
  if (!v) return fallback;
  int lo = 0, hi = 0; cudaDeviceGetStreamPriorityRange(&lo, &hi);   // numerically lo >= hi (smaller = higher)
  return std::max(hi, lo - std::max(0, std::atoi(v)));
}""")
sub("""    if (ss_prio_on()) cuda_check(cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, ss_prio(true)), "cudaStreamCreate");""",
    """    if (ss_prio_on()) cuda_check(cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, ss_prio_env("SS_PRIO_INFER", ss_prio(true))), "cudaStreamCreate");""")
sub("""ss_prio_on() ? ss_prio(std::getenv("SS_PREP_PRIO_LOW") == nullptr) : 0), "preprocessing stream");""",
    """ss_prio_on() ? ss_prio_env("SS_PRIO_PREP", ss_prio(std::getenv("SS_PREP_PRIO_LOW") == nullptr)) : 0), "preprocessing stream");""")
sub("""  cuda_check(cudaStreamCreateWithPriority(&g_hs, cudaStreamNonBlocking, ss_prio(false)), "huff stream");""",
    """  cuda_check(cudaStreamCreateWithPriority(&g_hs, cudaStreamNonBlocking, ss_prio_env("SS_PRIO_HUFF", ss_prio(false))), "huff stream");""")
open(p, "w").write(s)
print("stream priorities from SS_PRIO_INFER / SS_PRIO_PREP / SS_PRIO_HUFF")
