"""Stream priorities (run inside runtime/ after patch_prep): SS_STREAM_PRIO=1 (default) gives the
inference stream the highest priority and the Huffman stream the lowest, so pending TensorRT blocks
are scheduled first and the decode fills the gaps. Only scheduling changes; results are identical.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """#ifndef SS_MODEL_WORKERS""", """static bool ss_prio_on() { const char* v = std::getenv("SS_STREAM_PRIO"); return !v || std::string(v) != "0"; }
static int ss_prio(bool high) { int lo = 0, hi = 0; cudaDeviceGetStreamPriorityRange(&lo, &hi); return high ? hi : lo; }
#ifndef SS_MODEL_WORKERS""")
s = sub(s, """    cuda_check(cudaStreamCreate(&stream_), "cudaStreamCreate");""",
        """    if (ss_prio_on()) cuda_check(cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, ss_prio(true)), "cudaStreamCreate");
    else cuda_check(cudaStreamCreate(&stream_), "cudaStreamCreate");""")
s = sub(s, """    cuda_check(cudaStreamCreateWithFlags(&prep_stream_, cudaStreamNonBlocking), "preprocessing stream");""",
        """    cuda_check(cudaStreamCreateWithPriority(&prep_stream_, cudaStreamNonBlocking, ss_prio_on() ? ss_prio(true) : 0), "preprocessing stream");""")
s = sub(s, """    cuda_check(cudaStreamCreateWithFlags(&hs, cudaStreamNonBlocking), "huff stream");""",
        """    cuda_check(cudaStreamCreateWithPriority(&hs, cudaStreamNonBlocking, ss_prio(false)), "huff stream");""")
open(p, "w").write(s)
print("prio patched")
