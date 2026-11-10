p = "supership_cuda_variable.cpp"; s = open(p).read()
a = "cudaStreamCreateWithPriority(&prep_stream_, cudaStreamNonBlocking, ss_prio_on() ? ss_prio(true) : 0)"
assert a in s
s = s.replace(a, "cudaStreamCreateWithPriority(&prep_stream_, cudaStreamNonBlocking, ss_prio_on() ? ss_prio(std::getenv(\"SS_PREP_PRIO_LOW\") == nullptr) : 0)")
open(p, "w").write(s); print("prep prio env patched")
