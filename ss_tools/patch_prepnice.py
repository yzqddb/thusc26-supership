"""SS_PREP_NICE=k (default 0): the prepare threads lower their own priority by k (per-thread nice on Linux), so the
main thread, which issues the GPU work, is scheduled first when it wakes up. Same work, same output."""
p = "supership_cuda_variable.cpp"; s = open(p).read()
old = """  auto prepare = [&]() {
"""
new = """  static const int prep_nice = std::getenv("SS_PREP_NICE") ? std::atoi(std::getenv("SS_PREP_NICE")) : 0;
  auto prepare = [&]() {
    if (prep_nice > 0) setpriority(PRIO_PROCESS, 0, prep_nice);
"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(p, "w").write(s); print("prep nice patched")
