"""Number of Huffman synchronisation passes per chunk (run inside runtime/ after patch_async).

The first launch of a chunk runs SS_HUFF_PASSES (default 8: with the chain walk in k_sync, 4 passes converge on all reference chunks) passes; the existing
convergence check re-runs the chunk with 256 passes when they were not enough, so the decoded
coefficients are the same for any value. SS_HUFF_TRACE_RETRY=1 reports retries on stderr.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """                   SS_RAW_STRIDE / 2, &work, 40, hs);""", """                   SS_RAW_STRIDE / 2, &work, huff_passes, hs);""")
s = sub(s, """  auto issue_chunk = [&](size_t c) {""", """#ifndef SS_HUFF_PASSES_DEFAULT
#define SS_HUFF_PASSES_DEFAULT 8
#endif
  static const int huff_passes = std::getenv("SS_HUFF_PASSES") ? std::max(2, std::atoi(std::getenv("SS_HUFF_PASSES"))) : SS_HUFF_PASSES_DEFAULT;
  auto issue_chunk = [&](size_t c) {""")
s = sub(s, """    if (*work.flag_host) {  // not converged within 40 passes: run again with more passes""",
        """    if (*work.flag_host) {  // not converged within huff_passes passes: run again with more passes
      if (std::getenv("SS_HUFF_TRACE_RETRY")) std::fprintf(stderr, "HUFF_RETRY chunk %zu\\n", c);""")
open(p, "w").write(s)
print("passes patched")
