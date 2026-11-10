"""Second Huffman chunk size (after patch_first): SS_SECOND_CHUNK (default SS_SECOND_CHUNK_DEFAULT).

The second chunk's decode runs beside the first batch's inference; with 16 images it finished about
0.8 ms after that batch, leaving the GPU idle. A smaller second chunk is decoded in time. Chunks:
first, second, then kChunk each. Same images, same order, same output.
"""
def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)
p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """  auto chunk_begin = [&](size_t c) { return c == 0 ? size_t(0) : first + (c - 1) * kChunk; };
  const size_t nchunks = n <= first ? 1 : 1 + (n - first + kChunk - 1) / kChunk;""",
"""#ifndef SS_SECOND_CHUNK_DEFAULT
#define SS_SECOND_CHUNK_DEFAULT kChunk
#endif
  static const size_t second = [] {
    int f = std::getenv("SS_SECOND_CHUNK") ? std::atoi(std::getenv("SS_SECOND_CHUNK")) : SS_SECOND_CHUNK_DEFAULT;
    if (f < kBatch || f > kChunk || f % kBatch) throw std::runtime_error("SS_SECOND_CHUNK must be a multiple of the batch size and at most the chunk size");
    return size_t(f);
  }();
  auto chunk_begin = [&](size_t c) { return c == 0 ? size_t(0) : c == 1 ? first : first + second + (c - 2) * kChunk; };
  auto chunk_of = [&](size_t idx) { return idx < first ? size_t(0) : idx < first + second ? size_t(1) : 2 + (idx - first - second) / kChunk; };
  auto chunk_cap = [&](size_t c) { return c == 0 ? first : c == 1 ? second : size_t(kChunk); };
  const size_t nchunks = n == 0 ? 0 : chunk_of(n - 1) + 1;""")
s = sub(s, "        size_t c = idx < first ? 0 : 1 + (idx - first) / kChunk;", "        size_t c = chunk_of(idx);")
s = sub(s, "    int m = int(std::min<size_t>(c == 0 ? first : size_t(kChunk), n - chunk_begin(c)));",
        "    int m = int(std::min<size_t>(chunk_cap(c), n - chunk_begin(c)));")
open(p, "w").write(s)
print("second chunk patched")
