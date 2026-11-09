"""Smaller first Huffman chunk (run inside runtime/ after patch_async): SS_FIRST_CHUNK images
(default SS_FIRST_CHUNK_DEFAULT, a multiple of the batch size, at most the chunk size) form chunk 0,
so the first inference starts earlier; the remaining images use the normal chunk size.
Only the grouping changes; every image is processed identically.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """  const size_t nchunks = (n + kChunk - 1) / kChunk;
  HostChunk* host = g_host;""", """#ifndef SS_FIRST_CHUNK_DEFAULT
#define SS_FIRST_CHUNK_DEFAULT 16
#endif
  static const size_t first = [] {
    int f = std::getenv("SS_FIRST_CHUNK") ? std::atoi(std::getenv("SS_FIRST_CHUNK")) : SS_FIRST_CHUNK_DEFAULT;
    if (f < kBatch || f > kChunk || f % kBatch) throw std::runtime_error("SS_FIRST_CHUNK must be a multiple of the batch size and at most the chunk size");
    return size_t(f);
  }();
  auto chunk_begin = [&](size_t c) { return c == 0 ? size_t(0) : first + (c - 1) * kChunk; };
  const size_t nchunks = n <= first ? 1 : 1 + (n - first + kChunk - 1) / kChunk;
  HostChunk* host = g_host;""")
s = sub(s, """        size_t c = idx / kChunk; int pos = int(idx % kChunk); HostChunk& h = host[c % kHostBufs];""",
        """        size_t c = idx < first ? 0 : 1 + (idx - first) / kChunk;
        int pos = int(idx - chunk_begin(c)); HostChunk& h = host[c % kHostBufs];""")
s = sub(s, """    int m = int(std::min<size_t>(kChunk, n - c * kChunk));""",
        """    int m = int(std::min<size_t>(c == 0 ? first : size_t(kChunk), n - chunk_begin(c)));""")
s = sub(s, """          ids.push_back(images[c * kChunk + k * kBatch + j].id);""",
        """          ids.push_back(images[chunk_begin(c) + k * kBatch + j].id);""")
assert "c * kChunk" not in s
open(p, "w").write(s)
print("first chunk patched")
