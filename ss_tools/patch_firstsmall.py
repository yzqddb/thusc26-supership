"""Smallest files first (run inside runtime/ after all other patches). The first SS_FIRST_SORT (default 0 = off; measured: no gain)
images of the request are ordered by file size before processing, so the first group (8 images) is made of the
smallest of them: it is read, unstuffed and Huffman-decoded sooner and the GPU starts earlier. Only the processing
order changes; every image is processed exactly as before and its detections carry its own id.
A file whose size cannot be read keeps its place at the end of the sorted prefix."""
p = "supership_cuda_variable.cpp"; s = open(p).read()
old = "    size_t done = run_huff(images, writer, engine);"
new = """    {
      static const size_t first_sort = std::getenv("SS_FIRST_SORT") ? size_t(std::max(0, std::atoi(std::getenv("SS_FIRST_SORT")))) : size_t(0);
      const size_t m = std::min(first_sort, images.size());
      if (m > 1) {
        std::vector<std::pair<long long, size_t>> key(m);
        for (size_t i = 0; i < m; ++i) {
          struct stat st;
          key[i] = {::stat(images[i].path.c_str(), &st) == 0 ? (long long)st.st_size : std::numeric_limits<long long>::max(), i};
        }
        std::stable_sort(key.begin(), key.end());
        std::vector<Image> head; head.reserve(m);
        for (auto& k : key) head.push_back(std::move(images[k.second]));
        std::move(head.begin(), head.end(), images.begin());
      }
      ss_mark("first_sorted");
    }
    size_t done = run_huff(images, writer, engine);"""
assert old in s
s = s.replace(old, new, 1)
for inc in ("#include <sys/stat.h>", "#include <limits>", "#include <algorithm>"):
    if inc not in s: s = inc + "\n" + s
open(p, "w").write(s); print("first-small patched")
