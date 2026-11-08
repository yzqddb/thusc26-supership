"""Cheaper final fsync: preallocate the output's blocks (KEEP_SIZE) and commit that metadata right
after opening the file, while inference is still running (run inside runtime/ after patch_overlap)."""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """  void start(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_); path_ = path; started_ = true; cv_.notify_all();
  }""", """  void start(const std::string& path, size_t expected_bytes = 0) {
    std::lock_guard<std::mutex> lock(mu_); path_ = path; expected_ = expected_bytes; started_ = true; cv_.notify_all();
  }""")
s = sub(s, """      file = std::fopen(path.c_str(), "wb");
      if (!file) throw std::runtime_error("cannot open output");""", """      file = std::fopen(path.c_str(), "wb");
      if (!file) throw std::runtime_error("cannot open output");
      if (expected_ > 0) {
        // Allocate the blocks now and commit that metadata while the GPU is still busy, so the final
        // fsync only has to persist the data tail and the new file size. Best effort only.
        if (fallocate(fileno(file), FALLOC_FL_KEEP_SIZE, 0, off_t(expected_)) == 0) fsync(fileno(file));
      }""")
s = sub(s, "  std::string path_; bool started_ = false, finished_ = false, aborted_ = false;",
        "  std::string path_; size_t expected_ = 0; bool started_ = false, finished_ = false, aborted_ = false;")
s = sub(s, """    writer.start(output);
    size_t done = run_huff(images, writer, engine);""", """    writer.start(output, images.size() * size_t(24000));
    size_t done = run_huff(images, writer, engine);""")
if "#include <fcntl.h>" not in s:
    s = "#include <fcntl.h>\n" + s
open(p, "w").write(s)
print("writer patched")
