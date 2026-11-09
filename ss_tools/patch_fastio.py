"""Shorter request start and end (run inside runtime/ after patch_metawarm).

1. Metadata: a small dedicated parser extracts "images"[*].id / file_name and joins paths with plain
   string concatenation; any unexpected input (non-integer id, escapes it does not handle, absolute
   file names, duplicate ids, malformed JSON, ...) falls back to the original nlohmann code, which
   then accepts or rejects it exactly as before.
2. Writer: the last batch (known from the image count) is formatted by several threads, one image
   range each, and written in order. The formatter works per image, so the bytes are identical.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()

fast = r'''
namespace fastmeta {
struct Cur { const char* s; const char* e; };
static void ws(Cur& c) { while (c.s < c.e && (*c.s == ' ' || *c.s == '\n' || *c.s == '\r' || *c.s == '\t')) ++c.s; }
static bool lit(Cur& c, char ch) { ws(c); if (c.s < c.e && *c.s == ch) { ++c.s; return true; } return false; }
static bool str(Cur& c, std::string* out) {
  ws(c);
  if (c.s >= c.e || *c.s != '"') return false;
  ++c.s;
  while (c.s < c.e) {
    char ch = *c.s++;
    if (ch == '"') return true;
    if ((unsigned char)ch < 0x20) return false;
    if (ch == '\\') {
      if (c.s >= c.e) return false;
      char d = *c.s++;
      if (d == '"' || d == '\\' || d == '/') { if (out) out->push_back(d); }
      else return false;  // other escapes: leave them to the full parser
    } else if (out) out->push_back(ch);
  }
  return false;
}
static bool integer(Cur& c, int64_t* v) {
  ws(c);
  const char* b = c.s;
  bool neg = c.s < c.e && *c.s == '-';
  if (neg) ++c.s;
  if (c.s >= c.e || *c.s < '0' || *c.s > '9' || (*c.s == '0' && c.s + 1 < c.e && c.s[1] >= '0' && c.s[1] <= '9')) return false;
  uint64_t x = 0; int digits = 0;
  while (c.s < c.e && *c.s >= '0' && *c.s <= '9') { x = x * 10 + uint64_t(*c.s - '0'); ++c.s; if (++digits > 17) return false; }
  if (c.s < c.e && (*c.s == '.' || *c.s == 'e' || *c.s == 'E')) return false;
  (void)b; *v = neg ? -int64_t(x) : int64_t(x); return true;
}
static bool skip(Cur& c, int depth) {
  if (depth > 64) return false;
  ws(c);
  if (c.s >= c.e) return false;
  char ch = *c.s;
  if (ch == '"') return str(c, nullptr);
  if (ch == '{') {
    ++c.s;
    if (lit(c, '}')) return true;
    do { if (!str(c, nullptr) || !lit(c, ':') || !skip(c, depth + 1)) return false; } while (lit(c, ','));
    return lit(c, '}');
  }
  if (ch == '[') {
    ++c.s;
    if (lit(c, ']')) return true;
    do { if (!skip(c, depth + 1)) return false; } while (lit(c, ','));
    return lit(c, ']');
  }
  if (ch == '-' || (ch >= '0' && ch <= '9')) {
    while (c.s < c.e && (std::strchr("+-.eE0123456789", *c.s) && *c.s)) ++c.s;
    return true;
  }
  for (const char* w : {"true", "false", "null"}) {
    size_t n = std::strlen(w);
    if (size_t(c.e - c.s) >= n && std::memcmp(c.s, w, n) == 0) { c.s += n; return true; }
  }
  return false;
}
// true: images filled exactly as the nlohmann path would; false: use the nlohmann path
static bool parse(const std::vector<unsigned char>& raw, const std::string& root, std::vector<Image>& images) {
  Cur c{reinterpret_cast<const char*>(raw.data()), reinterpret_cast<const char*>(raw.data()) + raw.size()};
  std::vector<std::pair<int64_t, std::string>> items;
  bool have_images = false;
  std::string key;
  if (!lit(c, '{')) return false;
  if (!lit(c, '}')) {
    do {
      key.clear();
      if (!str(c, &key) || !lit(c, ':')) return false;
      if (key == "images") {
        if (have_images) return false;  // duplicate key: leave it to the full parser
        have_images = true;
        if (!lit(c, '[')) return false;
        if (!lit(c, ']')) {
          do {
            if (!lit(c, '{')) return false;
            int64_t id = 0; std::string name; bool has_id = false, has_name = false;
            if (!lit(c, '}')) {
              do {
                key.clear();
                if (!str(c, &key) || !lit(c, ':')) return false;
                if (key == "id") { if (has_id || !integer(c, &id)) return false; has_id = true; }
                else if (key == "file_name") { if (has_name) return false; name.clear(); if (!str(c, &name)) return false; has_name = true; }
                else if (!skip(c, 0)) return false;
              } while (lit(c, ','));
              if (!lit(c, '}')) return false;
            }
            if (!has_id || !has_name || name.empty() || name[0] == '/') return false;
            items.emplace_back(id, std::move(name));
          } while (lit(c, ','));
          if (!lit(c, ']')) return false;
        }
      } else if (!skip(c, 0)) return false;
    } while (lit(c, ','));
    if (!lit(c, '}')) return false;
  }
  ws(c);
  if (c.s != c.e || !have_images) return false;
  std::vector<int64_t> ids; ids.reserve(items.size());
  for (auto& it : items) ids.push_back(it.first);
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) return false;  // duplicate: full path reports it
  if (root.empty()) return false;
  std::string prefix = root.back() == '/' ? root : root + "/";
  images.reserve(items.size());
  for (auto& it : items) images.push_back({prefix + it.second, it.first});
  return true;
}
}  // namespace fastmeta
'''
s = sub(s, "struct Image { std::string path; int64_t id; };\n", "struct Image { std::string path; int64_t id; };\n" + fast)
old = """  auto raw = read_bytes(metadata); Json meta = Json::parse(raw);
  if (!meta.contains("images") || !meta["images"].is_array()) throw std::runtime_error("missing image metadata");
  std::vector<Image> images; std::set<int64_t> seen;
  for (const auto& item : meta["images"]) {"""
new = """  auto raw = read_bytes(metadata);
  std::vector<Image> images;
  static const bool fast_meta = !(std::getenv("SS_FAST_META") && std::string(std::getenv("SS_FAST_META")) == "0");
  if (!fast_meta || !fastmeta::parse(raw, root, images)) {
  images.clear();
  Json meta = Json::parse(raw);
  if (!meta.contains("images") || !meta["images"].is_array()) throw std::runtime_error("missing image metadata");
  std::set<int64_t> seen;
  for (const auto& item : meta["images"]) {"""
s = sub(s, old, new)
old = """    images.push_back({(std::filesystem::path(root) / item["file_name"].get<std::string>()).string(), id});
  }
"""
new = """    images.push_back({(std::filesystem::path(root) / item["file_name"].get<std::string>()).string(), id});
  }
  }
"""
s = sub(s, old, new)

# ---- writer: parallel formatting of the last batch
s = sub(s, """  Writer(double threshold, int class_limit) : threshold_(threshold), class_limit_(class_limit) {
    thread_ = std::thread([this] { run(); });
  }""", """  Writer(double threshold, int class_limit) : threshold_(threshold), class_limit_(class_limit) {
    // helpers for the last batch, created and their buffers touched before READY (untimed)
    last_threads_ = std::getenv("SS_LAST_FMT_THREADS") ? std::max(1, std::atoi(std::getenv("SS_LAST_FMT_THREADS"))) : 4;
    last_threads_ = std::min(last_threads_, int(kBatch));
    part_.resize(last_threads_);
    pb_.assign(last_threads_, -1); pw_.assign(last_threads_, 0);
    for (int t = 0; t < last_threads_; ++t) {
      part_[t].assign(size_t((kBatch + last_threads_ - 1) / last_threads_ + 1) * kQueries * 256 + 1, 0);
      if (t) helpers_.emplace_back([this, t] { helper(t); });
    }
    thread_ = std::thread([this] { run(); });
  }""")
s = sub(s, """  void start(const std::string& path, size_t expected_bytes = 0) {
    std::lock_guard<std::mutex> lock(mu_); path_ = path; expected_ = expected_bytes; started_ = true; cv_.notify_all();
  }""", """  void start(const std::string& path, size_t expected_bytes = 0, size_t total_images = 0) {
    std::lock_guard<std::mutex> lock(mu_); path_ = path; expected_ = expected_bytes; total_images_ = total_images; started_ = true; cv_.notify_all();
  }""")
s = sub(s, """  int64_t count_ = 0; std::exception_ptr error_; double threshold_; int class_limit_;
};""", """  int64_t count_ = 0; std::exception_ptr error_; double threshold_; int class_limit_;
  size_t total_images_ = 0, images_done_ = 0;
  // last-batch helpers
  int last_threads_ = 1; std::vector<std::thread> helpers_; std::vector<std::vector<char>> part_;
  std::vector<int64_t> pb_, pw_; std::mutex hm_; std::condition_variable hcv_;
  const OutputBatch* job_ = nullptr; int job_gen_ = 0, job_done_ = 0; bool hstop_ = false;
  void format_part(const OutputBatch& b, int t) {
    int nimg = int(b.ids.size()), i0 = nimg * t / last_threads_, i1 = nimg * (t + 1) / last_threads_;
    pw_[t] = 0;
    pb_[t] = i1 > i0 ? ss_format_coco_limited(b.ids.data() + i0, b.labels.data() + size_t(i0) * kQueries,
        b.boxes.data() + size_t(i0) * kQueries * 4, b.scores.data() + size_t(i0) * kQueries, i1 - i0,
        kQueries, threshold_, class_limit_, part_[t].data(), part_[t].size(), &pw_[t]) : 0;
  }
  void helper(int t) {
    int seen = 0;
    while (true) {
      const OutputBatch* b;
      { std::unique_lock<std::mutex> l(hm_); hcv_.wait(l, [&] { return hstop_ || job_gen_ != seen; });
        if (hstop_) return; seen = job_gen_; b = job_; }
      format_part(*b, t);
      { std::lock_guard<std::mutex> l(hm_); ++job_done_; } hcv_.notify_all();
    }
  }
  void stop_helpers() {
    { std::lock_guard<std::mutex> l(hm_); hstop_ = true; } hcv_.notify_all();
    for (auto& h : helpers_) if (h.joinable()) h.join();
  }
};""")
old = """        int64_t written = 0;
        int64_t bytes = ss_format_coco_limited(batch.ids.data(), batch.labels.data(), batch.boxes.data(),
          batch.scores.data(), int(batch.ids.size()), kQueries, threshold_, class_limit_,
          formatted.data(), formatted.size(), &written);
        if (bytes < 0 || written < 0 || written > int64_t(batch.ids.size()) * kQueries)
          throw std::runtime_error("invalid detections");"""
new = """        int64_t written = 0, bytes = 0;
        const int nimg = int(batch.ids.size());
        images_done_ += size_t(nimg);
        if (total_images_ && images_done_ == total_images_ && last_threads_ > 1 && nimg > 1) {
          // last batch: nothing overlaps it any more; image ranges are formatted by the helpers and
          // joined with ',' exactly where the single call would have put one
          { std::lock_guard<std::mutex> l(hm_); job_ = &batch; job_done_ = 0; ++job_gen_; } hcv_.notify_all();
          format_part(batch, 0);
          { std::unique_lock<std::mutex> l(hm_); hcv_.wait(l, [&] { return job_done_ == last_threads_ - 1; }); }
          for (int t = 0; t < last_threads_; ++t) {
            if (pb_[t] < 0 || pw_[t] < 0) throw std::runtime_error("invalid detections");
            if (!pw_[t]) continue;
            if (written) formatted[size_t(bytes++)] = ',';
            std::memcpy(formatted.data() + bytes, part_[t].data(), size_t(pb_[t]));
            bytes += pb_[t]; written += pw_[t];
          }
        } else {
          bytes = ss_format_coco_limited(batch.ids.data(), batch.labels.data(), batch.boxes.data(),
            batch.scores.data(), nimg, kQueries, threshold_, class_limit_,
            formatted.data(), formatted.size(), &written);
        }
        if (bytes < 0 || written < 0 || written > int64_t(batch.ids.size()) * kQueries)
          throw std::runtime_error("invalid detections");"""
s = sub(s, old, new)
s = sub(s, """  ~Writer() { abort(); }""", """  ~Writer() { abort(); stop_helpers(); }""")
s = sub(s, "    writer.start(output, images.size() * size_t(24000));", "    writer.start(output, images.size() * size_t(24000), images.size());")
open(p, "w").write(s)
print("fastio patched")
