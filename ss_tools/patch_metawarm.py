"""Warm the metadata parsing path before READY with a synthetic document (run inside runtime/).

The first parse inside the timed window paid for cold code and allocator paths (~0.7 ms for a
13 KB file). Before the CPU spin warm-up (which must stay right before READY) the worker now parses a generated metadata document of
the same shape (fake ids and file names, no evaluation data) through the same steps.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """  {
    // CPU warm-up (untimed, no evaluation data): keep every core busy briefly""", """  {  // synthetic metadata parse (same code path as the request, generated content only)
    std::string fake = "{\\"info\\":{\\"description\\":\\"warm-up\\"},\\"images\\":[";
    for (int i = 0; i < 256; ++i)
      fake += std::string(i ? "," : "") + "{\\"id\\":" + std::to_string(i + 1) + ",\\"file_name\\":\\"warm_" + std::to_string(i) +
              ".jpg\\",\\"width\\":1024,\\"height\\":1024}";
    fake += "],\\"categories\\":[{\\"id\\":0,\\"name\\":\\"a\\"}]}";
    for (int rep = 0; rep < 3; ++rep) {
      Json wm = Json::parse(fake);
      std::vector<Image> wimages; std::set<int64_t> wseen;
      for (const auto& item : wm["images"]) {
        if (!item.is_object() || !item.contains("id") || !item["id"].is_number_integer() ||
            !item.contains("file_name") || !item["file_name"].is_string()) throw std::runtime_error("warm-up metadata");
        int64_t id = item["id"].get<int64_t>();
        wseen.insert(id);
        wimages.push_back({(std::filesystem::path("/nonexistent-warm-up") / item["file_name"].get<std::string>()).string(), id});
      }
      if (wimages.size() != 256) throw std::runtime_error("warm-up metadata");
    }
  }
  {
    // CPU warm-up (untimed, no evaluation data): keep every core busy briefly""")
open(p, "w").write(s)
print("metawarm patched")
