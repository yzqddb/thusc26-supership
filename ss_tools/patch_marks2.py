"""Diagnostics only (MARKS2=1 builds): finer timeline marks around the metadata parse."""
def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)
p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, "  auto raw = read_bytes(metadata); Json meta = Json::parse(raw);",
        "  auto raw = read_bytes(metadata); ss_mark(\"meta_read\"); Json meta = Json::parse(raw); ss_mark(\"meta_json\");")
open(p, "w").write(s)
print("marks2 patched")
