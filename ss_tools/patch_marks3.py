"""Diagnostics only (MARKS3=1 builds): host marks around the first chunk's decode wait and first launches."""
def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)
p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, """    cuda_check(cudaEventSynchronize(decoded[b]), "huff decode");
""", """    if (c < 2) ss_mark(c == 0 ? "c0_wait" : "c1_wait");
    cuda_check(cudaEventSynchronize(decoded[b]), "huff decode");
    if (c < 2) ss_mark(c == 0 ? "c0_decoded" : "c1_decoded");
""")
if "engine.launch_split(slot, processed + size_t(count) >= n);" in s:  # split build (patch_split.py)
    s = sub(s, """        engine.launch_split(slot, processed + size_t(count) >= n);
""", """        if (batch_index < 3) ss_mark("before_launch");
        engine.launch_split(slot, processed + size_t(count) >= n);
        if (batch_index < 3) ss_mark("launched");
""")
else:
    s = sub(s, """        if (split) engine.launch_split(slot); else engine.launch(slot);
""", """        if (batch_index < 3) ss_mark("before_launch");
        if (split) engine.launch_split(slot); else engine.launch(slot);
        if (batch_index < 3) ss_mark("launched");
""")
s = sub(s, """    std::copy(h.meta, h.meta + m, meta[b]); count_of[b] = m; total_of[b] = total;
""", """    std::copy(h.meta, h.meta + m, meta[b]); count_of[b] = m; total_of[b] = total;
    if (c < 2) ss_mark(c == 0 ? "c0_issued" : "c1_issued");
""")
open(p, "w").write(s)
print("marks3 patched")
