"""Measure process-exit cost of a CUDA process under different resource footprints."""
import os, subprocess, sys, time
CHILD = r'''
import os, sys, time, mmap
mode = sys.argv[1]
import torch
torch.zeros(1, device="cuda")
if "reg" in mode:
    n = int(os.environ.get("REG_MB", "300")) << 20
    region = mmap.mmap(-1, n, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    t = torch.frombuffer(region, dtype=torch.uint8)
    torch.cuda.cudart().cudaHostRegister(t.data_ptr(), n, 0)
if "pin" in mode:
    p = torch.empty(int(os.environ.get("PIN_MB", "300")) << 20, dtype=torch.uint8).pin_memory()
if "dev" in mode:
    d = torch.empty(int(os.environ.get("DEV_MB", "2000")) << 20, dtype=torch.uint8, device="cuda")
if "trt" in mode:
    sys.path.insert(0, ".")
    from supership.trt_engine import TrtRunner
    import glob
    e = sorted(glob.glob("runtime/trt_cache/ship_e640*.engine"))[0]
    r1 = TrtRunner(e); r2 = TrtRunner(e, share=r1); r1.capture(); r2.capture()
if "unreg" in mode:
    torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
torch.cuda.synchronize()
sys.stdout.write("go\n"); sys.stdout.flush()
sys.stdin.readline()
os._exit(0)
'''
for mode in sys.argv[1:]:
    ts = []
    for _ in range(3):
        p = subprocess.Popen([sys.executable, "-c", CHILD, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p.stdout.readline()
        t0 = time.monotonic(); p.stdin.write(b"x\n"); p.stdin.flush(); p.wait()
        ts.append(time.monotonic() - t0)
    print("%-16s exit %.3f %.3f %.3f s" % (mode, *ts), flush=True)
