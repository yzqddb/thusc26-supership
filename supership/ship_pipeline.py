"""SuperShip end-to-end pipeline: CPU JPEG decode pool -> pinned shared ring ->
TensorRT (preprocess + RT-DETRv4-S + postprocess in one engine, CUDA graph) ->
C JSON formatter in a GIL-free thread -> output file.

Numerics follow the baseline (generate_submission.py):
  * pixels: libjpeg-turbo decode (pixel identical to PIL convert("RGB")),
  * resize: bit-exact PIL BILINEAR emulation inside the engine for the sizes we
    have an engine for; other sizes are resized by PIL in the worker (exact),
  * model: same weights, BN fused (deploy), TensorRT FP16,
  * postprocess: sigmoid + top-k over queries*classes, boxes scaled to the
    original size; only the top `keep` (default 100 = COCO maxDets) are written,
  * JSON: boxes rounded to 2 decimals, scores to 5.
"""

import ctypes
import json
import mmap
import os
import signal
import sys
import threading
import time

import numpy as np

NET = int(os.environ.get("SS_NET", "640"))  # network input edge
HERE = os.path.dirname(os.path.abspath(__file__))


def _mark(name):
    if os.environ.get("SS_MARKS") == "1":
        sys.stderr.write("MARK %s %.6f\n" % (name, time.monotonic()))
        sys.stderr.flush()


def log(msg):
    if os.environ.get("SS_VERBOSE", "0") == "1":
        print("[ship %.3f] %s" % (time.perf_counter(), msg), file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- decode workers

def _load_turbo():
    from turbojpeg import TurboJPEG

    cands = [os.environ.get("SS_TURBOJPEG_LIB", ""),
             os.path.join(os.getcwd(), "runtime", "lib", "libturbojpeg.so.0")]
    for c in cands:
        if c and os.path.exists(c):
            try:
                return TurboJPEG(lib_path=c)
            except Exception:
                pass
    return TurboJPEG()


def load_decoder():
    so = os.path.join(HERE, "csrc", "libssdec.so")
    src = os.path.join(HERE, "csrc", "dec.c") + " " + os.path.join(HERE, "csrc", "coef.c")
    newest = max(os.path.getmtime(os.path.join(HERE, "csrc", f)) for f in ("dec.c", "coef.c"))
    if not os.path.exists(so) or os.path.getmtime(so) < newest:
        rt = os.path.join(os.getcwd(), "runtime")
        flags = "-I%s/include -L%s/lib -Wl,-rpath,'$ORIGIN/../../runtime/lib'" % (rt, rt)
        prefix = os.environ.get("CONDA_PREFIX", "")
        if prefix:
            flags += " -I%s/include -L%s/lib" % (prefix, prefix)
        os.system("gcc -O2 -shared -fPIC %s -o %s %s -lturbojpeg -ljpeg" % (flags, so, src))
    lib = ctypes.CDLL(so)
    lib.ss_header.argtypes = [ctypes.c_void_p, ctypes.c_size_t] + [ctypes.POINTER(ctypes.c_int)] * 3
    lib.ss_decode_rgb.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.ss_decode_yuv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                  ctypes.POINTER(ctypes.c_int)]
    lib.ss_decode_coef.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    return lib


COEF = 40000  # key offset for Huffman-only (DCT coefficient) payloads: key = COEF + edge


def coef_bytes(edge):
    return (256 + edge * edge * 3 // 2) * 2


YUV = 20000  # engine key offset for planar-YUV-input engines: key = YUV + edge


def _worker_main(wid, region, slot_bytes, task_r, result_w, engine_sizes, half_sizes=(), dec=None):
    try:
        ctypes.CDLL("libc.so.6").prctl(1, 9)  # PR_SET_PDEATHSIG SIGKILL
    except Exception:
        pass
    import struct

    buf = np.frombuffer(region, dtype=np.uint8)
    base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(region))
    rf = os.fdopen(task_r, "rb", buffering=0)
    spin = [False]

    class _SpinReader:
        """Blocking reads, or busy polling (sched_yield) after a kind-4 command, so the core stays
        active while the worker waits: an idle vCPU needs milliseconds to wake up and ramp up."""

        def read(self, n):
            if not spin[0]:
                return rf.read(n)
            out = b""
            while len(out) < n:
                try:
                    chunk = os.read(task_r, n - len(out))
                except BlockingIOError:
                    os.sched_yield()
                    continue
                if not chunk:
                    return out
                out += chunk
            return out

    reader = _SpinReader()
    paths = None
    rec = struct.Struct("<iiiii")  # index, slot, width, height, edge (0 = already 640)
    W, H, S = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    OW, OH = ctypes.c_int(), ctypes.c_int()
    data = bytearray(4 << 20)
    data_ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
    scratch = np.empty(slot_bytes * 4, dtype=np.uint8)

    def read_file(path):
        nonlocal data, data_ptr
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size > len(data):
                data = bytearray(size + (1 << 20))
                data_ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
            mv = memoryview(data)
            got = 0
            while got < size:
                n = os.readv(fd, [mv[got:size]])
                if n <= 0:
                    break
                got += n
            return got
        finally:
            os.close(fd)

    wstats = os.environ.get("SS_WSTATS") == "1"
    busy = 0.0
    nimg = 0
    t_first = None
    while True:
        t_wait = time.perf_counter()
        head = reader.read(8)
        if len(head) < 8:
            os._exit(0)
        if t_first is None and paths is not None:
            t_first = t_wait
        kind, n = struct.unpack("<ii", head)
        payload = b""
        while len(payload) < n:
            chunk = reader.read(n - len(payload))
            if not chunk:
                os._exit(0)
            payload += chunk
        if kind == 0:  # path list
            paths = payload.decode("utf-8").split("\n")
            continue
        if kind == 4:  # switch to busy polling (sent right before READY)
            os.set_blocking(task_r, False)
            spin[0] = True
            continue
        if kind == 3:  # warm-up on a synthetic JPEG generated during init
            blob = np.frombuffer(payload, dtype=np.uint8)
            scratch_ptr = scratch.ctypes.data
            for _ in range(int(os.environ.get("SS_WARM_DECODES", "12"))):
                dec.ss_header(blob.ctypes.data, blob.size, ctypes.byref(W), ctypes.byref(H), ctypes.byref(S))
                dec.ss_decode_yuv(blob.ctypes.data, blob.size, scratch_ptr, scratch.nbytes,
                                  ctypes.byref(OW), ctypes.byref(OH), ctypes.byref(S))
                dec.ss_decode_coef(blob.ctypes.data, blob.size, scratch_ptr, scratch.nbytes,
                                   ctypes.byref(OW), ctypes.byref(OH))
                dec.ss_decode_rgb(blob.ctypes.data, blob.size, 1, 1, scratch_ptr, scratch.nbytes,
                                  ctypes.byref(OW), ctypes.byref(OH))
            buf[:] = buf  # touch the whole shared ring
            os.write(result_w, b"W")
            continue
        if kind == 2:
            os._exit(0)
        items = np.frombuffer(payload, dtype=np.int32).reshape(-1, 2)
        t_busy = time.perf_counter()
        out = []
        for index, slot in items:
            index = int(index)
            slot = int(slot)
            size = read_file(paths[index])
            off = slot * slot_bytes
            ok = dec.ss_header(data_ptr, size, ctypes.byref(W), ctypes.byref(H), ctypes.byref(S)) == 0
            w, h = W.value, H.value
            if ok and w == h and S.value == 2 and (COEF + w) in engine_sizes:
                rc = dec.ss_decode_coef(data_ptr, size, base_ptr + off, slot_bytes,
                                        ctypes.byref(OW), ctypes.byref(OH))
                if rc == 0:
                    out.append(rec.pack(index, slot, w, h, COEF + w))
                    continue
            if ok and w == h and S.value == 2 and (YUV + w) in engine_sizes:
                if dec.ss_decode_yuv(data_ptr, size, base_ptr + off, slot_bytes,
                                     ctypes.byref(OW), ctypes.byref(OH), ctypes.byref(S)) == 0:
                    out.append(rec.pack(index, slot, w, h, YUV + w))
                    continue
            if ok and w == h and w in half_sizes:
                if dec.ss_decode_rgb(data_ptr, size, 1, 2, base_ptr + off, slot_bytes,
                                     ctypes.byref(OW), ctypes.byref(OH)) == 0:
                    out.append(rec.pack(index, slot, w, h, OW.value))
                    continue
            if ok and w == h and w in engine_sizes and w * h * 3 <= slot_bytes:
                if dec.ss_decode_rgb(data_ptr, size, 1, 1, base_ptr + off, slot_bytes,
                                     ctypes.byref(OW), ctypes.byref(OH)) == 0:
                    out.append(rec.pack(index, slot, w, h, w))
                    continue
            # Generic path: full decode, then PIL's resize (exactly the baseline transform).
            from PIL import Image

            rgb = None
            if ok and w * h * 3 <= scratch.size:
                if dec.ss_decode_rgb(data_ptr, size, 1, 1, scratch.ctypes.data, scratch.size,
                                     ctypes.byref(OW), ctypes.byref(OH)) == 0:
                    rgb = scratch[: w * h * 3].reshape(h, w, 3)
            if rgb is None:
                import io

                im = Image.open(io.BytesIO(bytes(data[:size]))).convert("RGB")
                w, h = im.size
            else:
                im = Image.fromarray(rgb)
            small = np.asarray(im.resize((NET, NET), Image.BILINEAR))
            buf[off: off + NET * NET * 3] = small.reshape(-1)
            out.append(rec.pack(index, slot, w, h, 0))
        os.write(result_w, b"".join(out))
        if wstats:
            busy += time.perf_counter() - t_busy
            nimg += len(items)
            with open("/dev/shm/wstats_%d" % os.getpid(), "w") as fh:
                fh.write("%d %.6f %.6f\n" % (nimg, busy, time.perf_counter() - (t_first or t_busy)))


class DecodePool:
    def __init__(self, workers, slots, slot_bytes, engine_sizes, half_sizes=()):
        self.workers = workers
        self.slots = slots
        self.slot_bytes = slot_bytes
        self.region = mmap.mmap(-1, slots * slot_bytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
        self.result_r, self.result_w = os.pipe()
        self.task_w = []
        self.pids = []
        dec = load_decoder()
        for wid in range(workers):
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(w)
                os.close(self.result_r)
                for other in self.task_w:
                    os.close(other)
                _worker_main(wid, self.region, slot_bytes, r, self.result_w, set(engine_sizes), set(half_sizes), dec)
                os._exit(0)
            os.close(r)
            self.task_w.append(w)
            self.pids.append(pid)
        os.close(self.result_w)
        self.result_file = os.fdopen(self.result_r, "rb", buffering=0)

    def send(self, wid, kind, payload):
        import struct

        data = struct.pack("<ii", kind, len(payload)) + payload
        mv = memoryview(data)
        while mv:
            n = os.write(self.task_w[wid], mv)
            mv = mv[n:]

    def warmup(self, blob):
        for w in range(self.workers):
            self.send(w, 3, blob)
        got = 0
        while got < self.workers:
            got += len(os.read(self.result_r, self.workers))

    def start_spinning(self):
        for w in range(self.workers):
            self.send(w, 4, b"")

    def kill(self):
        for pid in self.pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for pid in self.pids:
            try:
                os.waitpid(pid, 0)
            except OSError:
                pass


# ----------------------------------------------------------------------------- formatter

class Formatter:
    def __init__(self):
        so = os.path.join(HERE, "csrc", "libssfmt.so")
        src = os.path.join(HERE, "csrc", "fmt.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            os.system("gcc -O3 -shared -fPIC -o %s %s -lm" % (so, src))
        self.lib = ctypes.CDLL(so)
        f = self.lib.format_batch
        f.restype = ctypes.c_longlong
        f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int,
                      ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
        self.fn = f

    def format(self, ids, labels, boxes, scores, n, keep, stride, threshold, first, out):
        count = ctypes.c_longlong(0)
        nbytes = self.fn(n, keep, stride, ids.ctypes.data, labels.ctypes.data, boxes.ctypes.data,
                         scores.ctypes.data, threshold, 1 if first else 0, out.ctypes.data,
                         ctypes.byref(count))
        return nbytes, count.value


# ----------------------------------------------------------------------------- detector

class ShipDetector:
    def __init__(self, engines, batch=16, workers=8, slots=None, keep=100, threshold=0.0,
                 device="cuda:0", warmup=True, half_sizes=(), pre_sizes=(), pre_yuv=False,
                 pre_coef=False):
        """pre_sizes: square edges handled by the GPU preprocessing kernels (decode to YUV when
        pre_yuv, else RGB) feeding the 640 engine."""
        """engines: {input_edge: engine_path}; edge 640 means 'already resized'."""
        self.batch = batch
        self.keep = keep
        self.threshold = float(threshold)
        self.engine_paths = dict(engines)
        if NET not in self.engine_paths:
            raise ValueError("a %d engine is required for the fallback path" % NET)
        self.pre_sizes = sorted(set(int(x) for x in pre_sizes))
        self.pre_keys = (set(self.pre_sizes) | set(YUV + x for x in self.pre_sizes)
                         | set(COEF + x for x in self.pre_sizes))
        # Slot size: the largest payload a worker will place in the ring. Pinned (registered)
        # host memory costs ~0.4 ms/MB at process exit, inside the timed window, so keep it small.
        need = [NET * NET * 3]
        for e in self.engine_paths:
            if e >= YUV:
                need.append((e - YUV) ** 2 * 3 // 2)
            elif e != NET:
                need.append(e * e * 3)
        for x in self.pre_sizes:
            need.append(coef_bytes(x) if pre_coef else (x * x * 3 // 2 if pre_yuv else x * x * 3))
        self.slot_bytes = (max(need) + 4095) // 4096 * 4096
        self.nslots = int(os.environ.get("SS_SLOTS", "0")) or slots or batch * 2 + 8
        big = [e for e in self.engine_paths if e != NET]
        big += list(self.pre_sizes) + ([YUV + x for x in self.pre_sizes] if (pre_yuv or pre_coef) else [])
        big += [COEF + x for x in self.pre_sizes] if pre_coef else []
        half = [h for h in half_sizes if h // 2 in self.engine_paths]
        # Fork before CUDA exists in this process.
        self.pool = DecodePool(workers, self.nslots, self.slot_bytes, big, half)
        self.formatter = Formatter()
        try:
            import io
            from PIL import Image

            rng = np.random.default_rng(0)
            base = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(base).resize((1024, 1024), Image.BILINEAR)
            bio = io.BytesIO()
            img.save(bio, format="JPEG", quality=95, subsampling=2)
            self.pool.warmup(bio.getvalue())
        except Exception as exc:  # warm-up is an optimisation only
            log("decode warm-up skipped: %s" % exc)

        import torch
        from supership.trt_engine import TrtRunner

        self.torch = torch
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        # Two execution contexts (own input/output buffers + CUDA graph) per engine, used
        # alternately, so the H2D copy of batch k+1 overlaps the compute of batch k.
        self.nctx = int(os.environ.get("SS_CONTEXTS", "2"))
        self.runners = {}
        for edge, path in self.engine_paths.items():
            first = TrtRunner(path, device)
            if first.batch != batch:
                raise ValueError("engine %s has batch %d, expected %d" % (path, first.batch, batch))
            group = [first] + [TrtRunner(path, device, share=first) for _ in range(self.nctx - 1)]
            self.runners[edge] = group
        self.turn = {edge: 0 for edge in self.runners}
        # One compute stream shared by all engines.
        self.stream = torch.cuda.Stream(device=self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        for group in self.runners.values():
            for r in group:
                r.stream = self.stream
                r.tensors["images"].zero_()
                r.tensors["sizes"].fill_(1024.0)
                r.capture()
                r.free_event = None  # compute that last read this context's inputs
        self.topk = self.runners[NET][0].tensors["scores"].shape[1]
        self.pre = None
        if self.pre_sizes:
            from supership.gpu_pre import GpuPre

            self.pre = GpuPre(self.pre_sizes, batch, out=NET, device=device)
            smax = max(self.pre_sizes)
            for r in self.runners[NET]:
                r.stage = torch.empty((batch, max(smax * smax * 3, coef_bytes(smax))), dtype=torch.uint8,
                                      device=self.device)
            # warm the kernels up
            r0 = self.runners[NET][0]
            for x in self.pre_sizes:
                self.pre.run("rgb", r0.stage, x, batch, r0.tensors["images"], self.stream.cuda_stream)
                self.pre.run("yuv", r0.stage, x, batch, r0.tensors["images"], self.stream.cuda_stream)
            self.stream.synchronize()
        self.keep = min(self.keep, self.topk)
        # Pin the shared ring so H2D copies DMA straight from it.
        self.ring = torch.frombuffer(self.pool.region, dtype=torch.uint8)
        if os.environ.get("SS_NO_REGISTER") == "1":
            self.pinned = False
        else:
            rc = torch.cuda.cudart().cudaHostRegister(self.ring.data_ptr(), self.ring.numel(), 0)
            self.pinned = int(rc) == 0 if not isinstance(rc, tuple) else int(rc[0]) == 0
        log("ring registered=%s is_pinned=%s" % (self.pinned, self.ring[:16].is_pinned()))
        # Host output buffers (double buffered per in-flight batch).
        self.nout = 4
        self.host_out = []
        for _ in range(self.nout):
            self.host_out.append({
                "labels": torch.empty((batch, self.topk), dtype=torch.int32).pin_memory(),
                "boxes": torch.empty((batch, self.topk, 4), dtype=torch.float32).pin_memory(),
                "scores": torch.empty((batch, self.topk), dtype=torch.float32).pin_memory(),
                "sizes": torch.empty((batch, 2), dtype=torch.float32).pin_memory(),
            })
        self.text = [np.empty(batch * keep * 160 + 16, dtype=np.uint8) for _ in range(self.nout)]
        if warmup:
            for group in self.runners.values():
                for r in group:
                    for _ in range(3):
                        r.launch()
            self.stream.synchronize()
            # Warm the formatter too.
            ids = np.zeros(batch, dtype=np.int64)
            h = self.host_out[0]
            self.formatter.format(ids, h["labels"].numpy(), h["boxes"].numpy(), h["scores"].numpy(),
                                  batch, self.keep, self.topk, self.threshold, True, self.text[0])
        torch.cuda.synchronize()

    # ------------------------------------------------------------------ run
    def run(self, image_dir, meta_file, output_file):
        torch = self.torch
        t0 = time.perf_counter()
        _mark("run_start")
        import resource

        _ru = resource.getrusage(resource.RUSAGE_SELF)
        self._ru0 = (_ru.ru_utime, _ru.ru_stime)
        with open(meta_file, "rb") as fh:
            meta = json.loads(fh.read())
        images = meta["images"]
        n = len(images)
        paths = [os.path.join(image_dir, e["file_name"]) for e in images]
        ids = np.array([int(e["id"]) for e in images], dtype=np.int64)
        blob = "\n".join(paths).encode("utf-8")
        W = self.pool.workers
        for w in range(W):
            self.pool.send(w, 0, blob)
        _mark("paths_sent")

        out_fd = os.open(output_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.write(out_fd, b"[")

        # Writer thread: waits for a batch's D2H event, formats in C (GIL released), writes.
        import queue

        wq = queue.Queue()
        state = {"first": True, "count": 0, "error": None}

        def writer():
            try:
                while True:
                    item = wq.get()
                    if item is None:
                        return
                    event, k, nimg, bids = item
                    event.synchronize()
                    h = self.host_out[k]
                    nbytes, cnt = self.formatter.format(
                        bids, h["labels"].numpy(), h["boxes"].numpy(), h["scores"].numpy(),
                        nimg, self.keep, self.topk, self.threshold, state["first"], self.text[k])
                    if cnt:
                        state["first"] = False
                    state["count"] += cnt
                    mv = memoryview(self.text[k])[:nbytes]
                    while mv:
                        mv = mv[os.write(out_fd, mv):]
                    out_free.release()
            except BaseException as exc:  # surface in the main thread
                state["error"] = exc
                out_free.release()

        out_free = threading.Semaphore(self.nout)
        wt = threading.Thread(target=writer, daemon=True)
        wt.start()

        # Dispatch: round-robin chunks of work to workers, bounded by free slots.
        free_slots = list(range(self.nslots))[::-1]
        next_task = 0
        chunk = int(os.environ.get("SS_CHUNK", "2"))
        import struct

        rec = struct.Struct("<iiiii")

        def dispatch():
            nonlocal next_task
            w = dispatch.w
            while free_slots and next_task < n:
                take = min(chunk, len(free_slots), n - next_task)
                pairs = np.empty((take, 2), dtype=np.int32)
                for j in range(take):
                    pairs[j, 0] = next_task + j
                    pairs[j, 1] = free_slots.pop()
                next_task += take
                self.pool.send(w, 1, pairs.tobytes())
                w = (w + 1) % W
            dispatch.w = w

        dispatch.w = 0
        dispatch()

        stats = {"wait_out": 0.0, "wait_dec": 0.0}
        pending = {}  # edge -> list of (index, slot, w, h)
        done = 0
        received = 0
        kslot = 0
        rf = self.pool.result_file
        leftover = b""
        launched = 0
        copy_done = []  # (event, slots) waiting to be released

        def release_copied(block=False):
            while copy_done and (block or copy_done[0][0].query()):
                ev, slots = copy_done.pop(0)
                ev.synchronize()
                free_slots.extend(slots)

        def launch(edge, items):
            nonlocal kslot, launched
            pre_kind = None
            if edge in self.pre_keys:
                pre_kind = "coef" if edge >= COEF else ("yuv" if edge >= YUV else "rgb")
                src_edge = edge % YUV if edge < COEF else edge - COEF
                gkey = NET
            else:
                gkey = edge
            group = self.runners[gkey]
            r = group[self.turn[gkey]]
            self.turn[gkey] = (self.turn[gkey] + 1) % len(group)
            if pre_kind:
                flat = r.stage
                per = {"rgb": src_edge * src_edge * 3, "yuv": src_edge * src_edge * 3 // 2,
                       "coef": coef_bytes(src_edge)}[pre_kind]
            else:
                flat = r.tensors["images"].view(self.batch, -1)
                per = flat.shape[1]
            nimg = len(items)
            ta = time.perf_counter()
            out_free.acquire()
            stats["wait_out"] += time.perf_counter() - ta
            if state["error"] is not None:
                raise state["error"]
            k = kslot
            kslot = (kslot + 1) % self.nout
            h = self.host_out[k]
            sz = h["sizes"]
            sz_np = sz.numpy()
            for j, (index, slot, w, hh) in enumerate(items):
                sz_np[j, 0] = w
                sz_np[j, 1] = hh
            for j in range(nimg, self.batch):
                sz_np[j] = sz_np[nimg - 1]
            # H2D on the copy stream, then compute waits.
            with torch.cuda.stream(self.copy_stream):
                if r.free_event is not None:  # the replay that last read these inputs
                    self.copy_stream.wait_event(r.free_event)
                for j, (index, slot, w, hh) in enumerate(items):
                    src = self.ring[slot * self.slot_bytes: slot * self.slot_bytes + per]
                    flat[j, :per].copy_(src, non_blocking=True)
                r.tensors["sizes"].copy_(sz, non_blocking=True)
                cev = torch.cuda.Event(blocking=True)
                cev.record(self.copy_stream)
            copy_done.append((cev, [it[1] for it in items]))
            self.stream.wait_event(cev)
            if pre_kind:
                src_view = r.stage[:, :per]
                if pre_kind == "coef":
                    src_view = r.stage.view(torch.int16)[:, : per // 2]
                self.pre.run(pre_kind, src_view, src_edge, nimg, r.tensors["images"], self.stream.cuda_stream)
            r.launch()
            fev = torch.cuda.Event(blocking=True)
            fev.record(self.stream)
            r.free_event = fev
            with torch.cuda.stream(self.stream):
                h["labels"].copy_(r.tensors["labels"], non_blocking=True)
                h["boxes"].copy_(r.tensors["boxes"], non_blocking=True)
                h["scores"].copy_(r.tensors["scores"], non_blocking=True)
                ev = torch.cuda.Event(blocking=True)
                ev.record(self.stream)
            bids = ids[[it[0] for it in items]]
            wq.put((ev, k, nimg, bids))
            launched += nimg
            if "first" not in stats:
                stats["first"] = time.perf_counter() - t0

        while done < n:
            release_copied()
            dispatch()
            if next_task - received == 0 and next_task < n:
                release_copied(block=True)
                dispatch()
            ta = time.perf_counter()
            data = rf.read(rec.size * 64)
            stats["wait_dec"] += time.perf_counter() - ta
            if not data:
                raise RuntimeError("decode workers exited early")
            data = leftover + data
            m = len(data) // rec.size
            leftover = data[m * rec.size:]
            for j in range(m):
                index, slot, w, hh, edge = rec.unpack_from(data, j * rec.size)
                if received == 0:
                    _mark("first_decoded")
                if received == n - 1:
                    _mark("all_decoded")
                key = edge if edge else NET
                lst = pending.setdefault(key, [])
                lst.append((index, slot, w, hh))
                received += 1
                if len(lst) == self.batch:
                    launch(key, lst)
                    pending[key] = []
                    done += self.batch
            if received == n:
                for key, lst in pending.items():
                    if lst:
                        launch(key, lst)
                        done += len(lst)
                pending = {}
                _mark("last_launch")
        t_loop = time.perf_counter()
        _mark("loop_done")
        # Workers are no longer needed: stop them while the GPU drains.
        self.pool.kill()
        _mark("workers_killed")
        wq.put(None)
        wt.join()
        _mark("writer_done")
        if os.environ.get("SS_WSTATS") == "1":
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF)
            sys.stderr.write("MAINCPU user %.3f sys %.3f\n" % (ru.ru_utime - self._ru0[0], ru.ru_stime - self._ru0[1]))
        if state["error"] is not None:
            raise state["error"]
        os.write(out_fd, b"]")
        _mark("written")
        os.fsync(out_fd)
        os.close(out_fd)
        _mark("fsynced")
        t_end = time.perf_counter()
        log("images=%d dets=%d loop=%.3f total=%.3f wait_dec=%.3f wait_out=%.3f first_launch=%.3f" % (
            n, state["count"], t_loop - t0, t_end - t0, stats["wait_dec"], stats["wait_out"],
            stats.get("first", 0.0)))
        return {"images": n, "detections": state["count"], "seconds": t_end - t0}
