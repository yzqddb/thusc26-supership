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

NET = 640
HERE = os.path.dirname(os.path.abspath(__file__))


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


def _worker_main(wid, region, slot_bytes, task_r, result_w, engine_sizes, half_sizes=()):
    try:
        ctypes.CDLL("libc.so.6").prctl(1, 9)  # PR_SET_PDEATHSIG SIGKILL
    except Exception:
        pass
    from turbojpeg import TJPF_RGB

    jpeg = _load_turbo()
    buf = np.frombuffer(region, dtype=np.uint8)
    rf = os.fdopen(task_r, "rb", buffering=0)
    paths = None
    import struct

    rec = struct.Struct("<iiiii")  # index, slot, width, height, kind(edge or 0 for 640)
    while True:
        head = rf.read(8)
        if len(head) < 8:
            os._exit(0)
        kind, n = struct.unpack("<ii", head)
        payload = b""
        while len(payload) < n:
            chunk = rf.read(n - len(payload))
            if not chunk:
                os._exit(0)
            payload += chunk
        if kind == 0:  # path list
            paths = payload.decode("utf-8").split("\n")
            continue
        if kind == 2:  # stop
            os._exit(0)
        # kind 1: work item list of (index, slot) pairs
        items = np.frombuffer(payload, dtype=np.int32).reshape(-1, 2)
        out = []
        for index, slot in items:
            index = int(index)
            slot = int(slot)
            with open(paths[index], "rb") as fh:
                data = fh.read()
            try:
                if half_sizes:
                    hw = jpeg.decode_header(data)
                    if hw[0] == hw[1] and hw[0] in half_sizes:
                        rgb = jpeg.decode(data, pixel_format=TJPF_RGB, scaling_factor=(1, 2))
                        h2, w2 = rgb.shape[0], rgb.shape[1]
                        base = slot * slot_bytes
                        buf[base: base + w2 * h2 * 3] = rgb.reshape(-1)
                        out.append(rec.pack(index, slot, hw[0], hw[1], w2))
                        continue
                rgb = jpeg.decode(data, pixel_format=TJPF_RGB)
            except Exception:
                from PIL import Image
                import io

                rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            h, w = rgb.shape[0], rgb.shape[1]
            base = slot * slot_bytes
            if w == h and w in engine_sizes and w * h * 3 <= slot_bytes:
                buf[base: base + w * h * 3] = rgb.reshape(-1)
                edge = w
            else:
                from PIL import Image

                small = np.asarray(Image.fromarray(rgb).resize((NET, NET), Image.BILINEAR))
                buf[base: base + NET * NET * 3] = small.reshape(-1)
                edge = 0
            out.append(rec.pack(index, slot, w, h, edge))
        os.write(result_w, b"".join(out))


class DecodePool:
    def __init__(self, workers, slots, slot_bytes, engine_sizes, half_sizes=()):
        self.workers = workers
        self.slots = slots
        self.slot_bytes = slot_bytes
        self.region = mmap.mmap(-1, slots * slot_bytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
        self.result_r, self.result_w = os.pipe()
        self.task_w = []
        self.pids = []
        for wid in range(workers):
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(w)
                os.close(self.result_r)
                for other in self.task_w:
                    os.close(other)
                _worker_main(wid, self.region, slot_bytes, r, self.result_w, set(engine_sizes), set(half_sizes))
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
            os.system("gcc -O3 -march=x86-64-v2 -shared -fPIC -o %s %s -lm" % (so, src))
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
                 device="cuda:0", warmup=True, half_sizes=()):
        """engines: {input_edge: engine_path}; edge 640 means 'already resized'."""
        self.batch = batch
        self.keep = keep
        self.threshold = float(threshold)
        self.engine_paths = dict(engines)
        if 640 not in self.engine_paths:
            raise ValueError("a 640 engine is required for the fallback path")
        max_edge = max(self.engine_paths)
        self.slot_bytes = max_edge * max_edge * 3
        self.nslots = slots or max(batch * 6, workers * 8)
        big = [e for e in self.engine_paths if e != 640]
        half = [h for h in half_sizes if h // 2 in self.engine_paths]
        # Fork before CUDA exists in this process.
        self.pool = DecodePool(workers, self.nslots, self.slot_bytes, big, half)
        self.formatter = Formatter()

        import torch
        from supership.trt_engine import TrtRunner

        self.torch = torch
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.runners = {}
        for edge, path in self.engine_paths.items():
            r = TrtRunner(path, device)
            if r.batch != batch:
                raise ValueError("engine %s has batch %d, expected %d" % (path, r.batch, batch))
            self.runners[edge] = r
        # One compute stream shared by all engines.
        self.stream = torch.cuda.Stream(device=self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        for r in self.runners.values():
            r.stream = self.stream
            r.tensors["images"].zero_()
            r.tensors["sizes"].fill_(1024.0)
            r.capture()
        self.topk = self.runners[640].tensors["scores"].shape[1]
        self.keep = min(self.keep, self.topk)
        # Pin the shared ring so H2D copies DMA straight from it.
        self.ring = torch.frombuffer(self.pool.region, dtype=torch.uint8)
        rc = torch.cuda.cudart().cudaHostRegister(self.ring.data_ptr(), self.ring.numel(), 0)
        self.pinned = int(rc) == 0 if not isinstance(rc, tuple) else int(rc[0]) == 0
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
            for r in self.runners.values():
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
            r = self.runners[edge]
            inp = r.tensors["images"]
            flat = inp.view(self.batch, -1)
            per = edge * edge * 3
            nimg = len(items)
            out_free.acquire()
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
                self.copy_stream.wait_stream(self.stream)  # previous replay finished reading inputs
                for j, (index, slot, w, hh) in enumerate(items):
                    src = self.ring[slot * self.slot_bytes: slot * self.slot_bytes + per]
                    flat[j].copy_(src, non_blocking=True)
                r.tensors["sizes"].copy_(sz, non_blocking=True)
                cev = torch.cuda.Event()
                cev.record(self.copy_stream)
            copy_done.append((cev, [it[1] for it in items]))
            self.stream.wait_event(cev)
            r.launch()
            with torch.cuda.stream(self.stream):
                h["labels"].copy_(r.tensors["labels"], non_blocking=True)
                h["boxes"].copy_(r.tensors["boxes"], non_blocking=True)
                h["scores"].copy_(r.tensors["scores"], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.stream)
            bids = ids[[it[0] for it in items]]
            wq.put((ev, k, nimg, bids))
            launched += nimg

        while done < n:
            release_copied()
            dispatch()
            if next_task - received == 0 and next_task < n:
                release_copied(block=True)
                dispatch()
            data = rf.read(rec.size * 64)
            if not data:
                raise RuntimeError("decode workers exited early")
            data = leftover + data
            m = len(data) // rec.size
            leftover = data[m * rec.size:]
            for j in range(m):
                index, slot, w, hh, edge = rec.unpack_from(data, j * rec.size)
                key = edge if edge else 640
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
        t_loop = time.perf_counter()
        # Workers are no longer needed: stop them while the GPU drains.
        self.pool.kill()
        wq.put(None)
        wt.join()
        if state["error"] is not None:
            raise state["error"]
        os.write(out_fd, b"]")
        os.fsync(out_fd)
        os.close(out_fd)
        t_end = time.perf_counter()
        log("images=%d dets=%d loop=%.3f total=%.3f" % (n, state["count"], t_loop - t0, t_end - t0))
        return {"images": n, "detections": state["count"], "seconds": t_end - t0}
