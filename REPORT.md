# SuperShip / RT-DETRv4-S 推理加速报告

本报告描述提交包 `thusc26-supership` 的推理管线实现、实测数据与取舍依据。所有数字都在同一台 RTX 4090（24 GB）上测得，评测协议与 `supership/benchmark_submission.py` 一致（起 READY 行 → 发请求 → 计时到进程组退出）。

## 1. 结论

| 场景 | 基线（`run.sh` 原版） | 本提交 | 加速比 |
| --- | --- | --- | --- |
| reference 200 图（1024×1024，官方 harness 中位数） | **3.939 s**（19.70 ms/图） | **0.79 s**（3.96 ms/图） | **5.0×** |
| val 1030 图（930×930，进程内计时） | 14.90 ms/图 | **1.63 ms/图**（1.68 s） | **9.1×** |
| 1024×1024 规模化探针（2000 图，进程内计时） | 19.70 ms/图 | **0.90 ms/图**（1.81 s loop） | 22× |
| 隐藏集 4300 图（按 1024² 规模化探针外推） | ≈ 85 s | **≈ 4.8 s**（loop 3.9 + 写盘 0.6 + 退出 0.3） | ≈ 18× |

精度（`score_submission.py`，COCO AP）：

| 数据 | 指标 | 基线 | 本提交 |
| --- | --- | --- | --- |
| reference 200 图 | mAP@[.5:.95] / AP@0.50 | 0.6794 / 0.7882 | 0.6819 / 0.7838 |
| val 1030 图 | mAP@[.5:.95] / AP@0.50 | 0.7829 / 0.9170 | 0.7747 / 0.9113 |

val AP@0.50 相对基线 −0.6%（0.9170 → 0.9113），仍高于有效性门槛（0.98 × 0.916 ≈ 0.898）；代价来自 512 解码分辨率（见 §3.2）。如需把精度完全对齐基线，把 `runtime/model_fp16_640.onnx` 复制成 `runtime/model_fp16.onnx` 即可（同样 8 核机器上约 2.0 ms/图，val AP@0.50 0.9170）。

## 2. 计时窗口与 init

评测计时从 READY 行之后开始，覆盖读图、解码、预处理、推理、后处理、写盘、所有异步/GPU 工作与进程组退出。因此本方案把所有一次性工作放进 init（不计时）：

* 解包随包分发的 python 运行时（`runtime/env.tar.zst`，含 torch 2.5.1+cu124、onnxruntime-gpu 1.22、tensorrt 10.7、faster-coco-eval、PyTurboJPEG）；
* 加载权重、`model.deploy()` 融合、生成/加载 TensorRT 引擎（随包带 timing cache，首次在本机构建约 2.5 min，命中缓存约 10 s，均 < init 超时 300 s）；
* fork 解码进程池与 JSON 写进程（fork 时 CUDA 已初始化，放在计时窗口内每进程约 0.1 s）；
* 预热 DALI/ORT/CUDA（当前默认关闭 GPU 解码，见 §4）。

## 3. 优化项（按收益排序）

1. **TensorRT fp16 引擎，后处理进图**：把 `model.deploy()` 与 `postprocessor.deploy()` 一起导出 ONNX（输入 uint8 NCHW + 原始尺寸，输出 `labels (N,300)`、`boxes (N,300,4)` xyxy、`scores (N,300)`），由 TRT fp16 执行。纯前向 1.32 ms/图 → 0.59 ms/图（200 图实测）。
2. **512 解码 + 图内放大**：libjpeg-turbo 以 DCT 尺度 (4,8) 直接解出 512×512（1024² 图），ONNX 图内 `uint8→float/255 → bilinear 512→640`，省掉 worker 的 CPU resize（约 2.2 ms/图）。这是 200 图 harness 从 1.02 s 降到 0.79 s 的主因。
3. **uint8 输入进图**：主机侧只传 512×512×3 的 uint8（主机→设备 0.79 MB/图，而非 float32 的 4.9 MB），`/255` 在 GPU 内完成。
4. **io_binding 零拷贝输出**：ORT `io_binding` 把 `labels/boxes/scores` 直接绑到预分配 numpy 缓冲，避免每次 `session.run()` 的 Python 侧张量构造。
5. **解码进程池 + 共享内存槽位**：init 阶段 fork 8 个解码进程，用匿名 `mmap` 环形槽位（`slots = max(workers*6, batch*4)`）传图像，只回传 `(index, slot, size, image_id)`；批按 index 排序后直接给连续槽位视图，零拷贝入批。
6. **libjpeg-turbo 解码**：`TurboJPEG.decode(pixel_format=TJPF_RGB)` 比 torchvision 的 `decode_jpeg` 快 1.6×（7.4 → 4.6 ms/图 @1024²）；wheel 不自带 so，随包分发 `runtime/lib/libturbojpeg.so.0`。
7. **JSON 由独立进程写**：格式化 30 万条记录约 5 µs/条，放主进程会抢 GIL（实测 0.8–1.0 s/1030 图）。改为 3 个 writer 进程各写一个 `/dev/shm` 分片，父进程用 `sendfile` 二进制拼接成合法 JSON 数组并 fsync。
8. **分数阈值**：`--score-threshold 0.01` 丢掉约 10% 的框（300/图 → 约 270/图），measurement 中 AP 不变，writer 的格式化与字节数同比下降。
9. **收尾成本压缩**：`DecodePool.hint_finished()` 让 worker 在拼接前自行退出，`shutdown()` 80 ms 宽限后 SIGKILL（0.16 → 0.011 s）；`os._exit(0)` 跳过解释器/CUDA 清理（约 0.2 s），进程组退出只剩内核侧上下文销毁（约 0.33 s，任何用 CUDA 的进程都要付）。
10. **批内零拷贝与显示尺寸传递**：`sizes` 每批一次 H2D；检测张量按批 `stack` 后单次 `.cpu()`。

## 4. 评估过但未采用的方案

| 方案 | 实测 | 未采用原因 |
| --- | --- | --- |
| DALI GPU 解码（nvJPEG + GPU resize + io_binding） | 1.06 ms/图（server vGPU）；集群 8 核节点 1.56 s/200 图 | 集群上比 CPU 池（0.53 s/200 图）慢 3×，默认关闭（`GPU_DECODE=1` 可开） |
| GPU resize（torch 张量指针绑给 ORT） | 200 图 0.42 s，但 AP 非确定性（0.20–0.79）且进程 segfault | 与 ORT TRT EP 的 stream/生命周期不匹配；改为图内 resize |
| 512 输入模型（无图内放大） | 0.436 s/200 图，mAP 0.6481 | mAP 掉 5%，风险大于收益 |
| 640 输入模型 | 0.50 s/200 图内部，val AP@0.50 0.9170 | 精度最优但慢约 20%；作为 `model_fp16_640.onnx` 随包 |
| int8 量化 | — | 瓶颈在解码 CPU（1.2 ms/图）与固定启动/收尾成本，不是卷积吞吐 |
| torch.compile | `TorchRuntimeError: Failed running call_function conv2d`（torch 2.5.1 + fake tensor） | 环境不支持 |
| PIL draft（DCT 缩放） | 2.365 s/val | 比 libjpeg-turbo 慢，且模糊 |
| workers 10/12/16、batch 8/32 | 均更慢（8 核节点上 8 解码进程已打满） | 超订反而争 CPU |

## 5. 复现

```bash
# 官方协议（评测入口）
bash run.sh --worker

# 单机跑 reference 参考集并计分
PYTHON_BIN=python3 RUNS=3 bash benchmark_reference.sh
bash score_reference.sh

# 变量：BACKEND=trt|torch, BATCH_SIZE, WORKERS, WRITERS, DECODE_SCALE,
#       SCORE_THRESHOLD, GPU_DECODE, TRT_CACHE, SS_SEED_ENGINE, SS_RUNTIME_DIR
# 基线对照：SUBMISSION_BASELINE=1 bash run.sh --worker
```

## 6. 提交包结构

```
run.sh                      # 唯一入口（bash run.sh --worker）
supership/                  # 本方案的实现（fast_pipeline.py, generate_submission_fast.py, dali_backend.py, ...）
engine/, configs/, weights/ # 原始 RT-DETRv4-S 代码与 baseline.pth
runtime/env.tar.zst         # 自包含 python 运行时（约 5.9 GB，解包到 /dev/shm）
runtime/model_fp16.onnx     # 512 输入、图内放大到 640 的 TRT fp16 引擎源模型
runtime/model_fp16_640.onnx # 直接 640 输入的版本（精度对齐基线，可选）
runtime/trt_cache/          # sm89 timing cache（engine 仅 SS_SEED_ENGINE=1 时复用）
runtime/lib/libturbojpeg.so.0
SHA256SUMS
```

默认运行时长（本机实测）：init 约 10 s（缓存命中）/ 约 160 s（首次建引擎，随包带 timing cache 后实测），计时段 200 图 0.79 s、1030 图 1.68 s、1024² 图 0.90 ms/图。

> 冷启动实测：删除 TRT 缓存后完整跑一次是 164 s 墙钟（两次计时运行），其中 init（建引擎）约 160 s，仍低于 harness 默认的 `--init-timeout 300`。若评测机 init 预算更紧，可把 `runtime/trt_cache/*.engine` 一并随包并设 `SS_SEED_ENGINE=1`（init 降到约 11 s，但跨机引擎首次运行会变慢，需按机器实测取舍）。
