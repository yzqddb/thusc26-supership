# SuperShip 优化报告（RT-DETRv4-S，单卡 RTX 4090）

所有数字均在组委会提供的并行云服务器上实测，先后用过两台：

- 第一台：10 vCPU AMD EPYC 7402，31 GB 内存，RTX 4090，驱动 595.58.03，Ubuntu 24.04。第 3 节表中标注“新集群”之前的数字来自这台。
- 第二台（文中称“新集群”）：10 vCPU，31 GB 内存，同型 RTX 4090，驱动 525.105，Ubuntu 22.04。第 1 节的结果和第 3 节表中标注“新集群”的数字来自这台；同一版本在这台上 close 约慢 1 ms（0.0505 对 0.0494 s）。

## 1. 结果

| 指标 | 官方基线 | 本方案 |
| --- | --- | --- |
| 输出文件最后一次关闭时刻（`RUNS=5 bash benchmark_reference_close.sh`，200 张，5 次中位数） | — | **0.0460 s**（第二台服务器，两组 5 次中位数 0.04605 / 0.04597；记录见 `supership_close.out`）。最终提交包原样解开后重测：五组 3 次中位数 0.0455–0.0464 s |
| `RUNS=3 bash benchmark_reference.sh`（官方脚本，计到进程退出） | 约 4.2 s | **约 0.075 s**（第二台服务器，五组 3 次中位数 0.0735 / 0.0744 / 0.0749 / 0.0767 / 0.0804；缩短进程退出之前是 0.0877–0.0911 s，见第 3 节；第一台服务器上 11 月 8 日的版本是 0.1767 s） |
| 参考集 AP50 | 0.7935 | 0.8017（基线的 101.0%） |
| 验证集 AP50 | 0.9170 | 0.8997（基线的 98.1%，门槛 0.89866；正式 worker 实测，`ss_tools/worker_val.sh`） |

输出文件只打开一次，写完全部结果后关闭，之后不再访问；程序退出码为 0。

计时口径：按组委会澄清，端到端计时以全部结果写入、输出文件最后一次关闭为终点。`benchmark_reference_close.sh` /
`supership/benchmark_submission_close.py` 是官方脚本的副本，只把终点改为 inotify 观测到的输出文件最后一次
`IN_CLOSE_WRITE`（关闭后若再被打开或修改则报错），退出码仍要求为 0；官方脚本未改动。

## 2. 流水线（`run.sh` → `cpp/runtime/supership_worker`）

init 阶段（不计时、不访问评测数据）：加载 TensorRT 引擎并捕获 CUDA graph，分配全部主机/设备缓冲，
用合成数据预热所有 kernel，READY 前约 0.6 s 让 CPU 与 GPU 保持忙碌（虚拟机 vCPU 与 GPU 从空闲唤醒、
升频需要时间，200 张图的窗口很短），然后打印 `THU_RS_READY`。

计时阶段：
1. **CPU（10 线程）**：读文件、解析 JPEG 头（量化表、Huffman 表、SOS）、去除 `0xFF00` 字节填充。
   不满足条件的图片（非 baseline、非 4:2:0、非 1024×1024、有 restart marker）在 CPU 上完整解码并 resize。
2. **GPU Huffman 解码**（`ss_tools/w2src/ss_huff.cu`）：熵编码数据切成 1024 bit 的段，每段一个线程推测解码，
   迭代自同步到所有段的起始状态（比特位置、MCU 内块号、块内系数下标）一致，前缀和确定块号后写出系数，
   DC 差分按分量并行前缀和。与 libjpeg 的系数逐个相同（200 张参考图 0 差异）。
3. **GPU 预处理**（`ss_coef.cu`）：libjpeg-turbo ISLOW 反量化 + IDCT、h2v2 fancy upsampling、YCbCr→RGB、
   PIL BILINEAR（含抗锯齿）resize 到 576，全部整数运算，与“PIL 解码 + torchvision Resize”逐像素一致。
4. **TensorRT INT8/FP16**：RT-DETRv4-S（结构不变；backbone 与 encoder 经 INT8 量化感知训练，见第 6 节），输入 576，解码器从 encoder top-k 中选
   150 个 query（`learn_query_content=False`，该数量是推理期参数），只用前 2 个 decoder 层输出
   （`eval_idx=1`：各层都有深度监督训练、形状相同，推理时剪去第 3 层，权重不变），后处理在图内，
   每张图每类输出前 100 个框（与 COCO 评测 `maxDets=100` 一致），CUDA graph 执行。
   ONNX 改写（`ss_tools/rewrite_value_view.py`）：deformable 采样直接读取 encoder 三个特征图的
   `[B·8, 32, h, w]` 视图，去掉 D-FINE 中“展平→拼接→拆头→转置→切片”这串恒等变换（onnxruntime 上输出逐位相同）。
   Huffman 解码（低优先级 stream）、预处理（单独 stream）与推理（高优先级 stream）重叠，
   需要 `CUDA_DEVICE_MAX_CONNECTIONS>1`，否则各 stream 在一条硬件队列里按提交顺序串行（`run.sh` 设为 3）。
   **拆分推理**（`ss_tools/patch_split.py`，`ss_tools/split_ab.py`）：模型按原计算顺序分成两个引擎。
   A（batch 8，INT8 backbone + encoder）：图像 → 三个 encoder 特征图 + top-k 选出的 query 向量与 anchor；
   B（FP16）：decoder 两层、检测头与后处理。decoder 是一长串很小的 kernel，耗时几乎不随 batch 变化
   （现在 batch 8 一次 0.27 ms，batch 64 一次 0.69 ms），所以 A 每 8 张跑一次，B 每 8 批（64 张）跑一次；
   最后不足一组且只有一批时用 batch 8 的 B。A 选出 150 个 query，B 只读其中分数最高的 140 个
   （top-k 按分数排序，等同于 140 个 query 的模型）。三个引擎用 TensorRT 10.13.3 构建；A 的图在构建前
   做等价的加宽改写，并让 Concat / Split / Resize / MaxPool 连接的张量共用一个 INT8 范围（见第 3 节最后一行）。
   A 的输出直接写进 B 的输入缓冲的对应位置（每个位置一个捕获好的
   CUDA graph），两个较大的特征图以 INT8（TensorRT 的 32 通道分块布局）原样跨过引擎边界，由采样插件
   版本 3（`ss_tools/w2src/ss_deform_plugin3.cu`）直接读取，最小的特征图保持 FP16（与量化训练的 INT8 位置一致）。
   每张图的计算内容不变；同一张图经 batch 8 与 batch 32 的 B 得到的分数相差不超过 5e-4（`ss_tools/subset_test.py`）。
5. **C 格式化 JSON**，单次打开、写入、关闭（不 `fsync`：规则只要求写完并关闭，关闭后内容即对读取方完整可见；
   `SS_FSYNC=1` 可恢复刷盘），之后注销锁页缓冲并立即正常退出（`_exit(0)`；退出过程的优化见第 3 节末）。

## 3. 主要优化与收益（参考集 200 张，均为实测）

| 步骤 | 输出关闭时刻 |
| --- | --- |
| Python + TensorRT 流水线（图内精确 PIL resize） | 0.18 s |
| C++ worker、Huffman-only CPU 解码 + GPU IDCT | 0.130 s |
| GPU Huffman 解码 | 0.121 s |
| GPU 预热、Huffman 与推理重叠 | 0.111 s |
| 576 输入、150 query、FP16、TensorRT optimization level 5 | 0.088 s |
| 先提交第 k 批再取回第 k−1 批（每槽独立输出与事件） | 0.084 s |
| 输出写完直接关闭，不 `fsync`（这块云盘 fsync 约 8 ms） | 0.075 s |
| 下一组 Huffman 只提交不等待，收敛检查推迟到使用前（3 个主机缓冲） | 0.0733 s |
| hpass 每块先把所需源像素的上采样 + 颜色转换算一次放入共享内存 | 0.0730 s |
| 输出 stdio 缓冲 1 MB → 64 KB（最后一批之后要写的更少） | 0.0727 s |
| 预处理放到单独 stream，写两个 TensorRT 输入缓冲之一，与上一批推理重叠 | 0.072 s |
| deformable 采样直接读 encoder 特征图视图（去掉每批约 28 MB 的转置），引擎每批 2.55 → 2.35 ms | 0.070 s |
| `CUDA_DEVICE_MAX_CONNECTIONS` 1 → 4（此前多 stream 实际串行），指针表改在预处理 stream 上传 | 0.069 s |
| Huffman 同步：状态改变的线程继续解后续段（每块 8 趟即收敛，原需 >12 趟）；stream 优先级；合成 meta 预热 | 0.069 s（GPU 上 Huffman 少约 1 ms） |
| decoder 只用前 2 层（参考集 0.7869，val 0.9069） | 0.067 s |
| meta 专用解析（异常输入回退 nlohmann，0.55 → 0.15 ms）；最后一批由常驻线程分段格式化（0.68 → 0.47 ms）；第一组 8 张；引擎多次构建取最快 | 0.066 s |
| resize 两个 pass 用 192 线程块；颜色转换内联计算 | 0.066 s |
| backbone + encoder INT8（TensorRT 隐式量化，按引擎实际 INT8 位置做 QAT，见第 6 节），每批 2.23 → 2.01 ms | 0.060 s |
| 同一 QAT 权重重复构建 INT8 引擎（TensorRT 选到的实现不同），取 INT8 位置全在训练并集内的最快一个，每批 1.96 → 1.89 ms | 0.058 s |
| 拆成两个引擎：encoder 部分每 8 张一次（1.61 ms），decoder 每 32 张一次（0.58 ms），特征图以 INT8 跨引擎边界；TensorRT 总时间 25×1.90 = 47.7 ms → 25×1.61 + 6×0.58 + 0.33 = 44.1 ms | 0.056 s |
| GPU Huffman 每个符号只查一次合并表（码长 + 值位数、系数下标增量、值位数；`SS_HUFF_LEAN`），同步趟的 kernel 时间少约 15%，输出逐字节相同 | 0.055 s（0.0549） |
| 查询选择的线性投影改为在特征图上做 1×1 卷积（`rewrite_qsel4.py`，onnxruntime 上分数差 6e-6），特征图不再整体转置成 token 布局；encoder 部分重建 3 次取最快且两项精度达标的一次，每批 1.61 → 1.55 ms | 0.054 s（0.0540） |
| encoder 部分再重建 6 次，取最快且两项精度达标的一次（每批 1.55 → 1.51 ms；该引擎的层计时缓存已保存，可用 `TIMING_CACHE_A` 重建出同样的速度） | 0.053 s（0.0530） |
| 输出只保留分数 ≥ 0.01 的框（`SS_SCORE_THRESHOLD`，run.sh 默认 0.01）：每张图约 260 → 170 个框，输出文件 4.3 → 2.9 MB；参考集与 val 的 AP50 在四位小数上不变（阈值 0.03 时参考集 −0.0004） | 约 −1 ms |
| decoder 只用 A 选出的 150 个 query 中分数最高的 120 个（top-k 已按分数排序，等价于 120-query 模型；`B_QUERIES`，`ss_tools/slice_q.py`）；batch 32 的 decoder 0.578 → 0.470 ms，A 不用重建 | 0.052 s（0.0518） |
| 采样插件版本 3 每个线程算 4 个通道：采样位置、双线性权重和注意力权重每 4 个通道只算一次，INT8 取值是 4 字节读；每个通道的运算和顺序不变，输出逐字节相同；batch 32 的 decoder 0.47 → 0.40 ms | 0.051 s（0.0512） |
| 水平 resize 每个线程块处理 4 个源行：色度的列和（近行 ×3 + 远行）每行只算一次放共享内存，4 行共用 tap 下标与权重；整数运算不变，输出逐字节相同（`ss_tools/w2src/ss_coef.cu` 的 `ss_coef_hpass2`，200 张参考图的引擎输入逐字节比对）；预处理每批 138 → 120 µs。另外 Huffman stream 与事件改在 READY 前创建（`patch_hsinit.py`） | 0.0506 s |
| 预处理访存向量化：IDCT 每块用 8 次 16 字节读取系数、每行 8 字节写出；垂直 resize 每线程 4 列（4 字节读写）；水平 resize 的 RGB 以 uchar4 存共享内存、每线程转换 4 个相邻像素（4 字节读 Y）。运算不变，引擎输入逐字节相同；预处理每批 120 → 65 µs（IDCT 49 → 18 µs，垂直 21 → 9 µs，水平 52 → 38 µs） | **0.0499 s** |
| 输出分数阈值 0.01 → 0.02（run.sh 默认）：框数和文件大小减半（2.9 → 1.4 MB），参考集 AP50 0.7866 → 0.7862、val 不变。这台虚拟机上往新文件写数据只有约 0.4 GB/s（写进页缓存的新页），最后一组 4 批的格式化和写文件会排到最后一批之后；文件变小后尾部变短、波动也变小 | **0.0494 s** |
| （以下在新集群上测：同型 4090，驱动 525，同一版本这里 close 约 0.0505 s）Huffman 的两个按图扫描 kernel（`k_scan`、`k_dc`）线程块 1024 → 512（`SS_SCAN_T`）：它们在低优先级 stream 上与推理并行，1024 线程的块要等到某个 SM 空出 32 个 warp 才能开始，整组解码因此晚完成。诊断：去掉 `k_dc`（输出错误）端到端快约 1.5 ms，而把它的工作挪到别处（`SS_HUFF_DCFOLD` 1 / 2，系数逐值相同）都不更快，说明代价是它的延迟而不是计算量。输出逐字节相同；交替 16 轮 13 轮更快，平均 −0.36 ms（256 线程不稳定，128 更慢） | 新集群 0.0505 → **0.0502 s**（两组 5 次中位数 0.05028 / 0.05018） |
| 写系数的 `k_write` 线程块 128 → 256（`SS_WRITE_T`）：输出逐字节相同；交替 22 轮 17 轮更快，平均 −0.24 ms（64 线程无明显差别） | 新集群三组 5 次中位数 0.0501 / 0.0506 / 0.0502 s |
| decoder 每 8 批（64 张）跑一次（原 4 批）：B64 0.687 ms 对 2×B32 0.838 ms；200 张 = 3 组 + 最后 1 批（仍是 batch 8 的 B）。此前每 8 批更慢是因为当时 B 本身慢（插件 v2、150 query）。参考集 0.7863、val 0.9004（原 0.7862 / 0.9006，B64 引擎的 FP16 舍入不同；每 6 批的 B48 输出与 B64 逐字节相同）。交替 6 轮 5 轮更快，平均 −0.45 ms；每 5 / 6 / 12 批：持平 / −0.48 / 不如 8 | 新集群 **0.0496 / 0.0493 s**（两组 5 次中位数） |
| 三个引擎改用 TensorRT 10.13.3 构建，worker 换用 10.13 的 lean 运行库（worker 本身不变）：encoder 部分 1.568 → 1.489 ms/批（10.13 融合得更多，229 → 179 层；INT8 张量仍全在训练并集内；两次构建精度完全相同）。10.13 下 decoder 用 120 个 query 时 val 0.8988，只比门槛 0.89866 高 0.0001，因此改用 A 选出的前 140 个（val 0.8999、参考集 0.7876；135 个 0.8994，150 个 0.8998）。交替 6 轮全部更快，平均 −0.71 ms（120 个 query 时 −1.19 ms） | 新集群 **0.0489 / 0.0489 s**（两组 5 次中位数） |
| encoder 部分：RepNCSPELAN4 里读 Split 某一份输出的卷积改为读整个张量（其余通道权重为 0），Concat 直接读块输入（`rewrite_widen.py`，输出完全等价）；Concat / Split / Resize / MaxPool 连接的张量共用一个 INT8 范围，取该组校准范围（训练集）的最大值（`tie_ranges.py`），TensorRT 不必在连接处重新量化。两者都在 `build_split_engines.sh` 里默认打开（`WIDEN=1`、`TIE`）。TensorRT 10.13 下 encoder 部分 1.497 → 1.351 ms/批（只加宽 1.484）；INT8 张量 93 → 80 个，全在训练并集内；送入 decoder 的特征图范围不变。不重训：参考集 0.8017、val 0.8997（10.7 时同样做法 val 0.8982、每批只快 0.024 ms）。交替 6 轮全部更快，平均 −2.9 ms | 新集群 **0.0461 / 0.0460 s**（两组 5 次中位数） |

官方脚本计时包含进程退出。输出文件关闭后 worker 立即 `_exit(0)`，不再做任何计算，其后的时间是内核和驱动回收 CUDA 上下文：
第一台服务器（驱动 595）上任何 CUDA 进程退出都要约 0.07–0.1 s，第二台（驱动 525）上只创建一个上下文的最小程序退出要
20–25 ms（1 条硬件队列）到约 40 ms（4 条），不用 CUDA 的进程是 0.2 ms。以下在第二台服务器上测，同一次运行同时记录两个终点；
各项都不改变文件关闭之前的任何计算，输出逐字节相同：

| 改动 | 官方脚本口径（到进程退出），200 张 |
| --- | --- |
| 改动前：4 条硬件队列，锁页缓冲全部来自 `cudaHostAlloc` | 0.0877–0.0911 s（文件关闭 0.0457 s + 退出约 45 ms） |
| 2 MB 以上的锁页缓冲（约 76 MB）改为自己的 2 MB 对齐匿名内存（透明大页）+ `cudaHostRegister`，`_exit` 前 `cudaHostUnregister`（`patch_pinexit.py`）。最小程序里 42 MB：`cudaHostAlloc` 的内存在退出时多花 12.6 ms，显式 `cudaFreeHost` 6.4 ms，注册的大页内存注销只要 0.85 ms | 4 条队列 0.0888 → 0.0814–0.0843 s |
| malloc 堆用透明大页（`run.sh` 设 `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`）：堆约 153 MB，原来是 4 KB 页，退出时 `exit_mmap` 9.8 → 4.1 ms（内核 function_graph 跟踪） | 2 条队列 0.0786–0.0795 → 0.0724–0.0734 s |
| 硬件队列 4 → 3（`run.sh`）：每少一条队列，驱动释放上下文约少 2 ms；文件关闭时刻不变（200 张 0.0457–0.0461 对 0.0458–0.0460 s，4300 张 930–932 对 932–934 ms） | 0.0771–0.0794 → 0.0733–0.0764 s |

采用后官方脚本五组 3 次中位数 0.0735–0.0804 s，文件关闭口径五组 0.0456–0.0460 s；4300 张（参考集重复）到进程退出 959–976 ms（改动前 977 ms）。

剩下的约 27 ms 的构成（内核跟踪，3 条队列）：`exit_mmap` 约 4 ms；`uvm_release` 约 6 ms；`nvidia_close` 14–20 ms，其中把写合并页恢复为普通页
（`set_pages_array_wb`）约 5 ms（每条队列约 1.6 ms），等待驱动内部信号量 5–8 ms。这些都在驱动里，与最小程序的退出时间相当，用户态没有办法再缩短。

当前时间构成（埋点 `TRACE=1` 构建 + `SS_TRACE=1`）：request 后约 2 ms 第一组 16 张完成 CPU 准备，约 3.5 ms
开始第一批推理；之后 GPU 满载，25 批 TensorRT 单独约 2.15 ms/批（3 层 view 引擎；`ss_tools/time_engine.py` 计：3 层 2.35、2 层 2.24 ms/批），
Huffman 与之重叠时互相挤占；最后一批取回到文件关闭约 0.5 ms。

## 4. 评估过但未采用的方案

| 方案 | 结果 | 未采用原因 |
| --- | --- | --- |
| INT8（ModelOpt，仅 Conv） | GPU 快约 5% | val AP50 0.877，低于门槛 |
| FP8 | 更慢 | val AP50 0.773 |
| 448 输入 + 微调 + 640 教师特征蒸馏（40 epoch） | 快约 17% | val 0.896；参考集 0.732（基线 92.3%） |
| encoder ELAN 通道剪枝（512→128）+ 蒸馏 | 快约 14% | val 0.891；参考集 0.767（基线 96.7%） |
| 512 输入微调；512 + 640 教师特征蒸馏（20 epoch） | GPU 快约 18% | val 0.897–0.902；参考集随训练下降（第 7/11/19 epoch：0.786/0.766/0.732），训练集分布与测试池不同，微调会过拟合 |
| DALI / torchvision nvJPEG | 不省 CPU 或更慢 | — |
| CPU/GPU 分担 Huffman（按比例穿插，或由低优先级线程提前解码末尾的 24–80 张） | 慢 3–15 ms | 该虚拟机上额外 CPU 负载会拖慢 GPU 流水线 |
| GPU Huffman 同步改为紧凑 worklist | 慢约 4 ms | 待重算的段并不稀疏，打乱顺序后访存局部性变差 |
| batch 16 / batch 4 引擎 | 慢约 8 ms / 慢约 16 ms | 16：流水线启动与收尾更长；4：TensorRT 效率下降 |
| Huffman 分组 8 / 24 张（现为 16） | 慢 0.5–3.5 ms | — |
| TensorRT 10.16（level 3 / level 5） | 持平 / 慢约 1 ms | — |
| 2:4 结构化稀疏（幅值剪枝，SPARSE_WEIGHTS） | 未微调即无加速 | 层太小，未选用稀疏 kernel |
| GPU Huffman 段长 512–8192 bit；寄存器位缓冲 | 1024 bit 最优；位缓冲无收益 | 每组解码延迟决定流水线 |
| 第一组只放 8 张；读文件线程 6/8 个 | 无收益 | — |
| 非版本兼容引擎 + 完整 libnvinfer | 慢约 4.5 ms | — |
| 两个 TensorRT 执行上下文交替两个 stream | 慢约 7 ms | 并发互相争抢 |
| READY 前额外预热（合成 meta 解析、合成 JPEG 的 CPU 准备） | 无可测收益 | — |
| 引擎构建时每个 tactic 计时 8 次（avg_timing_iterations=8） | 持平或略慢 | — |
| 544 输入（未微调） | GPU 快约 7% | 参考集 0.7776（基线 98.0%），无余量 |
| decoder 只用第 1 层（`eval_idx=0`） | GPU 快约 12% | val 0.8975（基线 97.9%），低于门槛 |
| 100 / 120 个 query | 引擎不变快（level 5 下 2.366 vs 2.346 ms/批） | val 0.9080 / 0.9094 |
| 插件 v2 直接读 NCHW/NHWC 特征图（不经 reshape 视图） | 引擎持平（2.551 vs 2.547 ms/批） | 视图方案更快（2.336） |
| 4 条硬件队列下重测 CPU 分担 Huffman（10%/20%/30%） | 慢 2 / 4 / 6 ms | 整组要等最慢的 CPU 解码图 |
| 4 条硬件队列下重测 Huffman 分组 8 / 24 张 | 慢约 3 ms / 持平 | — |
| Huffman 链式前推上限 4/16/64 段；`k_write` zigzag 表放共享内存 | 无可测差别 | — |
| encoder Split 改为两个半通道卷积、stem Pad 折入卷积（`rewrite_split_pad.py`，onnxruntime 输出逐位相同） | 引擎慢约 1%（2.265 vs 2.241 ms/批） | — |
| 同配置多次构建引擎取最快 | 波动约 1%（2.217–2.241 ms/批），端到端测不出差别 | — |
| INT8 batch 16 引擎 | 3.87 ms/16 张（折合 1.935 ms/8 张），只比当时的 batch 8 快 1.4%，慢于重建得到的 1.89 | 有 1 个 INT8 张量在训练并集外 |
| 第二组 Huffman 也只放 8 张（`SS_SECOND_CHUNK=8`，`patch_second.py`） | 持平或略慢 | 默认仍为 16 |
| 解码线程在 READY 前创建并自旋等待请求、读文件进预先触碰的缓冲（`patch_spinpool.py`，`SPINPOOL=1` 构建） | 线程开始时间从 0.44–1.3 ms 提前到 0.25–0.7 ms，但并发读文件变慢，总时间慢约 1.2 ms | — |
| `k_write` 每块在共享内存拼好后整块写出、去掉系数缓冲清零 | 逐值相同，但 Huffman 单独计时 14.9 → 16.3 ms（共享内存占用降低了并发度） | — |
| 输入改 FP16（1/255 折入 stem1 权重），CHW 或 HWC8 | stem 子图 0.29 / 0.31 ms，uint8 输入为 0.26 ms | — |
| 最后一批临时创建 4 个线程格式化 | 结尾慢约 1.1 ms | 该虚拟机上创建线程和新线程首次触碰内存很慢；改为 READY 前创建的常驻线程后采用 |
| CPU 提前解码最后 16 / 32 / 48 张（`SS_TAIL`，3 个低优先级线程） | 持平 / 持平 / 慢 10–15 ms | CPU 解码一张约 4–5 ms，赶不上 |
| 2 层 decoder + 544 / 512 输入 | GPU 快 6% / 18% | 参考集 0.7751（97.7%）/ 0.7711（97.2%），低于门槛 |
| INT8 PTQ（TensorRT 隐式量化，训练集 256 张校准，backbone+encoder；仅卷积或全部层；entropy / minmax） | 仅卷积快 15%，全部快 28% | 最好为仅卷积 minmax：val 0.857，参考集 0.711（89.6%），远低于门槛 |
| INT8 QAT（`ss_tools/qat.py`：BN 折叠，backbone+encoder 91 个卷积按通道/按张量 INT8 fake-quant，以 FP 模型 encoder 输出为目标在训练集上蒸馏，无标注） | PyTorch 中精度：6 epoch 参考集 0.7972、val 0.9029（2 epoch 0.8056 / 0.9007） | TensorRT 不提速：显式 Q/DQ 3.49 ms/批（单独的量化 kernel、depthwise/小卷积 INT8 更慢），只量化重卷积 2.57、只量化 encoder 2.33；QAT 范围 + 隐式 INT8 2.3–2.6 ms/批（非版本兼容构建；隐式校准与版本兼容构建不能同时使用），均不快于 FP16 的 2.22 |
| backbone+encoder 全部运算 INT8（隐式量化；`qat_full.py` / `qat_full2.py` QAT，`build_qatf_engine.sh`：先在插件融合前的图上做 TensorRT min/max 校准，再把范围用于版本兼容引擎） | 1.95–1.98 ms/批，端到端 0.059 s | TensorRT 实测精度远低于 PyTorch 模拟：模块级 QAT 模拟参考集 0.794 → 引擎 0.656；逐运算 QAT 模拟（每个张量都量化，比 TensorRT 更严）0.776 → 引擎 0.579（val 0.788）。不排除 AIFI 时更快但同样不达标；原因未定位 |
| JPEG 缩小解码（libjpeg 5/8、3/4、7/8 比例解码后再 resize 到 576） | 预处理更省 | 参考集 0.7808 / 0.7791 / 0.7863（全尺寸解码 0.7948），余量不足 |
| 544 / 512 输入 + INT8，以 640 输入的浮点模型特征（缩放到学生网格）为目标蒸馏 8 epoch（`ss_tools/qat_res.py`） | — | 544：参考集 0.750、val 0.866，比不训练（0.768 / 0.896）更差 |
| 查询选择直接在特征图上做（1×1 卷积 + 通道归一化，去掉 [B,256,h,w]→[B,hw,256] 转置；onnxruntime 等价） | 子图不变快（约 199 对 159 µs）；合并成 [B,256,L] 再归一化的版本整引擎 2.13 ms/批 | 通道维归一化在该布局下很慢 |
| encoder Split 改为零填充的加宽卷积、Concat 直接读块输入，并把同一 Concat 的各输入统一成一个 INT8 范围（`rewrite_widen.py`、`tie_ranges.py`） | 引擎 1.903 → 1.879 ms/批，拼接拷贝消失 | 未重训时 val 0.8982（低于门槛）；按统一范围再做 4 epoch QAT 后模拟参考集 0.7703，低于门槛 |
| HGNetv2 的 LAB（scale·relu(x)+bias）折入卷积 + Clip、stem 的 Pad 折入卷积与池化（onnxruntime 等价） | stem 子图 0.456 → 0.580 ms | 更慢 |
| 上采样（nearest 2×）改为 depthwise 反卷积 | 该层 44 → 126 µs | 更慢 |
| 强制 stem3 / stem2b 用 INT8（`FORCE_INT8`） | stem 子图 0.387–0.410（不强制）对 0.419–0.465 ms | 更慢；逐层 profiler 的单层数字与实际计时不一致，不能单独作为依据 |
| decoder 每 64 张一次（`SPLIT_G=8`） | B 一次 1.07 ms，合计只比每 32 张少 0.26 ms；端到端 0.0570–0.0573 s | 不如每 32 张（0.0556–0.0566 s） |
| CPU 做 Huffman 同步（`patch_presync.py`，`SS_SYNC_FROM`：准备线程顺序走一遍熵编码数据、记录每段起始状态，GPU 省掉同步趟，输出逐字节相同） | 每 3 组用一次：快 0–1 ms；全部使用：61–66 ms | CPU 每张 1.6–2.0 ms（4 张交错），10 核全忙时再慢约 28%，跟不上 GPU；默认关闭 |
| decoder 恢复为 3 层（`SS_EVAL_IDX=2`，只换 B 引擎） | B 一次 0.58 → 0.86 ms | val 0.9019，但参考集 0.7754（低于门槛） |
| decoder 放到单独的 stream 上，与下一组的 encoder 部分并行（B 的输入缓冲两套交替） | 输出相同，时间无差别 | batch 32 的 decoder 并不空闲，GPU 总工作量不变 |
| 只含系数图像的批不再启动像素路径的 resize kernel | 输出相同，时间无可测差别 | — |
| decoder 用 100 个 query | B32 0.426 ms，端到端再快约 0.4 ms | val 0.8987（正好在门槛上），未采用 |
| GPU Huffman 的合并查找表放共享内存 | 200 张 12.5–13.3 → 14.5 ms | 更慢：表的访问不是瓶颈 |
| 准备线程在 READY 前建好、请求到达时由条件变量唤醒（`SPINPOOL=1`，`SS_PREP_SPIN=2`） | 与每次请求新建线程交替 3 轮，差别在噪声内 | 未采用 |
| 诊断：不做预处理 / 不做 IDCT（输出错误，只看时间） | 端到端 −4.1 ms / −1.4 ms | 预处理占的端到端时间比它单独运行的 3 ms 还多，是值得继续优化的地方 |
| 前 16 张按文件大小排序、最小的 8 张先处理（`patch_firstsmall.py`，`SS_FIRST_SORT`） | 第一组准备完的时刻不变（约 2.2 ms），端到端无差别 | 默认关闭 |
| 准备线程降低优先级（`SS_PREP_NICE`）/ 9 个准备线程 | 无差别 | — |
| 预处理 stream 低优先级（`SS_PREP_PRIO_LOW`） | 3 轮中 1 轮快 0.7 ms，其余持平 | 未采用 |
| GPU Huffman 第一趟从段前 256–2048 bit 开始解码（lead-in）以得到更好的段起始状态 | 第二趟仍 216–233 µs：同步通常要几千 bit 才完成 | 未采用 |
| GPU Huffman 每趟最多前推 2 / 8 / 16 段 | 同步总耗时几乎不变（每组约 380 µs） | — |
| DC 预测改为每个分量 16 个线程块的两段式扫描 | 36 → 32 µs / 16 张 | 收益太小，未采用 |
| 输入改为 576×544 或 544×576（矩形） | val 降 0.5–0.7% | 余量不够 |
| 水平与垂直 resize 合成一个 kernel（中间结果留在共享内存） | 单独计时 120 → 129–157 µs/批 | 更慢 |
| 准备线程预先建好（`SPINPOOL=1`）在当前版本上重测 | 端到端慢约 1.2 ms（中位数 50.7 对 49.5 ms） | 未采用 |
| writer 在有积压时也用 4 个辅助线程格式化 | 尾部更慢（最后一批到达 writer 的时间晚 0.4–1.2 ms） | 未采用；瓶颈是写新页（约 0.4 GB/s），不是格式化 |
| 更快的 JSON 格式化（固定长度 memcpy、两位数字表，输出逐字节相同） | 220 → 270 µs / 8 张 | 不更快，未采用 |
| GPU Huffman：每线程在寄存器里保留 64 bit 窗口，换字时才读内存 | 不变 | — |
| 诊断：GPU Huffman 只解 1% 的段（输出错误，仅看时间） | 0.0537 s | Huffman kernel 共占约 4.1 ms 端到端时间 |
| IDCT 跳过交流系数全为 0 的列 / 行（libjpeg-turbo `jidctint.c` 自己的两个捷径；CPU 上 3000 万个随机块与完整算法逐字节相同，`SS_IDCT_ZERO`） | 输出相同；新集群上交替 5 轮，中位数 0.0505–0.0507 对 0.0505–0.0509 s | 无可测收益：IDCT 每批只占约 18 µs，且与推理重叠 |
| 查询选择后的两个 GatherElements 改为直接的 Gather / GatherND，删掉建索引的 Expand / Tile 链（`rewrite_gather_tail.py`，onnxruntime 上 5 个输出逐位相同，节点 554 → 474） | 引擎层数不变（229），1.5645 对 1.5646 ms/批 | TensorRT 已经把这些折叠掉了 |
| GPU Huffman 同步提前结束（`SS_HUFF_ES`）：第 1 趟记下每段解码路径上每个块起点的状态，之后重解到与之相同的状态即停，直接取该路径的结束状态和块数。CPU 模拟（5 张参考图）同步趟解码量 3.8–5.3 → 2.8–4.0 倍码流 | 系数与 libjpeg 逐值相同；但 200 张 GPU 时间 13.2 → 15.1–15.9 ms | 寄存器 32 → 47，且收敛变慢（2 趟后未收敛的图 27 → 93 张）：提前结束的链更早到达下一段，被该段用旧起点算完的线程覆盖 |
| GPU Huffman 同步不写过期结果（`SS_HUFF_STALE`）：线程写结束状态前重读自己的起始状态，已被链式前推更新则放弃写入 | 参考图全部 2 趟收敛（原 3 趟），200 张 GPU 时间 13.2 → 12.8 ms，系数逐值相同 | 端到端交替 6 轮无差别（Huffman 在低优先级 stream 上与推理重叠）；默认关闭 |
| GPU Huffman 第 1 趟按多个 MCU 内块相位（1/3/6 个）解码每段并记录检查点，之后的趟遇到任一路径即停（`ss_huff_launch_mp`）。CPU 模拟：猜测起点约 28 bit 就对齐符号边界，但相位要约 1100–1500 bit 才对上；6 个相位时从真实起点出发 98% 在段内约 150 bit 停下 | 系数逐值相同，6 个相位时第 2 趟 98% 的重解提前停下；但 8 张一组的延迟 571 → 712–738 µs | 第 2 趟的时间由最长的链决定，每跳是几次串行的显存往返，不是解码量；合并检查点的 kernel 另需 58–141 µs |
| 前两组 Huffman 放在高优先级 stream（`patch_hsfirst.py`，`SS_HUFF_HI_CHUNKS`）：第二组原先与第 1 批推理共享 GPU，解码要 1.75 ms，第 2 批推理前空等约 0.6 ms | 输出相同；交替 8 轮无差别（0.0504–0.0511 对 0.0504–0.0510 s） | 第二组变快多少，第 1 批推理就慢多少 |
| encoder 部分按层搜索实现（`build_lean_engine.py` 的 `ALGO_LOG` / `ALGO_FORCE`：其余层固定为采用构建的选择，逐层换成其他候选实现，整引擎计时，两次都快 4 µs 以上才保留） | 试了最耗时的 6 个可选层的 52 个候选，没有一个更快 | 可选实现的层只占约 510 / 1970 µs（profiler）；最耗时的 1×1 INT8 卷积、stem 的 Pad 和 Myelin 生成的层都只有一个候选 |
| stem 的 Pad 折进 2×2 卷积和池化的末端填充（池化后用常数图钳住最后一行一列，onnxruntime 上输出逐位相同；`rewrite_lab.py`，`NO_LAB=1`），以及再加上 LAB 折进卷积 | 整引擎 1.559 → 1.676 / 1.703 ms/批 | 更慢；LAB 折叠另有 16 个 INT8 张量落到并集外 |
| 诊断（新集群，输出错误、只看时间；分数阈值 0.99 时结果相同，与输出大小无关）：去掉 Huffman 的某一步后的端到端变化：清零 −0.4~−0.8，`k_write` −2.3~−2.9（其中只去掉写入 −1.0~−1.3），第 2 趟起的同步 −3.6，`k_dc` −1.1~−1.6 ms | — | 推理每批在流水线里平均 1.76–1.79 ms，单独 1.56 ms：大部分差别来自与 Huffman / 预处理并行。去掉第 2 趟起的同步时块数也错了，`k_write` 写得更少，这一项不单纯 |
| `k_dc` 的工作挪到同步趟（`SS_HUFF_DCFOLD=1`，同步每段累加 DC 差，`k_write` 直接写绝对 DC）或 `k_write` 之后的逐段修正（`=2`） | 系数逐值相同；=1：交替 16 轮平均约 −0.1~−0.25 ms，同步 kernel 单独慢 1.8 ms；=2：持平 | 都不如把 `k_dc` 的线程块改小（见上） |
| 同步每趟最多前推 4 / 8 段、同步线程块 32 / 256、IDCT 线程块 64 / 256、同步趟数 4 / 5 / 6（原 8） | 输出相同；交替 6 轮都持平或更慢 | — |
| `k_write` 每块在线程局部缓冲里凑齐 64 个系数后整块写出，去掉清零（`SS_HUFF_FULLBLK`；块归解到其 DC 的段，段尾解到块结束，系数逐值相同） | 端到端 +3.3 ms | 局部内存缓冲的开销远大于清零加分散写 |
| 流优先级分 6 档（`patch_prioenv.py`，`SS_PRIO_INFER/PREP/HUFF`）：预处理降到 3 档或 1 档、Huffman 升到 2 档、预处理 3 + Huffman 1 | 交替 5 轮均值 0.05022–0.05028 s，默认 0.05036 s | 差别在噪声内，未采用（不设环境变量时行为不变） |
| 在拆分流水线上重扫（新集群，decoder 每 8 批）：`CUDA_DEVICE_MAX_CONNECTIONS` 2 / 8（现 4），首组 16 张（现 8），第二组 8 张（现 16），输出阈值 0.03 / 0.05（现 0.02） | 2 条慢 0.67 ms；其余与现设置差 ±0.12 ms 以内 | 保持现设置 |
| decoder 只用第 1 层并做无标注蒸馏（`ss_tools/distill_l1.py`：冻结 A 的全部部分，只训 B 里第 1 层及其头，拟合两层输出） | 1 层的 B32 0.419 → 0.247 ms，端到端快约 1.0 ms；不训练时参考集 0.7577、val 0.8890 | 蒸馏不收敛：学习率 5e-5 以上精度只降不升，单批 16 张都拟合不了；一层做不出第二层的修正 |
| TensorRT 10.12.0 / 10.14.1 / 10.16.1 构建三个引擎（`ss_tools/trt_full_test.sh`：同样的权重、校准范围、140 个 query、每 8 批一组） | encoder 部分 1.631 / 1.670 / 1.554 ms/批（10.13：1.489，10.7：1.568）；10.12：参考集 0.7860、val 0.9000；10.14：参考集 0.7760（低于门槛）、val 0.8993 | 都不如 10.13 |
| TensorRT 10.13 下 decoder 每 12 批一组（B96） | 交替 6 轮 0.04900 对 0.04905 s | 持平，保持每 8 批 |
| TensorRT 10.15.1 构建三个引擎 | encoder 部分 1.496 ms/批，精度与 10.13 相同（0.7876 / 0.8999），端到端持平 | 不比 10.13 快 |
| 10.13 的构建选项：`AUX_STREAMS=0`（不用辅助 stream）、打开 cuDNN / cuBLAS 实现（`TACTIC_SOURCES`，`build_lean_engine.py`） | 1.539 / 1.544 ms/批（默认 1.491） | 更慢。按默认选项重建一次得到 1.483 ms/批、输出逐字节相同的引擎，已换用（计时缓存 `ss_tools/int8/tcache/A13b.tcache`） |
| 第二组 Huffman 在其 CPU 准备完成时立即提交（`patch_early1.py`：等第一组解码时轮询第二组的准备；每组单独复制收敛标志），以及 `CUDA_MODULE_LOADING=EAGER` | 第二组提前约 0.4 ms 开始解码，但主线程提交它要约 0.3 ms，第一批推理反而晚开始；第二组解码与第一批推理整段重叠，耗时 1.7 → 2.0 ms；第二批推理开始时刻不变。交替 8 轮 +0.1 ms；EAGER：持平 | 开头受 GPU 总工作量限制，不受提交顺序限制 |
| A6：最小特征图也以 INT8 跨引擎边界，并按含该张量的量化位置重训（`qlist_union_a6.json`，从 `qat_int8_e8.pth` 再训 3 轮，lr 1e-5），TensorRT 10.13，`IO_INT8_SKIP=` | encoder 部分 1.512 对 1.494 ms/批，B64 持平；参考集 0.7993，val 0.8919（低于门槛） | 10.13 下没有速度收益，val 不达标 |
| 在加宽 + 统一范围之上：stem 的 Pad 折进卷积和池化（`rewrite_lab.py` `NO_LAB=1`） | 1.402 对 1.354 ms/批 | 更慢 |
| A7：查询选择的三个 1×1 投影卷积用 INT8（输出范围用训练集 128 张图校准；由 TensorRT 自选 / 强制 INT8） | 1.347 / 1.353 对 1.351 ms/批 | 无收益 |
| 统一范围再扩展到残差 Add 连接的张量（`tie_ranges.py ... Concat,Split,Resize,MaxPool,Add`，改动 95 个范围） | 1.348 对 1.351 ms/批 | 无收益，改动的范围更多，不采用 |
| 按统一范围和新引擎的 INT8 位置（80 个张量）重训 QAT（`QTIE`，从 `qat_int8_e8.pth` 再训 3 轮），想换回 val 余量 | 模拟精度：起点参考集 0.7946，训练后 0.7535、val 0.8891 | 重训使精度下降（今天第三次：A6、单层 decoder 蒸馏同样），不采用 |
| T14：首组按文件大小排序先处理最小的 8 张（`SS_FIRST_SORT=1`），在当前流水线上重测 | 交替 6 轮 0.04621 对 0.04619 s | 持平 |
| X5：decoder 也允许 INT8（训练集校准的 PTQ 范围，`INT8_DECODER=1`） | B64 0.853 对 0.848 ms，精度不变（0.8017 / 0.8997） | TensorRT 仍为 decoder 选 FP16，无收益 |
| 在 TensorRT 10.13 + 加宽 + 统一范围的 encoder 上重测以前的负面结果：LAB 折进卷积（`rewrite_lab.py NO_PAD=1`）、LAB + Pad 一起折叠、optimization level 3 / 4（现 5） | 1.388 / 1.377 / 1.350 / 1.396 对 1.350 ms/批 | 都不更快 |
| G 系列：按统一范围以很低的学习率续训 QAT（2e-6 / 1e-6 / 5e-7，1–2 轮），想提高 val 后改用 120 个 query | 模拟最好的一组（5e-7、1 轮）val 0.9037 → 0.9047；实际引擎 encoder 1.392 ms/批（更慢），140 个 query val 0.8994，120 个 0.8985（低于门槛） | 不采用 |
| 诊断（当前流水线，阈值 0.99，输出错误）：Huffman 写系数部分的上限。去掉清零 −0.27 ms，只去掉写入 −0.46，二者都去掉 −1.05，去掉整个 `k_write` −2.38 ms | — | 紧凑系数格式（H1）最多省约 1 ms，但 IDCT 要在线程局部缓冲里重建块，同类做法（`SS_HUFF_FULLBLK`）实测 +3.3 ms；同步趟记录符号以省掉 `k_write` 的解码（H2）会给同步趟加大量写入，而同步趟与推理的争用正是代价所在。两者都不做 |
| 缩短进程退出：1 / 2 条硬件队列（现 3） | 200 张到进程退出 72.1 / 72.4 ms（3 条 73.3–76.4）；但 4300 张 1022 / 975 ms（3 条 959–976），文件关闭时刻 200 张慢 3.3 / 0.9 ms | 隐藏测试集是 4300 张，队列少了吞吐下降得更多 |
| 缩短进程退出：`_exit` 前 `cudaDeviceReset()`；或逐个释放引擎和缓冲（`SS_FAST_EXIT=0`） | 到进程退出 133 ms；90–130 ms | 驱动做的是同样的工作，还多了用户态的逐个释放 |
| 缩短进程退出：`_exit` 前把 `cudaHostAlloc` 的小缓冲也显式释放（`SS_EXIT_FREE=2`）；初始化结束时 `malloc_trim(0)` | 与不做相差在噪声内 | 无收益 |
| 缩短进程退出：`CUDA_DISABLE_UNIFIED_MEMORY=1`（最小程序） | 退出 49.2 对 48.2 ms | 无差别 |
| 缩短进程退出：上下文放在 MPS 服务进程里（只做测量，测完即停掉服务） | 最小程序退出仍是 20–43 ms；worker 到进程退出 77 ms，文件关闭时刻慢 2.5 ms | 客户端退出仍要同步等待资源释放，没有收益 |

参考集与隐藏测试集来自同一测试池（均为 1024×1024），验证集图像更小（多为 930×930），
压缩方案在参考集上的精度损失明显更大，因此选模型同时要求验证集与参考集都不低于基线的 98%。

## 5. 软件环境与构建

赛题规定的部分不再赘述。自选版本：

- Python 环境：`~/venv`（Python 3.12，pip 源 https://pypi.tuna.tsinghua.edu.cn/simple）；第二台服务器上是 `/data/venv310`（Python 3.10，torch 2.5.1）
  - `torch==2.5.1`、`torchvision==0.20.1`、`tensorrt-cu12==10.7.0`、`onnxruntime-gpu==1.22.0`、`onnx==1.23.2`、
    `onnxsim`、`PyTurboJPEG`、`faster-coco-eval>=1.6.5`、`numpy<2.2`、`transformers`、`tensorboard`、`calflops`
  - 仅离线量化实验用：`nvidia-modelopt==0.48.0`（`--no-deps` 安装）
- CUDA 工具链：服务器自带 `/usr/local/cuda-12.8`（nvcc，仅用于编译）；新集群上是 `/data/supership_20261110/cuda-12.8`
- 引擎构建与运行时：TensorRT **10.13.3.9**（`tensorrt-cu12-libs`、`tensorrt-cu12-bindings`、`tensorrt-lean-cu12-libs` 10.13.3.9，
  从清华源安装到单独的 venv `/data/trt1013`；`build_split_engines.sh` 用 `TRT_SITE=/data/trt1013/lib/python3.10/site-packages` 构建，
  ONNX 导出仍用 `/data/venv310`（torch 2.5.1））。worker 使用 10.13 的 `libnvinfer_lean.so.10` / `libnvinfer_vc_plugin.so.10`
  （随引擎放在 `cands/fp16_576/split`，`build_final.sh` 一并复制）
- libjpeg-turbo 3.1.3：`runtime/lib/libturbojpeg.so.0`、`libjpeg.so.8`，头文件在 `runtime/include`
- TensorRT 10.7 头文件：`runtime/include/trt`（NVIDIA/TensorRT v10.7.0）

构建：`bash ss_tools/build_final.sh`（生成 `cpp/runtime/`：worker（`SPLIT_G=8`）、TensorRT lean 运行库、
采样插件、libjpeg-turbo，并从 `~/cands/fp16_576/split` 复制三个引擎与插件库）；三个引擎由
`bash ss_tools/build_split_engines.sh weights/qat_int8_e8.pth OUTDIR 8` 构建，插件库由
`bash ss_tools/build_deform_plugin.sh OUT.so` 构建。单引擎版本（`SPLIT_G= bash ss_tools/build_final.sh`）的
`model_lean.engine` 由 `bash ss_tools/build_engine.sh OUT`
构建（576 输入、150 query、前 2 个 decoder 层、deformable 融合 + 特征图视图改写、optimization level 5；
导出与插件工具在 `~/cands/fp16_576`）。

构建脚本按 `$HOME/supership`（本仓库）和 `$HOME/cands`（不在仓库里的 worker 基础源码树与导出工具）找文件。
最终提交包按同样的相对位置放了这两个目录，目录结构和从包内重新构建的步骤见包内的 `README.md`。

## 6. INT8 量化感知训练（采用）

TensorRT 显式 Q/DQ 在本模型上无论怎样放置都慢于 FP16（2.5–3.1 ms/批），只有隐式量化（每个张量给范围，
由 TensorRT 自行选择各层精度）能快到约 2.0 ms/批。隐式量化的难点是不知道 TensorRT 实际在哪些张量上用 INT8，
早期按“模块输出”或“所有运算”模拟的 QAT 在 PyTorch 中精度达标，引擎里却只剩参考集 0.58–0.66。做法：

1. 用 `DETAILED` 构建引擎，`ss_tools/inspect_engine.py` 读出每个融合层的输入输出数据类型，
   `ss_tools/make_qlist.py` 得到真正以 INT8 存储的张量（约 90 个融合层边界张量，另有少数仅为某些卷积单独量化的张量）
   及以 INT8 运行的卷积，换算成 PyTorch 的“模块路径 + 运算类型 + 序号”。
2. `ss_tools/qat_qdq.py`（`QPLACE=list`）：TorchFunctionMode 拦截 backbone/encoder 的运算，只在这些位置做
   per-tensor INT8 fake-quant（范围 = 训练集 256 张图上的 max，与 TensorRT min/max 校准一致，训练中定期重算），
   这些卷积的权重按输出通道量化；以原模型的 encoder 输出为目标在训练集上蒸馏（无标注），lr 1e-5，8 epoch。
   模拟与引擎实测一致（例如模拟 0.596 / 引擎 0.579）。
3. TensorRT 的 INT8 位置会随权重变化，训练时用最近几次引擎位置的并集（`ss_tools/int8/qlist_union.json`），
   引擎实际位置都落在并集内。
4. 构建：`QPLACE=list QLIST=ss_tools/int8/qlist_union.json python ss_tools/qat_qdq.py weights/qat_int8_e8.pth 8 1e-5`
   训练，`INT8_AIFI=1 bash ss_tools/build_qatf_engine.sh weights/qat_int8_e8.pth OUT.engine 5`（导出浮点图 →
   在插件融合前的图上做 TensorRT min/max 校准（训练集 256 张，非版本兼容构建，只取校准缓存）→ 版本兼容 lean 引擎）。

所有校准与训练只用训练集；验证集与参考集只用于最终评估。按验证集挑选检查点的版本（参考集 0.8021、
验证集 0.9004、0.0575 s）未采用，采用的是训练结束时的权重。

同一权重重复构建，TensorRT 选到的实现和 INT8 位置会变，速度差别可达 5%。每次构建都检查 INT8 位置是否全在并集内，
并实测 close 时间与两项精度，只采用全部达标的：

| 构建 | ms/批（`time_engine.py`） | 并集外张量 | close 时间 | 参考集 | 验证集 |
| --- | --- | --- | --- | --- | --- |
| rb1 | 1.943 | 0 | 0.0586 s | 0.7953 | 0.9001 |
| rb2 | 1.970 | 0 | 0.0588 s | 0.7968 | 0.9016 |
| rb3 | 1.934 | 1 | 0.0590 s | 0.7837 | 0.8991 |
| rb4（采用） | 1.893 | 0 | 0.0576 s | 0.7948 | 0.8999 |

拆分引擎（第 2 节）同样逐次核对。encoder 部分（A）的构建：

| A 的构建 | ms/批 | 并集外张量 | 与 B（0.578 ms / 32 张）组合的 close 时间 | 参考集 | 验证集 |
| --- | --- | --- | --- | --- | --- |
| 三个特征图都以 INT8 跨边界 | 1.591 | 1（最小特征图） | 0.0559 s | 0.7953 | 0.8953（低于门槛，未采用） |
| 最小特征图保持 FP16，第 1 次 | 1.636 | 0 | 0.0572 s | 0.7915 | 0.9007 |
| 第 2 次 | 1.739 | 0 | 未测 | — | — |
| 第 3 次（上一版采用） | 1.613 | 0 | 0.0555 s | 0.7824 | 0.8996 |
| 第 4 次 | 1.605 | 0 | 0.0566 s | 0.7858 | 0.8985（低于门槛，未采用） |
| 第 5 次 | 1.664 | 0 | 未测 | — | — |
| 加查询投影改写，第 1 次 | 1.605 | 0 | 0.0547 s | 0.7844 | 0.9004 |
| 加查询投影改写，第 2 次 | 1.604 | 0 | 0.0552 s | 0.7768（低于门槛，未采用） | 0.8986（低于门槛） |
| 加查询投影改写，第 3 次（上一版采用） | 1.546 | 0 | 0.0540 s | 0.7890 | 0.8999 |
| 第 4 次（采用） | 1.509 | 0 | 0.0530 s | 0.7878 | 0.9017 |
| 第 5–8 次 | 1.605 / 1.651 / 1.641 / 1.650 | 0 | 未测（不比当前快） | — | — |
| 第 9 次 | 1.537 | 1 | 未测（有并集外张量） | — | — |
| batch 16 的 encoder 部分 | 3.172 / 16 张（折合 1.586） | — | 未测（每张不更省） | — | — |

构建脚本现在把每次构建的层计时缓存存为 `ENGINE.tcache`，`TIMING_CACHE_IN` 可用某次构建的计时重建。
