Steven2007yhq/fluxmoe-repro

## 历史实验（补录）

以下是 2026-10-30 至 2026-11-14 已经跑过的实验，按时间排列，从 `docs/`、`results/` 中的报告、运行回执和交付包整理。这段时间项目没有任何 git 提交，各条 commit 留空；原始记录里没有写明的种子同样留空。文中路径都相对项目根目录。

### 共同信息

**机器与环境**

- 本机：RTX 4060 Laptop 8 GB（SM 8.9，驱动 595.99.02）。用的是两个已有的 venv，不是为本项目单独建的环境：`/home/steve/torch_env`（Python 3.14.4，PyTorch 2.14.0+cu126）和 `/home/steve/vllm_env`（Python 3.14.4，vLLM 0.29.0，PyTorch 2.13.0+cu130，Transformers 5.17.0）。本机原生库用 `vllm_env` 里 NVIDIA wheel 自带的 nvcc 13.4.92 编译。快照见 `results/environment.json`。
- 服务器：主机名 `ps`，4×A40（SM 8.6，ECC 开，每卡驱动可见 46,068 MiB），GPU 0↔1、2↔3 为 NV4，两对之间为 SYS；CPU 为 AMD Threadripper PRO 5995WX（无 AVX-512），内存约 504 GiB，8 个 NUMA 节点；驱动 595.80，CUDA Toolkit 13.2（`/usr/local/cuda-13.2`，nvcc 13.2.78，cudart 13.2.75），g++ 11.4.0。四张卡的 UUID 依次为 `GPU-e81a0988-c3ff-59b8-8589-bee2898ca21e`、`GPU-52772f42-b234-dfc4-8f1d-dd535086e8ee`、`GPU-49a16f24-98bf-794a-4ad0-e62d6dff5dec`、`GPU-ea48857b-eef3-58d7-2b1d-02dc57f56d46`；11/14 的一次重启后它们的索引变为 1–4，下文的 GPU 编号指当时的索引。服务器与其他用户共享，多次准入失败是因为别人的进程占了卡。
- 服务器 Python 环境：conda 环境 `fluxmoe-steve`（`/home/bks-agent/miniconda3-steve/envs/fluxmoe-steve`），Python 3.12.16，torch 2.13.0+cu130，vLLM 0.29.0，Transformers 5.17.0，tokenizers 0.23.2，safetensors 0.8.0，numpy 2.3.5，triton 3.7.1，huggingface-hub 1.32.0，出图用 matplotlib 3.10.8。直接依赖见 `configs/requirements-a40-py312.txt`，完整包列表见 `results/server_environment/post_install_checks.json`。本项目的三个原生库（CPU 编码器、CUDA 解码器、VMM）都在服务器上用 nvcc 13.2 以 `sm_86`、`-O3` 重新编译。论文用的是 vLLM 0.23.0。

**模型与数据**

- tiny Mixtral：本地路径 `models/tiny_mixtral`。随机初始化（种子 27415）的 Mixtral 架构 fixture：4 层、每层 4 专家、hidden 128、intermediate 128、4 个 attention head / 2 个 KV head、head_dim 32、词表 256、BF16，配本地 WordLevel tokenizer。只用于检查执行链路和数值一致性。
- Mixtral：HF `mistralai/Mixtral-8x7B-Instruct-v0.1`，revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`，19 个 BF16 分片共 93,405,713,504 字节。服务器上完整 checkpoint 在 `/home/bks-agent/fluxmoe-data/mixtral-full-offline-eba92302.2jipyb54`（10/31–11/01 补齐并离线核验 19 个分片的 SHA256），只含第 0 层所需分片的目录为 `/home/bks-agent/fluxmoe-data/mixtral-l0-eba92302`；本机的第 0 层分片在 `weights-transfer/mixtral-l0-eba92302`。
- cache512：全部 512 个 routed 专家投影（32 层 × 8 专家 × gate_up/down）预先编码好的 FMBF 容器，服务器路径 `/home/bks-agent/fluxmoe-runs/manual-paper-receiptfix.eql6hj2k/cache512`，长负载配置里记录的 `cache512_sha256` 为 `52ba964e6f94a18215bcb59f957bd47cf868f5e3ddf1c5bf855cea9ce94a0325`。
- 三请求短负载：3 条固定 prompt，经 Mixtral tokenizer 后长度为 16、22、290 token，由交付包中 `ep2_validation.py` 的 `workload()` 定义（标识 `fixed-pinned-three-prompt-v1`）；每请求 greedy 生成 8 个 token。下文多卡引擎实验除特别说明外都用这个负载。
- ShareGPT 长负载：HF 数据集 `anon8231489123/ShareGPT_Vicuna_unfiltered`，revision `192ab2185289094fc556ec8ce5ce1e8e587154ca`，文件 `ShareGPT_V3_unfiltered_cleaned_split.json`。按选择种子字符串 `M-A40-P32-L4096-HB-ShareGPT-v1` 的 SHA256 顺序取首轮人类发言，按 token 长度分层抽出 32 条（输入 17–138 token，均值 46.69）。冻结清单为 `configs/host_kv_long/REQUEST_MANIFEST.json`（SHA256 `a4013c4615a9c8f35383c2bff4d2438d06b6319f6258ce27c9e243a2d4c923a1`）。

**方法与术语**

- FMBF：本项目自定的 BF16 无损压缩格式。指数用 canonical Huffman 编码，符号和尾数原样保存；每 256 个元素一个 chunk，索引记录各 chunk 码流的起始 bit。
- 解码器路径：tree 每线程顺序解一个 chunk，每个元素逐 bit 遍历 Huffman 树；lookup 改为 10-bit 前缀查表；tiled 在查表基础上用 warp 内 32×32 shared memory 转置，使输出连续；bulk 一次查表最多解出 4 个短码；buffered 为 bulk 加寄存器内缓存两个 32-bit 码字；packed 为 bulk 加 uint32 打包读写和 34 列 shared tile；vectorized 为 buffered 与 packed 的组合。长于 10 bit 的码统一回退到树。K0 指 packed 原实现，K1 把 packed 回退时读的普通前缀表从 shared memory 改为读已有的 global 表，每 CTA 静态 shared 从 20,992 降到 16,896 字节。11/01 起默认用 K1 packed、每 CTA 128 线程、chunk 256、所有 stream 优先级 0。
- 分页执行：每个专家投影在 GPU 上有固定的 CUDA VMM 虚拟地址，物理上每种投影只有两个缓冲块，按层轮换（双缓冲）。权重来自 GPU 上常驻的压缩源（CUDA 解码直接写入 VMM 地址）或 pinned host 内存（非阻塞 H2D）。计算 stream 读某层前等待该层加载完成事件（RAW），加载 stream 覆盖同一物理块前等待上一次读取完成事件（WAR），热路径上没有设备同步。
- 四卡拓扑 TP2/PP2/EP2：global rank 0/1 为 PP stage 0（全局层 0–15），rank 2/3 为 stage 1（层 16–31）；TP/EP 组为 [0,1]、[2,3]，TP-rank 0 持有专家 0–3，TP-rank 1 持有专家 4–7。两卡拓扑 TP2/PP1/EP2 中两个 rank 各持全部 32 层的 4 个专家。
- 驻留策略：U16、U8、U0 指每 rank 16 个本地层中以未压缩形式常驻 GPU 的层数，其余层走分页；R0 是 vLLM 原生加载的全驻留引擎。静态放置 A（对应论文 FluxMoE-H）把全局层 28–31 的全部本地专家放 CPU；静态放置 B（对应论文 FluxMoE）在每层把 TP0 本地专家 0 的 gate_up、TP1 本地专家 0 的 down 放 CPU。两种放置的 CPU 专家都是 routed 专家原始字节的 12.5%，共 10.5 GiB。
- 多卡引擎的数值门槛：attention 输出对独立参考 atol=1e-3、rtol=1e-2；完整 32,000 词表 logits 和层激活 atol=rtol=1e-5；KV 写入与历史读取按 BF16 位型逐位比较。比较基准一般是全驻留引擎在同一请求、同一位置上的结果。
- 多卡引擎上的计时都只有一到两个独立引擎、少量窗口，部分开着 profiler 或诊断采集，没有按论文协议做独立重复。

### H01 CPU 离散事件模拟

- 时间与机器：2026-10-30，本机 CPU（`/usr/bin/python3`，Python 3.14.4，只用标准库）
- 模型与数据：合成 toy MoE，权重和输入由种子生成。`configs/toy.json` 为 8 层、4 专家、hidden 16、intermediate 32、top-2；`configs/planner.json` 为 6 层、4 专家、hidden 8、intermediate 16、top-2。
- 内容与方法：在 CPU 上做真实的 BF16 编解码和小型 MoE 前向（top-k 路由、fused gate/up、SwiGLU、down、残差，Python float 累加），用离散事件模拟 H2D、解码、计算三类共享资源的排队和 RAW/WAR 依赖，每轮与常驻参考输出比较。`sweep` 比较五种放置策略（resident、compressed、hybrid、whole_layer_cpu、whole_layer_hybrid）× 预取开/关 × batch 2/4，共 20 个点，关闭驻留 planner；`planner` 单独运行开启 planner 的配置，检查控制决策和元数据版本发布。时间都是由配置里的带宽与计算时间参数推出的模拟时间。
- 超参：toy.json 为 cpu_fraction 0.125、iterations 4、remaining_batch 16、CPU 带宽 0.008 GB/s、解压带宽 0.080 GB/s、压缩读带宽 0.200 GB/s、launch 0.005 ms、专家计算 0.030 ms/token、非专家 0.030 ms、GPU 预算 2,000,000 字节、KV 8,192 字节、workspace 4,096 字节；planner.json 为 batch 2、iterations 8、remaining_batch 32、cpu_fraction 0.5、control_interval 1、adjustment_granularity 0.25。
- 种子：模型 17；第 \(i\) 轮（从 0 起）输入的种子为 \(17 + 1009\,(i+1)\)。
- 环境：本机 CPU
- commit：
- 交付包 SHA256：本机运行，无交付包。源码快照 `results/source_snapshot.tar.gz` 的 SHA256 为 `d7e5ae5ab2b65840aaa2ec77c3bc72d5f9a969d83e59265d962d20185bd5331d`。
- 结果：20 个扫描点全部通过，输出与常驻参考的误差为 0。开预取后 compressed/hybrid 的模拟等待明显减少，例如 batch 4 的 hybrid 从 5.63 ms 降到 2.15 ms。
- 记录：`results/validation/`、`results/demo/`、`results/sweep/`、`results/planner/`

### H02 本机 CUDA 原语与独立数值参考

- 时间与机器：2026-10-30，本机 RTX 4060
- 模型与数据：toy MoE 默认配置（6 层，batch 8）；解码 smoke 为 65,536 个 BF16 元素；VMM smoke 为 6 层、每层 1,031 字节。
- 内容与方法：三项独立检查。一是 PyTorch oracle，在 GPU 上用 PyTorch 矩阵运算（float64 累加）重算 toy MoE，与 Python float 参考对照。二是 CUDA Huffman 解码 smoke：CPU 完整校验 FMBF、建立 chunk 索引和解码树，上传后由 tree kernel 解码，再拷回与原数据逐位比较。三是 CUDA VMM 别名检查：用 Driver API 给 6 层各保留独立虚拟地址，按层号奇偶映射到两个物理块，检查写一层后同奇偶的层可见、地址保持稳定。另在 `FLUXMOE_TEST_CUDA=1` 下跑完整单元测试。
- 超参：解码 chunk 256；oracle 容差 1e-10
- 种子：PyTorch oracle 用 toy 模型默认种子 17；解码 smoke 的输入种子未记录
- 环境：`torch_env`；原生库构建记录在 `results/build_records/`
- commit：
- 交付包 SHA256：本机运行，无交付包。源码快照同 H01。
- 结果：oracle 最大绝对误差 1.11e-16；解码输出与输入逐位一致（首次调用 kernel 1.70 ms，含 CPU 校验与建索引的端到端 375 ms）；VMM 别名检查通过；82 项测试全部通过、无 skip。
- 记录：`results/torch_cuda_reference.json`、`results/cuda_codec_smoke.json`、`results/cuda_vmm_smoke.json`、`results/validation_cuda/`、`results/verification_summary.json`

### H03 单卡真实异步分页与 vLLM MoERunner 接入

- 时间与机器：2026-10-30，本机 RTX 4060
- 模型与数据：随机 BF16 专家权重。分页验证为 5 层、4 专家、hidden 64、intermediate 96、batch 8；vLLM smoke 为 4 层、4 专家、hidden 64、intermediate 128、top-2、batch 16。
- 内容与方法：`CudaMoEPager` 在初始化时完成 CPU 编码与索引、压缩源上传、pinned 分配和 VMM 映射；按 cpu_fraction 选出的投影走 pinned H2D，其余走 GPU 解码；每种投影各有一条解码 stream 和一条 H2D stream。每轮 `begin_iteration` 预取前两层，计算侧 `acquire(i)` 建立 RAW，`release(i)` 记录最后读取并允许预取第 \(i+2\) 层。`async_validation` 跑 5 轮真实 GPU MoE 前向，每轮与常驻权重结果比较，并检查物化权重的 BF16 位型。vLLM smoke 在 `process_weights_after_loading` 之后用 `Parameter.data = VMM 视图` 把 VMM 地址绑定到 vLLM 0.29 的 `MoERunner` 参数，forward pre/post hook 调用 acquire/release，在非默认 stream 上跑真实 `UnquantizedFusedMoEMethod → TritonExperts` 3 轮，与同一算子的全驻留结果比较。另在 `vllm_env` 的 PyTorch 2.13 下检查 VMM 零拷贝 Tensor 视图的指针、事件顺序和生命周期。
- 超参：分页验证 cpu_fraction 0.25、预取开、5 轮；vLLM smoke cpu_fraction 0.125、3 轮、TP1/EP1、eager、不编译、无 CUDA Graph
- 种子：两项均为 260402715
- 环境：分页验证用 `torch_env`，vLLM smoke 与 VMM 视图检查用 `vllm_env`
- commit：
- 交付包 SHA256：本机运行，无交付包。源码快照 `results/async_paging/source_snapshot.tar.gz` 的 SHA256 为 `d89d1cadb18ee943ad9f9ce0f4c3fe030fdbf6c5f476814022cb51c18c3d8cab`。
- 结果：分页验证 5 轮最大误差 0，50 次权重位型检查通过，VMM 指针稳定，共 125 次解码、75 次 H2D、75 次 RAW 等待、69 次 WAR 等待。vLLM smoke 3 轮与全驻留逐位一致，8 个参数地址稳定。vLLM smoke 第一次因未初始化 worker 的 `WorkspaceManager` 失败。基础回归 109 项中 108 项通过，跳过的 1 项是另在 `vllm_env` 单独运行并通过的 vLLM 集成测试（4 项）。
- 记录：`results/async_paging/`、`results/async_validation_cuda/`、`results/vllm_paging_smoke.*`、`results/vllm_paging_attempt1.*`、`results/vmm_torch_view_vllm_env.json`

### H04 tiny Mixtral 整引擎全驻留与分页对照

- 时间与机器：2026-10-30 至 10-31，本机 RTX 4060
- 模型与数据：tiny Mixtral；`fluxmoe/engine_validation.py` 内置的 11 个请求，覆盖短文本混合、长 prompt 的 chunked prefill、重复 prefix 的冷/热请求和 KV block 复用；去掉诊断 hook 后再跑 3 个请求。
- 内容与方法：注册两种 vLLM `load_format`。`fluxmoe_resident` 走 vLLM `DefaultModelLoader` 全驻留；`fluxmoe` 用同一 loader 完成 postprocess 后抽出专家权重，建 `CudaMoEPager` 并绑定 VMM。两侧在独立进程中顺序运行 `LLM.generate`，检查点、tokenizer、请求、采样相同。比较：加载后专家权重与直接从磁盘 safetensors 拼出的布局逐 tensor SHA256 对照；生成 token、停止原因、生成与 prompt logprob；第一层 attention 的 KV slot 写入逐位核对，历史读取用独立 FP32 CPU SDPA 重算；去 hook 后重放比对。
- 超参：BF16、eager、TRITON_ATTN、MoE backend triton、block size 16、KV 池固定 1 MiB、max_model_len 128、max_num_seqs 4、max_num_batched_tokens 32、chunked prefill 与 prefix caching 开、gpu_memory_utilization 0.4；temperature 0、每请求 16 token、`ignore_eos=True`、logprobs 5；分页侧 cpu_fraction 0.25（选中 12 个 down 投影走 pinned H2D）、预取开；`VLLM_USE_FLASHINFER_SAMPLER=0`
- 种子：vLLM seed 27415；tiny 模型初始化种子 27415
- 环境：`vllm_env`；`results/engine_validation/provenance.json` 记录了编译器、原生库 SHA256 和 vLLM 相关源文件 SHA256
- commit：
- 交付包 SHA256：本机运行，无交付包。源码快照 `results/engine_validation/source_snapshot.tar.gz` 的 SHA256 为 `bd495942d951e7ca91e77b3d05797a903a84a7c5c2e84733942ff53e5ed2a6d0`。
- 结果：通过。11 个请求、176 个生成 token 一致；176 个生成 logprob 与 200 个 prompt logprob 最大误差 0；每侧 454 次 KV 写入核对、165 次历史 attention 对照无失败（最大绝对误差 0.00184，在混合容差内）；去 hook 后 3 个请求 48 个 token 一致。分页侧共 107 次 iteration、2,140 次解码、1,284 次 H2D。最早的启动探测因 FlashInfer sampler JIT 找不到 nvcc 失败，此后统一关闭 FlashInfer sampler。
- 记录：`results/engine_validation/`、`results/engine_validation_attempt1/`、`results/engine_probe/`

### H05 A40 单卡 tiny Mixtral 迁移验收

- 时间与机器：2026-10-31，服务器单张 A40（`CUDA_VISIBLE_DEVICES=0`），用户手动执行
- 模型与数据：tiny Mixtral（与本机同一份 checkpoint），H04 的请求
- 内容与方法：在服务器重编译原生库后，按 `docs/A40_MIGRATION.md` 依次运行 CPU 测试、GPU 测试（解码、VMM、VMM Torch 视图、pager）、H03 的分页验证和 H04 的整引擎对照。结果拷回本机后独立重算对照。
- 超参：同 H03、H04
- 种子：同 H03、H04
- 环境：`fluxmoe-steve`；`HF_HUB_OFFLINE=1`、`VLLM_ENABLE_V1_MULTIPROCESSING=0`、`VLLM_USE_FLASHINFER_SAMPLER=0`、`CUDA_DEVICE_ORDER=PCI_BUS_ID`
- commit：
- 交付包 SHA256：
- 结果：146 项测试通过、无 skip；整引擎对照与 H04 相同（11 请求 / 176 token，logprob 最大误差 0，每侧 454 次 KV 写入与 165 次历史 attention 核对无失败）；分页验证 5 轮、50 次权重位型检查通过。服务器的原生构建记录没有拷回。
- 记录：`results/a40_server/a40-verify.IhdPv5/`

### H06 Mixtral 第 0 层真实权重：图 11 分布与表 3 pilot

- 时间与机器：2026-10-31，服务器 A40 GPU 0，用户手动执行
- 模型与数据：Mixtral（固定 revision），按 `configs/real_weight_plans/mixtral_layer0.json` 只下载第 0 层所需分片（约 4.89 GB）
- 内容与方法：`analyze` 读取第 0 层 8 个专家全部 24 个 gate/up/down 矩阵的原始 BF16 位，统计 exponent（256 个符号）和 mantissa（128 个符号）的分布，画图 11 的 Mixtral 面板。`benchmark` 对应表 3：工作单元是“一层 × 一个逻辑 EP rank”，Mixtral 按逻辑 EP2 划分。按 12.5% CPU 专家预算，rank 0 首个本地专家的 fused gate_up、rank 1 首个本地专家的 down 不参与 GPU 解码（论文没有给出专家 ID，这是本项目的假设），两 rank 合计解码原始专家体积的 87.5%。C++ 准备器在计时前完成编码、建索引和上传；gate_up、down 各用一条 CUDA stream，两者等待同一个 start event，control stream 等两路完成后记录 end，计时覆盖完整的双 stream 窗口。测量前后各对原始 BF16 逐位检查一次。两个逻辑 rank 在同一张卡上先后测量，解码器为当时唯一的 tree 路径。吞吐 = 未压缩输出字节 / 窗口时间（十进制 GB/s）。
- 超参：chunk 256；warmup 5、samples 20；覆盖 2/64 个 case（只有第 0 层）
- 种子：
- 环境：`fluxmoe-steve`
- commit：
- 交付包 SHA256：`fluxmoe-realweights-src.tar.gz`，`7b1f4f27495585de5800a64ad069b7e6fe60b36135e9709a07b1eab162957f02`（运行记录中的源码哈希与包内文件一致）
- 结果：图 11 Mixtral 面板完成，24 个矩阵共 1,409,286,144 个 BF16 值，exponent 熵约 2.554 bit、mantissa 熵约 6.973 bit。表 3 pilot：rank 0 解码 1,174,405,120 字节约 288 ms，rank 1 解码 1,291,845,632 字节约 318 ms，平均吞吐 4.07 GB/s（论文在 L40S 上为 401.9 GB/s）；压缩容器节省 33.71%，计入 GPU 上的索引和解码树后节省 32.14%。
- 记录：`results/real_weight_server/mixtral-offline.FqxVN6/`（图在 `figures/`）

### H07 本机解码器优化：tree → lookup / tiled / bulk

- 时间与机器：2026-10-31，本机 RTX 4060
- 模型与数据：本机的 Mixtral 第 0 层分片。单投影实验用第 0 层 expert 0 的 fused gate_up（[28672, 4096]，234,881,024 字节）；整层实验用 H06 的两个逻辑 rank case。
- 内容与方法：先离线复核 H06 的原始数据，在本机用同 revision 权重重算图 11 的直方图与熵。Nsight Systems 显示 tree kernel 占计时窗口约 99.8%，窗口内没有拷贝，瓶颈是解码 kernel 本身（每线程串行解 256 个元素、逐 bit 访问全局内存中的树、同一 warp 相邻线程的输出地址相隔 512 字节）。新增 lookup、tiled、bulk 三条路径，与 tree 在同一二进制中对照；另做 chunk 32 消融，并限制循环展开把 bulk 的寄存器从 197 降到 37 个/线程。
- 超参：chunk 256（消融 32），CTA 128；单投影 3 个独立进程，每路径 warmup 10、samples 30；整层双 stream 的 tree 与 bulk 各一个进程
- 种子：
- 环境：`vllm_env`（Python 3.14.4，PyTorch 2.13.0+cu130）
- commit：
- 交付包 SHA256：本机运行。本轮为 A40 准备的 `fluxmoe-decoder-opt-src.tar.gz`（`931e5bbe6b9d0dd6acd15867865387c702941ba34ad4161aa665ef467696bccb`）没有在服务器上运行，被 H08 的版本取代。
- 结果：单投影 tree 3.196 GB/s，bulk 10.473 GB/s，延迟比 3.277×；整层观测吞吐 2.837 → 10.462 GB/s，但 tree 有 2–3 秒的长尾样本。chunk 32 没有收益。163 项回归和 tiny Mixtral 引擎对照通过。
- 记录：`results/decoder_optimization/`

### H08 本机评审改进：bulk / buffered / packed / vectorized

- 时间与机器：2026-10-31，本机 RTX 4060
- 模型与数据：同 H07
- 内容与方法：按一份外部代码评审增加 buffered、packed、vectorized 三条路径，packed 设为默认，四条路径在同一二进制中对照；第二个进程反转路径顺序。另做 Nsight Systems 时间线、166 项回归和 tiny Mixtral 引擎对照（引擎默认走 packed）。
- 超参：chunk 256，10-bit 前缀表，CTA 128；单投影 3 个独立进程，每路径 warmup 10、samples 30；整层双 stream 的 bulk、packed 各一个进程，每 case 20 个样本
- 种子：
- 环境：`vllm_env`
- commit：
- 交付包 SHA256：本机运行。同轮源码打成的 `fluxmoe-decoder-review-src.tar.gz` 即 H09 在 A40 上运行的包。
- 结果：单投影三进程均值 bulk 9.575、buffered 9.060、packed 14.242、vectorized 14.007 GB/s，packed 相对 bulk 延迟比 1.488×；整层 bulk 9.011、packed 13.524 GB/s，两条路径都有超过中位数 2 倍的长尾样本。
- 记录：`results/decoder_review/`

### H09 A40 解码器评审版验证（stage 1/2）

- 时间与机器：2026-10-31，服务器 A40 GPU 0，用户手动执行
- 模型与数据：服务器上的 Mixtral 第 0 层分片；tiny Mixtral
- 内容与方法：stage 1 在服务器编译后跑完整回归（`FLUXMOE_TEST_CUDA=1 FLUXMOE_TEST_VLLM=1`），检查四条路径对真实 expert 0 gate_up 的解码逐位一致，并用 compute-sanitizer 的 memcheck 和 racecheck 跑改动相关的边界测试。stage 2 做单投影四路径对照、整层双 stream 的 bulk/packed 对照和 tiny Mixtral 引擎对照，所有窗口保留，统计在本机离线重算。
- 超参：chunk 256，CTA 128；单投影 3 个独立进程，每路径 warmup 10、samples 30（第二进程反序）；整层 bulk、packed 各一个进程，warmup 10、samples 50
- 种子：tiny 引擎 vLLM seed 27415
- 环境：`fluxmoe-steve`，nvcc 13.2.78 / sm_86，compute-sanitizer 2026.1.1.0
- commit：
- 交付包 SHA256：`fluxmoe-decoder-review-src.tar.gz`，`85a58b593253e5aa43fed7eede6e7163bb3569174fbd04686c28789931aaa4a8`；stage 2 另以散文件交付，清单为 `results/decoder_review/a40_stage2_handoff_20261031/stage2.sha256`
- 结果：166 项回归无 skip；四条路径逐位一致；sanitizer 0 错误、0 hazard。单投影 bulk 83.654 GB/s、packed 130.029 GB/s，延迟比 1.554×；整层观测延迟比 1.554×（仍为 2/64 case）；tiny 引擎 11 请求 / 176 token 一致，logprob 误差 0。
- 记录：`results/decoder_review_server/stage1-nPEGkFcD.e1vE5Hr2/`、`results/decoder_review_server/stage2.U5aGUKgp/`；离线审计 `results/decoder_review_a40/a40-stage2.2_1tkjjt/`

### H10 A40 解码与 GEMM 的双 stream 重叠（stage 3 与 Nsight）

- 时间与机器：2026-10-31，服务器 A40 GPU 0，用户手动执行
- 模型与数据：Mixtral 第 0 层 expert 0、expert 1 的 gate_up（各 [28672, 4096] BF16）；输入激活为固定种子生成的合成数据
- 内容与方法：模拟一个分页 MoE 层的“物化 + 计算”流水。只有两个 BF16 权重槽，按固定专家序列 0,1,1,0,0,1,1,0 执行 8 个 job，每个 job 先把压缩源解码进槽，再做一次 \([M, 4096]\) 激活与该权重的 GEMM，保留槽的 WAR、权重的 RAW 依赖以及两条 stream 的结束 join。比较三种调度：gemm_only（两个专家预先驻留，计时内不解码）、serial（解码与 GEMM 在同一 stream）、overlap（解码与 GEMM 分属两条 stream）。组合为 \(M \in \{32, 256\}\) × decoder ∈ {bulk, packed}。计时从 control stream 的公共 begin 到两路完成后的 end，包含初始填充与排空。NCU 因计数器权限（`ERR_NVGPUCTRPERM`）没有采到数据。随后在 M=256 下用 Nsight Systems 对 bulk/packed 的三种调度各采一个进程，分析真实 kernel 交叠。
- 超参：每 case 3 个独立进程 × (warmup 5 + 20 窗)；chunk 256；Nsight 每 case 1 个进程 × 3 窗
- 种子：激活生成种子 \(260431 + M\)
- 环境：`fluxmoe-steve`；nsys 2025.6.3
- commit：
- 交付包 SHA256：在 H09 的 decoder-review 包解包目录上运行，另以散文件交付，清单为 `results/decoder_review/a40_mechanism_handoff_20261031/stage3.sha256` 和 `results/decoder_review/a40_nsys_handoff_20261031/nsys_handoff.sha256`
- 结果：8-job 完整窗口（ms，3 进程均值）如下。

  | M | decoder | gemm_only | serial | overlap | serial→overlap |
  |---:|---|---:|---:|---:|---:|
  | 32 | bulk | 3.760 | 26.080 | 25.507 | −2.20% |
  | 32 | packed | 3.757 | 18.091 | 17.782 | −1.71% |
  | 256 | bulk | 4.702 | 26.817 | 26.516 | −1.12% |
  | 256 | packed | 4.686 | 19.028 | 18.878 | −0.79% |

  双 stream 只带来很小的收益；即使 overlap，packed 窗口仍是 gemm_only 的 4.0–4.7 倍。Nsight（M=256 packed）显示每窗真实 kernel 交叠约 1.24 ms，但同时解码 kernel 总时长增加 0.61 ms、GEMM 增加 0.37 ms，首末 kernel 跨度净缩短只有 0.25 ms。
- 记录：`results/decoder_review_server/stage3.9Z5bnNNM/`、`results/decoder_review_server/nsys.0kLlAROg/`；离线审计 `results/decoder_review_a40/a40-mechanism.sn3po49d/`、`results/decoder_review_a40/a40-nsys.e5739e3k/`；方案文档 `docs/A40_PACKED_NEXT_ROUND.md`

### H11 A40 K0/K1 与 compute stream 优先级筛选

- 时间与机器：2026-10-31，服务器 A40 GPU 0，用户手动执行
- 模型与数据：同 H10，M=256
- 内容与方法：两个可分开识别的因素。F 为 K0 与 K1（见共同信息）；P 为把 compute stream 设到可用的最高优先级（实际为 −3，load/control 保持 0），或保持等优先级。单投影比较 K0/K1；完整 8-job 窗口共 7 个 case：K0、K1 各自的 serial、overlap 等优先级、overlap 高优先级，再加 K0 的 gemm_only。两条 compute stream 共用同一组两个权重槽，在 case 边界切换句柄。统计先在进程内对窗口求均值，再对独立进程求均值和样本标准差。另对 6 个配置采短 Nsight 时间线解释机制。
- 超参：单投影每 kernel 3 个独立进程 × (warmup 10 + 30)；完整窗口每 case 3 个独立进程 × (warmup 5 + 20 窗)；共 12 个正式 worker；chunk 256，CTA 128
- 种子：激活种子 \(260431 + 256\)
- 环境：`fluxmoe-steve`；K0、K1 分别用 nvcc 13.2.78 / sm_86 编译
- commit：
- 交付包 SHA256：`fluxmoe-k0k1-priority-src.tar.gz`，`0a57246f2e38874a3206c91310a8fe0e5a736889e778bd4a3319ec76ba61c47f`
- 结果：单投影 K0 1.812 ms（129.6 GB/s）→ K1 1.680 ms（139.8 GB/s），降 7.31%；同一调度下完整窗口 K1 比 K0 降 5.3%–5.5%；高优先级在 K0、K1 上分别再降 0.70%、0.87%；K1 高优先级相对 K0 等优先级从 18.956 ms 降到 17.780 ms（−6.20%）。K0/K1 各 172 项回归和 sanitizer 检查通过。
- 记录：`results/decoder_review_server/k0k1.5SXVJVCF/`；离线审计 `results/decoder_review_a40/k0k1-priority.443m_gi2/`

### H12 A40 五进程确认与 M=32 对照

- 时间与机器：2026-10-31，服务器 A40 GPU 0，用户手动执行
- 模型与数据：同 H10，M ∈ {256, 32}
- 内容与方法：复用 H11 的 K0/K1 二进制，不重新编译。每个 M 比较 K0 等优先级、K1 等优先级、K1 高优先级三个配置，配置顺序按事先固定的平衡设计。另有 6 个独立正确性 worker，不进入统计。
- 超参：每配置 5 个新独立进程，每进程 warmup 5 + 20 窗
- 种子：激活种子 \(260431 + M\)
- 环境：同 H11
- commit：
- 交付包 SHA256：`fluxmoe-confirm-m256-m32-src.tar.gz`，`f477b6de281e3e220693dea5e34b7d73118898a4184be7e915833738250d9ff2`
- 结果：M=256 时 K1 等优先级比 K0 等优先级降 5.43%，高优先级再降 0.92%；M=32 时 K1 等优先级降 5.92%，高优先级反而比 K1 等优先级慢 1.69%。此后默认配置定为 K1、等优先级。
- 记录：`results/decoder_review_server/confirm-n5.awQn1KtD/`；离线审计 `results/decoder_review_a40/confirmation.xqj1fn46/`

### H13 表 3 全 64 case 解码矩阵：bulk 与 packed

- 时间与机器：2026-11-01，服务器 A40 GPU 0，助手经 SSH 执行（用户授权）
- 模型与数据：完整 Mixtral checkpoint。32 层 × 逻辑 EP2 共 64 个 case，每个逻辑 rank 持 4 个连续专家，按 H06 的放置去掉 1 个 CPU 投影，每 case 解码 7 个投影；全部 448 个投影共 78,920,024,064 字节原始数据。
- 内容与方法：先在 CPU 上把 448 个投影编码成 FMBF 并回解核对。每个 case 在计时外准备 native 表并上传，然后在 gate_up、down 两条 stream 上解码 7 个投影，窗口定义同 H06。对照同一 K1 构建中的 bulk 与 packed 路径。正确性阶段由两个独立进程各跑全部 64 case，检查初始和预热后的 GPU 输出 SHA256 与原始 BF16 一致；性能阶段与正确性阶段分开。
- 超参：chunk 256，CTA 128，所有 stream 优先级 0；每配置 5 个新独立进程，每进程 64 case × (warmup 5 + 20 窗)，配置顺序 BP、PB、BP、PB、BP
- 种子：
- 环境：`fluxmoe-steve`
- commit：
- 交付包 SHA256：`fluxmoe-next-stage.tar.gz`，`8894e94df1dccfa4a69c25f619ca4cdfb5ac701c90761094b435c499a08e211a`（服务器解包为 `projects/fluxmoe-next-stage.4KP0Cf8G`）
- 结果：两条路径 64/64 逐位正确，12,800 个正式窗口全部保留。每 case 均值 bulk 13.78–15.87 ms，packed 8.19–9.49 ms；平均吞吐 bulk 83.30 GB/s，packed 140.84 GB/s（论文 401.9 GB/s）。packed 每个 case 耗时降 38.34%–41.60%，64 case 的几何平均加速 1.691×。回收的结果包 SHA256 为 `944e85b0e5b9b79580e0d4f845fba5725e6f957df469aebc45e8cb5ea42ef3f3`。
- 记录：`results/authorized_server_20261031.pUSyREHp/execution.0P1fjJVB/heartbeat.0dv0te6l/BULK64_REPORT.md` 与同目录 `bulk-analysis-rendered/`

### H14 TP1/PP4/EP1 真实 Mixtral 引擎正确性（R1–R9）

- 时间与机器：2026-10-31 至 11-01，服务器 4×A40，助手经 SSH 执行（用户授权）
- 模型与数据：完整 Mixtral checkpoint；三请求短负载跑两轮，再去掉全部数值 hook 重放一轮
- 内容与方法：第一个能加载完整 Mixtral 的多卡候选。PP4 每卡 8 层；CPU 分阶段加载、逐模块在 GPU 上后处理，CPU 专家直接绑定 VMM，避开原单卡入口先把整模型放上 GPU 的做法。同样四张卡上先后运行 resident（全驻留）与 paged 两个引擎，比较完整 logits、生成与 prompt logprob、全部 32 层的 KV 写入与历史值，attention 对独立 CPU 参考。每次修正都打新包、用新目录运行。
- 超参：BF16、eager、TRITON_ATTN、MoE backend triton、每 rank KV 17 MiB、K1 packed CTA 128；作业内设 `NCCL_CUMEM_ENABLE=0`（默认设置下四 rank all_reduce 探针失败）；R7 起加 `CUDA_MODULE_LOADING=EAGER`
- 种子：vLLM seed 27415
- 环境：`fluxmoe-steve`
- commit：
- 交付包 SHA256：
  - R1 `kv-extension-source.tar.gz`：`d63161b37a307099a70a867a748a3b90a4e4e543ee70ef2fc325b870c0486dc9`
  - R2：`ac19a6615f586afad72113e63050b16edce427bda14aef9f96099c440b937d3b`
  - R3：`a64a22b7cd5beb1477be7272e2a91a3bd4006265b6500843dd3288d839fe1974`
  - R4：`4c0f832baa4f82c423c4c2a8980dee6579767f6e3652194514de9cefb5067407`
  - R5：`05d7dcfb4d9a4a9380c3819d64e88ce9aeaf83a5e154bbb61138d90364cff9b3`
  - R6：`588272626b14d505736c8199ac64a2b0a4a83935eca65dc7791d6ffe9e239c90`
  - R7：`a587baae91af03bf28280a5076aa3403e8babb813929512e1c69cd8150002c4a`
  - R8：`10e4c8d967e954da5b79e81c2edcc762cc5d3099351c2162fa8e6b50884dd0b8`
  - R9：`effcb90481d3f7fa1f6ddd1605351893194409bea848b9785d9c351802db91be`
- 结果：
  - R1、R2 的三次失败依次是 NCCL 初始化失败、KV 预算没算 vLLM 保留的 null block、跨进程 MsgPack 拒绝 Python 函数对象。
  - R3 resident 完成三轮请求，32 层 KV 写入（22,336 次）和历史 slot（152,320 次）逐位通过，但第 13–31 层 attention 与 FP32 CPU 参考超差。之后从 vLLM 0.29 源码确认 Triton attention 在 P×V 之前把未归一化概率转成 BF16，参考改为相同语义。R3 paged 在初始化预热卡住超过 300 秒，被停止。R4、R5 在上 GPU 前取消。
  - R6 resident 初始化时 rank 2 停在 Triton `load_binary`，其余 rank 的 NCCL RECV 600 秒超时；R7 加 EAGER 后仍失败。
  - R8 在初始化时预热 KV 写入内核并做一次 Gloo barrier，resident 与 paged 都完成。32 层 KV 检查通过；首轮两侧 349 个 logprob 误差 0，各侧首轮与去 hook 重放误差 0，greedy token 一致。但按同请求、同位置对齐后，第二轮 paged 与 resident 有 99/349 行完整 logits 超出 1e-5（最大 2.125）；resident 两轮之间逐位一致，paged 两轮之间同样是这 99 行不同。从第二轮开始两侧的 prefill 打包不同，例如 paged 第二轮局部步骤 1 的 query 长度为 [22, 106]，resident 为 [22]。这 99 行的 top-1 都没有变，生成 token 不变。R8 证据包 SHA256 为 `14ecb46d77895fc87229220d2101345957e5865b9a32902b0aef034e8c7864c7`。
  - R9（统一入队后再恢复调度）在上 GPU 前被用户叫停。
- 记录：`results/authorized_server_20261031.pUSyREHp/execution.0P1fjJVB/`（`CURRENT.md`、`heartbeat.0dv0te6l/REPORT.md`、`correctness-followup.plv47mhh/REPORT.md`）；R8 logits 影响的离线分析 `results/logits-output-impact.s4kefpb5/`

### H15 TP2/PP2/EP2 U16 全驻留控制的正确性

- 时间与机器：2026-11-01 至 11-02，服务器 4×A40，用户手动执行
- 模型与数据：完整 Mixtral checkpoint、cache512；三请求短负载，两轮
- 内容与方法：在四卡 TP2/PP2/EP2 上比较 vLLM 原生加载的 resident 引擎与新的混合驻留引擎（paper 分支）。U16 让每 rank 的 16 个本地层全部未压缩常驻，作为混合引擎在不分页时与 resident 的数值控制。准备阶段先用 manual-paper 包在服务器编译混合 VMM 与动态 K1 库；原生 smoke 因构建回执缺少 cudart 字段失败，用 receiptfix 脚本补齐后完成 smoke，并复用 H13 的 448 个投影、新编码 64 个，得到 cache512。U16 首次运行在引擎初始化停住 2,487 秒；300 秒通信诊断显示四个 rank 都停在 PP 初始化预热后的同步，PP 通信走了跨 SYS 的 P2P/IPC；只对子作业设 `NCCL_P2P_LEVEL=NVL` 后，通信检查 29.5 秒完成，跨 SYS 改走 SHM。下一次运行在首次入队后失败，原因是前端把 enqueue 返回的内部请求 ID 当成外部 ID，修正后重跑。这一轮中旧的 CPU attention 参考在第 17 层失败（global rank 2、请求 1、位置 24、head 5、dim 66），本机分析认为是某个中间 attention 权重落在 BF16 舍入分界附近。于是在单张 A40 上用 84 份已捕获的原始 Q/K/V 回放原 kernel，又写了只读原始 Q/K/V、按 BF16 语义计算的独立 GPU attention 参考，先在 84 个真实样本、16 个已知闭式答案的控制和 2 个反向控制上验证，再接入整引擎重跑 U16。
- 超参：每 rank 总预算 42,929,750,016 字节，诊断 KV 17,825,792 字节；max_num_seqs 1，max_num_batched_tokens 128，context 512；BF16、eager、TRITON_ATTN；K1 packed CTA 128，stream 优先级 0
- 种子：vLLM seed 27415
- 环境：`fluxmoe-steve`；四卡作业内 `NCCL_P2P_LEVEL=NVL`
- commit：
- 交付包 SHA256：
  - 准备：`fluxmoe-paper-mixed-prepared.tar.gz`，`65a10d4edd9b1bb3cd329c7d26aff3ddab255a369d6b6b360aa6d2cde86ba946`；补丁脚本 `receiptfix_jnknenar.py`，`26a7220fbe741d497c0145b3c7a07ee987efbe94bd9277a9a15ffedf5804f2fd`
  - 通信诊断、请求 ID 修正、第 17 层回放和 GPU 参考验证均以散文件交付，清单分别在 `results/comm-init-diag.nc2lozc8/`、`results/comm-nvl-scope.jl4fkkwt/`、`results/u16-idfix.7935xbyt/`、`results/u16-attn-replay.wk825rwk/delivery/`、`results/u16-oracle-gpu.dlrefuty/delivery/` 的 `delivery.sha256`
  - 通过的 U16 运行：`results/u16-oracle-engine.igs3ewdu/delivery.tar.gz`，`16982b0d66e97cf15f3576ebac70c968b90016e71f5340b3247a6a3d528a3ef2`
- 结果：U16（WORK `u16-oracle-engine.5rpu64rj`）通过。两侧共 5,376 次 attention 与新 GPU 参考逐位一致；两轮 698 个语义行完整 logits 最大差 0；99 个指定位置 × 32 层 × 2 个 TP 分片的层激活通过；每侧 44,672 次 KV 写入、304,640 次历史 slot 和 2,688 次历史 attention 核对无失败。旧 CPU 参考在第 17 层的失败保留在记录里。H16、H17 都以这次运行的 resident 结果为比较基准。
- 记录：`results/u16-engine-review.49urub04/`（含审计入口）、`results/u16-attn-arithmetic.wyF5bHPS/`、`results/u16-oracle-review.2hcxjq3j/`、`results/paper-mixed.s27gt4uc/`

### H16 TP2/PP2/EP2 U8 与 U0 固定策略的正确性

- 时间与机器：2026-11-02，服务器 4×A40，用户手动执行
- 模型与数据：同 H15
- 内容与方法：只运行混合引擎一侧，与 H15 的 resident 结果比较，门槛同 H15。U8 每 rank 8 层常驻、8 层压缩分页；U0 每 rank 16 层全部分页（每 rank 128 个压缩源），并保留原有的自然驻留控制器。
- 超参：同 H15
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256：U8 `u8-oracle-engine.qdjg_974.tar.gz`，`d2fd91126e52512debcd8b0063f8a7215d22a7c146cfd6aca4cc3472f842f694`；U0 `u0-oracle-engine.a2fi871l.tar.gz`，`9033995a8915fcea3ee4dc4ac54a90c2cd07e6b97c023540e65c4e80a800bedc`
- 结果：两者都通过（WORK 分别为 `u8-oracle-engine.lda7lu4z`、`u0-oracle-engine.ilg945rc`）。U0 的两个分页槽都实际用到；自然控制器在每个 rank 上发生了一次 down 投影的 CPU 换出与恢复，但恢复发生在完整数值采集结束之后。
- 记录：`results/u8-engine-review.2rsv3wy1/`、`results/u0-engine-review.zsjpc_rs/`

### H17 U0 受控换出/恢复（cycle、cycle2、两层栈）

- 时间与机器：2026-11-02 至 11-04，服务器 4×A40，用户手动执行
- 模型与数据：同 H15
- 内容与方法：在 U0 上通过受控 RPC 在指定轮次之前把投影换到 CPU（offload）或恢复成压缩源（restore），让 CPU 后备状态与恢复后的状态都落在完整数值采集的轮次内，与 H15 的 resident 结果比较。依次为：cycle，每 rank 一个 down 投影，第 0 轮前 offload、第 1 轮前 restore；cycle2，两次 down 的 offload/restore，共四轮；stack2，O/O/R/R 两层 down 栈，深度 2 的后进先出恢复，四轮的 CPU 投影数为 1/2/1/0，覆盖两个奇偶分页槽；gate_up stack2，同样的两层栈改用 gate_up 投影。
- 超参：同 H15
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256 与各次运行：
  - cycle `2c0f1cffbf0edd954808e192298422289d5fc330d32cdd1cec7fd6c0a4cae9da`：通过（WORK `u0-cycle-engine.co4opmg3`）
  - cycle2 `6b1235cad3919fe77c5a9685317a8d08a9496cf459edd147a5018063a5686b9b`：通过（WORK `u0-cycle2-engine.au5xgype`）；每 rank 159 次 iteration、20,300 次解码、52 次 H2D，四轮 logits 最大误差 0
  - stack2 `81514051b9ff8cba6812185b6eb8b8a1b0997be3089b7e13d6cfec1d860efe02`：失败，rank 1 的 worker 在引擎预热阶段退出，受控转换没有执行
  - stack2-diag `e14f7d551e21b1ed97724ffa664e8d4ba248cb010a20f227f1765d8ad07376a9`：失败，EngineCore 收到 SIGSEGV（当时开着周期性 Python 栈转储）
  - stack2-nodump `e928c60fa99e201256210810a7621e334fd237f7cad8a61748da4d29f7e1f53d`：只关掉周期栈转储，四轮数值与两层 LIFO 机制通过，但关闭时 EngineCore 被 SIGKILL，四个 worker 的退出记录缺失
  - stack2-shutdown `ec9aa0ca4cb02c8ef3fdc2ee63086e6fe72261a688a44ee019b0125c0ffd8d74`：第一次运行被资源门禁拒绝（有组外进程占用 GPU），未进入模型初始化；第二次以 `u0-stack2-shutdown-next.LnzbD9ry` 目录重新交付（散文件，清单 `SHA256SUMS`）后整轮通过，EngineCore 退出码 0，四个 worker 在父进程 SIGTERM 后以 −15 退出，关闭在 20 秒上限内
  - gate_up stack2 `b4fec6f9471b23583026d65ecc87c31dd293092305b7d63d7770f939ac154c0a`：CPU 预检失败，原因是包里固定的是笔记本 Python 3.14 的 `ast.dump` 哈希，与服务器 Python 3.12 的表示不同
  - gate_up sourcefix `1069335ba970d22840d3b1505099330eaaf5671931024cf02b504d4b84ac3322`：运行中资源门禁失败
  - gate_up guardcheck `845bf4cd5d1e0bd641d004e3d468c9ef71cd789246bb017314c15e3e4c92a79d`：通过（WORK `u0-gate-up-guardcheck.vn6w8ruq`）
- 结果：受控单次、两次 down 循环，两层 down 栈和两层 gate_up 栈都通过数值门槛。以 gate_up 两层栈为例：四轮 1,396 行完整 logits 最大误差 0，277,200 行层激活通过，5,376 次 attention 通过，89,344 次 KV 写入与 609,280 项历史值逐位一致；四个 rank 的 CPU gate_up 栈深度依次为 1→2→1→0，卸载的（全局层:专家）在 rank 0/1 上先后为 15:3、14:3，在 rank 2/3 上为 31:3、30:3，恢复顺序与卸载相反；每 rank 20,248 次解码、104 次 H2D。
- 记录：`results/u0-cycle-review-fix.y1nrqu9r/`、`results/u0-cycle2-engine-review.h0b8f09n/`、`results/u0-stack2-failure-review.s3d02x3j/`、`results/u0-stack2-diag-failure-review.vmk0u8n9/`、`results/u0-stack2-nodump-review.u9x5nhdf/`、`results/u0-stack2-shutdown-failure-review.pubgp3b4/`、`results/u0-stack2-shutdown-review.Mibg8zUv/`、`results/u0-gate-up-stack2-preflight-failure-review.lvACjpwp/`、`results/u0-gate-up-sourcefix-resource-failure-review.mjCd9UWe/`、`results/u0-gate-up-guardcheck-review.GZeuQbkF/`

### H18 R0 与 U0 的固定 batch 计时（并发 1 与 3）

- 时间与机器：2026-11-04，服务器 4×A40，用户手动执行
- 模型与数据：同 H15；每批为三请求短负载
- 内容与方法：先跑一次无计时资格（3 个预热批 + 2 个校验批，输出与已审计 resident 一致，不产生性能样本），验证测量入口。然后在同协议下分别计时 R0（全驻留）和自然 U0（全部分页，自然 planner 开、Eq7 关）。每个计时窗口从四 rank 设备完成同步之后开始，到生成返回并再次完成四 rank 同步结束；预热批不计入。先做并发 1（max_num_seqs 1），再做并发 3。
- 超参：每次 5 个预热批 + 20 个测量批，每批 3 请求 × 8 token（测量部分共 60 请求、480 token）；其余同 H15
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256 与各次运行：
  - 无计时资格 `b3c29e7317620ecd1b2d1cc52a3135fca26446182cfabedba8a2bd9bb5e07ad6`：通过
  - R0（并发 1）`b92e3b23294705c6079843267d52a37cce60491cea327e159f9ce48afbff7714`：启动失败，resident 启动器的 native 库选择与 scheduler 开关耦合；修正版 `982cd28581b581e1eb9d24e7637fdad25dfdc3f4ea1e7b446970bf9558cb9eaf` 通过
  - U0（并发 1）`75e8144cf6eff3a71c9aa0f17a1017ee7577abdeb740d4251cf10370aac01607`：初始化成功后、预热前被新增的加载身份校验拦下；修正版 `6afdfd400d23202e3468d51ce20a41454fbb52a002bd8948a35e5048e46e95b2` 完成，服务器上的 CPU 审计入口失败，本机原始审计通过
  - 并发 3 资格 `2092cae9054084ba2f7600c7e0c2ec9d76308a629b2722de6031402f7b719ba7`：reference、自然 U0 正确性都完成，最终审计因输出文件已存在而失败，之后本机补审通过
  - 并发 3 计时 `1ce3abcf8404c2b99170cef0de5592995bba06c4984405f99f7dd87c64e1d887`：CPU 入口导入失败（0.199 秒）；`a1e77dc452a18a9bd1733c462a4ae3f8734b5206ffa845b656f66f48f6d58c14`：R0 计时完成，但参考审计时一个进程经 libzmq 断言收到 signal 6；`c997b5609e5636dcac34ec3feb6899a7c7106d24f7d796ef2d1f318256eef7d4`（只改 ZeroMQ 关闭路径中 `SpinCondition` 的取消操作）通过
- 结果：并发 1 时 R0 窗口 23.898 s（20.09 token/s），U0 174.099 s（2.76 token/s），U0 耗时是 R0 的 7.29 倍；全程实际 decode batch 为 1，每 rank 每次 forward 要重新物化约 22.55 GB 专家权重。并发 3 时 R0 12.608 s（38.07 token/s），U0 67.680 s（7.09 token/s），比值降到 5.37。U0 全程后端版本为 0，没有 H2D、没有 CPU↔GPU 迁移，开销来自 GPU 压缩源的反复解码物化。离线分析显示从并发 1 到并发 3，U0 的物化次数减少 61.5%，窗口耗时减少 61.1%，每次 forward 的平均耗时只上升 1.1%。
- 记录：`results/tp2pp2ep2-untimed-pilot-review.qTicttSH/`、`results/tp2pp2ep2-resident-r0-nativefix-review.bc7m_z2d/`、`results/tp2pp2ep2-natural-u0-audit-import-review.3z00kzd3/`、`results/tp2pp2ep2-batch3-short-zmqfix-review.z9fmo9z7/`、离线分析 `results/u0-r0-cause-analysis.bu4wlh57/`、`results/bcfg1-bcfg3-offline-analysis.dlfuej5m/`

### H19 单引擎 ABBA 机制诊断（五项单因素）

- 时间与机器：2026-11-04 至 11-07，服务器 4×A40，用户手动执行
- 模型与数据：同 H15，U0，并发 3，每批为三请求短负载
- 内容与方法：每项在一个新引擎内按 A、B、B、A 四段运行，每段 1 个预热批和 1 个诊断批，前面先跑 1 个 B 路径的数值资格批（门槛同 H15）。窗口从四 rank 设备完成同步后开始，到生成返回并再次同步后结束；每臂比较两个诊断窗口的均值。运行时开着 Nsight Systems。五项依次叠加：前一项的较优或中性设置在后一项中固定。
  1. 预取：A 为两层预取开，B 为按需加载。
  2. retirement：两臂预取都开；A 为原 `VersionedBackends._collect`，B 在退休队列为空时直接返回。动机来自对上一项 trace 的离线分析：前向边界每 rank 每段有 26–31 ms 主机开销，其中空退休队列的读者扫描可以短路。
  3. native_call 观测：两臂 retirement 都用 B；A 记录 `native_call` 内部 JSON/NVTX/计时，B 关闭。
  4. 物化 stream 拓扑：A 为 gate_up、down 各用一条物化 stream，B 把 down 映射到 gate_up 的 stream。
  5. 投影提交顺序：A 为 gate_up → down，B 为 down → gate_up。
- 超参：每项 9 批（1 资格 + 4 预热 + 4 诊断），共 27 请求、216 token（native_call 一项无资格批，8 批）；其余同 H15
- 种子：vLLM seed 27415
- 环境：同 H15；nsys 2025.6.3
- commit：
- 交付包 SHA256：
  - 预取：`a37abbe8c1b33686bb3b746aef4f70dee76792dd6bfb7e920817a4627b01b58c` 启动失败；`6254fc97c8eeace5f6614ada218fcdc5bd28270095f00528ad566700de1af9bb`（缩短 IPC 路径）完成（WORK `tp2pp2ep2-prefetch-ipcfix.8mq97zp8`）；`6894f8b5068dd1a590cee0896595611e15d45b9e577f2181dfbd55575bb752eb` 只用于重新导出证据
  - retirement：`tp2pp2ep2-retirement-fastpath` `73279dc5125f7a03d47f0ae7e581fc9354ef354ee536d34abfaae6d8d772e272` 被资源准入拒绝；`admission` `2a8b927ca64f8ac3efff2c5acdc557481b86a9c2b14f81fff5c280e9aea6a2d1` 启动了引擎，但在资格批之前的辅助进程退出检查中，因 4 个 `which nvcc` 子进程（vLLM deep_gemm 查找 CUDA_HOME 时启动）退出码为 1 而停止；`cudahome` 两包 `3a3614253dd8ae1625ac5f6fe50fa486dad203350e740a255fb1172e91a278c9`、`1e92b98624a15776d5907890be845b9309bc5f868e7f9c38e1e960727da9ab11`，`trackerfix` `0f4c967e93c3b9dea8c59c664c8b724ec497f64130b01210991ac98776a06c2a`，`bootfix` `bdf2b228ab5158c5f90ed3e0b352c7f26213976c9e1da7e57e02eaffdbd0d8ed` 都停在启动前的前序退出核验、boot 身份或 CPU 预检；`astfix` `813217197971cca7f274e33b42d7988cc501ad33e3210921ffef4d3dbf07b4a0` 完成（WORK `tp2pp2ep2-retirement-astfix.luwwnxib`）
  - native_call：`98c7aa7aee50e833c6d725ecd5cb752ab645dd584b10b856dbe59fd916ce3c43`（WORK `tp2pp2ep2-native-observer.y_68ruhz`）
  - stream 拓扑：`6781685520d1486451ae139b2c31a2e5f2fb51c6abf4e9f64a3d900af129b106`（WORK `tp2pp2ep2-stream-topology.5wmjxm4q`）
  - 提交顺序：`d717b27dd4bfb0509e829212201c07f484a9670639320ef68a83fc769c50b430`（WORK `tp2pp2ep2-projection-order.so1g5pl3`）
- 结果（每臂两窗均值）：
  1. 预取：A 3.3962 s，B 3.4036 s，预取开快 0.22%。
  2. retirement：B 比 A 少 15.77 ms（−0.46%）。
  3. native_call：A 3.37550 s，B 3.37599 s，关闭记录没有缩短完整窗口。
  4. stream 拓扑：B 比 A 多 309.92 ms（+9.18%），保留两条物化 stream。
  5. 提交顺序：B 比 A 少 5.79 ms（−0.17%），未达到预设的 1% 筛选线。

  带资格批的四次运行中，B 路径数值资格都通过。U0 全程后端版本为 0、H2D 为 0，没有发生迁移。Nsight 采集带有一批保留的告警（含 worker CUPTI 缓冲区可能缺失事件），全局 trace 完整性没有闭合。
- 记录：`results/tp2pp2ep2-prefetch-review.5l0_h4_3/offline-review.8o6svx5z/`、`results/tp2pp2ep2-host-launch-analysis.tw5sd7f0/`、`results/retirement-complete-review.z1ixw20f/`、`results/native-observer-complete-review.f6iz4z4g/`、`results/stream-topology-complete-review.s0uet35q/`、`results/projection-order-complete-review._5asbqzm/`

### H20 静态 CPU 专家放置 A（FluxMoE-H）与 B（FluxMoE）

- 时间与机器：2026-11-07，服务器 4×A40，用户手动执行
- 模型与数据：同 H15，每批为三请求短负载
- 内容与方法：唯一变化是静态 CPU 专家放置（见共同信息）。两臂 CPU 专家都是 10.5 GiB，各 rank 分布 A 为 [0, 0, 5.25, 5.25] GiB，B 为 [3.5, 1.75, 3.5, 1.75] GiB；每 rank CPU 上限相同，为 5.25 GiB。其余固定：并发 3、cache512、两层预取、retirement B、native_call 记录关闭、gate_up → down 顺序、四条优先级 0 的 stream；运行中暂停驻留调整，不发生迁移。每臂先过新的数值资格（门槛同 H15，GPU 参考在资格请求和四 rank 同步之后运行）。共四步：带 profiler 的 A、B 各一个引擎；无 profiler 的 A 单引擎（未完成）；A 的正常生命周期验证；最后无 profiler 的四引擎 A1 → B1 → B2 → A2，每个引擎 5 批（1 批 token 重放 + 2 批预热 + 2 批计测），每臂两个独立引擎。
- 超参：同 H15，并发 3
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256：
  - 带 profiler 的 A/B：`76ad18bf8d14b423ee859a65e1f7f8570f15111f044a6d467f37f23c21c52c5a`（WORK `tp2pp2ep2-static-placement.bds082a_`）
  - 无 profiler 单引擎 A1：`fd04b54c3f927995f28eca8aa258089676cdaa83a7f219ccfb3a5dfa1c66a6e4`，在测量前失败，EngineCore 关闭超时后被 SIGKILL
  - A1 生命周期：`165e882de1b0100cd43d2fe159936e2788cc0044377c3ae3377396ba93210cdb`，通过
  - 四引擎 ABBA：`e731fd7de27a810b3f736bef4213a7cdf27743ec0d38e059d34642eff81b9ab4`
- 结果：两臂资格都通过（349 行 logits 误差 0，69,300 行层激活，1,344 对 GPU attention 参考误差 0，KV 22,336 / 1,344 / 152,320 次逐位）。带 profiler 时每窗 A 7.037 s、B 3.703 s（−47.4%），trace 显示 B 的 decoder 与 H2D 重叠增加、后一 PP stage 的物化区间缩短。无 profiler ABBA 中各引擎均值 A1 5.695 s、B1 3.502 s、B2 3.383 s、A2 6.183 s，四引擎汇总 A 5.939 s、B 3.443 s，B 耗时低 42.03%，两个顺序相反的区块方向一致。这是固定小 batch 下的开销对比，没有涉及容量。
- 记录：`results/static-placement-complete-review.d6f291qv/`、`results/static-unprofiled-failure-review.rb279bym/`、`results/static-lifecycle-complete-review.uk00xu6m/`、`results/static-abba-complete-review.irqmc4_x/`（原始证据在对应 `*-prep.*/received.*/raw`）

### H21 TP2/PP1/EP2 两卡短负载的严格数值资格

- 时间与机器：2026-11-08 至 11-11，服务器 2×A40（前期 GPU 0/1，`ycs08yu8` 起 GPU 2/3），用户手动执行，后期由助手经 SSH 执行
- 模型与数据：完整 Mixtral checkpoint、cache512；三请求短负载，一个真实 batch；参考为 H18 并发 3 资格运行中 PP2 resident 的已审计数组（12,665 个索引文件；PP1 的专家与 dense 权重哈希等于对应 PP2 层的并集）
- 内容与方法：把静态放置迁到两卡 TP2/PP1/EP2（论文主实验的部署形态），单个静态 B 引擎（后补 A），门槛同 H15。比较键为（轮次、请求序号、输入位置），PP2 取 rank 2/3 的 logits，PP1 取 rank 0/1。第一次完整数值运行有 190/698 个位置的 logits 超差，首个超差边界在全局第 0 层 attention 输出。为定位原因，在第 0 层采集 RoPE 前后的 Q/K/V 与 InputBatch，做现场交接、PP1 自回放和按 PP2 记录布局回放三道逐位门槛。结论是两者在 step 1 的批布局不同（PP1 处理两个短请求的首次 decode 和长请求的 [90, 216)，resident 只处理长请求的 [90, 218)），差异来自不同的批内行上下文。随后的完整数值运行通过 vLLM 已有的 eligibility 条件把短请求顺延一步，使布局与 resident 完全一致。
- 超参：BF16、eager、TRITON_ATTN、K1 packed CTA 128；其余沿用 H15 的预算与容差
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256 与各次运行：
  - `tp2pp1-cache-qualification-prep.j8t0lfza` `5efc2a0c7a960271caba3ed4285c80630f1c45d1632245d474a0d389b0cd2dd7`：停在历史前序门禁的 source_pins 比较，未建 WORK
  - `tp2pp1-lineagefix-prep.ct0uhzlc` `759478be7decf16dc4830d227f8e28489bcbfe1615e691e7b78e9a32128970d0`：policy 顶层导入失败，未建 WORK
  - `tp2pp1-importfix-prep.hbnyl1xp` `db8628349885f4baf40e68f30ef3fa441460bcb94ef6083cca4295592882318c`：两 rank × 32 层初始化完成后前端诊断日志容量耗尽，未进入数值资格
  - `tp2pp1-capturefix-prep.qj7hdnfx` `d66e5ae9732b02e7ce8850af1647cc309225522dd6a9d86ad7f7c2328ef09a27`：完成，数值失败，698 个位置中 190 个超差、最大绝对差 5.25，698 个 argmax 全部相同
  - `tp2pp1-qkv-context-prep.qLshN4ji` `64d6926f942eb0a00d3f85bcf652a9c265fb74bb2150bebf8b98a0f1f29e5dc1`：采集 hook 的 Q/K 视图检查失败
  - `tp2pp1-qkv-handoff-prep.JhXQaLeJ` `e4c6b85a0db3e0a9c5c3908df417053208d605d77b5b2573878c2eb0957dd3c4`：各层共用同一个 RoPE 对象，非第 0 层的调用触发了 `duplicate layer-0 boundary`
  - `tp2pp1-qkv-owner-prep.546soock` `3c8f580ef9fe4c9d17674a195341752d0ef8934453bb0f68eb2ee67cd4d9d683`：准入时 GPU 0/1 被占，未解包
  - `tp2pp1-qkv-owner-prep.ycs08yu8` `6f1d8a4fdcc78b82606c5edf9339b0d08f6f511fe4134b88678843c5cc888c42`：通过（WORK `tp2pp1ep2-qkv-owner.3behj7nr`），现场交接、PP1 自回放、PP2 布局回放逐位一致，两 rank 各 12 个历史见证复现
  - `tp2pp1-full-numeric-prep.oq98hnk8` `0818fcb55d62d57e1aec3248a69b80cca59482e2dcc64b36c70b3b6f9a76d989`：B 臂通过（WORK `tp2pp1ep2-full-numeric.hqqkvsu8`）；此前一次准入因 GPU 2 被占而未上传
  - `tp2pp1-short-a1-prep.IkcIlWaU` `abc2c3c9d366f78da4b210916a793d5316ba7e8bba3da89584821c5219f8ade7`：A 臂通过（WORK `tp2pp1ep2-full-numeric.l5yjiehl`）
- 结果：布局对齐后，B 臂 698 行完整 logits 最大误差 0，两轮各 69,300 行层激活最大误差 0，44,672 次 KV 写入、304,640 项历史值、2,688 次独立 attention 全部通过；A 臂同一协议通过。两臂短资格是 H22 长负载的前提。
- 记录：`results/pp1-admission-complete-review.a12mvdkm/`、`results/pp1-import-admission-review.76aapjng/`、`results/pp1-capture-complete-review.2bm1vk5w/`、`results/pp1-numeric-failure-review.04bzzeyn/`、`results/pp1-qkv-context-failure-review.Fu6oL0mf/`、`results/pp1-qkv-handoff-failure-review.5mP5fE3w/`、`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/`（`HANDOFF.md`、`checks/b1-gpu23-operation.9PmV7BuA/`、`checks/full-model-b1-operation.zHxKNCeP/`、`checks/a1-operation.vTI8DDjZ/`）

### H22 ShareGPT 32×4096 长负载的 H/B 两臂资格（含 host-KV）

- 时间与机器：2026-11-11，服务器 2×A40（GPU 0/1，NV4），助手经 SSH 执行
- 模型与数据：完整 Mixtral checkpoint、cache512；ShareGPT 长负载 32 条请求，每条输出 4,096 token，共 131,072 个输出 token
- 内容与方法：论文图 5(a)、图 6(b)、表 4 在 Mixtral 上共用的首个坐标点 \(B_{cfg}=32\)、输出 4096。H 臂用静态放置 A，B 臂用放置 B，两臂每 rank 都是 32 个 CPU 投影、224 个压缩投影，CPU 专家 H 为 5.25/5.25 GiB，B 为 7/3.5 GiB。KV 在 GPU 和 host 两级：vLLM 的 `OffloadingConnector`（native 后端）把 KV 页换出到 pinned host 内存，之后回填并被 attention 读取。验收包括：全部请求完成、两 rank 设备完成同步、原父进程退出；17 个由解码生成的 KV 页在两 rank 全部 32 层完成 GPU→host、释放旧 GPU 块、host→GPU、实际 attention 读取，并逐位比较其位型；每最终 TP rank 保存 209 个完整 logits 行及对应的全层样本，供 H24 的独立参考比较。运行时开着诊断采集。
- 超参：max_model_len 5232，max_num_batched_tokens 128，max_num_seqs 32，chunked prefill 开，prefix cache 关，eager，BF16，TRITON_ATTN，MoE triton，async scheduling 关；temperature 0、`ignore_eos=True`、min_tokens = max_tokens = 4096；GPU KV 4 GiB/rank（LBHNC 布局，16-token 页），host-KV 每 rank 12 GiB pinned、共 24 GiB；单臂时限 7,200 s，累计 RSS 上限 160 GiB
- 种子：vLLM seed 27415；请求抽样种子字符串见共同信息
- 环境：同 H15
- commit：
- 交付包 SHA256：H 首次 `32c4b09ac2b2dec7878adab97e8dabee02bc8f0cafba84e9811072e3973d2536`；B `5083258a4c679faf26d1d1a6374d2b094b05557e81262d1e01c44bd1bd150133`；H 重跑 `8dbfb389d1168d63a0b9c4b08b4f5d683b08599f4d09b3e0775a21219da89fa3`（均为各目录下的 `SOURCE.tar.gz`）
- 结果：H 首次运行 rank 1 收到 SIGSEGV（退出码 −11，rank 0 为 −9），完成请求数 0。B 通过：32 个请求、131,072 个 token 完成，17 个恢复读取见证逐位一致，tracker 峰值 RSS 约 154.4 GB。H 重跑只在模型加载结束时取消周期性栈转储，通过，同样 17 个见证逐位一致。两臂 131,072 个 greedy 输出位置全部相同。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/tp2pp1-long-hb-gpu01-prep.iYdNMCzc/`、`.../tp2pp1-long-hb-gpu01-h-prep.6AUlL7gG/`；首点配置 `.../pp1-long-p32-l4096.kTmCeXpc/POINT.json`

### H23 四卡全驻留 host-KV 长资格（未完成）

- 时间与机器：2026-11-11，服务器 4×A40，助手经 SSH 执行
- 模型与数据：完整 Mixtral checkpoint；ShareGPT 长负载 32×4096
- 内容与方法：在四卡 TP2/PP2/EP2/DP1 的 vLLM 全驻留 BF16 引擎上单独验证 host-KV 换出恢复：先跑一个带 native `OffloadingConnector` 的引擎完成全部请求并取证，再用独立新引擎按同一布局回放作为参考。方案见 `docs/HOST_KV_LONG_QUALIFICATION.md`。
- 超参：GPU KV 每 rank 4,096 个 16-token 块（约 2 GiB），CPU KV 池聚合 18 GiB；BF16、eager、TRITON_ATTN；单次两引擎合计时限 7,200 s
- 种子：
- 环境：同 H15
- commit：
- 交付包 SHA256 与各次运行：`DTzwpKRk` `26ae2d1ad7a5855b5a2063260d8fe54b2a0bc30e7d33c3050bbf83e4a6f91bab`：模型预热时 FlashInfer 采样需要的 `ninja` 不在 PATH（启动脚本用了绝对路径 Python，没把 conda 环境的 `bin` 加入 PATH），提交请求数 0；`1akNj9Jy` `61e5d4146f2f8e597341709c55b47d5ac1675724c33b1330e5e913d123d00326`：初始化 rank 2 时 GPU 2 被其他用户占用，可用显存不足；`4p5EJHzP` `1efa5cc3a84956ee7f90fbbccc8871a30e8bff5e2d91d038515a3889491a1b13`：启动前复查时 GPU 2 被占，未启动
- 结果：没有完成任何一侧的请求。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/checks/host-kv-four-gpu-qualification.*/`

### H24 四卡常驻 BF16 独立长参考与 H/B 对照

- 时间与机器：2026-11-11 至 11-13，服务器 4×A40，助手经 SSH 执行
- 模型与数据：完整 Mixtral checkpoint（vLLM 原生 safetensors 加载）；H22 的 H/B 输出历史
- 内容与方法：在四卡 TP2/PP2/EP2/DP1 上运行 vLLM 默认 BF16 全驻留引擎，KV 全部常驻 GPU。参考按 H22 记录的实际 InputBatch 逐步回放 6,207 个 step，每步以方法实际生成的 token 作为输入，独立给出 greedy 预测、209 个采样位置的完整 logits、32 层采样张量，以及 17 个恢复锚点上的常驻 KV 页，与 H、B 两臂逐项比较。第一次参考的 greedy 最早分歧在 step 60，离线分析发现参考侧没有按 `min_tokens=4096` 屏蔽 EOS（该位置掩码前的 argmax 正是 EOS）。按目标 vLLM 原生的 EOS 归一化（掩码集合 {2}、`ignore_eos=True`、`stop_token_ids=[]`、min_tokens = max_tokens = 4096，恢复后重新注册）重做了一次全长参考，因服务器重启，参考与 H/B 分属两个 boot，按跨 boot 配对审计。
- 超参：每 rank 5 GiB 常驻 GPU KV；BF16、eager、TRITON_ATTN；容差同共同信息
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256：第一次参考 `tp2pp2-resident-bf16-reference-prep.zCPozoMj` `c92f41da6586afaa89093b772ff1db9736b3a4eb2393f390c8a9bf804b6b35d8`；EOS 对齐后的全长参考 `tp2pp2-resident-bf16-long-cross-boot-prep.dTVoVmG7` `393e3874d7e274bb189f063f16d6fc05cc74987ccc1550cbb43f58623e177bf1`（均为 `SOURCE.tar.gz`）
- 结果：H 与 B 的 43,200 个采样数组彼此逐位一致。对第一次参考：每臂 172/209 个去重 logits 行超差（最大 6.648），层激活 61,006/80,256 行、attention 9,720/13,376 行超差，greedy 预测 748/131,072 个不同，最早在 step 60；17 个恢复锚点的历史 KV 在两 TP rank 共 34 页、17,825,792 个 BF16 值与参考完全一致。EOS 对齐后：step 60 的差异消失，greedy 不同降到 277/131,072（265 个在第一次恢复之前），最早剩余差异在 step 395（`sharegpt-p32-15` 第 391 个输出，H/B 为 28723，参考为 28733）；logits 仍是 172/209 行超差；host-KV 的 17 个恢复位置仍逐位一致。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/tp2pp2-resident-bf16-reference-prep.zCPozoMj/`、`.../bf16-reference-first-divergence.ik2gVytg/`、`.../tp2pp2-resident-bf16-long-cross-boot-prep.dTVoVmG7/live-index-change.p7X2JSSC/`

### H25 分歧定位短回放：step 0–61、step 395、step 372–374

- 时间与机器：2026-11-12 至 11-14，服务器 A40（B 两卡 TP2/PP1/EP2，参考四卡 TP2/PP2/EP2），助手经 SSH 执行
- 模型与数据：同 H24；从 H22/H24 原件中截取的前缀布局
- 内容与方法：B 臂和四卡参考各运行一次短回放，双方消费同一份冻结的 InputBatch 与 token 历史，在被怀疑的 step 附近逐层采集：RoPE 前后的 Q/K/V、Triton attention 的实际调用参数与 launch、按实际 block table 读到的历史 K/V 和当步写入、O 投影的 TP 局部结果与归约结果、层激活和 PP 交接张量、掩码前后的完整 logits。所有采集都在本臂全部 rank 完成同步后落盘，然后按位置配对比较。三次回放：
  1. step 0–61（32 请求、3,264 个输入 token），采 step 59–61，检验 step 60 的 EOS 解释。
  2. step 0–396（13,984 个输入 token），采 step 394–396，定位 step 395 的分歧。
  3. step 0–374，采 step 372–374，追踪位置 459 的 K/V 写入链。
- 超参：B 沿用 H22 的配置（4 GiB/rank GPU KV、24 GiB host-KV、cache512），参考沿用 H24（5 GiB/rank 常驻 KV）；容差同共同信息
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：
- 交付包 SHA256 与各次运行：
  - step 0–61：`step60-short-replay-prep.32kMOSdy` `593213606a679597c01724f0deccd74abd9fb2722ddde536e86d9a822a133cdd`，B 采集通过，参考在权重哈希后的准入中因 GPU 2 被占而退出；`step60-reference-eos-prep.HRTbzmv9` `a25ab68f2ea370013d13a6c802164f600d81853abfc4753f619196e64a690cbd` 因服务器 boot 已变而停在上传前；`step60-reference-cross-boot-prep.0L324gbt` `4be3fa385259019dce2f5958e62fb97b2141a6b4405bb5b666db10ad99471a79` 第一次因 GPU 0/1 被占停在上传前，第二次完成
  - step 395：`step395-short-replay-prep.br5iSXuY` `f1a6a0cd3b2e37111171d5895558970be702442c55b9526bc24d843e4ba3e51a`
  - step 372–374：`step373-short-replay-prep.WajmSVZ7` `363f4b084fc2bb0879f7d37c94f70a4d1889535e22aaf463a89387cec389fe46`，在 `step373-short-replay-prep-r2.f1Jf7uIn` 目录中执行
- 结果：
  1. step 0–61 两侧 1,802 个 greedy token 全部一致，step 59–61 的 6,144,000 个 logits 值与请求 11 的 3,456 组层内张量全部逐位一致；step 60 请求 11 的掩码前 argmax 两侧都是 EOS，施加 `min_tokens` 掩码后都采到 13，确认此前的差异来自参考侧 EOS 掩码未对齐。
  2. step 395 回放中两臂各 12,522 个预测分别与各自长跑原件一致，唯一的选词分歧仍是 step 395 请求 15（28723 对 28733）。请求 15 在第 11 层读到的历史 K/V 只在输入位置 459 不同，该位置由 step 373 写入。
  3. step 372–374 回放显示存储与读回不是差异来源：位置 459 的 K/V 在 step 373 写入前就已不同；更上游是第 6、8、10 层的 Q 在 RoPE 之后各有 1 个元素不同（RoPE 之前相同），都在频率 18。用 vLLM 0.29 的 `_compute_cos_sin_cache` 公式在 CPU 上重建缓存，可逐位复现 B 臂的焦点 Q/K；把 `inv_freq[18]` 下调 1 个 fp32 ulp 则可复现参考。原因是 B 臂的加载器 `pp1_long_loader.py` 在 `torch.device('cpu')` 下构建模型，RoPE cos/sin 缓存在 CPU 上算，而参考按 vLLM 原生路径在 GPU 上算；位置 459 处 \(\sin\theta\) 在 fp32 下距 BF16 舍入中点仅 \(2.4\times10^{-8}\)，1 ulp 的差异翻转了 BF16 舍入。这一差异与卸载、KV 存储和 host-KV 恢复无关。修正见 H27。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/step60-short-replay-prep.32kMOSdy/live-operation.LnRxYbHi/`、`.../step60-reference-cross-boot-prep.0L324gbt/live-reference.9BD3odYy/LIVE_REPORT.md`、`.../step395-live.qDnLDxTz/LIVE_REPORT.md`、`.../step373-short-replay-prep-r2.f1Jf7uIn/STEP373_LIVE_REPORT.md`

### H26 真实 FMBF 投影的长码统计

- 时间与机器：2026-11-06，本机 CPU
- 模型与数据：Mixtral 第 0 层 expert 0 的 fused gate_up 完整投影（本机已有的 FMBF 缓存 `results/decoder_workload_cache/`）
- 内容与方法：按 bulk 路径的 10-bit 前缀表逐 chunk 重放解码过程，统计长于 10 bit 的长码比例、bulk 表一次查表输出的符号数，以及长码在 warp 组之间的分布，用来判断长码回退是否值得优先优化。
- 超参：chunk 256，10-bit 前缀表
- 种子：
- 环境：本机 CPU
- commit：
- 交付包 SHA256：本机运行，无交付包
- 结果：117,440,512 个指数、306,021,471 个有效 bit、458,752 个 chunk 全部计数。长于 10 bit 的码只占 0.058697%，bulk 表输出了 99.941303% 的权重，每次成功查表平均输出 3.415 个符号；长码分散在几乎所有 warp 组中。
- 记录：`results/decoder-longcode-stats.klxgqxg2/`

### H27 B 在 GPU 上重建 RoPE 缓存后的 step 0–396 短回放

- 时间与机器：2026-11-15 05:13–05:32 UTC，服务器 A40 1/2（NV4，B 两卡 TP2/PP1/EP2），助手经 SSH 执行；当时 GPU 3 被本账号的 sglang 进程占用，四卡参考无法重跑
- 模型与数据：同 H25，回放 step 0–396 的冻结 InputBatch（32 请求、13,984 个输入 token）
- 内容与方法：只改 B 的一个变量：`pp1_long_loader.py` 在 CPU 上构建模型、把非专家参数和 buffer 搬上 GPU 之后，在目标 GPU 上用 vLLM 0.29 `RotaryEmbeddingBase._compute_cos_sin_cache` 重算 `cos_sin_cache` 并转为 BF16，与 vLLM 原生加载（在 GPU 上构建模型）得到的缓存相同。参考臂不重跑，沿用 H25 第 3 次回放中已回收的四卡常驻 BF16 参考（与旧 B attempt `a776e391…` 配对运行，同一次开机），审计的配对检查相应改为核对这一身份。回放协议配套调整一处：原来 B 以自己的选词作为下一步输入，并要求 step 395 及之前的选词等于原 H/B 历史；本次 B 与参考一样每步写入冻结的 H/B 输入，去掉这两处历史检查，B 的选词由配对审计与参考比较。上传前在本机用 vLLM 0.29 和 RTX 4060 确认：按新代码重算的缓存与直接在 GPU 上构建的缓存逐位相同，而 CPU 构建的缓存在 32,768 个位置中有 1,380 个 BF16 元素不同，含位置 459 第 82 列；改过的审计在 H25 原有 B/参考数据上的输出与原审计完全一致。
- 超参：同 H25 的 B（4 GiB/rank GPU KV、24 GiB host-KV、cache512、采样 step 372–374、详细采集第 0–11 层）；容差同共同信息
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：`b8531fbb65d66439595ae09000080af606dbaf3c`（运行时仓库 HEAD；运行代码全部在交付包内）
- 交付包 SHA256：`step373-rope-gpu-prep.mEC2N0C7` `d283896a0242d507db62058d20d576a9a0f3dcc2fdbb4f0ae9973d915bec1090`
- 结果：B 单次运行成功（attempt `d8aa7b90b23b43d1a7647e4f19f2336c`，两个 rank 均退出 0，峰值累计 RSS 143.28 GiB），回收后与参考配对审计为 `SHORT_DIAGNOSTIC_NUMERIC_MATCH`。两臂 12,522 个预测完全一致，step 395 请求 15 第 391 个输出从 28723 变为参考的 28733；step 372–374 窗口内 attention、层激活、历史与当步 KV、KV 写入链、完整 logits 全部 0 个逐位差异。B 与参考在这段回放上的数值差异完全来自 RoPE 缓存的构建设备。修正后的全长回放见 H28。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/step373-rope-gpu-prep.mEC2N0C7/LIVE_REPORT.md`

### H28 RoPE 修正后的全长 32×4096 回放（H、B 两臂）

- 时间与机器：2026-11-15 06:25 UTC 至 2026-11-17 08:06 UTC，服务器 A40（B 的 XKMgrQd3 至 r3 用 1/2，r4、r5 用 3/4；H 用 3/4；两对均为 NV4），助手经 SSH 执行
- 模型与数据：同 H22；回放 H/B 长跑的全部实际 InputBatch（`REPLAY_LAYOUT.jsonl`，6,207 步、132,633 个输入 token、131,072 个预测）
- 内容与方法：在 H27 的基础上把回放从 step 0–396 延长到全长。方法臂在 GPU 上构建 RoPE 缓存，每步写入冻结的旧 H/B 输入，逐行核对原生调度与冻结布局一致；对照 H24 跨重启那次四卡常驻 BF16 长参考，它同样逐步喂旧 H/B 历史，逐位置给出 131,072 个预测。全长比短回放多出三类情形：请求在第 4096 个输出处以 length 结束、step 4097 起请求被抢占后恢复（以当时历史长度重新 prefill，vLLM 重新注册采样状态，首次 32 次加恢复 17 次）、host-KV 恢复读取；代码相应放宽输入、结束和注册核对，恢复处不采张量，17 个恢复页的换出/回填/attention 读取由连接器原件在本机用 `audit_witness` 逐位复算。H 臂与 B 臂代码相同，只换臂名、请求命名空间与 GPU 绑定；为让两臂在不同 GPU 对上并行，执行入口的 GPU 锁从每个 UID 一把改为每对 GPU 一把，选卡函数也接受 3/4 这一对。
- 超参：同 H27（4 GiB/rank GPU KV、24 GiB host-KV、cache512、采样 step 372–374）；单次上限 7,200 秒
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：H r3 运行时仓库 HEAD 为 `a4611ab`，B r4、r5 为 `5a3aa35`；运行代码全部在交付包内
- 交付包 SHA256 与各次运行：
  - B `rope-gpu-full-replay-prep.XKMgrQd3` `da8895c9b53771b8003e9af316b3e94a87a5f402e9b467fa51f4533022a56713`：启动 0.16 秒退出，打包时删掉了执行入口要复制的 `CONFIG_REFERENCE.json`，未占用 GPU
  - B `rope-gpu-full-replay-prep-r2.4r0KRbPJ` `70fa17ae744403babb5b47236891c11481b4121aa042c7aff4597560e510e7d4`：运行约 39 分钟后在 step 4097（首次抢占恢复）失败，采样器观察只允许每请求注册一次
  - H `rope-gpu-full-replay-h-prep.WOe2I0Qh` `7c0a9147c1a11c0f6ec123b76fdb0593761c943efada2ea04b59f7bbe8a7b9d5`：启动即退出，B 臂持有每 UID 一把的 GPU 锁
  - H `rope-gpu-full-replay-h-prep-r2.D7u5iCp3` `df5642dc94b7ee8935fb4e1eea1380bd8501efaad6ec27839b81154610794a09`：跑到第 1,491 步时服务器宕机（两臂运行时日志最后落盘于 11-15 07:24:26 UTC，此时 B r3 已加载完、推理到第 647 步），中断后回收
  - B `rope-gpu-full-replay-prep-r3.bD4UqCtk` `d1f1c0977271df955393e43818d13c1923360a7bcb1a394a24769168000301c0`：07:09 UTC 启动，07:19:49 加载结束，推理到第 647 步时随服务器宕机中断，原件回收在 `recovery-B.Qq0TcO0Z`
  - H `rope-gpu-full-replay-h-prep-r3.NyokKs7W` `0d77c47612d447c25bc90896e872f68b278015362a39a0530ba9586e74778bf3`：11-16 04:59:48–06:19:26 UTC 单独运行，成功
  - B `rope-gpu-full-replay-prep-r4.oylLkmBi` `973dc44769e8df3d3c14206f783c9575a74b161a2f7a34538f8b01a5b933f881`：代码与 H r3 逐字节相同，只换臂名、请求命名空间与 GPU 绑定（3/4）。11-16 06:28:31 UTC 启动（attempt `47e3e2a2e2de46ef834fb6f7e6255a20`），06:38:50 加载结束，推理到第 1,401 步时服务器宕机，资源采样最后落盘于 06:48:56，当时 GPU 1/2 上有其他用户的 sglang；原件回收在 `recovery-B.HcndANL8`
  - B `rope-gpu-full-replay-prep-r5.KLFCSIdg` `6fc0d59ec4672fb8a23506d7157f011b0c39016cae8ef2c7dbe62b2f2e6cfaf8`：代码与 r4 相同，只换包 ID。11-17 07:09:48–08:05:47 UTC 运行，启动前四张 A40 都空闲，运行期间 GPU 1/2 无计算进程，成功
- 结果：H 臂（attempt `43a8ebf12d6e4d418048d21f7bc6a523`，79.6 分钟，峰值累计 RSS 143.43 GiB）与 B 臂（attempt `2f4e10365d58490083211af2947c15e8`，56.0 分钟，峰值累计 RSS 144.06 GiB）各自的 131,072 个 greedy 预测都与四卡参考完全一致；两臂相对旧 H/B 历史各改变 277 个预测，位置与旧 H/B 对参考的 277 处差异逐条相同。两臂各自的 17 个 host-KV 恢复页逐位复算通过，恢复锚点与 H22 原件相同。H24 中 H/B 对参考的全部选词差异都来自 RoPE 缓存的构建设备。
- 宕机：两次都是服务器停机维护，与本实验和同时运行的其他任务无关。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/rope-gpu-full-replay-h-prep-r3.NyokKs7W/LIVE_REPORT.md`、`.../rope-gpu-full-replay-prep-r5.KLFCSIdg/LIVE_REPORT.md`；各次失败或中断的原件在对应包目录的 `recovery-B.*`

### H29 运行时并入仓库后的 B 全长回放复验

- 时间与机器：2026-11-17 08:29–09:29 UTC，服务器 A40 3/4（NV4，B 两卡 TP2/PP1/EP2），运行期间 GPU 1/2 空闲，助手经 SSH 执行
- 模型与数据：同 H28
- 内容与方法：此前运行的代码分两部分：服务器上 H15 的 paper-mixed candidate 树（运行时插入 `sys.path`），以及各封存包里的 32 个扁平模块。本次把两者并入仓库：`fluxmoe/`、`native/`、`tests/` 换成 candidate 树（与服务器副本逐文件一致），保留仓库原有的 `host_kv_*` 模块；32 个模块按角色放入 `fluxmoe/tp2pp1`（两卡方法运行时）、`fluxmoe/ref4`（四卡常驻参考）、`fluxmoe/replay`（冻结 InputBatch 回放与配对审计），文件名不变，模块间导入和 vLLM 配置里的模块路径改成包路径。执行入口改为从交付包里的 `fluxmoe/`、`native/` 树运行：源码快照复制这两棵树和交付根目录的配置，子进程用 `python -m` 启动。去掉三处要求 `source_id()` 等于冻结常量 `56cf07cf…` 的检查，代码身份由 git commit 和交付包 SHA256SUMS 保证。CPU 编解码库的路径可由 `FLUXMOE_CPU_CODEC_LIBRARY` 指定，驱动传入 SHORT_REUSE 中已核验的那份，与 K1、VMM 的做法相同。输入、配置和回放协议与 H28 的 B r5 相同，用全长回放检验合并后结果不变。
- 超参：同 H28
- 种子：vLLM seed 27415
- 环境：同 H15
- commit：r6 为 `b6f4cde`，r7 为 `f542289`
- 交付包 SHA256 与各次运行：
  - r6 `rope-gpu-full-replay-prep-r6.3g0Y8yJe` `807f01e3f22b4a09498688a4d9242b2e4382346f215d33c44be8e4d516ae80c4`：08:29:52 启动，08:31 在模型加载时失败。`paper_sources` 用 `fluxmoe/` 上一层的 `native/` 源码核对 K1 库的构建回执，而交付包和源码快照里没有 `native/`
  - r7 `rope-gpu-full-replay-prep-r7.MSdV6o1F` `6f226e4c8ac8da43caedd1c3c1ef41a7c3693266fc86e06e6e3dbad913fce0e0`：带上 `native/` 源码并由驱动指定 CPU 编解码库，08:36:59–09:29:25 运行，成功
- 结果：r7（attempt `6ded78f991474817a9a2c6482d3398dc`，52.4 分钟，峰值累计 RSS 143.96 GiB）的 131,072 个 greedy 预测与四卡参考 0 处差异，相对旧 H/B 历史的 277 处改变与旧差异逐条相同，17 个 host-KV 恢复页逐位复算通过。与 r5 的方法原件相比，`outputs.json` 逐字节相同，251 个采集与 KV 文件中全部采样张量和 KV 页原件逐字节相同，其余元数据文件去掉进程号和 vLLM 随机请求 ID 后缀后相同。合并进仓库的运行时可以替代封存包使用。
- 记录：`results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/rope-gpu-full-replay-prep-r7.MSdV6o1F/LIVE_REPORT.md`；r6 原件在 `.../rope-gpu-full-replay-prep-r6.3g0Y8yJe/recovery-B.c1VziqKU`

### H30 表 7：WikiText-2 困惑度，vLLM 与 FluxMoE（TP/EP 4/4）

- 时间与机器：2026-11-17 09:50:42–10:06:55 UTC，服务器 4×A40（GPU 1–4，两对 NV4，对间 SYS），助手经 SSH 执行
- 模型与数据：Mixtral（固定 revision，checkpoint 自带 tokenizer，transformers 5.17 中类名为 `TokenizersBackend`）；HF `Salesforce/wikitext` 修订 `b08601e04326c79dfdd32d625aee71d232d685c3` 的 `wikitext-2-raw-v1/test-00000-of-00001.parquet`（SHA256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`），本机用 pyarrow 21.0.0 取出 `text` 列，存为 4,358 个字符串的 JSON（`results/table7-wikitext2-ppl/data/wikitext-2-raw-v1-test.json`，SHA256 `5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c`）
- 内容与方法：按论文附录 C，全部条目以 `\n\n` 拼接后整体编码，不加 BOS/EOS；窗口 2048、步长 512，重叠部分只作上下文，每窗只给新进入的 token 计分，首窗位置 0 不计分；每窗一个请求、batch 1，不复用 KV，不开前缀缓存。对数概率取 vLLM `prompt_logprobs=0` 返回的 prompt token 值。两臂共用 `fluxmoe/tp4ep4/perplexity.py` 和相同引擎参数，只有 `load_format` 不同：vLLM 臂为原生 `safetensors` 全驻留；FluxMoE 臂为新实现的 `fluxmoe_tp4ep4`，vLLM 原生加载后把每个 rank 的两个本地专家换成分页视图。FluxMoE 的放置是每层一个 gate_up、一个 down 放 pinned CPU，按层轮转到不同 rank（第 l 层 gate_up 在 rank l mod 4，down 在 rank (l+2) mod 4，都取本地专家 0），每 rank 16 个投影、恰为其 routed 字节的 12.5%；其余 112 个投影用原生编码器压缩后常驻 GPU，按层解码到 VMM 双缓冲。比较两臂困惑度与每个计分 token 对数概率的位型。
- 超参：TP4、EP4（linear 放置）、BF16、eager、TRITON_ATTN、Triton MoE、`max_model_len=4096`、`max_num_batched_tokens=4096`、`max_num_seqs=1`、每 rank 2 GiB KV、block 16、`max_tokens=1`、temperature 0；`NCCL_P2P_LEVEL=NVL`、`NCCL_CUMEM_ENABLE=0`、`CUDA_MODULE_LOADING=EAGER`
- 种子：vLLM seed 27415，`PYTHONHASHSEED=27415`
- 环境：同 H15；FluxMoE 臂的预编译库为 K1 `60b36586…`、CPU 编解码 `14aed14f…`（与 H29 r7 相同），VMM `2ec06c8e…`（服务器上已有的双块 VMM 库，源码哈希与 `native/paged_arena.cpp` 一致）
- commit：`57ae15f`
- 交付包 SHA256：`results/table7-wikitext2-ppl/run-r1.T2sJHGKS` `ef88b7a5c52e0f8b8d74a43c20852c39b4071fa9f1658b84e2704ea646f1a350`
- 结果：334,660 个 token，651 个窗口，334,659 个计分 token，与论文相同。两臂困惑度都是 3.6980（3.6980485284…），差值 0.0000，334,659 个对数概率逐位相同；论文两臂为 3.6976（L40S、vLLM 0.23）。加载完成后 vLLM 统计的 torch 显存占用为 vLLM 臂 21.76 GiB/rank、FluxMoE 臂 0.76 GiB/rank。耗时：vLLM 臂加载 30.7 s、评测 201.0 s，FluxMoE 臂加载 404.9 s（含 CPU 压缩）、评测 311.7 s，仅作记录。
- 记录：`results/table7-wikitext2-ppl/run-r1.T2sJHGKS/REPORT.md`；结果包 SHA256 `7a6b1137d4b7116e8267635c0241c5513ca5fe69651081bce1d76e4d97b8fa45`

### H31 首点 32×4096 计时（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-11-17 10:30 UTC 起，服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H22
- 内容与方法：新增关闭诊断的计时入口 `fluxmoe/tp2pp1/timing.py`，供图 5(a)、图 6(b) 的首点（\(B_{cfg}=32\)、输出 4096）使用。运行时与 H22/H28 相同（静态放置 H/B、cache512、K1 packed、host-KV 走 vLLM 原生 `OffloadingConnector` 加每 rank 私有 pinned 池），但不装诊断 Bridge、KV 见证连接器和论文信号采集，只记录每个请求的提交、首 token、末 token、完成时刻，以及每个 rank 每步根 forward 前后的 CUDA event。引擎加载后先用同样 32 条 prompt 各生成 32 token 预热（cache salt 与正式运行不同），排空后一次提交全部 32 个请求。吞吐为输出 token 总数除以提交到最后一个请求完成的时间；TTFT、TPOT 取 32 个请求的均值；纯解码步的前向时间取两 rank 中较大者再求均值；Bact 为纯解码步的平均请求数。每槽一个新引擎，严格串行，启动前要求四张 A40 都空闲；先跑 Q1-H、Q1-B 两个资格运行，核对通过后跑 5 个正式配对，配对内先后顺序按 HB、BH、HB、BH 交替（F1-H F1-B F2-B F2-H …）。
- 资格核对：最初要求 H、B 的输出逐请求相同。r1 中两臂的调度从 step 4098 起出现差异：host-KV 恢复是异步的，恢复完成的时刻决定被抢占的请求从哪一步重新进入调度，于是两臂有 8 个步（4098–4101、4395、4615、5129、5633）调度的请求数不同；批内组成不同会改变 BF16 数值，请求 18、21、23 的输出分别从第 3,687、3,222、3,160 个 token 起不同。核对因此改为：每步记录调度的 [请求, 本步 token 数, 本步采样的输出序号]，两臂按请求对齐后找出第一个调度不同的步，在此之前采样出的所有输出 token 必须逐个相同，之后不作要求。
- 超参：TP2、EP2（linear）、PP1、BF16、eager（无 CUDA graph）、TRITON_ATTN、MoE triton、`max_model_len=5232`、`max_num_seqs=32`、chunked prefill 开、prefix cache 关、async scheduling 关、block 16；temperature 0、`ignore_eos=True`、min_tokens = max_tokens = 4096；host-KV 每 rank 12 GiB、共 24 GiB；GPU 显存预算为 A40 可见显存的 90%（42,929,750,016 B/rank）。GPU KV 与 `max_num_batched_tokens` 随各次运行的点配置变化，见下。
- 种子：vLLM seed 27415，`PYTHONHASHSEED=27415`
- 环境：同 H15；预编译库与 H29 r7 相同
- 各次运行（交付包均在 `results/timing-first-point/`，SHA256 为各目录下的 `SOURCE.tar.gz`）：
  - r1 `run-r1.k9aV6pYF`，commit `dcb3b43`，`a20711741a56765ee30a6914939ac288e8cb814371af2c9ae0835487f6bdc4d1`：沿用 H22 的点配置，GPU KV 4 GiB/rank、`max_num_batched_tokens=128`。11-17 10:30:26–12:44:11 UTC，Q1-H、Q1-B 完成，资格核对失败（见上）。结果包 SHA256 `161b7be6ba4c15954a38fc3d1a5248861796ea58cd91ca1683386bd051947616`。
  - r2 `run-r2.KecmJ0WI`，commit `9ae96b6`，`8588d4244282c7b967ee066e770dc0e424e3496fe17a4949b30496a70f517754`：GPU KV 改为两臂在 90% 预算内的最大共同值 7,926 MiB/rank（运行时预留仍按账本的 2 GiB），`max_num_batched_tokens=128`。已上传，未启动；改为对齐 `max_num_batched_tokens` 后作废。
  - 显存探测 `probe-r1.0PXPHrkP`，commit `ddfd830`，`7c4cba885d323d5e99357dbcd0127f5d90b4f2dd79b5df11aa3aa8467360c555`：`max_num_batched_tokens` 改为 8192（vLLM 0.29 离线 `LLM` 在显存小于 70 GiB 的卡上的默认值；论文未写此参数）。一步 8192 个 prefill token 的激活远大于 128 时，账本里 2 GiB 的运行时预留需要实测。B 臂（KV 仍为 4 GiB），预热后用 workload 的 prompt token 拼出长度 5,231 与 2,961 的两条 prompt，各生成 1 token，使一步调度满 8,192 个 prefill token，记录这一段内各 rank 的峰值显存（torch 分配器的峰值保留量加上分配器之外的占用）。11-17 12:48:54–12:59:37 UTC 运行，两条 prompt 在同一步调度，共 8,192 个 token。峰值占用 rank 0 为 38,487,326,720 B、rank 1 为 41,029,074,944 B；扣除账本中的 dense、KV、两层复用块与压缩源后，运行时的实际占用为 rank 0 4,271,310,536 B、rank 1 4,263,654,118 B（约 3.98 GiB），其中 torch 在 dense 与 KV 之外的峰值保留量两 rank 都是 1,861,738,496 B，其余是分配器之外的 CUDA 上下文、NCCL 与库工作区等。结果包 SHA256 `6a6a19580565502afc4dcde84762be7fb4e94877f03a28e3d44e3b65da918d2f`。
  - r3 `run-r3.xFElRFGE`，commit `ddfd830`，`46da657b39634d30f85e66c609f72f0f4727aa8ea149dbdf32e540b84941afea`：`max_num_batched_tokens=8192`。运行时预留取探测中较大的 rank 0 值，向上取整到 MiB，为 4,271,898,624 B/rank，写入两臂账本；GPU KV 取两臂四个 rank 在 90% 预算内余量的最小值，为 5,900 MiB/rank（6,186,598,400 B，可容纳 94,400 个 token），瓶颈仍是 B 的 rank 1，32 条请求跑满需要 8,305 MiB/rank。点配置与两臂策略由 `python -m fluxmoe.tp2pp1.timing_point` 按探测结果和 `probe-r1` 的点配置生成（输出与交付包逐字节相同；逻辑：runtime = max_rank(峰值 − dense − KV − 两层复用块 − 压缩源)，KV = min_{arm,rank}(预算 − dense − runtime − 两层复用块 − 压缩源)，再用 `long_policy` 重算两臂账本）；启动前在服务器上用 CPU 核对两臂策略可由服务器端 cache512 清单重建、资产哈希一致。11-17 13:01:37 UTC 启动，Q1-H、Q1-B 完成且资格核对通过；F1-H 于 14:57:43 开始，15:15:29 因发现主机内存的 NUMA 位置不受控（见结果）而停止。结果包 SHA256 `54e79c3cd175cc1ced497b3d70c20730d30d5e08d7f0e6e70f57454f3b4f1bf8`。
  - H2D 带宽测试 `numa-h2d.AqioA2JF`，commit `92a6cf1`，`2aaea23dbffb388333dbd63a666c41b28ba6657bc80402e4aa885480e28151a8`：`fluxmoe/tp2pp1/numa_h2d.py` 用 libnuma 的 `numa_set_membind` 依次在 NUMA 节点 0、3、4、7 上各分配两块 2 GiB pinned 缓冲（`/proc/self/numa_maps` 核对页全部落在目标节点），每次测量向 GPU 发 16 次 256 MiB 的 `copy_`，轮流取缓冲中不同的切片，按 CUDA event 计 GB/s，1 轮预热后取 3 轮。测单卡（GPU 3、GPU 4 各自逐节点）与两卡同时拷贝（两卡源节点的 16 种组合）。11-17 15:18 UTC 运行，开始前所有 GPU 无计算进程。结果包 SHA256 `28804e32b0185ff6abf46cdace2f7133b4afbf5a2d6232fd6c7d4c20ae99c358`。
  - r4 `run-r4.qncuEYDp`，commit `372639c`，`cef186fb71b5ec02d10889a8ca31b222d705aee6dd93970b3bd7d6de7fa6d50f`：在 r3 基础上，每个 worker 在加载模型前把内存策略设为 MPOL_BIND，rank 0（GPU 3）绑节点 7、rank 1（GPU 4）绑节点 4，即带宽测试中两卡同时拷贝最快的组合；专家 pinned 源与 host-KV 池都在绑定之后分配。节点写在点配置的 `configuration.host_memory_nodes`，由 `python -m fluxmoe.tp2pp1.timing_point … 7,4` 以与 r3 相同的输入生成，两臂策略与 r3 逐字节相同。每个 rank 计时结束时记录本进程内存在各节点上的字节数（`host_numa_bytes`）。11-17 15:23:12 UTC 启动。Q1-H 加载完成后读 `/proc/<pid>/numa_maps`：rank 0 有 48.86 GiB 在节点 7；rank 1 有 44.39 GiB 在节点 4、4.63 GiB 在节点 7，后者是绑定前分配的 Python 堆等小块，含专家 pinned 源与 host-KV 池的 42.12 GiB 匿名映射全部在节点 4。Q1-H、Q1-B 完成且资格核对通过；正式 5 对 11-17 17:08:05 至 11-18 01:57:01 UTC 跑完，12 个槽的两个 worker 都以 0 退出。汇总按每臂 5 次正式运行取均值、样本 SD 与 Student-t 95% CI（\(t_{0.975,4}=2.776\)），配对差为同一对内 B − H。结果包 SHA256 `01bc91d3604a16b5752d6ad8cdf34b88c30ef66cb48462b529dc218cddcefc16`。
- 结果：r1 两个资格运行（GPU KV 4 GiB 使 Bact 只有约 21，`max_num_batched_tokens=128` 把 prefill 拆成多步，均不对应论文配置，只作记录）：

  | | Q1-H | Q1-B |
  | --- | --- | --- |
  | 吞吐（token/s） | 31.38 | 52.93 |
  | 平均 TTFT（s） | 4.56 | 2.72 |
  | 平均 TPOT（ms） | 788.5 | 468.4 |
  | 纯解码步前向（ms） | 668.4 | 394.8 |
  | 纯解码步平均 Bact | 21.12 | 21.12 |
  | 步数（纯解码） | 6,209（6,191） | 6,209（6,191） |
  | 加载 / 预热（s） | 662.8 / 30.2 | 614.9 / 18.0 |

  r3 两个资格运行（两臂 5,297 步调度完全相同，131,072 个输出 token 逐个相同；两臂推理期各有 2 次 Triton JIT，`fused_moe_kernel` 与 `kernel_unified_attention` 各一次）：

  | | Q1-H | Q1-B |
  | --- | --- | --- |
  | 吞吐（token/s） | 41.87 | 57.39 |
  | 平均 TTFT（ms） | 767.8 | 584.1 |
  | 平均 TPOT（ms） | 625.9 | 455.0 |
  | 纯解码步前向（ms） | 586.5 | 426.7 |
  | 纯解码步平均 Bact | 24.75 | 24.75 |
  | 步数（纯解码） | 5,297（5,294） | 5,297（5,294） |
  | 加载 / 预热（s） | 613.4 / 19.0 | 617.5 / 14.0 |

  B 的纯解码前向比 H 低 27.2%，r1 为 41%。纯解码步的前向时间几乎不随批大小变化（r3 H 在批大小 1 与 32 时为 536.6 与 590.2 ms），同一批大小下比较：H 从 r1 到 r3 在各批大小上都少约 80 ms（批大小 32 时 670.5 → 590.2 ms，批大小 1 时 620.0 → 536.6 ms），B 则多 29–38 ms（399.3 → 427.9、370.7 → 408.6 ms）。两次运行每步的分页工作完全相同（32 次 H2D 拷贝、224 次解码 launch，RAW/WAR 等待次数相同），两臂策略只有 KV 与运行时预留两个预算数字不同，r1 到 r3 的代码改动不涉及前向路径；变化的是每个引擎每步的固定开销。H 每 rank 每步搬 5.25 GiB，全部在 28–31 层、不能与其他层的计算重叠，B 的 rank 0 每步搬 7 GiB，分散在 32 层中，两臂步时都受 H2D 带宽影响。

  服务器为两 socket、8 个 NUMA 节点，只有节点 0、3（socket 0）和 4、7（socket 1）有内存；GPU 3、4 在 socket 1 上，GPU 3 的本地节点 5 没有内存。r3 停止前，socket 1 的节点 4、7 只剩 4.5 与 0.6 GiB 空闲，page cache 占 144 GiB；worker 由 vLLM 绑了本地 CPU，但没有绑内存，`zone_reclaim_mode=0` 时本 socket 内存不足会直接到另一个 socket 分配。当时 F1-H 的 rank 0 进程约 41 GiB 的内存在节点 4（9.4 GiB）与节点 7（31.8 GiB），rank 1 在节点 4（41.6 GiB）。主机内存落在哪个节点取决于每次加载时各节点的空闲量，r1、r3 各槽的分布没有记录。

  带宽测试（GB/s，取 3 轮的典型值）：单卡时，两卡从节点 4、7 读都约 26.5，从节点 0、3 读约 25.0；GPU 4 单独从节点 7 读只有 20.0–20.2，但两卡同时、GPU 3 读其他节点时 GPU 4 从节点 7 读到 25.7–26.4，原因未查。两卡同时拷贝时，GPU 3 读节点 7、GPU 4 读节点 4 为 26.7 / 26.7；两卡读同一个 socket 1 节点时降到 22.1 / 24.0（节点 4）、22.9 / 22.7（节点 7）；读同一个 socket 0 节点时降到 12.6 / 12.8；GPU 3 读节点 3 而 GPU 4 读 socket 1 节点时，GPU 3 为 20.8–21.0。即两卡共用一个节点时带宽损失最大，单纯跨 socket 只损失约 6%。r1 与 r3 之间 H 每步约 80 ms 的差别，相当于每步 5.25 GiB 的搬运从 26.7 GB/s 降到约 19.4 GB/s，在测得的范围内。

  r4（主机内存绑定后）资格运行与正式 5 对：

  | | Q1-H | Q1-B | H 正式均值 [95% CI] | B 正式均值 [95% CI] | 配对差 B − H [95% CI] |
  | --- | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 43.31 | 62.85 | 43.32 [43.31, 43.33] | 62.96 [62.91, 63.01] | +19.64 [19.60, 19.68] |
  | 平均 TTFT（ms） | 751.2 | 588.3 | 745.8 [744.4, 747.2] | 584.5 [583.1, 585.8] | −161.4 [−163.6, −159.1] |
  | 平均 TPOT（ms） | 605.0 | 419.5 | 604.84 [604.67, 605.02] | 418.80 [418.50, 419.10] | −186.04 [−186.26, −185.82] |
  | 纯解码步前向（ms） | 567.3 | 389.4 | 567.01 [566.86, 567.15] | 388.77 [388.50, 389.03] | −178.24 [−178.40, −178.08] |
  | 纯解码步平均 Bact | 24.75 | 24.75 | 24.75 | 24.75 | 0 |
  | 加载 / 预热（s） | 505 / 18.4 | 596 / 12.6 | 532–637 / 18.4 | 564–628 / 12.6 | |

  按配对差均值除以 H 均值，B 的吞吐高 45.3%，TTFT、TPOT、纯解码前向分别低 21.6%、30.8%、31.4%。同臂 5 次纯解码前向的样本 SD 为 0.12 ms（H）与 0.22 ms（B）。12 个槽的调度与输出完全相同：每槽 5,297 步（纯解码 5,294 步），32 个请求的输出 token 哈希全部一致；每槽推理期各 2 次 Triton JIT，与 r3 相同。与 r3 资格运行相比，绑定后 H 每步快 19.2 ms，B 快 37.3 ms。各槽主机内存：rank 0 在节点 7 上 70.4–73.1 GiB，rank 1 在节点 4 上 63.5–66.5 GiB、节点 7 上 4.4–5.2 GiB，其余节点都不到 1 GiB；B 的 rank 0 比 H 多约 1.8 GiB、rank 1 少约 2 GiB，与两臂 CPU 专家 7/3.5 GiB 对 5.25/5.25 GiB 的差一致。

- 记录：r1 结果在 `results/timing-first-point/run-r1.k9aV6pYF/fetch.oRw0TDld/`，r3 在 `run-r3.xFElRFGE/fetch.iggEZpvk/`，带宽测试在 `numa-h2d.AqioA2JF/fetch.D4rcFmPG/`，r4 在 `run-r4.qncuEYDp/fetch.kXuUQf97/`（`summary.json` 为 `run-r4.qncuEYDp/aggregate.py` 的汇总输出）

### H32 表 4 逐层物化计时（首点，两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-11-18 02:41 UTC 上传并启动，服务器 A40 3/4（NV4），助手经 SSH 执行。启动时 GPU 3 上有同账号的 sglang 进程（01:59 UTC 起），按 RUN.sh 等四张 A40 都空闲后才开始第一槽，L-H 于 04:41 UTC 开始。
- 模型与数据：同 H22
- 内容与方法：H31 r4 中 B（FluxMoE）的纯解码前向比 H（FluxMoE-H）低 31.4%，论文图 6(b) 在 \(B_{cfg}=32\) 时约低 20.6%（像素读数 0.503 对 0.634 s）。论文表 4 显示其 FluxMoE 每层仍有 7.72 ms stall。本实验按表 4 的口径测我们两臂每层的物化与 stall。计时入口 `fluxmoe/tp2pp1/timing.py` 加 `--layer-timing`：计时请求期间，分页器每次发起一层的加载（迭代开始时发起第 0、1 层，第 \(l\) 层释放时发起第 \(l+2\) 层），在计算流上记一个 event 作为发起时刻 \(t_{\text{issue}}\)，即计算流做完第 \(l\) 层 MoE（第 0、1 层为本次前向开始）的时刻。主机通常领先 GPU，若在空闲流上按主机发起时刻记，E2E 与窗口会含计算流的排队积压；论文的 event 也只记在加载流和推理流上；本层每条加载流（投影 × 后端各一条）在等待上一个占用该槽的层读完之后、拷贝或解压之前和之后各记一个 event；计算流在本层 MoE 开始、等待加载完成之前记一个 event 作为取用时刻 \(t_{\text{use}}\)。记 \(t_{\text{ready}}\) 为本层各加载流完成 event 的最大值，则 E2E 物化 \(=t_{\text{ready}}-t_{\text{issue}}\)，无 stall 窗口 \(=t_{\text{use}}-t_{\text{issue}}\)，stall \(=\max(0,\,t_{\text{ready}}-t_{\text{use}})\)；CPU 卸载与解压分别为该后端各流从最早开始到最晚完成的区间。每步结束后把已完成步的 event 换成毫秒数，逐层逐步写入 `layers.json`；`result.json` 汇总纯解码步上各量的均值、总体标准差与样本数，E2E 与窗口按层的后端组成分组（只走 CPU、只走压缩、两者都有），按 rank 分别统计并合并两 rank，另给每步各层 stall 之和。warmup 期间不记。
- 超参、种子、环境：与 H31 r4 相同；点配置、两臂策略与主机内存绑定（rank 0 节点 7、rank 1 节点 4）逐字节相同
- 运行：`results/timing-first-point/layer-r2.ujOjj2XM`，commit `c19293c`，交付包 SHA256 `ccffb305d69e35f84e6496977b32121f643e3c5533190212a655bc216717f18f`。L-H、L-B 各一槽，串行。
- 本机检查：用 RTX 4060 与借用的 `/run/media/steve/Lenovo/CS336/assignment1-basics/.venv`（torch 2.11.0+cu130）按双槽预取协议驱动 `LayerTiming`（6 层，前 4 层以矩阵乘代替解压，后 2 层从 pinned 内存拷 256 MiB，每步开始前同步），CPU 卸载耗时与单独测的拷贝时间一致（53.4 对 53.4 ms），各字段与 stall 的关系符合定义；加载流由上一层释放 event 放行，可比发起 event 早几微秒开始。
- 结果：L-H 04:41–05:42 UTC，L-B 05:42–06:27 UTC，各 5,297 步（纯解码 5,294 步），worker 正常退出，每槽推理期 2 次 Triton JIT。插桩没有改变运行：两臂 32 个请求的输出 token 哈希与 r4 全部 10 个正式槽相同，纯解码前向 H 566.99 ms、B 388.90 ms，落在 r4 同臂 5 次的范围内（566.86–567.18、388.53–389.06）；主机内存分布与 r4 相同（rank 0 在节点 7 上 70.9 / 72.6 GiB，rank 1 在节点 4 上 65.8 / 64.0 GiB、节点 7 上 4.9 GiB）。结果包 SHA256 `61cdcc16123b1dad54ddac8e1e4a0a56b77603664c0895456b10fa53211af4e0`。

  纯解码步逐层物化（ms，两 rank 合并，均值 ± 总体 SD；论文为表 4 的 \(B_{cfg}=32\)，每步 stall 按每层均值 × 32 换算）：

  | | B | 论文 FluxMoE | H | 论文 FluxMoE-H |
  | --- | --- | --- | --- | --- |
  | CPU 卸载 | 7.42 ± 2.39（rank 0 9.80，rank 1 5.04） | 15.37 | 79.36 ± 8.82 | 126.10 |
  | 解压 | 10.11 ± 1.07 | 3.12 | 10.76 ± 0.33 | 3.50 |
  | E2E 物化 | 10.47 ± 1.88 | 28.13 | C 96.04 ± 12.98，D 11.07 ± 1.74 | C 200.74，D 3.51 |
  | 无 stall 窗口 | 21.24 ± 2.43 | 21.19 | C 48.44 ± 36.73，D 22.82 ± 2.66 | C 100.30，D 13.46 |
  | 每层平均 stall | 0.002 | 7.72 | 5.95 | 13.05 |
  | 每步 stall | 0.07 ± 0.11 | 约 247 | 190.42 ± 8.89 | 约 418 |

  B 的 CPU 卸载是 rank 0 拷 expert 0 的 gate_up（224 MiB）、rank 1 拷 expert 0 的 down（112 MiB），合 24.0 与 23.3 GB/s；E2E 约等于较慢的解压，始终短于窗口，只有 rank 0 的第 31 层偶有 stall（每步均值 0.14 ms）。H 的 stall 全在 CPU 层 28–31，每层均值 76.1、19.1、76.2、19.0 ms。CPU 层 gate_up、down 各一条流，相邻两个 CPU 层的拷贝同时在途：第 28、29 层共 2.82 GB 从第 26 层释放起约 105 ms 拷完（第 29 层 E2E 103.0 ms 加第 28 层窗口 3.4 ms，减去第 28 层 attention），合约 26.7 GB/s，与带宽测试中两卡同时拷贝的值相同；单层 CPU 卸载区间为 70.4 或 88.1 ms，取决于两条流与相邻层拷贝的交错。H 第 28 层的窗口（第 27 层 attention 与 MoE 加第 28 层 attention）只有 3.4 ms，而压缩层同样跨度的窗口约 22.8 ms：这一段没有并发的解压。B 每层 12.15 ms，约等于解压 10.11 ms 加 2 ms。

- 记录：`results/timing-first-point/layer-r2.ujOjj2XM/fetch.mulFfCi7/`，逐层逐步数据在各槽的 `layers.json`

### H33 按 DFloat11 算法改写的解码路径：A40 验证与表 3 全 64 case 矩阵

- 时间与机器：2026-11-18 07:10–12:04 UTC，服务器 A40（UUID `e81a0988`，即 H13 用的同一张卡，当前编号 1），助手经 SSH 执行。
- 模型与数据：完整 Mixtral checkpoint（revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`），manifest `/home/bks-agent/fluxmoe-data/mixtral-full-offline-eba92302.2jipyb54/download_manifest.json`。case 定义同 H13：32 层 × 逻辑 EP2 共 64 个 case，每 case 解码 7 个投影。
- 内容与方法：论文的解压 kernel 引自 DFloat11（Zhang et al., 2025），其 CUDA kernel 公开（Apache-2.0）。新增 `decoder=dfloat11`，按该 kernel 的两遍算法改写：码流按 8 字节分段，每线程一段；每段用 5 bit 的 gap 记段内第一个码的起点，每个 512 线程的 block 记它的第一个元素序号。第一遍数出段内的码字个数，用 CUB 块内前缀和得到各线程的输出位置；第二遍解码写入 shared memory，再整块合并写回。查表用 DFloat11 的分级 8 bit 表（值 240–255 表示用下一字节查下一级表），最后一张表按指数给出码长，一个码最多查 4 次表。索引在首次选用该解码器时由 GPU kernel 按现有 chunk 偏移和 10 bit 前缀表把码流解一遍生成，FMBF 格式不变。适用条件是指数小于 240、码长不超过 32；服务器 cache512 的 512 个投影码长最长 23–30 bit、指数 75–127，全部满足。与原 kernel 相比另加两项检查：每个非末 block 解出的个数必须与索引一致，单符号码表中无对应码字的前缀会报错。
  运行步骤：服务器编译；跑 `test_codec`、`test_cuda_codec`、`test_cuda_async_codec`，再对 dfloat11 测试跑 compute-sanitizer 的 memcheck 与 racecheck；单投影试测（第 0 层 expert 0 的 gate_up，packed 与 dfloat11，3 轮交替顺序，warmup 10 + 30 样本）；最后按 H13 的协议跑 64 case 矩阵（每 case warmup 5 + 20 个窗口，计时前后都逐位核对输出），packed 与 dfloat11 各 5 个独立进程，顺序 PD DP PD DP PD。
- 超参：dfloat11 每线程 8 字节码流、每 block 512 线程；packed 为 K0（RUN.sh 调用 `build_cuda_library` 时没有开 `packed_global_fallback`，构建记录为 `-DFLUXMOE_PACKED_GLOBAL_FALLBACK=0`；H13 与引擎用的是 K1）、chunk 256、CTA 128；所有 stream 优先级 0。该开关只影响 packed，不影响 dfloat11。
- 种子：测量不含随机性；新增测试中模拟权重用 torch 种子 20261118。
- 环境：服务器 `fluxmoe-steve`，nvcc 13.2.78、`sm_86`。本机检查用借用的 CS336 venv（torch 2.11.0+cu130），编译器是装在本会话暂存目录的 NVIDIA wheel（nvidia-cuda-nvcc 13.0.88、nvidia-cuda-cccl 13.0.85、nvidia-nvvm 13.0.88、nvidia-cuda-crt 13.0.88），`sm_89`；本机 glibc 2.43 与 CUDA 13.0 头文件中 `rsqrt`、`rsqrtf` 的异常说明冲突，在暂存的 `crt/math_functions.h` 里给这两处声明补了 `noexcept(true)`。
- 运行：`results/decoder-dfloat11/d11-r1.mJR3syjO`，commit `93a5680`，交付包 SHA256 `14b51c102af55c83e5b1839e88b2ee2f02fdabd646c52b6a2620f4c101fc68cc`。
- 本机检查：RTX 4060 上 `test_cuda_async_codec` 的 15 项全部通过，新增的 dfloat11 用例覆盖各种尾部长度、奇数地址输出、跨多个 block 的模拟权重、长码、拒绝条件与码流损坏。全量 221 项中 206 项通过、14 项需要 vLLM 而跳过，1 项错误是 `test_packed_priority` 导入仓库中不存在的 `experiments` 模块，与本改动无关。同一个真实投影（第 0 层 expert 0 的 gate_up）单 stream 解码：packed 16.45 ms，dfloat11 8.39 ms，输出逐位相同；4060 笔记本卡的绝对吞吐偏低（H08 的 packed 也只有 14 GB/s），只看相对差。
- 结果：服务器编译后 43 项回归通过；dfloat11 用例的 memcheck 0 错误、racecheck 0 hazard。

  单投影试测（3 轮，每轮 30 样本）：dfloat11 0.723–0.724 ms，324.6–324.8 GB/s，P99 约 0.78 ms（由每轮第一个样本决定）；packed（K0）1.804–1.806 ms，130.1–130.2 GB/s，与 H11 中同一投影 K0 的 1.812 ms 相差 0.4%（K1 为 1.680 ms）；同字节量的显存到显存拷贝 0.861 ms（273.0 GB/s）。按不重复的读写字节计，dfloat11 每次读 158.7 MB（符号尾数、码流、gap 与 block 起点）、写 234.9 MB，合 544 GB/s；拷贝读写共 469.8 MB，合 546 GB/s，即 dfloat11 kernel 已达到拷贝的显存吞吐。

  64 case 矩阵 07:11–12:04 UTC，10 个进程各 64/64 case 通过（计时前后输出逐位一致），12,800 个窗口全部保留。结果包 SHA256 `bd1fcbb03b321441393d93ed0bc656e9240d621b46240ec8108e853b317c1f7e`。汇总脚本为运行目录下的 `aggregate.py`：每 case 先对 20 窗求进程内均值与 P99（线性插值），再对 5 个进程求均值和样本 SD；表 3 各列为 64 个 case 的均值 ± SD，吞吐为每 case 原始字节（平均 1.233 GB，论文 1.23 GB）除以该 case 的均值延迟。H13 的 K1 packed 从它保留的窗口按同一方法重算，平均延迟与吞吐与 H13 原记录相同。

  | | dfloat11 | packed K0（本次） | packed K1（H13） | 论文（L40S） |
  | --- | --- | --- | --- | --- |
  | 平均延迟（ms） | 3.90 ± 0.20 | 9.68 ± 0.41 | 8.75 ± 0.35 | 3.07 ± 0.14 |
  | P99（ms） | 4.11 ± 0.21 | 9.78 ± 0.41 | 8.80 ± 0.36 | 3.13 ± 0.14 |
  | 吞吐（GB/s） | 316.5 ± 2.5 | 127.4 ± 2.3 | 140.8 ± 2.6 | 401.9 ± 0.8 |
  | 各 case 5 进程均值的最大 SD（ms） | 0.043 | 0.012 | 0.016 | |

  同场配对（第 i 个 packed 进程对第 i 个 dfloat11 进程）：dfloat11 比 K0 快 2.42–2.66 倍，64 case 几何平均 2.485 倍，64 个配对降幅的 95% t 区间（df 4）都在 0 以上，最低 58.1%。与 H13 的 K1 按 case 均值比（同一张卡，不配对）：快 2.19–2.45 倍，几何平均 2.247 倍。本次 K0 比 H13 的 K1 慢 8.5%–12.0%（均值 10.6%），大于 H11/H12 中两者 5.7%–7.9% 的差；H13 用的是另一个计时脚本（`results/mixtral_full_next_20261031.ED7Tasu1/bulk/worker.py`），这部分差异没有拆开。10 个进程各自 64 case 的平均延迟，packed 为 9.679–9.684 ms，dfloat11 为 3.894–3.901 ms，不随运行顺序变化。

  dfloat11 的窗口在每个 case 内逐渐变慢：前 7 窗持平，此后逐窗上升，第 19 窗比前 5 窗均值慢 8.8%；后 5 窗对前 5 窗之比在 5 个进程 × 64 case 上为 1.037–1.118（均值 1.081）。packed 没有这个现象（0.988–1.007），它的最大窗口是第 0 窗。因此 dfloat11 的 P99 比均值高 5.5%，packed 只高 1.0%。只用前 5 窗算，dfloat11 为 3.77 ± 0.18 ms、326.7 GB/s。原因没有查，可能是持续高访存负载下 GPU 降频，要在解码时同时采频率和功耗才能确认。

  论文的 401.9 GB/s 是我们 316.5 GB/s 的 1.27 倍（只用前 5 窗为 1.23 倍），L40S 与 A40 的显存带宽之比为 864/696 = 1.24。

  存储（64 case 均值；H13 与本次 packed 的容器和 GPU source 字节逐个相同）：只算 FMBF 容器节省 33.73%；packed 的 GPU source 节省 32.16%，其中 chunk 偏移、解码树和两张 10 bit 前缀表占原始数据的 1.57%，dfloat11 不读它们；dfloat11 的索引（分级查找表、每段 gap、每 block 起点）占原始数据的 1.29%。本次 dfloat11 的 source 两者都带，节省 30.87%；只算 dfloat11 用到的部分（符号尾数、码流、错误标志加它的索引）节省 32.44%（论文 32.4%）。各部分由 `aggregate.py` 从每个投影的 `device_source_bytes` 按分配公式反推，解码树节点数与查找表张数都核对为整数。
- 记录：`results/decoder-dfloat11/d11-r1.mJR3syjO/fetch.WBGuhqdV/`（`summary.json`、`cases.csv` 为 `aggregate.py` 的输出）

### H34 dfloat11 接入引擎后的首点计时与逐层计时（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-11-18 12:55 UTC 起，服务器；原生库构建与回归在 A40 GPU 1（UUID `e81a0988`），计时在 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H22
- 内容与方法：引擎的压缩源改为只走 H33 的 dfloat11 解码路径（commit `704db6c`）。每个投影只上传符号尾数、码流、查找表、每 64 bit 码流段的 gap、每 512 段（一个 block）的起点与错误标志，不再上传 packed 用的 chunk 偏移、解码树与两张 10 bit 前缀表；gap 与 block 起点在 CPU 解码时一并生成，创建压缩源时不用 GPU 建索引。显存核算公式随之改为只由容器字节与元素数算出，按 B 的放置 rank 0 / rank 1 的压缩源比 H31 少 100.5 / 110.3 MiB，H 的两个 rank 各少约 105.3 MiB。计时协议同 H31 r4，每臂 5 次正式运行，配对内先后交替，第一对跑完后做与 H31 相同的资格核对；10 个正式槽都按 H32 的口径开逐层计时。KV（5,900 MiB/rank）、运行时预留、主机内存绑定（rank 0 节点 7、rank 1 节点 4）、请求与采样都与 H31 r4 相同，两臂只换了解码器；dfloat11 解出的权重与 packed 逐位相同，预期各槽输出哈希与 H31 r4 一致。
- 超参、种子、环境：同 H31 r4
- 原生库构建：`results/decoder-dfloat11/engine-native.KMrwmwDx`，commit `704db6c`，交付包 SHA256 `317c09eaf425c6ec57d04bd9ed6697a5c9a8b80c97eb244193ce5a507e6a989c`。服务器以 `sm_86`、K1 开关构建 CPU 编解码库与 dfloat11 扩展库，扩展库与 H31 用的旧扩展库一样链接 conda 环境的 `libcudart.so.13`。GPU 1 上 46 项回归通过（含新增的引擎压缩源测试），引擎压缩源测试的 memcheck 0 错误、racecheck 0 hazard。CPU 编解码库 `0e8a4abdd6fce7499ab44d99987661ef90f54cc2b1f9393a762b76d3a3fac937`（15,192 B），扩展库 `5c31c41606de243d65194824f08975136dc418816c469465bf03e15fc5116031`（272,064 B），都在 `/home/bks-agent/fluxmoe-runs/decoder-engine-native.KMrwmwDx/native/`。结果包 SHA256 `35666a3dfc2ed974efa9834df51940032873cae29d1dc03f74ca9856463b0ce0`。
- 计时输入：由 `results/timing-first-point/d11-r1.HvkjSWvq/make_inputs.py` 从 r4 的输入生成。两臂策略按新核算重新生成，点配置只更新策略哈希、预算账本与状态，SHORT_REUSE 换上新构建的两个库，驱动中 SHORT_REUSE 的哈希随之更新（commit `42fba87`）。点配置 SHA256 `cd3647eee07aec71e3fcffa4d824058c19213768fa8f9e9a89e295db46da882f`。
- 各次运行：
  - r1 `results/timing-first-point/d11-r1.HvkjSWvq`，commit `42fba87`，交付包 SHA256 `1d19831b4f5c7f4cb885801173c527e41bb36a3174fd076b371d4aed9232aa10`：12:58:36 UTC 启动后立即开始 Q1-H。此时 GPU 3/4 上有另一用户的 sglang 服务（每卡约 37 GB），vLLM 启动时空闲显存只有 6.23 GiB，不足 90% 预算而退出，没有计时数据，sglang 不受影响。RUN.sh 的空闲检查是 `nvidia-smi … | grep -qE` 且开着 pipefail：匹配到两行以上时 grep 读到第一行就退出，nvidia-smi 写下一行时收到 SIGPIPE（退出码 141），整条管道非零而被当成空闲。H32 启动时只有一个占用进程，没有触发。结果包 SHA256 `07290a56cb2869d861deedec813f980df6ff50aa39f66058b103d5b4f35e1833`。
  - r2 `results/timing-first-point/d11-r2.8SnEAStj`，commit `42fba87`，交付包 SHA256 `3646da4344febb24e4db721662044399183f095c10dc797ca67f7de75a64d355`：代码与输入同 r1，空闲检查改为先取完整的 nvidia-smi 输出再匹配，nvidia-smi 本身失败则停止。11-19 00:45:55 UTC 启动，空闲检查通过后开始 Q1-H；同一时刻另一用户在 GPU 3/4 上新起了 sglang 服务（约 00:45:50 启动，检查时还没有建立 CUDA 上下文）。Q1-H 加载权重时由助手手动停止，避免两边争用显存，sglang 不受影响，没有计时数据。结果包 SHA256 `89cc43052cd0c890a509f84dc3462962d619ecbb3aaaedce31e5d056667b57ac`。
  - r3 `results/timing-first-point/d11-r3.oeYa2O5h`，commit `42fba87`，交付包 SHA256 `98d3613352029e30574f623e88256a41d0c48702b860e2b580df00501798cdbd`：代码与输入同 r1。对照论文 §6.1 重新核对后去掉 Q1 资格槽（论文没有这一步），改为第一对正式运行 F1-H、F1-B 跑完后做同样的资格核对再继续；10 个正式槽都开逐层计时，不再单跑 L-H、L-B（H32 中开逐层计时的两臂前向都落在 r4 同臂 5 次的范围内）。每槽开始前要求四张 A40 连续 10 分钟（每分钟查一次）没有计算进程；运行全程每 30 秒把各卡的计算进程记入 `gpu-apps.log`。11-19 01:00:08 UTC 启动，此时 GPU 3/4 上仍有另一用户的 sglang，等待空闲。08:18:40 开始 F1-H，09:07:45 完成，运行期间四张 A40 上只有本运行的两个 worker。F1-B 09:16:46 开始，09:28:53 进入推理；09:32 同账号下另一项目（`/home/bks-agent/projects/moe-kv-oracle-a40-20261111`）在 GPU 1 上起了 sglang 测量，其启动脚本只检查 GPU 1 本身是否空闲。约 09:42 服务器因维护停机，09:53 重启，`gpu-apps.log` 最后落盘于 09:42:03，F1-B 没有输出。F1-H 的 32 个请求输出哈希与 r4 的 H 臂全部相同，吞吐 59.06 token/s（r4 H 5 次为 43.31–43.34），纯解码前向 414.9 ms（r4 为 566.9–567.2），TTFT 593.9 ms，TPOT 444.5 ms。结果在 `d11-r3.oeYa2O5h/fetch.MJF1S7Ko/`，结果包 SHA256 `7c90f2493e3f2ae37de196e95702bb057a78fe5b5409c76c9f00af20d5ba4622`。
  - r4 `results/timing-first-point/d11-r4.Eb0ERyP4`，commit `42fba87`，交付包 SHA256 `98d3613352029e30574f623e88256a41d0c48702b860e2b580df00501798cdbd`（与 r3 逐字节相同）：维护重启后内核与驱动（595.80）未变，11-19 09:59:29 UTC 启动，F1-H 10:23:31 开始，F5-B 19:11:22 结束。结果包 SHA256 `569a2089857094ce50394d61f2b0f7cbf882669c1151c718a63e7fd61a528eac`。
- 结果（r4）：10 个槽都正常完成，每槽 5,297 步（纯解码 5,294 步），推理期各 2 次 Triton JIT；每槽运行期间各卡上只有本槽的两个 worker（每槽 76–105 次采样）。F1-H 与 F1-B 资格核对通过：调度完全相同，131,072 个输出 token 逐个相同。8 个槽的 32 个请求输出哈希与 H31 r4 全部相同；F2-H、F3-H 在第 4,096 步就调度了请求 25（恢复时重算 16 个 token），其余槽到第 4,097 步才调度它，此后批内组成不同，请求 27、30 从第 3,329、3,398 个输出 token 起不同，两槽彼此逐 token 相同。这是 H31 r1 中见过的 host-KV 异步恢复造成的调度差异，第 4,096 步之前两者的调度与输出逐个相同。汇总方法同 H31 r4。

  | | H 均值 [95% CI] | B 均值 [95% CI] | 配对差 B − H [95% CI] | H31 r4（packed）H / B |
  | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 59.02 [58.97, 59.07] | 79.90 [75.19, 84.61] | +20.88 [16.13, 25.63] | 43.32 / 62.96 |
  | 平均 TTFT（ms） | 594.6 [594.0, 595.2] | 427.9 [425.8, 429.9] | −166.8 [−168.9, −164.6] | 745.8 / 584.5 |
  | 平均 TPOT（ms） | 444.90 [444.49, 445.32] | 327.14 [306.24, 348.03] | −117.77 [−138.97, −96.56] | 604.84 / 418.80 |
  | 纯解码步前向（ms） | 414.97 [414.78, 415.16] | 306.02 [286.50, 325.54] | −108.95 [−128.57, −89.33] | 567.01 / 388.77 |
  | 纯解码步平均 Bact | 24.75 | 24.75 | 0 | 24.75 / 24.75 |
  | 加载 / 预热（s） | 661–884 / 14 | 637–732 / 10–11 | | |

  按配对差均值除以 H 均值，B 的吞吐高 35.4%，TTFT、TPOT、纯解码前向分别低 28.0%、26.5%、26.3%（H31 r4 为 +45.3%、−21.6%、−30.8%、−31.4%）。与 H31 r4 相比，H 的前向少 152.0 ms，B 少 82.7 ms。H 5 次前向在 414.8–415.2 ms 之间；B 的波动全部来自 F4-B，它的前向为 334.1 ms，其余 4 次为 298.8–299.1 ms，只用这 4 次时 B 的前向为 299.0 ms，比 H 低 27.9%。F4-B 的 rank 0 每层 CPU 卸载在整次运行中都是 10.4 ms（其余 B 槽 9.3 ms），32 层一致变慢，前后段没有差别，合 22.6 GB/s，每步 stall 110.5 ms（其余 74.6–75.0 ms）。F5-B 的 rank 1 每层 CPU 卸载也变慢（6.2 对 4.9 ms），但 rank 1 没有 stall，前向不受影响。原因没有查明：这两个 rank 的主机内存分布与其他槽不同（F4-B rank 0 有 4.3 GiB 在 socket 0 的节点 0、3，F5-B rank 1 有 4.4 GiB 在节点 3），但 F1-B 的 rank 0 在节点 3 上也有 2.7 GiB，CPU 卸载并没有变慢。

  纯解码步逐层物化（ms，5 次运行的全部样本合并，均值 ± 总体 SD；H32 为 packed 的单槽结果；论文为表 4 的 \(B_{cfg}=32\)）：

  | | B | H32 B | 论文 FluxMoE | H | H32 H | 论文 FluxMoE-H |
  | --- | --- | --- | --- | --- | --- | --- |
  | CPU 卸载 | 7.32 ± 2.25（rank 0 9.50，rank 1 5.13） | 7.42 | 15.37 | 79.32 ± 8.80 | 79.36 | 126.10 |
  | 解压 | 4.18 ± 0.27 | 10.11 | 3.12 | 4.71 ± 0.15 | 10.76 | 3.50 |
  | E2E 物化 | 10.80 ± 5.66（rank 0 16.30，rank 1 5.30） | 10.47 | 28.13 | C 96.02 ± 12.89，D 4.84 ± 0.76 | C 96.04，D 11.07 | C 200.74，D 3.51 |
  | 无 stall 窗口 | 13.75 ± 1.47 | 21.24 | 21.19 | C 48.38 ± 36.68，D 11.99 ± 1.34 | C 48.44，D 22.82 | C 100.30，D 13.46 |
  | 每层平均 stall | 1.28（rank 0 2.56，rank 1 0） | 0.002 | 7.72 | 5.95 | 5.95 | 13.05 |
  | 每步 stall | 41.0 ± 43.5（rank 0 82.0，rank 1 0） | 0.07 | 约 247 | 190.56 ± 8.89 | 190.42 | 约 418 |

  运行中的解压为每层 4.2–4.7 ms，H33 单独测的是 3.90 ms。H 的 CPU 层（28–31）与 H32 相同：CPU 卸载、E2E 和 stall 都没变，每层 stall 为 76.2、19.1、76.1、19.2 ms；压缩层的窗口从 22.8 降到 12.0 ms，E2E 从 11.07 降到 4.84 ms，H 前向少的 152 ms 全部来自 28 个压缩层。B 的 rank 1 每层拷一个 down（112 MiB），从不 stall；rank 0 每层拷一个 gate_up（224 MiB，正常槽 9.3 ms，合 25.3 GB/s），E2E 15.9 ms 长于 13.5 ms 的窗口，每层都有 stall（第 1–30 层 2.0–2.6 ms，第 0 层 1.6 ms，第 31 层 6.1 ms）。B 正常槽的前向 299.0 ms 与 rank 0 的 32 次拷贝之和（约 297 ms）相当，即 B 已受 rank 0 的 PCIe 带宽限制：每步 7 GiB，接近两卡同时拷贝的 26.7 GB/s。两臂去掉 stall 后都约 224 ms（H 415.0 − 190.6，B 299.0 − 74.9），前向之差就是 stall 之差。
- 记录：`results/timing-first-point/d11-r4.Eb0ERyP4/fetch.pWvqT0xV/`，`summary.json` 为 `d11-r4.Eb0ERyP4/aggregate.py` 的汇总输出，逐层逐步数据在各槽的 `layers.json`

### H35 B_cfg 扫描：B_cfg=64、输出 4096（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-11-20 05:33 UTC 起，服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：模型同 H22。请求清单由 `python -m fluxmoe.tp2pp1.freeze_requests 64 4096 <首点清单源目录> <输出>` 生成：ShareGPT 源、tokenizer、chat template 与种子 `M-A40-P32-L4096-HB-ShareGPT-v1` 都同首点，按 prompt token 数分层的名额为首点的 2 倍（16–31、32–63、64–95、128–192 各 20、28、14、2 条），同一种子下层内按同一顺序取，因此包含首点的全部 32 条 prompt。prompt 长度 16–170，均值 48.2；全部请求的完整历史为每 rank 16,611 块（每块 16 token、1 MiB/rank）。清单 SHA256 `3ae091dd8dd2530c1b5ad3186b203f0ad59d033c2462465a8285b12f00bc1853`。同一脚本取 64 改为 32 时输出与首点清单逐字节相同。
- 内容与方法：图 5、图 6(b) 的 B_cfg 扫描点，并按表 5 的口径记逐层物化。协议同 H34：每臂 5 次正式运行，配对内先后交替，第一对跑完后做资格核对，每槽都开逐层计时。与 H34 相比只改三项：请求清单换成上述 64 条；`max_num_seqs` 取 B_cfg=64；host-KV 取能放下全部计时请求完整历史和预热请求的最小整 GiB，为每 rank 17 GiB（聚合 34 GiB，17,408 块/rank），运行中不会写满、不会淘汰。GPU KV 5,900 MiB/rank、运行时预留、主机内存绑定（rank 0 节点 7、rank 1 节点 4）、`max_num_batched_tokens` 8192、采样（温度 0、固定输出、种子 27415）与 dfloat11 原生库都与 H34 相同；两臂策略只有 host-KV 字段变化，GPU 预算账本与 H34 相同。论文 512 GB 的 host-KV 在这个负载下同样不会满。
- 超参、种子、环境：同 H34
- 代码与输入：commit `2b617a1`，计时入口的请求数、输出长度与 host-KV 大小改由点配置决定；点配置由 `python -m fluxmoe.tp2pp1.sweep_point <H34 输入> <清单> <cache512 清单> <输出>` 生成，点配置 SHA256 `f37dd0bd5c8a89e258084e8bc833912cd8b79c9699c47376b9629ab0c752a9cf`。
- 各次运行：
  - r1 `results/timing-sweep/P64-L4096-r1.ez57Vnov`，commit `2b617a1`，交付包 SHA256 `b283d102f69fe0e3b95d10393a947582385911308476286d9a0ee40629968c10`：11-20 05:33:45 UTC 启动，F1-H 05:42:46 开始，F5-B 23:01:14 结束。F2-H 结束后另一用户在 GPU 3/4 上接连跑 sglang（10:24–15:48，每次 21–40 分钟，间隔不到 1 分钟），第三对等到 15:57 才开始。结果包 SHA256 `c9c49a1c1ed727a23905a10300a7f1cd053f7f5721ee9f7725a23432d3723421`。
- 结果（r1）：10 个槽都正常完成，H 每槽 8,209 步（纯解码 8,194 步），B 8,209–8,210 步（纯解码 8,184–8,185 步），推理期各 3 次 Triton JIT；每槽运行期间各卡上只有本槽的两个 worker。F1-H 与 F1-B 资格核对通过：第 4,139 步之前调度相同，188,890 个输出 token 逐个相同。其余 8 槽与 F1-H 比，调度都在第 4,096 步分歧，此前 187,299 个输出 token 逐个相同；之后被换出再恢复的 14–17 个请求输出不同，原因同 H34（host-KV 异步恢复）。

  | | H 均值 [95% CI] | B 均值 [95% CI] | 配对差 B − H [95% CI] | H34（B_cfg=32）H / B |
  | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 75.81 [75.78, 75.84] | 99.90 [94.11, 105.69] | +24.09 [18.32, 29.87] | 59.02 / 79.90 |
  | 平均 TTFT（ms） | 815.9 [813.9, 817.8] | 679.7 [678.1, 681.2] | −136.2 [−139.2, −133.1] | 594.6 / 427.9 |
  | 平均 TPOT（ms） | 558.16 [557.93, 558.39] | 421.09 [395.69, 446.50] | −137.07 [−162.37, −111.77] | 444.90 / 327.14 |
  | 纯解码步前向（ms） | 416.28 [415.99, 416.58] | 315.43 [296.72, 334.14] | −100.85 [−119.67, −82.04] | 414.97 / 306.02 |
  | 纯解码步平均 Bact | 31.93 | 31.93 | 0 | 24.75 / 24.75 |
  | 加载 / 预热（s） | 621–719 / 14 | 681–764 / 10–11 | | |

  按配对差均值除以 H 均值，B 的吞吐高 31.8%，TTFT、TPOT、纯解码前向分别低 16.7%、24.6%、24.2%。B_cfg 从 32 加到 64，两臂的前向几乎不变（H +0.3%，B +3.1%），吞吐的增加（H ×1.28，B ×1.25）全部来自 Bact（×1.29）。Bact 受 GPU KV 限制：64 条请求在前 1,420 步全部同时解码，之后 KV（5,900 块/rank，94,400 token）写满，请求陆续换出到 host-KV，批降到 25 左右；先完成的请求腾出位置后被换出的请求恢复，批回升到 34，最后约 20% 的步数只剩个位数请求。每 10% 步数的平均批为 64.0、62.7、45.0、32.0、24.9、33.8、29.0、18.9、6.0、3.5，两臂相同。

  B 的 5 次前向为 332.0、302.9、305.2、331.8、305.3 ms，分成两组。慢的 F1-B、F4-B 中 rank 0 每层 CPU 卸载 10.3 ms（其余 9.4–9.5 ms），每步 stall 107 ms（其余 77–80 ms）；F4-B 的 rank 1 每层 CPU 卸载也慢（6.1 对 4.9–5.0 ms），但 rank 1 没有 stall。只用正常的 3 次时 B 的前向为 304.5 ms，比 H 低 26.9%。慢的两槽 rank 0 不在绑定节点上的 2.5–3.3 GiB 落在节点 3，正常的 3 槽落在节点 0（3.9–5.0 GiB）；H34 中 F1-B 的 rank 0 在节点 3 上有 2.7 GiB 却不慢，原因仍未查明。

  纯解码步逐层物化（ms，5 次运行的全部样本合并，均值 ± 总体 SD）：

  | | B | H34 B | H | H34 H |
  | --- | --- | --- | --- | --- |
  | CPU 卸载 | 7.49 ± 2.40（rank 0 9.80，rank 1 5.19） | 7.32 | 79.36 ± 8.81 | 79.32 |
  | 解压 | 4.20 ± 0.27 | 4.18 | 4.76 ± 0.17 | 4.71 |
  | E2E 物化 | 11.14 ± 5.96（rank 0 16.91，rank 1 5.36） | 10.80 | C 96.09 ± 12.91，D 4.89 ± 0.77 | C 96.02，D 4.84 |
  | 无 stall 窗口 | 14.11 ± 1.61 | 13.75 | C 48.48 ± 36.71，D 12.10 ± 1.34 | C 48.38，D 11.99 |
  | 每层平均 stall | 1.41（rank 0 2.82，rank 1 0） | 1.28 | 5.95 | 5.95 |
  | 每步 stall | 45.1 ± 47.3（rank 0 90.1，rank 1 0） | 41.0 | 190.44 ± 8.89 | 190.56 |

  每层物化与 H34 基本相同：Bact 多 7，B 的窗口只长 0.36 ms。B 的每层平均 stall 比 H 少 76.3%（论文 B_cfg 64/128 为 39.8–44.8%）；rank 0 第 0–30 层每层 stall 2.2–2.9 ms，第 31 层 6.0 ms，rank 1 从不 stall。H 的 stall 仍全在 CPU 层，第 28–31 层每层 76.1、19.1、76.2、19.1 ms。

  每个 rank 的主机内存（运行结束时 worker 进程在各 NUMA 节点上的驻留量之和）：H 86.9–87.4 GiB，B 的 rank 0 88.5–89.4 GiB、rank 1 84.5–85.3 GiB，比 H34（H 70.9–71.4，B 73.0–73.4 / 69.0–69.3）多约 16 GiB，全部来自 host-KV。vLLM 为 32 层各分配一个 pinned 张量，torch 2.13 的 pinned 分配器默认把每次分配向上取整到 2 的幂：这里每层 544 MiB，实占 1 GiB，host-KV 实占 32 GiB/rank；H34 每层 384 MiB，实占 512 MiB，共 16 GiB。按这一取整核算，每 rank 的主机内存由四部分组成：加载时留在 CPU 的本 rank 全部专家原始权重 42 GiB（非 pinned，静态放置的运行中不读），host-KV，pinned 的 CPU 专家（H 6 GiB，B 的 rank 0 / rank 1 为 8 / 4 GiB，均为取整后），以及约 7 GiB 其他内存。两个点、两臂、两个 rank 的实测值都与之相差不到 0.5 GiB。
- 记录：`results/timing-sweep/P64-L4096-r1.ez57Vnov/fetch.0EwrDaTj/`，`summary.json` 为 `results/timing-sweep/aggregate.py` 的汇总输出（口径同 H34，另含输出分组、活跃批分布与主机内存），逐层逐步数据在各槽的 `layers.json`

### H36 vLLM-O 基线：首点 B_cfg=32、输出 4096（两卡 TP2/PP1/EP2）

- 时间与机器：2026-11-20 06:36 UTC 上传并启动，排在 H35 之后；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H34，请求清单与 H34 相同
- 内容与方法：论文的 vLLM-O 把前面的 MoE 层不压缩、常驻 GPU，最后几层整层放 CPU，执行第 \(i\) 层时预取第 \(i+1\) 层；CPU 专家预算与其他系统共用 12.5%，即末 4 层，论文称这是基线能放下的最小预算。按我们的显存账本（90% 预算 42.93 GB/卡、dense 1.61 GB、运行时预留 4.27 GB、每层专家 1.41 GB/卡、整层预取需要两块共用缓冲），末 4 层放 CPU 时即使 KV 为 0 也超出 5.23 GB，至少 8 层放 CPU 才放得下。为此跑两种配置：
  - O（主对照）：第 20–31 层共 12 层（37.5%）放 CPU，KV 取该布局在 90% 预算内的最大值 5,766 MiB/卡（92,256 token），与 FluxMoE、FluxMoE-H 的 5,900 MiB 相当，比较同等 KV 下多卸载整层与压缩的代价。每卡 pinned CPU 专家 15.75 GiB。5 次正式运行。
  - O8（补充）：第 24–31 层共 8 层（25%）放 CPU，即按论文“基线能放下的最小预算”这一规则在我们平台上得到的配置，KV 只剩 390 MiB/卡（6,240 token），用来复现论文中 vLLM-O 因 KV 少而 Bact 小这一机制。每卡 pinned CPU 专家 10.5 GiB。1 次运行。

  两者都沿用同一引擎：常驻层的专家放进专用显存（BF16，加载时一次拷入），CPU 层的专家 pinned 在主机，用与 FluxMoE-H 相同的两块共用缓冲和 gate_up、down 两条拷贝流，第 \(l\) 层释放时发起第 \(l+2\) 层的拷贝，即执行第 \(l+1\) 层时拷第 \(l+2\) 层。host-KV（24 GiB）、运行时预留、主机内存绑定、调度参数、采样与逐层计时都与 H34 相同。O 与 O8 的第一次运行各与 H34 的 F1-H 做资格核对：调度分歧之前采样出的输出逐个相同。
- 超参、种子、环境：同 H34
- 代码与输入：commit `014ebbe`；输入由 `python -m fluxmoe.tp2pp1.vllm_o_point {O|O8} <H34 输入> <cache512 清单> <输出>` 生成，H/B 两臂的策略在该提交下与 H34 逐字节相同。点配置 SHA256：O `8b556021852f8762947580d30e4372a485f10c085fd8b49120fbecda8f8379f7`，O8 `562c03de0e1ea82378ee1b12e791323b4fa623041f3491bb3865fbfd04cc43f9`。
- 各次运行：
  - r1 `results/timing-vllm-o/P32-L4096-r1.1klGtAEI`，commit `014ebbe`，交付包 SHA256 `25a7f36cecb8435fadecb2b5bdd07f7c52a92eb74505aeb965bec2732a6f304d`：顺序为 F1-O、资格核对、F2-O 至 F5-O、F1-O8、O8 资格核对；RUN.sh 等 H35 的会话结束且其 done.utc 存在后才开始。11-20 06:36:32 UTC 启动，等 H35 结束后 F1-O 于 23:10:34 开始。
  - r2 `results/timing-vllm-o/P32-L4096-r2.k25e28IT`，commit `3495175`，交付包 SHA256 `08beec59ed135a0f3171f63b77bc98ecc1fb0d6885a4820d77ce34238af0d176`：只重跑 F1-O8 与 O8 资格核对，O8 点配置与 r1 相同。该提交相对 r1 去掉了分页器运行历史的条数上限，计时入口另记 pinned 分配器统计；O8 点配置不带 H37 的两项主机内存设置，主机内存与 O 一致。RUN.sh 等 H37 的会话结束且其 done.utc 存在后才开始。11-21 09:49:11 UTC 启动，15:11 UTC 随 H37 r1 停止，没有开始任何槽。
  - r3 `results/timing-vllm-o/P32-L4096-r3.FGRbWwkm`，commit `126180c`，交付包 SHA256 `63240d16b5552675df03854053829d72d5ea74cf92d32e71176aef55dbbeb78d`：内容同 r2，跟在 H37 r2 之后同样在 GPU 2/1 上跑，绑定节点 4/7，空闲等待只看这两张卡。O8 点配置由 `move_point` 从 r1 的生成，SHA256 `353a6111b67f9093ec3291b897ac26a37251a8f6ada410e7b7637bba9338c9af`。11-21 15:12:17 UTC 启动，15:26 随 H37 r2 停止，没有开始任何槽。
  - r4 `results/timing-vllm-o/P32-L4096-r4.o0y8oRtT`，commit `3495175`，交付包 SHA256 `c95e4314e775ef662d629d41c8e646184279a0bb0342bd7ef73acf3ffdafa74a`：与 r2 只差 RUN.sh 等的会话与 done.utc 换成 H37 r3 的，在 GPU 3/4 上跑。11-21 15:27:01 UTC 启动，11-22 服务器维护重启时仍在等，没有开始任何槽。
  - r5 `results/timing-vllm-o/P32-L4096-r5.IenTV3h2`，commit `3495175`，交付包 SHA256 `e1a504fc8b284f2f861abae655f97ada3550b9dffbb3c46457f7c66c9677434f`：与 r4 只差 RUN.sh 等的会话与 done.utc 换成 H37 r5 的。没有上传：GPU 预算改为 vLLM 的口径（H39）后，O 与 O8 的 KV 都要重算。
- 结果（r1，取回于 `fetch.QyCWtKVb`）：
  - O 的 5 槽都正常完成，每槽约 64 分钟，5,363 步，推理期间各卡上只有本槽的两个 worker。F1-O 与 H34 F1-H 资格核对通过：第 2,830 步之前调度相同，90,560 个输出 token 逐个相同。5 次的均值（95% CI 半宽）：吞吐 36.862（±0.012）tok/s，TTFT 728.0（±1.9）ms，TPOT 701.75（±0.24）ms，解码前向 659.24（±0.22）ms/步，Bact 24.445。H34 同负载下 H 为 59.02 tok/s、前向 414.97 ms，B 为 79.90 tok/s、前向 306.02 ms，即 FluxMoE 的吞吐是 vLLM-O 的 2.17 倍，FluxMoE-H 是 1.60 倍。Bact 比 H34 的 24.75 略小，是因为 KV 少了 134 MiB/卡。每 rank 在绑定节点上的主机内存约 78 GiB。
  - F1-O8 于 07:52:49 UTC 失败，没有结果：分页器每个引擎迭代记一条运行历史，上限 20,000 条，O8 跑了 2.5 小时到达上限。O8 的 KV 每次只放得下约 2 条请求，此时正在生成的是编号 11、12 的两条（已出 3,055 和 1,840 token），总迭代数远超 2 万。O8 资格核对与 done.utc 都没有执行。
  - H38、H37 的 RUN.sh 要求本次的 done.utc 存在，随之退出，两者都没有开始任何槽。

### H37 B_cfg 扫描：B_cfg=128、输出 4096（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-11-21 09:49 UTC 上传并启动，排在 H38 之后；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：模型同 H22。请求清单由 `python -m fluxmoe.tp2pp1.freeze_requests 128 4096 <首点清单源目录> <输出>` 生成，按 prompt token 数分层的名额为首点的 4 倍（16–31、32–63、64–95、128–192 各 40、56、28、4 条），包含 H35 的全部 64 条 prompt。prompt 长度 16–170，均值 48.2；全部请求的完整历史为每 rank 33,215 块。清单 SHA256 `c7d8c3a20f34f37e9b27f88e396053861a3ddf3bbe231729ccbe099716c64008`。
- 内容与方法：协议同 H35。与 H35 相比改四项：请求清单换成上述 128 条；`max_num_seqs` 取 128；host-KV 为每 rank 34 GiB（聚合 68 GiB，34,816 块/rank），运行中不会写满；主机内存另设两项（主机内存的组成见 H35 结果）：
  - 大于 64 MiB 的 pinned 分配不按 2 的幂取整、释放时不缓存，即 worker 环境 `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:64,pinned_max_cached_size_mb:64`。host-KV 每层 1,088 MiB，取整时每 rank 实占 64 GiB。缓存也要关掉，因为 torch 的 pinned 空闲表按 2 的幂分桶取块、不核对块的大小。CPU 专家（224 / 112 MiB）随之不再取整。
  - 加载器建好静态放置后、引擎分配 host-KV 之前，把留在 CPU 的本 rank 全部专家原始权重（42 GiB，非 pinned）的存储缩为 0。它们只在动态改放置与拆卸恢复时用，静态放置的运行中不读。加载器日志的 `CPU_expert_backups_release` 段记有前后的 VmRSS。

  预计每 rank 主机内存约 45–48 GiB（H35 为 85–89 GiB）。两项设置只改变没有被读取的内存，计时路径上的拷贝不变，H38 在 B_cfg=64 上检验这一点。另在计时请求前后各记一次 torch pinned 分配器的统计（`torch.cuda.host_memory_stats()`）：`num_host_alloc` 前后相同即计时窗口内没有新的 cudaHostAlloc，`allocated_bytes` 给出 pinned 实占量。GPU KV、运行时预留、主机内存绑定、`max_num_batched_tokens`、采样与 dfloat11 原生库都与 H34 相同；两臂策略只有 host-KV 字段变化。

  为查 B 的慢槽（H34、H35 中 rank 0 的 H2D 在个别槽里整槽慢约 11%，第 0–28 层一律变慢，从运行开始持续到结束；rank 1 也有慢槽，但它从不 stall，不影响前向），本点另加两项观测，都不在计时窗口内：
  - 每槽在等 GPU 空闲之后、引擎启动之前，以及引擎退出之后，各跑一次 `python -m fluxmoe.tp2pp1.h2d_probe`。每卡一个新进程，按点配置绑定主机内存节点，分配与该卡 B 臂 CPU 专家同样大小和个数的 pinned buffer（rank 0 为 32 个 224 MiB，rank 1 为 32 个 112 MiB），在一条 stream 上逐个拷到 GPU，各拷 10 遍并记每次拷贝的耗时，依次测 rank 0 单独、rank 1 单独、两卡同时。探测与引擎同慢说明是系统状态，只有引擎慢说明与引擎实例的内存分配有关。
  - 全程每 30 秒记两卡的 PCIe 当前代数与宽度、SM 与显存时钟、温度、功耗与降频原因（`gpu-telemetry.log`）。
- 超参、种子、环境：同 H34
- 代码与输入：commit `3495175`，扫描点的点配置带上述两项主机内存设置，由计时入口与加载器执行，计时入口记 pinned 分配器统计，分页器的运行历史不设条数上限；点配置由 `python -m fluxmoe.tp2pp1.sweep_point <H34 输入> <清单> <cache512 清单> <输出>` 生成，SHA256 `d33a3eacd22a895034528ca45acbd1d710cf6878a4e7b699875ae7a17a36fca5`。
- 各次运行：
  - r1 `results/timing-sweep/P128-L4096-r1.vKk9KyYp`，commit `3495175`，交付包 SHA256 `4977465af4e7b4c890bdb828c80d1eb5823c280392e244299e9500e3214d3b5b`：槽的顺序与资格核对同 H35；RUN.sh 等 H38 的会话结束且其 done.utc 存在后才开始。11-21 09:49:05 UTC 启动。H2D 探测事先在 H38 的 F1-H 结束后、F1-B 开始前（09:47:55 起 36 秒）用本点配置在 GPU 3/4 上试跑过一次：pinned buffer 全在绑定节点上；rank 0 单独时每次拷贝中位数 8.80 ms（26.7 GB/s），但有偶发长尾（最大 38 ms），因此结果另存每次拷贝的耗时。11-21 15:11 UTC 停止，没有开始任何槽：H38 结束后另一用户的 sglang 交替占用 GPU 1 与 GPU 3，四卡一直凑不满 10 分钟空闲。
  - GPU 1/2 能否替代 3/4 的 H2D 探测（11-21 14:29 UTC 起约 1 分钟，H37 等 GPU 3 空闲期间）：四张卡都在第二路 CPU 上，GPU 3、4 挂在 NUMA 节点 5、4，GPU 1、2 挂在节点 7、6，其中节点 5、6 没有内存，同一路内节点间距离都是 12。按镜像绑定，rank 0 用 GPU 2、主机内存节点 4，rank 1 用 GPU 1、节点 7，路径与 3/4 一一对应。探测代码为 `3495175` 的 `h2d_probe`，只把 GPU UUID 改由环境变量给出，连跑两次。rank 0 每次拷贝的中位数为 8.79–8.80 ms，与 3/4 相同，长尾也相近（p99 16.6–21.1 ms）。rank 1 没测干净：另一用户 14:28 在 GPU 1 上启动了 sglang，第二次两卡同时测时 rank 1 的中位数从 4.6 ms 升到 8.8 ms。15:06 GPU 1 再次空出（GPU 3 仍被占用）时补测一次：rank 1 单独与两卡同时的中位数为 4.70、4.81 ms（112 MiB，约 25 GB/s），rank 0 仍为 8.80 ms。记录在 `results/h2d-probe/gpu21.hylLqEJo/`（第三次为 `gpu21-run3.json`），结果包 SHA256 `10bf7078531311bc7b260157db3916b2e02dc04f64b4fdf378fd33e09cd949b6`。
  - r2 `results/timing-sweep/P128-L4096-r2.HvXOF01l`，commit `126180c`，交付包 SHA256 `13630054a9aac5e09fadc91e2d3ec6118282c92a2040850c7a18a00543ef63ef`：按上一条的镜像绑定在 GPU 2/1 上跑（rank 0 用 GPU 2、主机内存节点 4，rank 1 用 GPU 1、节点 7）。该提交让计时入口与 H2D 探测的卡对取自点配置（未给时仍为 GPU 3/4），其余代码与 `3495175` 相同。点配置由 `python -m fluxmoe.tp2pp1.move_point <r1 点配置> <输出> <GPU 2 UUID>,<GPU 1 UUID> 4,7` 生成，与 r1 只差卡对与绑定节点，SHA256 `210046e2029dc05a538d08ca666a1dd994bb4ab2594c04d27447ecb888eaae93`。空闲等待改为本对两张卡连续 10 分钟没有计算进程，另一对卡上的进程不等，照常记在 gpu-apps.log；遥测记 GPU 1/2。槽的顺序与资格核对同 r1。11-21 15:12:16 UTC 启动。等满 10 分钟空闲后，H2D 探测正常完成，F1-H 于 15:21:51 开始加载；rank 1（绑定节点 7）读检查点 7 秒后被系统的 OOM killer 杀掉（用户 cgroup 的 `memory.events` 记有 `oom_kill`），会话随之结束，没有结果。当时另一用户的 sglang（hicache 实验，每轮重启一次）在节点 7 上占着不可回收的内存：15:24 新一轮的 scheduler 启动 1 分钟后就在节点 7 上占了 73.3 GiB，节点 7 的 FilePages 为 75.6 GiB。本点每 rank 在绑定节点上加载时约需 49 GiB。O8 r3 等的是 r2 的 done.utc，随之停止。换回 3/4 时 rank 0 同样绑节点 7，节点 7 的内存冲突照旧，靠等四卡都空闲 10 分钟避开对方的任务。
  - r3 `results/timing-sweep/P128-L4096-r3.J459QhHv`：交付包与 r1 逐字节相同（commit `3495175`，SHA256 `4977465af4e7b4c890bdb828c80d1eb5823c280392e244299e9500e3214d3b5b`），回到 GPU 3/4，等四张 A40 都空闲 10 分钟。11-21 15:27:01 UTC 启动。F1–F3 于 17:22–03:31 跑完，资格核对通过；之后另一用户在 GPU 1、2 上轮流起 sglang，F4 一直在等。
    - 空闲等待只管槽的开始，槽内别的卡上的任务照常记在 gpu-apps.log。F3-B（02:11–03:31）的后半段，另一用户于 02:47–03:25 在 GPU 1、02:51–03:30 在 GPU 2 上跑任务，其余槽内只有本点的进程。三个 B 槽的步序列相同，按步号逐步对比：02:47 以前 F3-B 与 F1-B、F2-B 的步间隔和两 rank 前向耗时之比的中位数都在 0.999–1.001；02:46–02:48 这一档降到 0.98，并一直保持到 03:24，GPU 1 的任务结束后（03:26 起）回到约 0.99。也就是说，对方的任务在跑时，F3-B 每步快约 2%，整槽吞吐 128.88 tok/s，F1-B、F2-B 为 127.29、127.43。同期 GPU 3/4 的 SM、显存时钟和降频原因没有变化，原因在主机侧。H 槽都没有遇到这种重叠：F1–F3 的 H 为 93.26、93.45、93.47 tok/s。F3 由 r4 补跑的一对替换。
    - F4-B 11-22 05:33 UTC 开始，06:47 UTC 服务器维护重启时还在推理，没有结果，F4-H、F5 没有开始。服务器 07:29 UTC 起来后换到内网地址 10.100.100.45、端口 22（主机密钥不变），旧地址不再可达，12-05 才重新连上。期间 11-24 有人把 `/home/bks-agent` 下的大目录迁到 `/data/bks-agent`，原处留符号链接，r3 的 6 个槽目录也在其中；`OPS.sh` 的 fetch 改为跟随符号链接（`find -L`、`tar -h`）后取回，6 槽各 16 个文件。结果在 `fetch.s90H8XNG`，结果包 SHA256 `99d48c3baff110290b221324a712fe48a01a46dec0000e255effdef48adb72aa`。
  - r4 `results/timing-sweep/P128-L4096-r4.f3vt8WRl`，commit `3495175`，交付包 SHA256 `91f1c418ea4c0cb81a5c04bd51bfd10bdb4fb6c2e0e90b80bdbd6f48d73b26de`：补跑一对 F6，与 F3 同为先 H 后 B，本点汇总用 r3 的 F1、F2、F4、F5 与 F6。与 r3 只差 RUN.sh：不做资格核对，等 O8 r4 的会话结束且 r3 的 done.utc 存在后才开始。11-22 04:51:39 UTC 启动，服务器重启时仍在等，没有开始任何槽。
  - r5 `results/timing-sweep/P128-L4096-r5.HM6KrgTh`，commit `3495175`，交付包 SHA256 `312675d3d32a9dddb34ace7624ca8a8566f7dd72581bd509cb40242dcca80625`：续跑 r3 余下的槽并补跑 F6，与 r3 只差 RUN.sh：依次跑 F4-B、F4-H、F5-H、F5-B、F6-H、F6-B，不做资格核对，不等别的会话。没有上传：B 的放置与 GPU 预算口径改动（H39）后本点在新设置下重跑。

### H38 B_cfg=64 新主机内存设置复核（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-11-21 08:31 UTC 上传并启动，排在 H37 之前；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H35，请求清单与 H35 逐字节相同
- 内容与方法：H37 起扫描点用两项新的主机内存设置，B_cfg=32、64 是旧设置下跑的。为了把新旧点画在同一张图上，在新设置下重跑 H35 这一点（旧设置下主机内存离上限最近的点），检验三件事：
  1. 输出：F1-H 与 H35 的 F1-H 用 `qualify` 核对，调度分歧之前采样出的输出逐个相同，即释放的原始权重没有被读到；F1-H 与 F1-B 照常做资格核对。
  2. 性能：H 在 H35 的 5 次纯解码前向为 415.89–416.49 ms（SD 0.24 ms），吞吐 75.78–75.84 token/s，用它判断有无系统性偏移，H38 的两次 H 须落在这一范围的 ±0.25% 内。B 在 H35 分快慢两组（前向 302.9–305.3 与 331.8–332.0 ms）；H34 的 B_cfg=32 主机内存离上限很远，同样有一次慢槽，所以慢槽不是内存压力造成的，两次运行也判断不了慢组会不会消失。H38 的每次 B 须落在其中一组的 ±0.5% 内。逐层物化同样比较。
  3. pinned 分配：计时窗口内 `num_host_alloc` 不变；`allocated_bytes` 等于不取整的 host-KV 与 CPU 专家之和加少量小块（超过 64 MiB 的块也经过这一统计，分配与销毁时都计数）；加载器日志 `CPU_expert_backups_release` 段前后的 VmRSS 相差约 42 GiB。

  判定：三项都满足时，新设置不改变性能，B_cfg=64 保留 H35 的结果；B_cfg=32 的主机内存离上限更远，也不重跑。性能不满足时，B_cfg=32、64 都按新设置重跑。

  2 个配对，顺序 F1-H、F1-B、F2-B、F2-H，每槽记逐层物化。点配置与 H35 只差两项主机内存设置，H/B 两臂策略与 H35 逐字节相同；代码相对 H35 另有 vLLM-O 的两个提交（只把静态放置推广到 O 臂）和去掉分页器运行历史条数上限的提交。
- 超参、种子、环境：同 H34
- 代码与输入：commit `234cbb6`，点配置 SHA256 `3eaad66c2b69316f170ccb410f211a7ca9b776cf850322753c37aaca626745d8`
- 运行：`results/timing-sweep/P64-L4096-r2.EwP7Acyh`（该点的第二次运行），commit `234cbb6`，交付包 SHA256 `1cbb4c89a968fe812b5a57215ec7fe93afb3548eaa6b257dcb846a5a28b051a8`。11-21 08:31:02 UTC 启动。F1-H 与 F1-B 之间（09:47:55 起 36 秒）在 GPU 3/4 上试跑过 H37 的 H2D 探测，不在任何槽内，F1-B 的空闲等待因此顺延。此前用 `da95e0c` 的同一配置在 08:05 启动过一次，F1-H 加载时释放专家原始权重报“存储不可缩小”：加载器和分页器校验哈希时对原权重取了 numpy 视图，torch 因此把这些存储标记为不可缩小。`234cbb6` 改为对副本取视图，哈希值不变。
- 结果（取回于 `fetch.d64dDZR1`，结果包 SHA256 `f95118a5ac19920ec61cadd23f4594999f4f01b532a5a0097c92ede7e1f6efbc`）：4 槽都正常完成，F2-H 于 11-21 13:13:14 UTC 结束。步数与纯解码步数同 H35（H 8,209 / 8,194，B 8,210 / 8,185），每 10% 步数的平均批也与 H35 相同。
  1. 输出：F1-H 与 H35 的 F1-H 在第 4,096 步调度分歧，此前 187,299 个输出 token 逐个相同；F1-H 与 F1-B 在第 4,139 步之前调度相同，188,892 个 token 逐个相同。
  2. 性能：H 两次前向 416.26、416.71 ms，吞吐 75.84、75.76 token/s，F2-H 比 H35 范围的上限高 0.05%，在 ±0.25% 内；按步对比，F2-H 全程比 F1-H 慢约 0.1%。H 的逐层物化各项与 H35 相差不到 0.15%。B 两次前向 305.44、305.40 ms，都在快组：rank 0 每层 CPU 卸载 9.49 ms、无 stall 窗口 13.8 ms、每步 stall 79.7–80.0 ms，与 H35 快组的 F3-B、F5-B（9.47–9.48、13.79、79.6–79.8）相同。
  3. pinned 分配：计时开始时，两臂两个 rank 的 `allocated_bytes` 都等于不取整的 host-KV 与 CPU 专家之和再加 4.44 MiB；加载器释放原始权重时 VmRSS 每 rank 降 42.0 GiB。`num_host_alloc` 在计时窗口内从 560 增到 740，新增的 180 次分配共 6.45 MiB（平均 37 KiB），都没有释放，四槽两 rank 完全相同。两项设置只作用于大于 64 MiB 的块，这些小块的取整与缓存不变，旧设置下同样会分配。预设的“`num_host_alloc` 不变”写得过严，本意是计时窗口内没有大块 pinned 分配，这一点成立。

  每 rank 主机内存 H 29.2–29.8 GiB，B 的 rank 0 / rank 1 为 31.4–31.5 / 27.9 GiB（H35 为 85–89 GiB），即 17 GiB host-KV、不取整的 CPU 专家与约 7 GiB 其他内存。F2-H 最后约 11 分钟（13:02 起）另一用户在 GPU 1 上跑进程，GPU 1 的 NUMA 亲和是节点 7，即 rank 0 的绑定节点；按步对比，这一段 F2-H 相对 F1-H 的比值（0.9998–1.0006）不高于此前（1.0012–1.0013），没有可见影响。

  判定：新设置不改变性能，B_cfg=64 保留 H35 的结果，B_cfg=32、64 都不重跑。
- 记录：`results/timing-sweep/P64-L4096-r2.EwP7Acyh/fetch.d64dDZR1/`，`summary.json` 为 `results/timing-sweep/aggregate.py` 的汇总输出（配对数按槽数取，95% CI 用相应自由度的 t 分位数）

### H39 B 按层交替放置与 vLLM 口径的 GPU 预算：显存探测（两卡 TP2/PP1/EP2，B 臂）

- 时间与机器：交付包 2026-11-28 在本机准备，服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H34，请求清单与 H34 相同
- 内容与方法：H31–H38 的设置有两处与论文不同，都使 GPU KV 偏小（5,900 MiB/rank，32 条请求跑满需要 8,305 MiB，\(B_{cfg}=32\) 时 Bact 只有 24.75）。两处都改，此后各点在新设置下重跑。
  1. B 的放置。原来 rank 0 每层放 expert 0 的 gate_up（224 MiB）在 CPU，rank 1 每层放 expert 0 的 down（112 MiB），两卡 CPU 专家为 7 / 3.5 GiB，rank 1 压缩源 27.93 GB，GPU 余量只剩 116 MB，是两臂四个 rank 中唯一的瓶颈；H2D 也全压在 rank 0 上（H34 中 B 的前向约等于 rank 0 每步 32 次拷贝之和）。论文 §6.1 只写每层一张卡卸 gate_up、另一张卸 down，§4.2 的 CPU 目标比例按各 rank 自己的带宽算，两张相同的卡应得到相同的 CPU 字节。改为按层交替：第 \(l\) 层 rank \(r\) 卸 expert 0 的 gate_up 当且仅当 \((r+l)\) 为偶数，否则卸 down。两卡 CPU 专家各 5.25 GiB，压缩源各约 26.66 GB，与 H 相同，瓶颈变为 H 的 rank 1（余量 1,384,064,313 B）。`h2d_probe` 按同样的层序拷贝。
  2. GPU 预算口径。vLLM 0.29 在 `init_device` 中建好 CUDA 上下文、初始化 NCCL 并清空缓存后取初始显存快照，90% 预算 \(\lceil 0.9\times\text{total}\rceil\) 只扣快照之后新增的占用（权重、激活峰值等），快照时已有的占用不计入。原账本把探测到的绝对峰值占用全部记入，多扣了快照时的占用：H38 各槽 vLLM 日志的 “Initial free memory 42.85 GiB” 对应快照时每 rank 已用约 1,607 MiB，加载器第一段记录（尚未拷入任何权重）为 1,608 MiB，其中 torch 保留 22 MiB。改为：探测时同时记录 vLLM 快照（`worker.init_snapshot`）时的占用 \(U_{\text{init}}\)，运行时预留取 \(\max_{\text{rank}}(\text{峰值}-U_{\text{init}}-\text{dense}-\text{KV}-\text{两层复用块}-\text{压缩源})\)。我们的 `CUDA_MODULE_LOADING=EAGER` 让全部 kernel 模块在快照前加载；vLLM 默认的 LAZY 下，实际用到的模块在快照后加载、要计入预算，这部分差别没有单独测。
  按 `probe-r1` 的峰值加上 1,607 MiB 的快照占用估算：运行时预留约 2.41 GiB，两臂共同 GPU KV 约 8,826 MiB/rank，高于 32 条请求所需的 8,305 MiB；vLLM-O 末 12 层放 CPU 时 KV 最大约 7,373 MiB，末 8 层约 1,997 MiB，末 7 层约 653 MiB，末 6 层放不下。
  vLLM-O 沿用 H36 的两条规则，层数随之改变：主对照 O 取 KV 与 FluxMoE 最接近的末 13 层（第 19–31 层，KV 约 8,717 MiB，比 FluxMoE 少约 109 MiB，这个差与运行时预留无关），每卡 pinned CPU 专家 17.06 GiB；O8 换为放得下的最少层数，即末 7 层的 O7（第 25–31 层，KV 约 653 MiB），每卡 9.19 GiB。O7 的 KV 至少要放下一条 5,232 token 的请求（327 MiB），探测后按实测的运行时预留核对。
  探测协议同 `probe-r1`：B 臂，`max_num_batched_tokens=8192`，预热后用两条拼接 prompt（5,231 与 2,961 token）在一步内调度满 8,192 个 prefill token，记录这一段各 rank 的峰值显存与 \(U_{\text{init}}\)。探测的点配置由 `python -m fluxmoe.tp2pp1.sweep_point <H34 输入> <H34 清单> <cache512 清单> <输出>` 生成：两臂策略按新放置重算（H 与 H34 只差 host-KV 字段），KV 5,900 MiB 与运行时预留沿用 H34，host-KV 取能放下全部请求的最小值（每 rank 9 GiB），主机内存设置同 H37。点配置 SHA256 `e7ad0dbc741f18185dc8893754d7a6d5a60b09db1c33eb4a241087fd7849a942`。探测后由 `timing_point` 生成 \(B_{cfg}=32\) 的正式点配置（另三个输入文件从探测的输入复制），再由 `sweep_point`、`vllm_o_point` 生成其他点；本机用模拟的探测结果试跑过这一串，生成正常。
- 超参、种子、环境：同 H34
- 运行：`results/timing-first-point/probe-r2.eSA66SRB`，commit `065a5a7`，交付包 SHA256 `5090c717e672b89872fedec725741424b40b55812d06c052913d3fa179ffaf46`。RUN.sh 等四张 A40 连续 10 分钟没有计算进程后跑一槽 P1-B，全程每 30 秒记各卡计算进程。12-05 13:42:06 UTC 上传并启动。服务器 12-04 再次重启，内核由 H34 时的 6.8.0-138 换为 6.8.0-149，驱动仍为 595.80；检查点随 11-24 的迁移落在 `/data`（原路径为符号链接）。
- 结果（取回于 `fetch.xA447oy9`，结果包 SHA256 `a22201fec115f7bf6be903494e8278e67196405279100026aac9a623953e8d3c`）：13:51:07 开始，14:10:42 结束，两个 worker 都以 0 退出，两条 prompt 在同一步调度，共 8,192 个 token；运行期间 A40 上只有本槽的两个 worker。两 rank 的读数完全相同：快照时占用 \(U_{\text{init}}\) 为 1,686,503,424 B（1,608 MiB，vLLM 日志同为 “Initial free memory 42.85 GiB”），峰值占用 41,064,726,528 B，其中 torch 峰值保留量去掉 KV 后为 3,468,689,408 B，与 `probe-r1` 逐字节相同。运行时预留为 2,106,589,184 B/rank（2,009 MiB），比按 `probe-r1` 估算的少约 480 MiB。
  由 `timing_point … 7,4` 生成 \(B_{cfg}=32\) 的点配置：两臂共同 GPU KV 为 9,284 MiB/rank（9,734,979,584 B，148,544 token），高于 32 条请求所需的 8,305 MiB；瓶颈为 H 的 rank 1，余量 0.95 MiB。点配置 SHA256 `deeee3c6c5e02dc439707dc71368da4c2f95ea2926f1870c7e352b2081b69190`。由它生成的扫描点 \(B_{cfg}=64\)、128 的 KV 相同；vLLM-O 的 O 为 9,175 MiB，O7 为 1,111 MiB（17,776 token），高于一条请求所需的 327 MiB。O、O7 的 host-KV 与主机内存设置随之与 H/B 相同。

### H40 新设置下的首点：B_cfg=32、输出 4096（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-12-05 14:18 UTC 上传并启动，服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H34，请求清单与 H34 相同
- 内容与方法：H34 这一点在 H39 的两项设置下重跑：B 按层交替放置，GPU 预算按 vLLM 的口径，GPU KV 9,284 MiB/rank，32 条请求全部放得下。协议同 H37：每臂 5 次正式运行，配对内先后交替（F1-H F1-B F2-B F2-H …），第一对跑完后做资格核对；每槽记逐层物化，引擎启动前和退出后各做一次 H2D 探测（按 B 的新层序拷贝），全程每 30 秒记各卡计算进程和两卡的 PCIe 链路、时钟、温度与功耗。host-KV 每 rank 9 GiB（能放下全部请求的最小值），主机内存设置同 H37。
- 超参、种子、环境：同 H34；服务器内核 6.8.0-149，驱动 595.80
- 代码与输入：commit `cf67261`；点配置由 `timing_point` 按 H39 的探测生成，SHA256 `deeee3c6c5e02dc439707dc71368da4c2f95ea2926f1870c7e352b2081b69190`
- 运行：`results/timing-sweep/P32-L4096-r1.1XwBLUJ8`，交付包 SHA256 `59dc848181c3fadb12e86ec0ad90606a4d5760ca4d8c806e8d36bf699c97d783`，12-05 14:18:50 UTC 启动。F1-H 14:28:24 开始，F5-B 21:38:43 结束。
- 结果（取回于 `fetch.iqKaDzIX`，结果包 SHA256 `ee7e8518d39edebbd997ff3a821d31265e45fde5e0b52d59bfa77aafc9d4adf2`）：
  - 运行情况：10 个槽都正常完成，每槽 4,096 步（纯解码 4,095 步），32 条请求从第一步到最后一步都在批内，没有换出，每 10% 步数的平均批都是 32。每槽运行期间两张 A40 上只有本槽的两个 worker；另一用户的进程只在 GPU 0（A6000）上。
  - 资格核对与输出：F1-H 与 F1-B 资格核对通过，4,096 步调度完全相同，131,072 个输出 token 逐个相同。10 个槽的输出全部相同。与 H34 的 F1-H 相比，22 条请求的 4,096 个输出 token 全同；其余 10 条（序号 7、8、17、18、19、21、25、26、27、30）从第 2,944–4,016 个 token 起不同，因为 H34 在 KV 写满后换出请求，此后批内组成不同。

  | | H 均值 [95% CI] | B 均值 [95% CI] | 配对差 B − H [95% CI] | H34 H / B |
  | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 75.65 [75.58, 75.71] | 133.16 [133.12, 133.19] | +57.51 [57.46, 57.56] | 59.02 / 79.90 |
  | 平均 TTFT（ms） | 588.7 [587.2, 590.2] | 422.8 [421.0, 424.6] | −165.9 [−168.7, −163.2] | 594.6 / 427.9 |
  | 平均 TPOT（ms） | 422.97 [422.60, 423.33] | 240.27 [240.21, 240.33] | −182.70 [−183.02, −182.37] | 444.90 / 327.14 |
  | 纯解码步前向（ms） | 418.63 [418.27, 418.98] | 236.01 [235.94, 236.07] | −182.62 [−182.94, −182.31] | 414.97 / 306.02 |
  | 纯解码步平均 Bact | 32.00 | 32.00 | 0 | 24.75 / 24.75 |
  | 加载 / 预热（s） | 579–655 / 13.5 | 626–764 / 7.7–7.8 | | |

  - 两臂对比：按配对差均值除以 H 均值，B 的吞吐高 76.0%，TTFT、TPOT、纯解码前向分别低 28.2%、43.2%、43.6%（H34 为 +35.4%、−28.0%、−26.5%、−26.3%）。5 次前向 H 为 418.4–419.1 ms，B 为 235.9–236.1 ms，B 没有再出现 H34、H35 那样的慢槽。
  - 与 H34 相比：H 的前向只多 0.9%，吞吐 ×1.28，全部来自 Bact（×1.29）。B 的吞吐 ×1.67，除了 Bact，前向也少 70.0 ms（−22.9%）。

  纯解码步逐层物化（ms，5 次运行的全部样本合并，均值 ± 总体 SD；论文为表 4 的 \(B_{cfg}=32\)）：

  | | B | H34 B | 论文 FluxMoE | H | H34 H | 论文 FluxMoE-H |
  | --- | --- | --- | --- | --- | --- | --- |
  | CPU 卸载 | 7.09 ± 2.40（rank 0 7.08，rank 1 7.10） | 7.32 | 15.37 | 79.42 ± 8.84 | 79.32 | 126.10 |
  | 解压 | 4.21 ± 0.25 | 4.18 | 3.12 | 4.71 ± 0.16 | 4.71 | 3.50 |
  | E2E 物化 | 8.73 ± 1.83（rank 0 9.12，rank 1 8.33） | 10.80 | 28.13 | C 95.93 ± 12.82，D 4.84 ± 0.75 | C 96.02，D 4.84 | C 200.74，D 3.51 |
  | 无 stall 窗口 | 11.75 ± 1.31 | 13.75 | 21.19 | C 48.55 ± 36.70，D 12.10 ± 1.29 | C 48.38，D 11.99 | C 100.30，D 13.46 |
  | 每层平均 stall | 0.05（rank 0 0.06，rank 1 0.04） | 1.28 | 7.72 | 5.92 | 5.95 | 13.05 |
  | 每步 stall | 1.63 ± 1.09（rank 0 1.97，rank 1 1.30） | 41.0 | 约 247 | 189.51 ± 9.11 | 190.56 | 约 418 |

  - 逐层物化：
    - H 的各项与 H34 相差不到 1%。stall 仍全在 CPU 层，第 28–31 层每层 75.9、18.7、76.1、19.0 ms（rank 0）。
    - B 两卡每层交替拷 gate_up（224 MiB）和 down（112 MiB），每层 CPU 卸载平均 7.1 ms，加解压后 E2E 8.3–9.1 ms，短于 11.75 ms 的窗口。stall 只剩 rank 0 第 0 层的 1.4 ms 与两卡第 31 层的 0.2 / 1.3 ms。
    - B 每层平均 stall 比 H 少 99.2%，论文表 4 同一 \(B_{cfg}\) 为 40.8%。论文 FluxMoE 每层 CPU 卸载 15.37 ms，占 21.19 ms 窗口的 73%，E2E 28.13 ms 长于窗口；这里卸载占窗口的 60%，E2E 也短于窗口。
    - 每 rank 每步拷 5.25 GiB，32 次拷贝之和约 227 ms，占 B 前向的 96%，B 仍接近 PCIe 带宽上限。
    - 两臂去掉 stall 后，H 为 229.1 ms，B 为 234.4 ms。
  - H2D 探测：每槽前后单独拷贝的带宽为每 rank 18.7–21.2 GB/s，各槽之间没有系统性差别。
  - pinned 分配：计时开始时两臂两 rank 的 `allocated_bytes` 都等于不取整的 host-KV（9 GiB）与 CPU 专家（5.25 GiB）之和再加 2.22 MiB。`num_host_alloc` 在计时窗口内从 367 增到 395（共 30.5 KiB），10 槽两 rank 完全相同。
  - 主机内存：每 rank 20.7–21.8 GiB，即 9 GiB host-KV、5.25 GiB CPU 专家与约 7 GiB 其他内存。rank 0 全在节点 7；rank 1 有 16.0–16.7 GiB 在节点 4，4.2–5.1 GiB 在节点 7（H38 中两 rank 各有 3.8–5.0 GiB 在节点 0）。rank 1 没有 stall，H2D 也没有变慢。
  - GPU 遥测：运行期间两卡 PCIe 都是 Gen4 x16（只在槽首尾空闲时降到 Gen1），最高 67 °C、307 W，时钟事件原因只有空闲与软件功耗上限两种，同臂各槽相同。
- 记录：`results/timing-sweep/P32-L4096-r1.1XwBLUJ8/fetch.iqKaDzIX/`，`summary.json` 为 `results/timing-sweep/aggregate.py` 的汇总输出，逐层逐步数据在各槽的 `layers.json`

### H41 新设置下的 vLLM-O：B_cfg=32、输出 4096（两卡 TP2/PP1/EP2，O 与 O7）

- 时间与机器：2026-12-05 14:18 UTC 上传并启动，排在 H40 之后；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H34，请求清单与 H34 相同
- 内容与方法：引擎与协议同 H36，层数按 H39 的预算口径重定：O 放末 13 层（第 19–31 层，每卡 pinned CPU 专家 17.06 GiB），GPU KV 9,175 MiB/rank，与 H40 最接近；O7 放末 7 层（第 25–31 层，9.19 GiB），是放得下的最少层数，KV 1,111 MiB/rank。O 跑 5 次，O7 跑 1 次，每槽记逐层物化；O 与 O7 的第一次运行各与 H40 的 F1-H 做资格核对。运行时预留、host-KV 与主机内存设置都与 H40 相同。
- 超参、种子、环境：同 H40
- 代码与输入：commit `cf67261`；输入由 `vllm_o_point {O|O7} <H40 输入> …` 生成，点配置 SHA256：O `83124a73e0387938059a72c704519a80e15c06256b9571f734e0f0384213822f`，O7 `25304b98676db6399af4464acac4998d667356eb1124b0bb5a0938d298f4b17e`
- 运行：`results/timing-vllm-o/P32-L4096-r6.pEJAyWfP`，交付包 SHA256 `01e9c81313217789f69950cdc652931c8b3a6ee114eafea4469e0c7c3d19b2b7`，12-05 14:18:52 UTC 启动，等 H40 的会话结束且其 done.utc 存在后才开始。F1-O 12-05 21:52:53 开始，F1-O7 12-06 05:11:30 结束。
- 结果（取回于 `fetch.R9CDo5bx`，结果包 SHA256 `4fefe2eeb2df8fe825a40ec901801100d8a6eca682792918fe60776f40761ad6`）：
  - 运行情况：6 个槽都正常完成。O 每槽约 54 分钟，4,096 步（纯解码 4,095 步），32 条请求全程都在批内。O7 用了 2 小时 05 分，18,009 步（纯解码 17,987 步）：前 502 步 32 条都在批内，此后 KV 放不下，平均批降到 5–8，每 10% 步数的平均批依次为 20.5、6.2、5.3、6.8、5.9、8.0、6.6、6.9、4.5、2.1。O 的 5 个槽运行期间各卡上只有本槽的两个 worker，F1-O7 的情况见下面的重叠一条。
  - 资格核对与输出：F1-O 与 H40 的 F1-H 资格核对通过，4,096 步调度完全相同，131,072 个输出 token 逐个相同；O 的 5 个槽输出全部相同。F1-O7 与 H40 的 F1-H 资格核对通过：调度在第 502 步分歧，此前 16,064 个输出 token 逐个相同；分歧之后批内组成不同，全程 32 条中有 27 条的输出与 F1-H 不同。

  | | O 均值 [95% CI] | O7（1 次） | H40 H / B | H36 O（末 12 层） |
  | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 44.71 [44.68, 44.74] | 18.12 | 75.65 / 133.16 | 36.86 |
  | 平均 TTFT（ms） | 773.8 [771.3, 776.3] | 504.1 | 588.7 / 422.8 | 728.0 |
  | 平均 TPOT（ms） | 715.72 [715.29, 716.15] | 1,003.00 | 422.97 / 240.27 | 701.75 |
  | 纯解码步前向（ms） | 711.88 [711.45, 712.32] | 399.37 | 418.63 / 236.01 | 659.24 |
  | 纯解码步平均 Bact | 32.00 | 7.28 | 32.00 / 32.00 | 24.45 |
  | 加载 / 预热（s） | 222–292 / 23.0 | 216 / 13.1 | | |

  - 与 FluxMoE 比：同一负载下 B 的吞吐是 O 的 2.98 倍、O7 的 7.35 倍，H 是 O 的 1.69 倍、O7 的 4.18 倍（H36 中 B、H 是 O 的 2.17、1.60 倍）。三臂 Bact 都是 32 时，吞吐之比就是前向之比。O7 的前向比 O 短，但 KV 每卡只有 1,111 MiB，Bact 只有 7.28，复现了论文中 vLLM-O 因 KV 少而批小的机制。
  - 与 H36 比：O 的吞吐 ×1.21，Bact ×1.31，前向多 52.6 ms（×1.08），即多放 1 层到 CPU 的代价。5 次前向在 711.5–712.4 ms，各槽吞吐相差不到 0.1%。
  - 逐层物化（纯解码步，两 rank 各项相差不到 1%，取均值）：

  | | O | O7 |
  | --- | --- | --- |
  | 每层 CPU 卸载（ms） | 77.4 | 75.6 |
  | 每层 E2E 物化（ms） | 93.5 | 86.5 |
  | 每层无 stall 窗口（ms） | 46.75 | 41.11 |
  | 每层平均 stall（ms） | 46.8 | 45.4 |
  | 每步 stall（ms） | 608.2（rank 0 609.9，rank 1 606.5） | 317.9 |

    - stall 是计算流到达该层后等拷贝完成的时间，按层相加就是每步的等待。O 的前向去掉 stall 后为 103.7 ms，比 H40 中 H 的 229.1 ms 少约 125 ms，主要因为 O 的常驻层不压缩，不用解压（H 每层解压 4.7 ms）。O7 去掉 stall 后为 81.4 ms（批更小）。
    - 每步每卡要拷的 CPU 专家 O 为 13 × 1,344 MiB（18.3 GB），O7 为 7 层（9.9 GB），按前向折合 25.7、24.7 GB/s，接近 PCIe Gen4 x16 的实际上限，前向基本由整层拷贝决定。H36 的 O 折合也是 25.7 GB/s。
  - 主机内存：O 每 rank 32.9–33.6 GiB（host-KV 9 GiB、CPU 专家 17.06 GiB，其余约 7 GiB），O7 为 25.5 GiB。rank 0 全在节点 7，rank 1 另有 4.8–5.0 GiB 在节点 7，与 H40 相同。
  - F1-O7 期间的重叠：另一用户在 GPU 1、2 上断续跑了 25 个短进程（GPU 1 上 12 个，GPU 2 上 13 个），时段为 03:33–03:42、03:54–03:58、04:03–04:17、04:33–04:43 UTC，每个不到 30 秒到约 10 分钟，显存 3,506–43,706 MiB。本包不记 GPU 遥测，也没有第二次 O7 可以逐步对比，因此按批大小比较同一槽内的纯解码步间隔：有任务时段内 4,181 步，无任务时段（两侧各留 30 s 不计）其余步。批 4–12 各档的中位数之比为 0.9992–1.0017，按步数加权 1.0002，没有可见的影响（H37 的 F3-B 中对方任务在跑时快约 2%）。与用户商定保留这次结果，不重跑。
- 记录：`results/timing-vllm-o/P32-L4096-r6.pEJAyWfP/fetch.R9CDo5bx/`，`summary.json` 为 `results/timing-vllm-o/aggregate.py` 的汇总输出（含按批大小的重叠对比，单调时钟到墙钟的偏移在服务器同一次启动内实测），逐层逐步数据在各槽的 `layers.json`

### H42 新设置下的 B_cfg=64、输出 4096（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-12-05 14:18 UTC 上传并启动，排在 H41 之后；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H35，请求清单与 H35 逐字节相同
- 内容与方法：H35 这一点在 H39 的两项设置下重跑，协议同 H40。GPU KV 9,284 MiB/rank，host-KV 每 rank 17 GiB。
- 超参、种子、环境：同 H40
- 代码与输入：commit `cf67261`；点配置由 `sweep_point <H40 输入> <H35 清单> …` 生成，SHA256 `59cb6ccc095172c1d7e6191cfe5a7f7182b29abe698f64720fc6f8143315cd50`
- 运行：`results/timing-sweep/P64-L4096-r3.eh8X4apr`，交付包 SHA256 `90837410e984d3adfcc7a679c5c0faf2bc930a80de024b55b642a53f7e6f1d30`，12-05 14:18:53 UTC 启动，等 H41 的会话结束且其 done.utc 存在后才开始。F1-H 12-06 05:23:34 开始，F5-B 14:25:09 结束。
- 结果（取回于 `fetch.3H8b9vOk`，结果包 SHA256 `cf30b88494d791a4fcf139418b7605040f0f551d56356c4b8ab73f915ff28b36`）：
  - 运行情况：10 个槽都正常完成，每槽 5,927 步（纯解码 5,924 步）。GPU KV 放不下全部 64 条请求：前 2,266 步 64 条都在批内（此时约 148,000 token，正好填满 148,544 token 的 GPU KV），此后陆续换出到 host-KV，每 10% 步数的平均批依次为 64.0、64.0、64.0、63.7、54.4、44.5、37.1、25.4、18.1、7.6，两臂相同。
  - 资格核对与输出：F1-H 与 F1-B 资格核对通过，5,927 步调度完全相同，262,144 个输出 token 逐个相同。8 个槽的调度与输出与 F1-H 完全相同；F3-H、F5-H 两槽的调度从第 4,096 步起与 F1-H 不同，二者彼此相同，请求 51、55、62 分别从第 3,872、3,725、3,450 个输出 token 起与 F1-H 不同，其余 61 条相同，步数与 Bact 不变。原因见下面“第 4,096 步的调度分歧”。

  | | H 均值 [95% CI] | B 均值 [95% CI] | 配对差 B − H [95% CI] | H35 H / B |
  | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 104.24 [104.16, 104.32] | 182.82 [182.72, 182.91] | +78.57 [78.45, 78.70] | 75.81 / 99.90 |
  | 平均 TTFT（ms） | 804.9 [803.6, 806.1] | 669.5 [666.0, 673.0] | −135.4 [−138.9, −131.9] | 815.9 / 679.7 |
  | 平均 TPOT（ms） | 478.30 [477.91, 478.68] | 273.18 [273.03, 273.33] | −205.12 [−205.52, −204.71] | 558.16 / 421.09 |
  | 纯解码步前向（ms） | 419.23 [418.92, 419.54] | 236.89 [236.76, 237.01] | −182.34 [−182.64, −182.05] | 416.28 / 315.43 |
  | 纯解码步平均 Bact | 44.23 | 44.23 | 0 | 31.93 / 31.93 |
  | 加载 / 预热（s） | 599–760 / 13.8 | 639–771 / 8.0–8.1 | | |

  - 两臂对比：按配对差均值除以 H 均值，B 的吞吐高 75.4%，TTFT、TPOT、纯解码前向分别低 16.8%、42.9%、43.5%（H35 为 +31.8%、−16.7%、−24.6%、−24.2%）。5 对的吞吐差在 78.43–78.70 token/s；5 次前向 H 为 419.0–419.6 ms，B 为 236.7–237.0 ms，B 没有慢槽。
  - 与 H35、H40 相比：H 的吞吐是 H35 的 1.375 倍，Bact 为 1.385 倍，前向只多 0.7%；B 的吞吐是 H35 的 1.83 倍（H38 B 的 1.78 倍），前向比 H35 少 78.5 ms、比 H38 少 68.5 ms。与 H40（B_cfg=32）相比，两臂前向只多 0.6、0.9 ms，吞吐都随 Bact 增加约 37%。H44 的 KV 容量模型给出 Bact 44.28、5,920 步，与实测相符。

  纯解码步逐层物化（ms，5 次运行的全部样本合并，均值 ± 总体 SD；论文为表 5 的 \(B_{cfg}=64\)）：

  | | B | 论文 FluxMoE | H | 论文 FluxMoE-H |
  | --- | --- | --- | --- | --- |
  | CPU 卸载 | 7.08 ± 2.39 | 15.28 | 79.33 ± 8.81 | 155.02 |
  | 解压 | 4.22 ± 0.25 | 3.13 | 4.75 ± 0.21 | 3.51 |
  | E2E 物化 | 8.66 ± 1.87（rank 0 9.00，rank 1 8.32） | 27.84 | C 95.95 ± 12.81，D 4.88 ± 0.78 | C 207.96，D 3.51 |
  | 无 stall 窗口 | 11.89 ± 1.33 | 21.64 | C 48.58 ± 36.70，D 12.26 ± 1.34 | C 106.50，D 12.65 |
  | 每层平均 stall | 0.06（rank 0 0.09，rank 1 0.04） | 7.17 | 5.92 | 13.00 |
  | 每步 stall | 2.06 ± 5.21（rank 0 2.81，rank 1 1.30） | | 189.50 ± 8.92 | |

  - 逐层物化：除 B 本来就很小的 stall 外，各项与 H40 相差不到 2%，不随批大小变化。H 的 stall 全在 CPU 层，第 28–31 层每层 76.0、18.8、76.0、19.0 ms（rank 0）。B 的 stall 只剩 rank 0 第 0 层 1.26 ms 与 rank 1 第 31 层 1.26 ms。B 每层平均 stall 比 H 少 99.0%，论文表 5 同一 \(B_{cfg}\) 为 44.8%。
  - 第 4,096 步的调度分歧：第 4,095 步批内的 35 条请求同时生成完第 4,096 个 token，批变空，此前换出的 29 条（序号 35–63）一起换回。vLLM 0.29 的 OffloadingConnector 对命中 host-KV 的请求走异步读回，请求在读回被报告完成后才能调度；完成与否由每步前向发出后一次不等待的 `end_event.query()` 判断，并且只按提交顺序认连续完成的一段。8 个槽第一组换回 35–47、第二组 48–63；F3-H、F5-H 中请求 47 的读回在那次查询时还没完成，落入第二组。此后请求 47 每步的输出序号比 F1-H 少 1，直到第 5,151 步，批内组成随之不同，3 条请求出现数值差异。读回与查询的具体时刻没有记录。5 次 H 中出现 2 次，5 次 B 中没有出现；F3-H 槽内没有别人的进程，与重叠无关。
  - 槽内其他用户的进程（GPU 0 上一直有另一用户的 sglang，不计）：F1-H、F1-B、F2-B、F2-H、F3-H、F4-H 没有。另外四槽逐步对比同臂其他槽同一步步长的中位数（F5-H 在第 4,096–5,152 步只与调度相同的 F3-H 比）：
    - F3-B：GPU 1 上 1 个进程，10:17:50–10:18:20，最多 10,278 MiB，在加载期间；计时 10:21:22 开始。与 F1-B、F2-B 的步长比中位数 0.9998、1.0002。
    - F4-B：GPU 1 上 2 个进程，11:11:59（438 MiB）与 11:13:30–11:14:30（最多 1,518 MiB），在计时窗口内。重叠前、两段重叠中、重叠后的步长比中位数为 1.0003、1.0003、0.9996、0.9991。
    - F5-H：GPU 2 上 1 个进程 13:10:48–13:34:22（最多 44,666 MiB），GPU 1 上 5 个进程 13:09:48–13:26:51（最多 42,566 MiB）。重叠前、中、后的步长比中位数为 1.0007、1.0009、1.0013，两分钟分档最高 1.0017；整槽慢约 0.1%，其中 0.07% 在重叠开始前就已存在。
    - F5-B：GPU 1、2 上 7 个进程 13:50:54–14:25:30，覆盖整个计时窗口（14:00:59–14:24:53），最多 45,424 MiB。与 F1–F4-B 的步长比中位数为 1.0001–1.0007，整体 1.0003，两分钟分档 0.9990–1.0015。
    - 与用户商定：四槽都保留，不重跑。
  - H2D 探测：每槽前后单独拷贝的带宽为每 rank 18.6–24.0 GB/s，各槽之间没有系统性差别。
  - pinned 分配：计时开始时两臂两 rank 的 `allocated_bytes` 都为 22,788.44 MiB，即 host-KV 17 GiB 与 CPU 专家 5.25 GiB 之和再加 4.44 MiB；`num_host_alloc` 在计时窗口内从 560 增到 700（共 5.51 MiB），10 槽两 rank 相同。
  - 主机内存：每 rank 29.1–29.8 GiB。rank 0 全在节点 7；rank 1 有 24.1–24.8 GiB 在节点 4，4.5–4.9 GiB 在节点 7，与 H40 相同。
  - GPU 遥测：运行期间两卡 PCIe 为 Gen4 x16（只在槽首尾空闲时降到 Gen1），最高 67 °C、308 W，时钟事件原因只有空闲与软件功耗上限两种。
- 记录：`results/timing-sweep/P64-L4096-r3.eh8X4apr/fetch.3H8b9vOk/`，`summary.json` 为 `results/timing-sweep/aggregate.py` 的汇总输出，逐层逐步数据在各槽的 `layers.json`

### H43 新设置下的 B_cfg=128、输出 4096（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-12-05 14:18 UTC 上传并启动，排在 H42 之后；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：同 H37，请求清单与 H37 逐字节相同
- 内容与方法：H37 这一点在 H39 的两项设置下重跑，协议同 H40。GPU KV 9,284 MiB/rank，host-KV 每 rank 34 GiB。
- 超参、种子、环境：同 H40
- 代码与输入：commit `cf67261`；点配置由 `sweep_point <H40 输入> <H37 清单> …` 生成，SHA256 `05349e272b7ad17c304bccdd7151bc88b82960438af4980cb35b1879111faac5`
- 运行：`results/timing-sweep/P128-L4096-r6.svrC178x`，交付包 SHA256 `5c0ed73719060685ed3c6b1ee43411beea6cfcad418ab6cda256c26edbc26b5d`，12-05 14:18:54 UTC 启动，等 H42 的会话结束且其 done.utc 存在后才开始。H42 于 12-06 14:25 结束后，14:28–15:04 另一用户在 GPU 1–4 上跑一个任务（每卡约 38 GB），空闲等待随之推迟；F1-H 15:14:41 开始，F5-B 12-07 03:29:40 结束。
- 补跑：`results/timing-sweep/P128-L4096-r7.pV6LIycp`，交付包 SHA256 `0857bab5ebd59db087a5bf3be3424c7df08998bb3e3c3bb4280ae1ee4b132e35`。代码与输入同 r6（commit `cf67261`），只换 RUN.sh：只跑 F5-B 一槽，替换 r6 的 F5-B（原因见结果），与 r6 的 F5-H 配对，不做资格核对；另每 30 秒记 NUMA 节点 0、3、4、7 的空闲内存、页缓存与 loadavg（`host-memory.log`）；等 r6 的会话结束且其 done.utc 存在后才开始。12-07 03:37:43 UTC 启动。
- 结果（r6，取回于 `fetch.elkMRoqm`，结果包 SHA256 `219aa26147a45ce747ce5930c92f988584aadf5d1c1b26ff1391f00e1e6a57aa`）：
  - 运行情况：10 个槽都正常完成，每槽 9,140 步（纯解码 9,101 步），F3-B 为 9,141 / 9,102。前 1,105 步 128 条都在批内，此后陆续换出到 host-KV，每 10% 步数的平均批依次为 128.0、105.3、63.9、45.4、47.0、47.7、50.7、37.6、32.4、15.5，两臂相同。纯解码步平均 Bact 57.38，H44 的 KV 容量模型给出 57.39、9,136 步。
  - 资格核对与输出：F1-H 与 F1-B 资格核对通过，9,140 步调度完全相同，524,288 个输出 token 逐个相同。除 F3-B 外，8 个槽的调度与输出都与 F1-H 完全相同。
  - F3-B 第 4,096 步的调度分歧，机制同 H42：第 4,095 步批内的 35 条请求（序号 0–34）同时生成完，此前换出的请求一起换回。其他槽第 4,096 步进批的是 35–69；F3-B 中请求 68 的读回在那次查询时还没完成，68、69 晚一步进批，此后两条请求的输出序号比 F1-H 少 1，分歧后有 20 行批大小不同，F3-B 也因此多 1 步。33 条请求的输出不同，共 64,965 个 token（12.4%），每条请求第一个不同的 token 都在第 4,131 步或之后生成，分歧之前的输出全部相同。F3-B 的吞吐与前向与其他 B 槽相同。本点 5 次 H 中没有出现，5 次 B 中出现 1 次（H42 为 H 2 次、B 0 次）。
  - 槽内其他用户的进程（GPU 0 是 A6000，不计）：只有 F5-H 有。GPU 1 上 1 个进程只在 01:12:52 的一次采样中出现，10 MiB，在加载期间（01:11:54–01:21:50）；计时窗口为 01:22:36–02:28:11。F5-H 各项指标都在 F1–F4-H 的范围内，调度与输出与 F1-H 相同。与用户商定保留。
  - F5-B 整槽偏慢：吞吐 228.89 token/s，F1–F4-B 为 231.14–231.21；纯解码前向 244.65 ms，F1–F4-B 为 242.32–242.46 ms。按 10% 步数分段与调度相同的 F1、F2、F4-B 的中位数比较，步长比每段都在 1.0085–1.0132，两 rank 前向比在 1.0040–1.0124，即从头慢到尾，不是一段时间的干扰。逐层看，无 stall 窗口长 0.5%（12.18 → 12.24 / 12.26 ms），CPU 卸载长 0.9% / 1.3%（7.08–7.09 → 7.15 / 7.18 ms），解压不变，rank 0 每步 stall 从 1.9 增到 3.7 ms。两卡的 SM 与显存时钟、温度、功耗、PCIe 代数都与其他 B 槽相同，槽内其他 A40 上没有进程，原因在主机侧。能看到的差别有两处。一是两 rank 各有约 4.4 GiB 主机内存在节点 0，其他槽这部分两 rank 都在节点 7；这是绑定之前分配的部分，说明加载时第二路 CPU 的节点空闲内存不足。槽开始前 02:32–02:38 GPU 0 上有一个约 27.9 GB 的进程，槽后 03:33 同一账号下有一个 sglang 在跑，共享内存约 60 GiB。二是槽前的 H2D 探测为 23.6 / 26.4 GB/s，高于其他槽的 18.7–21.0。H38 也有约 4 GiB 在节点 0 而没有变慢，所以无法事后确定是哪一项造成的。与用户商定用 r7 补跑一槽替换。
  - H2D 探测：除 F5-B 槽前外，每槽前后单独拷贝的带宽为每 rank 18.7–21.0 GB/s。
  - pinned 分配：计时开始时 10 槽两 rank 的 `allocated_bytes` 都为 40,200.88 MiB，即 host-KV 34 GiB 与 CPU 专家 5.25 GiB 之和再加 8.88 MiB；`num_host_alloc` 在计时窗口内从 945 增到 1,243（共 10.32 MiB）。
  - 主机内存：每 rank 46.2–46.8 GiB，比 H42 多约 17 GiB，即 host-KV 的增量。除 F5-B 外，rank 0 有 45.5–46.3 GiB 在节点 7；rank 1 有 41.4–42.0 GiB 在节点 4，4.6–4.9 GiB 在节点 7。
  - GPU 遥测：运行期间两卡 PCIe 为 Gen4 x16（只在槽首尾空闲时降到 Gen1），最高 68 °C、308 W，时钟事件原因只有空闲与软件功耗上限两种。
- 结果（r7，取回于 `fetch.zHxC8NP6`，结果包 SHA256 `202b55acf7964bdc6bca50417ac7f5832126450e0448190a528e8d7575b96b50`）：F5-B 03:47:23 开始，04:37:24 结束，正常完成，计时窗口 03:58:50–04:37:01。吞吐 228.86 token/s，纯解码前向 244.65 ms，与 r6 的 F5-B（228.89、244.65）相同，仍比 r6 的 F1–F4-B 慢约 1%；分歧前的 4,095 步按 10% 分段，与 F1、F2、F4-B 中位数的步长比在 1.0077–1.0110，逐层无 stall 窗口 12.24 / 12.25 ms、CPU 卸载 7.18 / 7.18 ms，与 r6 的 F5-B 相同。两 rank 又各有 4.4 GiB 主机内存在节点 0（rank 0 节点 7 上 41.2 GiB，rank 1 节点 4 上 41.6 GiB、节点 7 上 0.5 GiB）。`host-memory.log` 显示，槽开始时节点 4、7 的空闲内存为 49.1、45.2 GiB，不缺内存；同一时刻节点 0、3 的页缓存各少了约 36 GiB、空闲内存多了约 29、38 GiB，说明第一路 CPU 上另一用户的任务刚刚释放了内存。r6 的 F5-B 也是在 GPU 0 上的任务最后一次出现（02:38:06）后 40 秒开始的。两次变慢都伴随绑定之前分配的约 4.4 GiB 落在第一路 CPU 的节点 0 上，而这与第二路缺不缺内存无关；推测是 worker 启动时被调度到了刚空出来的第一路 CPU 上，按本地分配落在节点 0，没有直接证据。调度在第 4,096 步与 F1-H 分歧（与 r6 的 F3-B 也不同），33 条请求输出与 F1-H 不同。GPU 1 上另一用户的进程只在 03:58:46 的一次采样中出现（306 MiB），在计时开始前 4 秒。与用户商定先修启动再补跑。
- 再补跑：`results/timing-sweep/P128-L4096-r8.5fm3ryEZ`，交付包 SHA256 `3dd3a6c4fad94f5c90a227f5e5a1d3056ebec6e92a105f0c4f0dee354b447cf4`，commit `d71327e`。计时入口在启动引擎之前把本进程的 CPU 限在点配置 rank 0 主机内存节点所在一路（节点 4–7 的 128 个逻辑 CPU），默认内存策略设为优先节点 7，引擎与 vLLM worker 继承这两项，加载时仍按点配置各自绑定节点 7、4；实际设置写入每槽 `launch.json` 的 `host_start`。上传前在服务器上只用 CPU 核对过：设置后启动的子进程 `Cpus_allowed_list` 为 64–127、192–255，内存策略为 `prefer:7`，新分配的 1 GiB 全在节点 7。交付包与 r7 只差这两个文件和 RUN.sh（等 r7 跑完才开始）。12-07 04:57:05 UTC 启动。此后各点的计时都用这一启动方式。
- 结果（r8，取回于 `fetch.xbeUYOWc`，结果包 SHA256 `3830ad70849f63f16f9d0a1e089625661989bb427c804b50c050fe08e0e9d111`）：F5-B 05:06:45 开始，05:57:51 结束，正常完成，计时窗口 05:19:42–05:57:29。`host_start` 为节点 4–7 的 128 个逻辑 CPU、优先节点 7。主机内存 rank 0 有 46.2 GiB 在节点 7，rank 1 有 41.5 GiB 在节点 4、5.0 GiB 在节点 7，节点 0 上都不到 0.1 GiB，与 F1–F4-B 相同。吞吐 231.21 token/s，纯解码前向 242.39 ms，回到 F1–F4-B 的范围（231.14–231.21、242.32–242.46）；分歧前 4,095 步按 10% 分段，与 F1、F2、F4-B 中位数的步长比为 0.9994–1.0014；逐层无 stall 窗口 12.18 ms、CPU 卸载 7.08 / 7.09 ms，与 F1–F4-B 相同。调度与 524,288 个输出 token 与 F1-H 完全相同。r6、r7 的 F5-B 变慢由此可以确定来自绑定之前分配的内存落在节点 0。GPU 1 上另一用户的进程只在 05:22:18 的一次采样中出现（22 MiB），在计时窗口内；这一分钟（05:21:48–05:22:48，第 498–733 步）与 F1、F2、F4-B 的步长比中位数为 1.0003，此前为 1.0000，此后到 05:25 为 1.0001、再到计时结束为 0.9997。与用户商定保留。
- 汇总（r6 的 9 个槽加 r8 的 F5-B）：

  | | H 均值 [95% CI] | B 均值 [95% CI] | 配对差 B − H [95% CI] | H42 H / B |
  | --- | --- | --- | --- | --- |
  | 吞吐（token/s） | 133.27 [133.12, 133.41] | 231.18 [231.14, 231.22] | +97.91 [97.74, 98.08] | 104.24 / 182.82 |
  | 平均 TTFT（ms） | 1275.6 [1259.7, 1291.6] | 1189.2 [1181.4, 1196.9] | −86.4 [−101.7, −71.2] | 804.9 / 669.5 |
  | 平均 TPOT（ms） | 643.37 [642.68, 644.06] | 372.59 [372.51, 372.67] | −270.78 [−271.50, −270.05] | 478.30 / 273.18 |
  | 纯解码步前向（ms） | 424.62 [424.13, 425.10] | 242.40 [242.33, 242.47] | −182.22 [−182.73, −181.70] | 419.23 / 236.89 |
  | 纯解码步平均 Bact | 57.38 | 57.38 | 0 | 44.23 / 44.23 |
  | 加载 / 预热（s） | 641–832 / 14.7–14.8 | 693–769 / 8.9–9.0 | | |

  - 两臂对比：按配对差均值除以 H 均值，B 的吞吐高 73.5%，TTFT、TPOT、纯解码前向分别低 6.8%、42.1%、42.9%（H42 为 +75.4%、−16.8%、−42.9%、−43.5%）。5 对的吞吐差在 97.67–98.02 token/s；5 次前向 H 为 423.99–425.02 ms，B 为 242.32–242.46 ms。
  - 与 H42、H37 相比：H 的吞吐是 H42 的 1.278 倍，Bact 为 1.297 倍，前向多 1.3%；B 的吞吐是 H42 的 1.265 倍，前向多 2.3%。与 H37 的旧设置相比，H 高 42.7%（H37 的 F1–F3-H 为 93.26–93.47），B 高 81.5%（H37 的 F1、F2-B 为 127.29、127.43）。Bact 与 H44 模型的 57.39、9,136 步相符；论文图 6(b) 同一 \(B_{cfg}\) 约为 60.0，差别来自 KV 容量（见 H44）。
  - TTFT：128 条 prompt（6,165 token）在第一步一起 prefill，所有请求在同一时刻得到首 token，TTFT 等于第一步的前向再加约 17 ms。第一步前向 H 为 1,242–1,275 ms，B 为 1,163–1,181 ms。prefill 的计算量大，H 的 CPU 层拷贝大部分被计算掩盖，所以 B 只快 6.8%；H 的 TTFT 5 次相差 2.6%，是单个 prefill 步的波动。

  纯解码步逐层物化（ms，5 次运行的全部样本合并，均值 ± 总体 SD）：

  | | B | H42 的 B | H | H42 的 H |
  | --- | --- | --- | --- | --- |
  | CPU 卸载 | 7.09 ± 2.39 | 7.08 | 79.35 ± 8.81 | 79.33 |
  | 解压 | 4.25 ± 0.30 | 4.22 | 4.78 ± 0.24 | 4.75 |
  | E2E 物化 | 8.40 ± 1.87（rank 0 8.59，rank 1 8.20） | 8.66 | C 95.85 ± 12.77，D 4.91 ± 0.80 | C 95.95，D 4.88 |
  | 无 stall 窗口 | 12.18 ± 1.34 | 11.89 | C 48.73 ± 36.61，D 12.55 ± 1.34 | C 48.58，D 12.26 |
  | 每层平均 stall | 0.04（rank 0 0.06，rank 1 0.03） | 0.06 | 5.89 | 5.92 |
  | 每步 stall | 1.41 ± 3.62（rank 0 1.86，rank 1 0.96） | 2.06 | 188.50 ± 8.87 | 189.50 |

  - 逐层物化：除 B 本来就很小的 stall 外，各项与 H42 相差不超过 3%，无 stall 窗口随批变大长 2.4%。H 的 stall 全在 CPU 层，第 28–31 层每层 75.6、18.6、75.8、18.7 ms（rank 0）。B 的 stall 只剩 rank 0 第 0 层 1.23 ms 与 rank 1 第 31 层 0.91 ms，每层平均 stall 比 H 少 99.3%。
- 记录：`results/timing-sweep/P128-L4096-r6.svrC178x/fetch.elkMRoqm/`、`results/timing-sweep/P128-L4096-r7.pV6LIycp/fetch.zHxC8NP6/`、`results/timing-sweep/P128-L4096-r8.5fm3ryEZ/fetch.xbeUYOWc/`；汇总视图 `results/timing-sweep/P128-L4096-merged.r6r8/` 是 r6 的 9 个槽与 r8 的 F5-B 的副本（已按两次取回的清单核对哈希），`summary.json` 为 `results/timing-sweep/aggregate.py` 的输出，逐层逐步数据在各槽的 `layers.json`

### H44 图 6(b) 的 Bact 对照：论文读数与 KV 容量模型（本机分析）

- 时间与机器：2026-12-06，本机，助手执行；不上服务器，没有交付包
- 模型与数据：论文 PDF（`fluxmoe.pdf`，arXiv 2604.02715v3，SHA256 `1ab3be9721c1e501f7c2171af919722b5271e284089bf76b4f39f00bf89975c3`）第 9 页的图 6(b)；H40、H41 的实测 Bact；H42 F1-H 的逐步批大小（在服务器上读取，H42 尚未取回）
- 内容与方法：
  - 读数：论文正文没有给 Mixtral 的 Bact 数值，从图上量。用 pdftoppm（poppler 26.01.0）按 300 dpi 渲染第 9 页，在 Mixtral 的 Bact 子图里以图框上下两条横线（第 726.5、916.5 行）为纵轴 80 与 0，取每根柱各列彩色像素的最高一行为柱顶，按线性比例换成 Bact，一个像素约 0.42。误差棒的横帽画在均值处，会盖住柱顶中间几列，所以不取各列的中位数。按这个方法，B_cfg=32 的 FluxMoE 读为 31.8，KV 足够时应为 32，读数误差约 ±0.5。
  - 模型：B_cfg 条请求同时开始，prompt 固定 48 token，每条输出 4,096 token，KV 按 16 token 一块。每步先按编号顺序换回放得下的请求，KV 仍放不下就换出编号最大的请求，再让批内每条请求生成 1 个 token，求平均批与步数。先用我们的 KV 容量与 H42 F1-H 的实测核对，再二分找出与论文 B_cfg=64 读数相同的 KV 容量，用它算 128、256 两点。
- 超参、种子、环境：本机 Python 3.14.4、Pillow 12.1.1；模型没有随机性
- 代码与输入：commit `abb4fb7`，`python -m fluxmoe.tp2pp1.bact_model <第 9 页 PNG>`（在仓库根目录运行）；渲染的 PNG 不入库，可按上面的命令重做
- 结果：

  | B_cfg | 论文 FluxMoE / FluxMoE-H | 论文 vLLM-O | 我们 H/B 实测 | 我们 O7 实测 | 模型：我们的 KV | 模型：拟合论文的 KV |
  | --- | --- | --- | --- | --- | --- | --- |
  | 32 | 31.8 / 31.8 | 7.4 | 32.00（H40） | 7.28（H41） | 32.00 | 32.00 |
  | 64 | 46.5 / 46.5 | 7.8 | 44.23（H42 F1-H） | | 44.28 | 46.55 |
  | 128 | 60.0 / 60.0 | 7.8 | | | 57.39 | 59.90 |
  | 256 | 67.2 / 67.6 | 7.4 | | | 66.00 | 68.99 |

  - 机制与论文一致：论文在 B_cfg ≥ 64 时 Bact 也小于 B_cfg，同样受 KV 限制；FluxMoE 与 FluxMoE-H 的 Bact 相同，我们 H/B 两臂 KV 相同，Bact 也相同。论文的 vLLM-O 在各点为 7–8，我们按同一规则（放得下的最少 CPU 层数）得到的 O7 为 7.28。
  - 模型核对：H42 F1-H 前 2,266 步 64 条都在批内，此时 64 条共约 148,000 token，正好填满 148,544 token 的 GPU KV；之后每 10% 步数的平均批依次为 64.0、64.0、64.0、63.7、54.4、44.5、37.1、25.4、18.1、7.6。模型给出 44.28、5,920 步，实测为 44.23、5,927 步。
  - 论文的 KV：按 B_cfg=64 的读数 46.5 拟合，约 167,000 token（每 rank 10.19 GiB），比我们的 148,544 token（9.07 GiB）多 12%，即每 rank 多约 1.1 GiB；读数 46.0–47.0 对应多 9.7–15.2%。用这个容量，模型给出 128 为 59.9，与论文的 60.0 相符；256 为 69.0，比论文的 67.2–67.6 高约 1.5，原因没有查。论文没有给出 KV 大小与运行时预留，差在哪一项无法核对。
  - 与旧设置相比：H35 在 B_cfg=64 的 Bact 为 31.93，比论文低约 31%；新设置下低约 5%。
  - 预测：按我们的 KV，H43（B_cfg=128）的 Bact 约 57.4，比论文低约 4%；B_cfg=256 约 66.0，低约 2%。H43 跑完后用实测核对。
  - 差额定位（每 rank，MiB；我们的取自 H40 点配置的账本）：

  | 项 | 我们 | 论文 | 结论 |
  | --- | --- | --- | --- |
  | 90% 预算 | 40,941（0.9 × cudaMemGetInfo 总量 45,490） | 未给实际值；表 2 的 86.9 GB 等于 0.9 × 2 × 48.3 GB，即按 nvidia-smi 显示的 46,068 MiB 算 | 同为 48 GB、开 ECC 的卡，应相同，未核实；若实际预算就是 86.9 GB，每卡多约 500 MiB |
  | dense | 1,532.5 | 同模型、同 TP | 相同 |
  | GPU 上的压缩专家 | 25,425（省 32.44%） | 表 3：Mixtral 省 32.4% | 相同 |
  | 两块复用层 | 2,688 | §3：两块完整的本 rank MoE 层，占本 rank 专家的 2/N | 相同 |
  | 对齐填充 | 0 | §4.1：\(M_{pad,r}=0\) | 相同 |
  | 运行时预留 | 2,009 | 未给 | 差额只能在这里 |
  | KV | 9,284 | 拟合约 10,430 | |

    - 运行时预留的组成：H39 探测的峰值去掉快照时占用、dense、KV、两块复用层与压缩源后为 2,009 MiB，其中 torch 激活与工作区 1,776 MiB，快照后新增的非 torch 占用 233 MiB。torch 部分里，vLLM 0.29 triton fused_moe 的两块中间缓冲按一步的 token 数 \(M\) 一次分配、不分块，共 \(M\times 2\times(28{,}672+14{,}336)\times 2\) B，\(M=8{,}192\) 时为 1,344 MiB；其余 432 MiB 主要是隐状态大小的激活。
    - 推断：除运行时预留外，各项都与论文给出的一致，差额应在运行时预留（论文按拟合约 0.6–1.1 GiB，我们 2.0 GiB）。最可能的原因是每步最大 token 数（`max_num_batched_tokens`）：探测的峰值出现在一步满额 prefill，我们取 8,192，与 vLLM 0.29 在 48 GB 卡上 `LLM` 类的默认值相同；同一版本 API server 的默认值为 2,048；论文没有给出取值。假设 torch 部分与 \(M\) 成正比：\(M=4{,}096\) 时 KV 多 888 MiB，模型给出 B_cfg=64、128、256 为 45.9、59.4、67.9；\(M=2{,}048\) 时多 1,332 MiB，为 46.8、60.4、69.7。两者都在读数范围内，从论文无法确定是哪个值。这一条是推断，没有在服务器上实测较小 \(M\) 的运行时预留。
- 记录：结果即上表，由上述命令在本机输出

### H45 新设置下的 B_cfg=256、输出 4096（两卡 TP2/PP1/EP2，H/B 两臂）

- 时间与机器：2026-12-07 准备；服务器 A40 3/4（NV4），助手经 SSH 执行
- 模型与数据：模型同 H22。请求清单由 `python -m fluxmoe.tp2pp1.freeze_requests 256 4096 <首点清单源目录> <输出>` 生成，源目录为 `results/codex-four-thread-handoff.TbHV6Yvp/work/01-rope-owner/pp1-long-p32-l4096.kTmCeXpc`。按 prompt token 数分层的名额为首点的 8 倍（16–31、32–63、64–95、128–192 各 80、112、56、8 条），包含 H37 的全部 128 条 prompt。prompt 长度 16–185，均值 48.7，共 12,474 token；全部请求的完整历史为每 rank 66,447 块。清单 SHA256 `adfb1831ca84a0bf4b543682a4e9cd2fb8e9cccac61f12c520f99ae3f0149eb4`。同一命令取 128 时与 H37 的清单逐字节相同。
- 内容与方法：协议同 H43：每臂 5 次正式运行，配对内先后交替，第一对跑完后做资格核对，每槽都开逐层计时。与 H43 相比只改请求清单、`max_num_seqs`（256）与 host-KV（每 rank 67 GiB，聚合 134 GiB，运行中不会写满）；GPU KV 9,284 MiB/rank、运行时预留、主机内存绑定（rank 0 节点 7、rank 1 节点 4）、`max_num_batched_tokens` 8192、采样与原生库都相同，两臂策略只有 host-KV 字段变化。计时入口用 H43 r8 起的启动方式。prompt 共 12,474 token，超过 8,192，开头的 prefill 分两步。H44 的 KV 容量模型预测 Bact 66.0、15,888 步，论文图 6(b) 约 67.4。
  - 主机内存预估：每 rank 约 79 GiB（host-KV 67、CPU 专家 5.25、其他约 7），节点 7 上共约 84 GiB（含 rank 1 绑定之前分配的约 5 GiB），节点 4 上约 75 GiB。两节点各 126 GiB，准备时空闲 52.7、48.3 GiB，另有约 61、74 GiB 页缓存可回收。另一用户若在这两个节点上占用大量不可回收的内存，可能像 H37 r2 那样被 OOM 杀掉。
  - 用时预估：按 P128 每步的时长外推，H 每槽约 2.2 小时，B 约 1.4 小时，加上空闲等待，10 槽约 19 小时。
- 超参、种子、环境：同 H43
- 代码与输入：交付包中的代码与 H43 r8 相同（commit `d71327e`）。点配置由 `python -m fluxmoe.tp2pp1.sweep_point <H40 输入> <上述清单> <cache512 清单> <输出>` 生成，H40 输入为 `results/timing-sweep/P32-L4096-r1.1XwBLUJ8/package/inputs`，cache512 清单为 `results/tp2pp1-short-a1-prep.IkcIlWaU/origin/cache512.target-manifest.json`；同一命令换成 H37 清单时，输出与 H43 r6 的输入逐字节相同。点配置 SHA256 `c2bce048c0b990a79c6d24ec904430cd20b2708174214d22ea7f4daa157d483d`。
- 运行：`results/timing-sweep/P256-L4096-r1.109GaSo1`，交付包 SHA256 `02383a6a89dce82a1ca9c441dd6b416c2ec3fb0c38b9d9ef90dd3470df46a1ae`。与 H43 r6 只差 RUN.sh（等 H43 r8 跑完；另记各 NUMA 节点的空闲内存、页缓存与 loadavg）、`host_numa.py`、`timing.py` 与输入。12-07 上传，服务器上核对过包内哈希，以及点配置与两臂策略、请求清单的绑定。12-07 06:28:12 UTC 启动，等 H43 r8 的会话结束且其 done.utc 存在后才开始。
