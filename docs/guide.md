# aSimulator 使用与计算说明

[返回项目首页](../README.md)

## 从目标配置开始

1. **模型架构**　先选「模型系列」，再选「尺寸 / 版本」。尺寸从小到大排列，同尺寸的 Base、Instruct 等版本分开显示。首次切换系列默认选用该系列下载排名最高的仓库，当前会话内切回时恢复上次选择。没有标称尺寸的仓库按估算参数量显示。也可在「模型库」中搜索并直接载入模型。推理、训练和算子页面共用选中的完整架构，手动编辑后显示为自定义模型。
2. **目标硬件**　选择模板或编辑名称、每卡显存、显存带宽和各精度稠密算力。显存单位为 GiB，带宽单位为十进制 GB/s，浮点算力单位为 TFLOP/s，整数算力为 TOPS。FP8 需要独立的 BF16 参考算力。
3. **集群拓扑**　设节点数和每节点卡数。点「互联与预留」输入节点内外的有效单向带宽、延迟和显存预留。单卡配置为 1 个节点、每节点 1 卡。
4. **设定负载**　[推理规划](http://127.0.0.1:8765/#infer) 输入同一批请求的并发数、输入和输出 token 数。[训练规划](http://127.0.0.1:8765/#train) 输入每步全局样本数和序列长度。训练全局批量等于 DP × 每副本微批 × 梯度累积次数。
5. **推荐与复算**　选吞吐、每卡吞吐、用卡最少等目标，点击「搜索并仿真」。推理还可优化首 token 或平均单步解码延迟。点任一候选查看布局、每卡显存和时间分解。「手动仿真」沿用选中布局，可指定 TP、PP、DP、微批，以及训练 ZeRO 阶段和激活重算。可留空微批让引擎择优。
6. **比较**　「设为基准」保留当前结果，更改目标卡、拓扑、精度或并行参数后对比吞吐、总耗时、每卡显存和用卡数。模型或负载发生改变时暂停百分比比较。基准仅在当前页面会话内生效。
7. **下钻算子**　[算子仿真](http://127.0.0.1:8765/#ops) 绘制目标规格 Roofline，列出未分片模型的 Prefill、最后一个 Decode 步或训练前向的算子 Shape、次数、精度和延迟。点击散点或表格行可修改 Shape 并连续对比。这里的批量按单卡处理，不能直接相加当作多卡总耗时。

首次打开优先使用 Qwen/Qwen3-4B-Instruct-2507、1 节点 × 8 张 H100 SXM、FP8 的演示场景。算力效率 100%、带宽效率 100%、启动下限 3 μs、节点内外 300 / 25 GB/s、3 / 12 μs 和显存预留 10% 都是可修改的假设。更换硬件模板会重置该卡的效率和耗时下限，拓扑参数单独保留。请按部署条件修改。

## 推理精度与显存

「推理规划 → 推理精度」提供权重 / 激活与 KV Cache 两个独立选择。修改后重新搜索，也可以先锁定手动布局对比每卡需求。算子页的推理模式沿用这两个选择，训练使用独立精度。自动 KV 跟随基础浮点格式，FP8 W8A8 默认配 BF16 KV。候选中显示相对同布局、同批量、同工作区的基础浮点方案节省量。

| 方案 | 权重布局假设 | 算力参考 |
|---|---|---|
| BF16、FP16、FP32 | 按原宽度保存 | 对应浮点峰值 |
| FP8 E4M3 W8A8、块量化 W8A8 | 每矩阵或每 128 × 128 块一个 4 B 缩放 | FP8 峰值，单计动态激活量化 |
| FP8 / INT8 W8A16 | 每矩阵 4 B 或每输出通道 2 B 缩放 | BF16 或 FP16 |
| INT8 W8A8、INT4 / INT8 W4A8 | 每输出通道 2 B 或对称分组 128 | INT8 峰值，未提供时明确标记 16 位近似 |
| INT4 AWQ / GPTQ W4A16 | 每行每 128 元素 2 B 缩放，AWQ 另存 4 bit 零点，GPTQ 假设对称 | BF16 或 FP16 |
| MXFP4 / NVFP4 W4A16 | 每 32 或 16 元素 1 B 缩放，NVFP4 另计每矩阵 4 B | BF16 或 FP16 |
| NVFP4 W4A4 | NVFP4 分块 | 仅在「编辑规格」提供独立 NVFP4 峰值时可选 |

采用所有 N、K 对齐 16 的线性层及输出头可压缩的假设，权重共享时按实际流水段计一次。嵌入、归一化和未对齐的其余参数保留基础精度。实际检查点可能跳过更多层。低位激活只改变 GEMM 流量和转换开销，临时工作区、通信、残差保持基础精度。解码按压缩数据量读取缓存，假设反量化融合。没有对内核可用性和精度损失做预测。

缓存可选 FP8 E4M3 / E5M2、每 token 每头的 FP8 / INT8 / INT4 以及 MXFP4 / NVFP4。每头格式按向量另加 4 B 缩放，MXFP4 和 NVFP4 按每 32 和 16 元素 1 B 缩放。512 + 64 维 MLA 的 NVFP4 模式保留 64 维 FP8 RoPE。忽略固定的缓存张量缩放、页表和碎片。线性递归状态和短卷积历史不随 KV 精度改变。格式集合是存储仿真选项，实际部署需核对 [SGLang 量化](https://docs.sglang.io/docs/advanced_features/quantization)、[vLLM 量化](https://docs.vllm.ai/en/latest/features/quantization/)、[缓存选项](https://docs.vllm.ai/en/latest/configuration/engine_args/) 和 [MLA 布局](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)。稠密 INT8 峰值参考 [H100](https://www.nvidia.com/en-us/data-center/h100/)、[H200](https://www.nvidia.com/en-us/data-center/h200/) 和 [A100](https://www.nvidia.com/en-us/data-center/a100/) 的官方规格，稀疏值除以二。

HTTP 请求和命令行 recommend 的 plan 文件可增加顶层 `"quantization": {"format":"awq","kv":"fp8_e4m3"}`。可选键见 `/api/catalog` 的 `inference_options`。hardware.dtype 指参考算力的精度，例如 AWQ 用 bf16 或 fp16，FP8 W8A8 用 fp8。原请求省略量化字段时保持旧行为。

## 模型目录与跨硬件评估

- **榜单口径**　[Hugging Face 文本生成模型](https://huggingface.co/models?pipeline_tag=text-generation&sort=downloads) 按近 30 天下载量排序，见[下载量统计说明](https://huggingface.co/docs/hub/models-download-stats)。使用公开元数据的 Transformers 仓库，许可标签限定 Apache-2.0、MIT、BSD-2-Clause、BSD-3-Clause、ISC。按仓库区分基础版和指令版。从原榜前 500 个仓库筛选出有可读配置且支持的前 50 个，排除独立量化版本、测试及草稿仓库。榜单衡量下载热度，不代表质量、安全性或许可证审查结果。
- **离线快照**　[models.json](../examples/models.json) 记录快照日期、原榜排名、下载量、许可标签、版本提交和生成架构所需的配置字段。只获取公开 JSON，不运行仓库代码，也不下载权重。点「模型库 → 更新榜单」或在项目目录运行 `python3 -m asim.refresh_models` 刷新。网络不可用或未取得 50 个可解析配置时保留原快照。启动仿真不联网。
- **适配范围**　支持 llama、mistral、qwen2、qwen3、phi3、gpt2、gpt_neox、qwen3_moe、gpt_oss、bailing_moe、bailing_hybrid 结构，以及 bailing_moe_v3_vl 的文本主干。单独读取 head_dim，例如 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json)。[Qwen3 MoE](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) 和 [GPT-OSS](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) 按全部专家权重常驻、每 token 激活 Top-K 个专家建模，均匀派发并向上补齐至完整行。忽略路由通信和不均衡，不做专家并行。统一使用目标精度评估模型结构，不复刻原始量化权重格式。归一化耗时按 RMSNorm、滑窗按全注意力近似。部分偏置、额外归一化、融合与特殊缓存未精确覆盖。超出配置上下文长度时仅作外推。
- **Ling 扩展目录**　选择「模型系列 → Ling」后，按标称尺寸和版本选模型，例如 7.9B · 3.0-tiny 或 104B · 2.6-flash。[ling.json](../examples/ling.json) 固定了 32 个 [inclusionAI 官方仓库](https://huggingface.co/inclusionAI) 的公开配置和提交版本。扩展项独立于 Top 50，刷新时按仓库 ID 去重。包含 Base、Coder 和部分领域版本，省略重复量化、训练中间检查点等衍生版本。3.0-flash-VL 和 3.2 系列只计算语言主干，不计视觉编码。尺寸为标称值，显存和时间使用结构推算的参数量。目标 FP8 等精度由用户选择。
- **混合层计算**　从配置读取前置稠密层数与宽度，每个 MoE 层按全部专家常驻、Top-K 路由和常激活共享专家估算。PP 按实际层顺序分别汇总各段参数、矩阵、FP8 缓存与耗时。早期 Ling 用 GQA，[Ling 2.6](https://huggingface.co/inclusionAI/Ling-2.6-flash) 用 Lightning + MLA，[Ling 3.0](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 等用 KDA + MLA。混合模型每组末层为 MLA，压缩缓存按每条请求、每个 MLA 层、每个 token 保存 KV 低秩维度加 RoPE 维度，TP 内复制。其余层按本卡每头一个 FP32 矩阵（头维度平方）与 KDA 短卷积历史计，不随上下文增长。线性核心每头每 token 按 5 或 7 倍头维度平方 FLOP 估算，MLA 解码采用吸收投影的等价计算量。混合核心仅支持 Roofline 估算，未精确计入短卷积计算、额外门控逐元素操作、MTP、路由倾斜及框架特定的工作区。训练激活按最大层宽作近似。
- **本机校准**　目标硬件下拉框会直接提供已有本机记录。选择后切到单节点单卡自动推荐，模型和负载保持不变。切换计算精度会读取该轮独立的峰值、带宽和启动下限，实测有效值不再乘以模板效率。未提供校准时仍可选择所有模板和自定义卡。
- **跨硬件对比**　点击推理或训练页的「跨硬件对比」。固定架构、精度、负载、互联、卡数上限和并行限制。当前目标沿用编辑值，其他硬件使用各自模板和默认效率或实测有效值。没有所选精度的卡保留为不可用，显存不足时显示需求与预算，不自动换精度。多张本机同型卡属于假设部署。

## 阅读每个候选的推荐依据

推理和训练共用同一套分析。点「候选方案 → 资源开销」横向比较各布局的显存、KV 或激活、计算量、发送量和耗时。点击某一行，在「推荐依据与计算过程」中点「展开全部」。首选与第二名比较，其他方案与第一名比较。还会给出同一布局下的次选微批、ZeRO、重算组合（若有）。手动模式仅比较未锁定的参数。

1. **显存**　每卡预算等于容量乘以可用比例。按 TP 分片计算层内矩阵、KV 头和词表大小，按 PP 分配层和首尾嵌入，按 DP 划分请求或训练样本。取各显存分项的上界后求和，峰值可能来自不同流水段。普通 GQA 推理 KV 每卡字节数为 2 × 最大段层数 × 每副本请求数 ×（输入长度 + 输出长度 − 1）× 每卡 KV 头 × 每头向量字节数（含分组缩放）。FP8 权重默认配 2 B 的 BF16 KV，缓存可独立量化。混合注意力缓存按上文分层计算。训练分开计权重、梯度、优化器、主权重、激活、工作区和 FP8 缓存。当前约束下无可行配置时，推理和训练页面会说明原因。显存不足时以搜索范围内每卡显存需求最低的一组为依据，列出切分方式、预留后预算、各项占用及缺口。展开「查看分项公式与代入值」可核对权重、缓存或训练状态、工作区等计算。切分约束冲突时直接指出具体参数，此时没有可用于计算显存的合法布局。
2. **算子**　按分片后真实 Shape 分别估算各算子。展示 QKV 投影的完整代入过程和每种算子的全卡调用次数、计算量、逻辑访存、单次延迟。训练的调用次数列仅统计原始前向，FLOPs 和访存量还包括反向与重算。逻辑流量没有建模片上缓存命中。AdamW 更新和权重刷新耗时单列。
3. **通信**　单向发送字节数不重复计接收。每轮环传的单卡发送量为张量字节数 × (组大小 − 1) ÷ 组大小。每次启动按互联延迟计，传输时间按发送字节数除以有效单向带宽计。PP 按每条 TP 通道各传一份激活。全卡合计覆盖所有分片、副本和微批。关键路径量仅覆盖决定总延迟的传输，DP 同步时间取参数最多的阶段。
4. **延迟与排名**　单次流水线耗时为各段耗时之和加上（微批数 − 1）× 最慢段耗时。推理生成首个 token 后还需输出长度减一次解码。训练每次更新额外计入步末同步、AdamW 与 FP8 权重刷新。固定工作量下，总吞吐按总耗时排序，每卡吞吐按总耗时乘用卡数排序。也可优化用卡数、TTFT 或 TPOT。目标相同再依次比较总耗时、卡数、ZeRO 阶段和显存。

「导出分析报告」生成独立 HTML，包含本次展示的所有布局及完整推导，可离线查看。「导出方案」保存可重新导入的 JSON。接口返回的 results[i].analysis 包含 memory、phases、sync（训练）和总体统计。phases 中的 kernels 与 transfers 分别为算子明细和通信明细。search[i] 为对应布局的搜索统计，含可行次选时提供 alternative。无可行配置时接口通过 failure 返回原因，显存不足时仍可从 closest.analysis.memory 读取明细。

## 配置与复现

可直接在「导入 JSON」中选择 [双节点自定义硬件方案](../examples/scenario.json)。这个文件包含模型、加速卡、网络、两种负载和优化目标，可复制后修改。

三个仿真页面共用目标配置，推理和训练分别记住负载。设置保存在当前浏览器，点「重置」恢复示例。导出 JSON 包含输入、当前候选和最近一次完整结果。重新导入会根据配置重新计算。要锁定某个候选，可先切到手动仿真再导出。

可直接导入完整方案、[模型 JSON](../examples/model.json)、[FP8 硬件 JSON](../examples/hardware-fp8.json) 或上述支持架构的 config.json。只读取结构参数。以下为可独立导入的示例卡。

```json
{
  "hardware": {
    "name": "Example Accelerator",
    "dtype": "fp8",
    "tflops": 800,
    "bf16_tflops": 400,
    "memory_gib": 64,
    "gb_s": 1600,
    "floor_us": 3
  }
}
```

上述简化格式和 HTTP 接口使用**有效算力和有效带宽**。导入时效率设为 100%。导入含 samples 的实测 JSON 也只取硬件参数。完整方案和 [模板目录](../examples/catalog.json) 使用 rates 描述各精度峰值，界面会乘以对应效率，再将计算得到的有效值传给引擎。

硬件模板的厂商资料见 [H100](https://www.nvidia.com/en-us/data-center/h100/)、[H200](https://www.nvidia.com/en-us/data-center/h200/) 与 [A100](https://www.nvidia.com/en-us/data-center/a100/)。选用 SXM 规格，对标有稀疏加速的 Tensor Core 数值按一半折为稠密峰值。标称容量按十进制 GB 换算为 GiB。不同板卡、功耗、软件栈和可用显存会影响实际结果。

## 仿真范围与解释

- 算子耗时取计算时间、逻辑访存时间和耗时下限中的最大值。乘加算 2 FLOP。FP8 GEMM 另计激活动态量化，推理使用预量化权重。按 E4M3 输入、BF16 输出估计。N 或 K 未对齐 16 回退 BF16。Attention、非 GEMM 算子和通信保留 BF16，KV Cache 可独立指定。
- FP8 训练保留 BF16 参数、梯度和 FP32 主权重、AdamW 状态，另计权重缓存和每步刷新。对齐的反向 GEMM 估计 E5M2 量化与两次矩阵乘，其他算子反向近似为前向两倍。仿真没有预测模型质量或收敛性。
- 最多 64 张同型卡。枚举合法 TP、PP、DP 和微批，训练还搜索 ZeRO 0–3 与重算。TP 必须整除头数、FFN 和词表，KV 头可在部分 TP 卡间复制。PP 不超过层数，DP 整除全局批量。自动推理在 PP 为 1 时使用完整副本批量。可以要求用满卡数。
- 按每卡显存预算剔除超限配置。每种布局保留一个最优候选，展示前 12 个。显存不足时仅展示原因及显存计算，不对超限方案做性能排名。推荐结果只在指定搜索空间、假设和目标下成立。
- 推理吞吐只统计生成 token。TTFT 对应静态整批的预填充完成时间，TPOT 对剩余输出步估计平均值，长输出最多取 32 个分段。训练吞吐统计每次参数更新消耗的全局 token。流水线考虑填充、排空和最慢阶段，通信按环形集合通信和点对点传输估算，不计通信重叠。
- 暂不支持专家并行、异构设备、动态批处理、排队、网络争用或真实框架分配器。显存、延迟和吞吐均为近似值。硬件模板与多卡策略未做目标集群实测。

## 硬件档案

选择硬件与计算精度后，可查看官方规格、实测值和仿真采用值。推理、训练和算子共享相同的硬件档案。默认采用对应精度的实测峰值，没有时使用该精度的稠密理论值。预设效率默认 100%，手动调整效率只影响规格估算。容量和带宽优先使用同精度实测，其次使用同卡其他校准记录。未提供的精度不会由 AI TOPS 推断。启动耗时下限缺测时使用配置值。

实测明细跨该卡的校准记录筛选。先选算子，再选已有 Shape，最后按算子实际执行精度过滤。FP8 校准中部分算子实际使用 BF16，因此实际精度与校准精度可能不同。CSV 只导出筛选结果。

多设备记录放入 `results/devices/<设备目录>/<精度>/profile.json`，刷新后自动载入。按文件中的硬件名称和精度匹配，可在 `examples/catalog.json` 的 `aliases` 中配置确切型号别名。相同硬件及精度保留第一份，默认校准目录优先，其余按目录排序。每次校准使用新目录，记录保留在 Git 忽略的 results 内。

硬件列表只提取校准记录里的规格。进入 [硬件档案](http://127.0.0.1:8765/#validation) 后才展示实测样本。可以在有 CUDA 和兼容 PyTorch 的环境执行以下命令，或用 `python3 -m asim.web --profile path/to/profile.json` 加载已有文件。重复实验请换用新的 --out 路径，避免覆盖旧记录。

```bash
python3 -m asim bench --dtype fp8 --suite examples/sweep.json --out results/fp8
python3 -m asim bench --dtype bf16 --suite examples/sweep.json --out results/local
```

FP8 实测需要设备和 PyTorch 的 FP8 GEMM 支持。页面中的偏差是（仅按硬件参数估计的延迟 / 实测 P50 − 1）× 100%。单个 Shape 的实测耗时不会直接用于该 Shape 的估算。硬件峰值来自校准，因此偏差仅供诊断。FP8 加速比取同轮 BF16 P50 / 含激活量化的 FP8 P50。

「在本机实测」会对匹配设备启动 CUDA 子进程，新增记录写入 profile.web.json。「用作目标」只复制硬件规格并切到单卡自动推荐，保留模型和负载。校验文件缺失不影响其余页面。

## 接口与命令行

GET /api/catalog 提供模型、来源和硬件模板。POST /api/recommend 和 POST /api/compare 需要 hardware、model_id（或直接传 model）、cluster、work 和 objective，可附加 fixed。POST /api/import-model 解析 config.json，POST /api/refresh 刷新榜单。POST /api/operators 按模型生成算子。POST /api/predict 按 op、shape 预测。POST /api/simulate 保留单卡串行推理与训练接口。上述接口都要求明确给出 hardware。校验单独使用 /api/data、/api/check 和 /api/measure。

```bash
python3 -m asim recommend --model Qwen/Qwen3-4B-Instruct-2507 --hardware examples/hardware-fp8.json --plan examples/parallel-infer.json
python3 -m asim recommend --hardware examples/hardware-fp8.json --model examples/model.json --plan examples/parallel-infer.json
python3 -m asim simulate --hardware examples/hardware-fp8.json --model examples/model.json --workload examples/train.json
python3 -m asim predict --hardware examples/hardware-fp8.json --suite examples/predict.json
python3 -S -m unittest discover -s tests
```

命令行的 --hardware 忽略实测样本。显式传 --profile 可使用历史样本查表。单卡 simulate 返回显存下限，并行推荐另计工作区、激活与预留。服务运行后可用 Node.js 22.12+ 执行 `node tests/target-ui.mjs`，检查前端组件与 HTTP 接口联动。
