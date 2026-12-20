# aSimulator

给定大模型架构、目标硬件和负载，估算算子、推理与训练性能，并在显存和并行约束内搜索配置。默认使用内置规格和公开模型配置，无需 GPU、PyTorch 或模型权重。

## 快速启动

使用 Python 3.10 或更高版本，在项目根目录运行以下命令。

```bash
python3 -m asim.web --open
```

Windows 可双击 `Start.cmd`，或运行 `py -3 -m asim.web --open`。服务只监听回环地址，默认页面为 [推理规划](http://127.0.0.1:8765/#infer)。端口冲突时可用 `--port 8766`，按 Ctrl+C 停止。

## 第一次仿真

1. 在「模型系列」和「尺寸 / 版本」选择模型。内置目录包含下载榜快照及 Ling 系列，支持导入架构配置。
2. 选择目标硬件、节点数、每节点卡数和互联参数。也可以导入[双节点示例](examples/scenario.json)。
3. 设置工作负载和精度，选择优化目标，点击「搜索并仿真」。在「推荐依据与计算过程」核对每卡显存、计算量、通信量和时间分解。若无可行配置，页面会解释约束冲突或显存缺口。

| 页面 | 输入和结果 |
| --- | --- |
| 推理规划 | 并发数、输入和输出长度、权重及 KV 精度。比较 TP、PP、DP 对吞吐、首 token 延迟和解码时间的影响 |
| 训练规划 | 全局批量和序列长度。比较微批、梯度累积、激活重算与 ZeRO 对每步耗时和显存的影响 |
| 算子仿真 | 按目标算力和带宽绘制 Roofline，比较不同 Shape 的耗时和瓶颈 |
| [硬件档案](http://127.0.0.1:8765/#validation) | 对照官方规格、实测与仿真取值，按算子、Shape 和实际精度筛选样本 |

推荐结果取决于搜索范围、目标规格和效率假设。部署前应在目标环境复测。详见[使用与计算说明](docs/guide.md)，包括量化方案、模型来源、显存公式、适用范围、API 和命令行示例。

## 测试

后端测试只依赖 Python 标准库。

```bash
python3 -S -m unittest discover -s tests
```

前端测试使用 Node.js 22.12 或更高版本。保持 Web 服务运行，另开终端执行以下命令。使用其他端口时，将服务地址作为第一个参数传给 `target-ui.mjs`。

```bash
node tests/target-ui.mjs
node tests/precision-ui.mjs
```

测试使用合成样本，无需提交实测记录。校准结果默认写入 `results/`。请将自定义配置、导出报告和实验记录保存在被 Git 忽略的 `outputs/` 或 `results/` 中。

## 代码分层

| 层次 | 文件 | 职责 |
|---|---|---|
| 数据与适配 | asim/refresh_models.py、hub.py、hardware.py、catalog.py | 排名快照、外部配置映射、校准规格和目录查询 |
| 架构 | asim/architecture.py、attention.py、quantization.py | 规范化模型、各 TP 分片矩阵、算子图、权重与量化缓存 |
| 计算 | asim/ops.py、model.py、parallel.py、analysis.py | Roofline、串行仿真、并行搜索和候选解释 |
| 应用 | asim/service.py、target.py | 解析模型 ID，单设备和跨设备调用同一评估函数 |
| 接入 | asim/web.py、__main__.py | HTTP 与命令行 |
| 可选校准 | asim/bench.py、fp8.py、validate.py、report.py | 实测、校验和报告 |
| 界面 | web/settings.js、library.js、studio.js、parallel.js、analysis.js | 方案状态、目录与比较、交互、排名和报告 |

新增同结构模型只需导入配置。新增架构在适配层映射外部字段，并在架构层提供分片张量和算子。新硬件通过规格目录或校准适配层引入。评估器不按品牌或仓库名分支。
