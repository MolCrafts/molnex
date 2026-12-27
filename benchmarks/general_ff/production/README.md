# B8-M-R1 · 静电参数训练与导出

[验收报告](RESULTS.md)给出 24 轮训练结果、1,152 个独立骨架和 288 个第二构象的配对区间。架构冻结，R1 单独提供。相对原 8 轮版，有效点电势在主组改善，第二构象的偶极退化。默认导出路径保持原样。

[阶段规格](../../../.claude/specs/general-ff-22-production.md)记录冻结范围、验收办法与实测结果。[架构与签发](CONTRACT.md)说明单卡版本。[完整导出](DEPLOY.md)、[HCNO 固定电荷](HCNO.md)、[原生输入](NATIVE.md) 是各自解压目录中的操作说明。[证据包](EVIDENCE.md)给出脱离训练环境的数值复核方法。

这里的模型只在准备固定拓扑时运行。相同分子图的参数按 ID 映射到每一份拷贝。原生引擎计算电荷作用以及所选的高阶项。改拓扑、化学状态或原子编号后需要重新参数化或重新映射。

## 版本约定

- 冻结 8 层 B8-M 架构、骨架划分、目标权重和 24 轮顺序。总参数 37,689,356，更新 36,487,430，固定两个先验中的 1,201,926 个参数。按末步选择模型。固定层和完整张量形状见 [architecture.json](architecture.json)。
- 08–21 的结果保留原版本。仓库公共导出入口仍指向此前的模型。`stage_kit.py` 只为独立包固定 R1 的分片清单，不更改公共入口。R1 包内旧 CLI 参数名 `b8m`、`b8m-physical` 均指向 R1。参考构象校正器不适用于新父模型。
- `production` 是 `benchmarks/general_ff` 下的实验目录。训练、评估和交付的工作目录彼此隔离。运行实测需要项目环境、指明版本的原始分片、父权重、缓存和前期参考。仓库仅保存代码和报告，已有证据包可在无原始训练数据时核对统计结论。

## 从签发到末步

本次工作区记录在仓库同级的 `corpora/runtime/general-ff-22-20261213T0845Z`。目录中的 `runs/b8mr1/last.pt` 为带优化器的终态，`runs/b8mr1/model.pt` 为同一步的完整模型，`shards/b8m` 为相同权重的 19 个分片。`archive` 存放签发记录和分发包，`delivery` 存放验收报告。原始训练记录不进入版本库。

下列是既有试验的调用关系。`RUN` 为该次试验目录，`SCRATCH` 为本地工作目录。训练用的源文件来自相应试验的 `src` 快照。只有精确匹配的网络、数据、执行路径和目标设备通过校准，训练入口才接受启动。

| 阶段 | 程序与约束 |
|---|---|
| 数据与结构 | `freeze` 校验父模型、分片、训练与留出编号和坐标，写入隔离清单、布局和顺序。`control` 固定摘要 |
| 单卡校准 | `launch RUN calibrate` 及新的 `launch RUN recover` 进程。复核参考对照、梯度、优化器更新、过拟合、扫描和恢复证据。作业回收后由 `control` 复核签发 |
| 正式训练 | `launch RUN train` 运行已核准的计划，`optimize` 每 2,048 步和轮末保存断点。只有匹配的原计划允许 `resume` |
| 训练复核 | `replay` 在本机副本加载断点，`certify` 复核末步、模型导出、原始遥测、训练集和监控集回算。分片重组必须逐张量相等 |
| 资源 | `account` 核对本次作业 ID 与 Lavas 服务端时间，成功、失败 TTL 均设置为 1 分钟，核准和清理均查看 Pod 状态 |

例如，训练期间可只核查已结束的轮次。在配置了相应的项目和实验模块搜索路径后从工作区运行。

```bash
python -m production.verify_contract "$RUN"
python -m production.certify "$RUN" "$SCRATCH" --live
```

## 独立校验与发布

1. `validation_panel`、`alternate` 生成 1,152 个独立骨架和其中 288 个图的第二构象。`quantum`、`recover_qm` 在 CPU 上做独立计算，同一目标恢复时验证面板、点集和计算器版本。
2. `panel_tables` 分别保存历史对照与末步表。`assessment` 使用两套实现计算场与偶极。`statistics_r1` 逐骨架配对。`diagnostics`、`decomposition` 只解释源误差与共表下限。`coverage_check` 单独核对同源留出。
3. `stage_kit` 和 `build_exports` 产生版本隔离的静态导出。独立引擎进程只在 [interface/tests/general_ff](../../../interface/tests/general_ff) 启动。对照分片、显式开关、短时周期轨迹、单点扩展、原生计时和二聚体。额外用 `roundtrip RUN WORK --prepare` 构造打乱原子 ID 的混合请求。用完整包对 `WORK/request.json` 分别运行 `b8m` 和 `b8m-physical`，输出到 `WORK/effective` 与 `WORK/point`。再运行 `roundtrip RUN WORK` 对照评分时的参数。
4. `render` 从数值记录生成 Markdown、交互页和 JSON。`portable` 分别构建三类使用包。`evidence` 生成数值与签发证据包。`recheck` 不加载训练框架，按逐构象误差重算区间和诊断，复核遥测、导出清单和资源记录。

复现旧版流程时，`--pilot-test` 只在隔离目录用于集成验证，不能签发 R1。分发文件另有 SHA-256 清单。
