# Fugue 从零训练预试任务书（修订版）

本文是自足的执行任务书，交给执行 Agent。Fugue 只在 GH200 上运行。代码、进度和数据流程都经 GitHub 与 MolHub 流转，机器之间不搬任何文件。各仓库 `AGENTS.md` 是约束性规范，与本文冲突时以 `AGENTS.md` 为准，并在进度清单里记录冲突。

## 0. 基线、分支与回收

| 仓库 | 工作分支（GitHub） | 起点 |
|---|---|---|
| [MolCrafts/molnex](https://github.com/MolCrafts/molnex) | `feat/fugue` | `590baa7`（合并后的 dev，含 general-ff 线） |
| [MolCrafts/molhub](https://github.com/MolCrafts/molhub) | `feat/fugue` | `aa6c79b`（`fix/registry-snapshot-contract`，含 master） |
| [MolCrafts/molpy](https://github.com/MolCrafts/molpy) | `feat/fugue`（仅当需要改 MolPy 时创建） | `5381bd5`（MolCrafts `dev` 顶端） |

- 起点 SHA 已经包含此前所有本地开发和 general-ff 线，三仓库已对齐，不要另找旧提交。
- **每完成并验证一个单元，就提交并 push 到对应仓库的 `feat/fugue`**。只做快进 push，禁止 force push，禁止直接推 `dev` / `master`，合并 PR 由用户决定。push 前在本仓库跑 `python scripts/affected_tests.py --run`。
- 跨仓依赖固定到 GitHub 提交：molnex 的 `pyproject.toml` 用 `git+https://github.com/MolCrafts/<repo>.git@<sha>` 引用 molpy / molhub。改了上游仓库后，先 push，再把 molnex 的引用更新到新 SHA，两个提交一起记录。
- 权重、原始数据、凭证、运行输出不进 git。原始数据和训练出的模型版本由 MolHub 管理；模型二进制需要远端存放时用 MolHub 支持的远端（如 Hugging Face），只在用户同意后上传。本轮只登记本地版本。
- 进度清单放在 `molnex/benchmarks/fugue/CHECKLIST.md`，随 `feat/fugue` 提交。另一台机器拉下分支就能接着做。

## 1. 任务边界

- **从零训练统一 Fugue。** 模型只从网络定义构建，每个学习参数有明确的初始化规则。禁止读取旧权重、预训练编码器、教师输出、旧参数表文件、历史训练名单或其他实验的检查点。只有显式恢复本次运行时才读本次检查点。代码里写死的、有文献依据的逐元素物理常数（如范德华半径、电负性量级），可以作为初值中心和先验，但必须在模块文档字符串里注明出处。
- **只做小规模预试。** 训练池最多 753 个分子，开发池最多 508 个。不启动大规模训练，不对外发布模型。只估算扩大规模所需的时间和资源。
- 所有分子共用同一套图编码器、物理读出和非键参数。参数只是分子图的函数，同一拓扑在不同构象下参数完全相同。禁止按数据集、分子类别、官能团或测试案例分支。
- 化学前处理全部经 MolPy，缺的通用能力在 MolPy 里实现并测试。训练、可微物理和推理在 MolNex。缺的数据或模型管理能力在 MolHub 里补齐。
- 可以按数学、物理化学、机器学习、高性能计算四个方向并行，由主 Agent 统一把关接口、预算、数据隔离和验收。

## 2. 网络：Fugue 是重写，不是给旧代码补入口

现有 `src/molzoo/general_ff/` 是冻结推理与离线制表流水线：`PointEncoder` 不是 `nn.Module`，`training.py` 用 numpy/SciPy BLAS 在冻结编码器上做 Gram 拟合，readout 加载后 `requires_grad_(False)`。它不能用于本任务的训练，也不能通过它的加载器构建训练模型。

- 新建 `src/molzoo/fugue/`，按 `AGENTS.md` 的 *Networks (molzoo)* 契约实现：带 pydantic spec（`extra="forbid"`），子类化编码器与 `molix.autograd.Potential`，只有 `energy(frame)` 和 `forward` 两个公开方法，力走 `Derivative(self.energy, wrt=("atoms.pos",))`，没有其他力路径。
- 部件优先复用树内现成的可训练模块：编码器 `molrep.encoders.covalent_graph.CovalentGraphEncoder`；物理项 `molpot.classical`（`BondHarmonic`、`AngleHarmonic`、`DihedralPeriodic`、`ImproperCvff`、`LJCut`、`PairCoulCut`、`BondChargeCorrection`）及其头部。缺的能力在对应包里补成 `nn.Module`，不写模块级函数。
- 先写 `src/molzoo/specs/fugue.md`，与 `docs/molzoo/specs/fugue.md` 字节相同。内容包括方程、每一项的参数化、单位、与 general_ff 和所引用论文的对照表、已知偏差。写完再写代码。
- **编译铁律**：编码器、参数头、能量/力热路径在 `torch.compile(fullgraph=True)` 下零 graph break，每个新热路径模块要有 explain 测试（0 breaks）。形状由 padder 的固定容量加掩码决定（`MoleculePadder.from_counts`），图数也要 pad。
- **参数每分子只算一次**：一个批次里，编码器和参数头对每个分子图只前向一次，参数广播到该分子的 K 个构象再计算能量项。禁止缓存会随训练变化的编码器输出；禁止预计算依赖可训练变量的 Gram 矩阵或能量二次型。只有基函数在数学上与全部训练变量无关时才允许预计算，并且要和直接计算的 FP64 前向、力、梯度、单步更新逐项对照。
- general_ff 在 Fugue 覆盖它的制表和导出能力之前保留不动。覆盖之后在单独的提交里删除，不并存两套参数化。

## 3. 硬件、环境与精度

- **Fugue 只在 GH200（aarch64）上跑。** 训练、GPU 数值检查、剖析、批量标定、评测都在 GH200 计算节点上做，用 sbatch 提交短作业（墙时十分钟级，长任务拆短，带断点恢复）。不为 x86 或其他 GPU 构建 CUDA。
- GH200 用 `.venv-aarch64`（Python 3.12，`torch>=2.15` 的 aarch64 CUDA 构建），按 `AGENTS.md` 的 *Environment* 创建，用 `source scripts/env/activate.sh` 使用。每次环境或 torch 变化后，要对着这个解释器的 torch 一起重编全部原生库（`TORCH_CUDA_ARCH_LIST=9.0`）。作业脚本的入口只用标准库，因为 aarch64 环境里不一定有 x86 环境的工具包。
- x86 登录节点上的 `.venv-x86_64` 装 CPU 版 torch，只用于 CPU 单元测试和 FP64 正确性参照（直接计算参考、有限差分、对称性检查）。不在 CPU 上训练。
- 记录 GH200 节点的 CPU、内存、GPU 与显存、CUDA、驱动、torch、存储余量和三仓库的实际 SHA。
- **训练一律 FP32**：不用 TF32、混合精度、半精度或 FP8，也不改全局 matmul 精度。提速只靠算法和架构。每个模块的 `dtype` 由调用方给定，没有全局精度。

## 4. 数据

### 4.1 获取

| MolHub 坐标 | 角色 | 用途 |
|---|---|---|
| `dataset:molcrafts/spice@2.0.1` | `main` | SPICE 2.0.1：PubChem 子集用于训练、开发、留出；二肽子集只用于留出 |
| `dataset:themol/torsion-scan@1` | `shard-042` | THEMol 训练与开发 |
| `dataset:themol/torsion-scan@1` | `shard-046` | 只用于独立留出，隔离检查需要时才获取 |

SPICE 已在 MolHub `feat/fugue` 登记（`757fe45`）。若从更早的起点出发：参照 `src/molhub/dataset/liqwat.py` 新增 `src/molhub/dataset/spice.py`，把它的 MANIFEST 纳入 `src/molhub/catalog.py` 的 `builtin_manifests()`，并加离线解析和来源锁定测试（不联网）。来源信息如下：

| SPICE 字段 | 值 |
|---|---|
| 文件与格式 | `SPICE-2.0.1.hdf5`，hdf5，37,479,271,148 字节 |
| 来源 | `zenodo://10975225/SPICE-2.0.1.hdf5` |
| DOI 与许可 | `10.5281/zenodo.10975225`，CC0-1.0 |
| 平台摘要（manifest 钉住的） | `md5:bfba2224b6540e1390a579569b475510`（Zenodo 发布的，MolHub 约定原样照抄平台摘要） |
| SHA-256（下载后单独核对） | `33a2cb88ca286f2a492bc0111db9b34bdff4baf044f6ea62893b6abe525f54c7` |

先 `resolve` 并核对角色、哈希、大小和缓存空间，再按角色 `fetch`：

```python
from molhub import Molhub

hub = Molhub()
spice, scan = "dataset:molcrafts/spice@2.0.1", "dataset:themol/torsion-scan@1"
for coordinate, role in [(spice, "main"), (scan, "shard-042"), (scan, "shard-046")]:
    print(coordinate, hub.resolve(coordinate).artifact(role))   # resolve 不下载

spice_path = hub.fetch(spice, roles=["main"])["main"]
train_scan = hub.fetch(scan, roles=["shard-042"])["shard-042"]
# shard-046 留到 4.4 的隔离检查时再 fetch，标签永远不参与训练、调参、归一化。
```

### 4.2 合法性过滤（MolPy）

只用 MolPy 构建分子身份与骨架，核对原子顺序、显式氢、键级、芳香性、立体化学、构象与图的对应、单位和数值有限性。保留条件：拓扑固定、连通、中性、闭壳层、每个原子形式电荷为 0、无同位素、含氢 2–80 个原子、最大原子度 4，元素限 H、B、C、N、O、F、Si、P、S、Cl、Br、I。每条排除记录写明来源和原因。（带电侧链的二肽会被滤掉，这在预期之内。）

### 4.3 计数单位与分组

- **一个"分子"等于一个规范分子图加它的全部构象。** THEMol 的一行是一整条扫描（约 24 个构象），uuid 标识扫描而不是分子，同一分子可能有多条扫描：按分子图合并，不按 uuid 计数。
- **身份键**：MolPy 规范图（含键级和形式电荷，不含立体）。
- **骨架键**：含环分子用 Bemis–Murcko 骨架（保留元素和键级）的规范形式。无环分子用通用链骨架：重原子全部视为 C、键全部视为单键后的规范图。这样同形的同系物落在同一组。
- 组排序键为 `SHA-256(骨架键 ‖ "20261218")`，跨来源统一。

### 4.4 划分与隔离

| 来源 | 训练 | 开发 | 留出 |
|---|---:|---:|---:|
| SPICE PubChem | ≤ 380 | ≤ 256 | ≤ 351 |
| THEMol `shard-042` | ≤ 373 | ≤ 252 | — |
| THEMol `shard-046` | — | — | ≤ 236 |
| SPICE 二肽 | — | — | ≤ 206 |
| 合计 | ≤ 753 | ≤ 508 | ≤ 793 |

1. **内部隔离（骨架级）**：按排序键依次分配骨架组，先分给 SPICE PubChem 留出，再分给开发，最后分给训练。训练、开发、PubChem 留出三者之间骨架交集为零，同一骨架的全部分子和构象不跨组。
2. **外部固定留出（身份级）**：THEMol `shard-046` 和 SPICE 二肽是固定的外部分片。凡是身份键与它们相同的分子，都从训练和开发中剔除。**骨架重叠不剔除**，否则苯环、吲哚、咪唑这类常见骨架会整体移出训练，训练分布会失真。外部留出结果按"骨架训练中见过 / 未见过"分层报告。
3. 外部留出分子不进入训练、开发和任何归一化统计。
4. 不足上限时保留实际数量并报告原因，不为凑数放宽隔离。

划分用 MolHub 的数据派生机制登记（参照 `src/molhub/conveyor/splits.py` 与 `scripts/build_class1_splits.py`，缺的在 SDK 里补齐并测试），记录来源坐标、角色、过滤规则、种子、划分算法版本和结果摘要。验收标准：重新计算摘要相同；内部骨架交集为零；外部身份交集为零。不产出供分发的名单文件。

### 4.5 单位

SPICE 能量从 Hartree 换算；力取梯度的负值，从 Hartree/Bohr 换算。THEMol 核对力的符号和单位。统一用 kcal/mol 和 kcal/(mol·Å)，换算一律经 `from molix.units import units`，不写浮点换算因子。

## 5. 训练

### 5.1 初始化与参数化

- 线性层按激活选 Xavier 或 Kaiming；归一化层尺度为 1、偏置为 0。
- 物理量用正值、有界或守恒的参数化（如键长与力常数用有界窗口，电荷用守恒的键电荷转移），初值中心取有物理依据的范围。明确区分三类量：物理常数（库仑常数等）、固定的结构约定（1-2/1-3/1-4 排除权重、组合规则）、可学习参数。
- **所有物理系数都可学习**，包括 LJ 和电荷。不冻结，不当作标签。非键项在单分子能量和力监督下可辨识性弱，对它们加"回到物理先验"的 L2 正则（在无约束参数空间里），权重写进配置，并报告非键参数相对先验的漂移、覆盖范围和局限。电荷是潜变量，不用 MBIS 或 AM1-BCC 电荷做标签；SPICE 的偶极只作诊断指标报告。
- 禁止冻结随机初始化的编码器。

### 5.2 证明没有加载历史状态

在没有任何模型缓存的环境里初始化。记录初值摘要和每个模块的可训练参数数目。同种子可复现，换种子随机参数改变。验证编码器、参数头和非键参数都有有限非零梯度，并且确实被更新。

### 5.3 数值验证（训练前）

两个训练来源各取少量分子，在 CPU FP64 下建立直接计算参考，检查以下各项：能量；力；力 = −∂E/∂x（有限差分）；参数梯度（有限差分）；平移与旋转不变性；原子置换等变性；总电荷守恒；优化器单步更新；同一拓扑跨构象参数不变；padded 批与逐分子参考在输出、损失和梯度上一致。然后在 GH200 上以 FP32 复现这些检查，报告误差。

### 5.4 小批过拟合

最多 200 次更新。要求目标下降、梯度稳定、显存不持续增长，断点恢复后的轨迹与连续训练一致。失败时先排查实现，不靠调超参数掩盖。过拟合得到的参数不得作为正式预试的初值。

### 5.5 训练前优化门（`AGENTS.md`：*No training before verified optimisation*）

在 5.6 之前完成：真实 packed 批次的剖析，覆盖 MolPy、HDF5 读取、打包、设备传输、前向、物理项、反向、优化器和存储；GH200 上的批量标定；compiled（`fullgraph=True`）与 eager 的结果一致性。

### 5.6 学习率筛选与联合预试

从同一随机起点联合训练编码器、参数头和非键参数，完全由量子化学标签监督。先做短程学习率筛选，每个候选最多 100 次更新；再选定一套配置，从零跑最多 8 个 epoch。只用开发集选模。

| 超参数 | 起点（按实测梯度和吞吐调整，并记录） |
|---|---|
| 优化器 | AdamW，weight decay 0，梯度范数裁剪 1.0 |
| 学习率 | 1e-4，短测对比 3e-4 |
| 调度 | 前 5% 更新线性预热，之后余弦衰减 |
| 批次 | 每批 24 个分子 × 每分子 K = 8 个构象（不足则全取），按 padder 原子容量装包，累积 4 批 |
| 来源权重 | 两个来源各 50%，来源内逐分子等权 |
| 目标 | 分子内相对能量 0.30、全域力 0.35、低能加权力 0.35 |
| 低能权重 | `w = exp(−(E_ref − E_ref,min)/kT)`，**只由参考能量计算**，分子内归一化，kT 默认 2.5 kcal/mol，筛选 {1, 2.5, 5} |

只用训练集估计固定的归一化尺度。能量按分子去常数偏移。验证力损失能回传到网络参数。8 个 epoch 不足以证明收敛：报告学习曲线和不确定性。

## 6. 性能

- 每次实验都要报告 **compiled 速度**，并与精度并列。报告每秒处理的分子数、构象数、原子数和优化步数，单 epoch 时间，峰值内存和显存。GPU 测速前先预热并同步。
- 速度只在 GH200 上测。CPU 只报告前处理时间和 FP64 参照的数值误差，不做 CPU 与 GPU 的吞吐对比。
- 优先复用静态拓扑和每分子一次的参数计算，评估分桶、批量张量化、减少重复索引与同步、算子融合。多卡扩展只做估算。

## 7. 评估

- 按来源、逐分子等权报告相对能量和力的 MAE、RMSE，低能区力误差，能量跨度，扭转曲线，P50/P90/P95/P99 和最差样本。给出按分子 bootstrap 的置信区间，并与同次实验的随机初值对比。
- 先在开发集上固定唯一候选，再做一次独立留出评估：PubChem 留出、THEMol 46、二肽分开报告，外部留出按骨架见过与否分层。不得根据留出结果重新调参。

## 8. MolHub 模型版本与交付

- 唯一候选用 MolHub 登记为新的本地版本（坐标形如 `model:molcrafts/fugue@0.0.1-pretrial`），不覆盖已有版本。记录内容：架构的 Git 提交、训练配置、数据派生摘要、随机种子、权重摘要、评测结果。MolHub 已支持 `model` 这一 kind；缺的登记或加载能力在 SDK 里补齐并测试，禁止手工生成交接文件。验收：按坐标重新加载候选，复现开发集预测。
- 恢复状态只服务于本次运行，包含模型、优化器、调度器、采样器、随机数状态、进度和版本信息。验收后清理重复检查点和临时输出。
- 交付以下内容：push 到 `feat/fugue` 的可复现代码；已验证的启动和恢复命令；MolHub 坐标；精度与性能报告；资源预算；已知局限。只交一套候选参数。没有达到验收条件时写明失败原因。

## 9. 进度清单

在 `benchmarks/fugue/CHECKLIST.md` 中维护。每一项写明实际证据（提交 SHA、作业号、指标、日志位置），验证后勾选，每勾一项就提交并 push。清单首部汇报完成比例、正在运行的任务、真实指标、阻塞项，以及按实测吞吐估算的剩余时间。

- [ ] 01. 拉取 `feat/fugue`，建 GH200 环境并重编原生库，核验硬件和三仓库 SHA
- [ ] 02. MolHub 新增 SPICE，resolve/fetch SPICE 与 THEMol 042
- [ ] 03. MolPy 过滤、身份与骨架、划分登记，验证隔离
- [ ] 04. 写 `fugue.md` spec，实现 Fugue（nn.Module、编译零 break）
- [ ] 05. 无缓存从零初始化，验证种子和可训练参数
- [ ] 06. CPU FP64 数值验证，GH200 FP32 复现
- [ ] 07. 小批过拟合、梯度、断点恢复
- [ ] 08. 训练前优化门：剖析、批量标定、compiled 一致性
- [ ] 09. 学习率筛选与 8 epoch 联合预试
- [ ] 10. 开发集选模，独立留出评估
- [ ] 11. MolHub 本地版本登记与重新加载验收
- [ ] 12. 交付命令、报告和资源预算，清理临时文件

预试完成后停止，不启动大规模训练。
