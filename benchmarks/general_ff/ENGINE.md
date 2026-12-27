# 离线参数化与原生分子动力学

同一显氢映射图只需离线推理一次，重复分子共用一张位点表。积分时没有神经网络、Python 力回调或 MolNex 插件。

柔性固定电荷体系既可以由 MolPy 0.20.1 的 `mp.md.MD` 进程内积分，也可以由 LAMMPS 运行。刚体恒温和 AMOEBA 互诱导用 LAMMPS。`mp.engine.LammpsEngine` 提供从 MolPy 启动外部 LAMMPS 的入口。

统一命令与实际输入见[离线导表](rank_delivery/README.md)。[引擎核验](offline/RESULTS.md)区分独立的 MolPy 积分和通过 MolPy 调 LAMMPS。由 LAMMPS 的 `rerun` 核算一批已有坐标时，时间不向前推进。短时轨迹稳定性另用真实积分检验。

## 哪个入口适合当前体系

| 任务 | 入口 | 使用边界 |
| --- | --- | --- |
| 已有有键、排斥、色散与约束，只要固定电荷 | [22 的离线导表](production/DEPLOY.md) | `b8m` 有效电荷或 `b8m-physical` 物理电荷。默认不加永久高阶多极、极化和穿透。元素分片由显氢映射图确定 |
| 同一静态电荷表做跨构象评估 | [24A 的可选电荷读出](multiframe/EXPORT.md) | 仍使用原引擎。跨构象和首构象存在取舍，见[确认结果](multiframe/RESULTS.md) |
| 对同一体系增加近场穿透 | [22 的周期输入](production/DEPLOY.md) | 物理电荷配价层穿透表。原有 1–4 缩放、相互作用混合约定和单位需要核对 |
| 仅要静态电荷和价层穿透 | [47 的 31B 导表](static_cloud/README.md) | 图输入生成 TSV，坐标输入生成零步原生静电单点。用于静电分量诊断，不能单独积分 |
| 小分子刚体簇的静态或互诱导非键模型 | [36 的离线输入](native_release/README.md) 与 [运行说明](native_release/NATIVE.md) | `mode=static` 为 S，`mode=mutual` 为 P。各自的排斥和色散另行拟合，必须整套切换 |
| 周期静态非键模型 | [36 的周期盒](native_release/README.md) | S，带 Ewald 或 PPPM，保留分子编号和 `hybrid/molecular` 的表配置 |
| 周期互诱导非键模型 | [37 的离线输入](polar_box/README.md) 与 [运行说明](polar_box/NATIVE.md) | P，原生 AMOEBA。限制为总电荷为零的小分子刚体盒，每个分子内任意两个原子最短路径至多三条键 |
| 在小簇上复核量化参考 | [42 的单点入口](contact_check/NATIVE.md) 和 [实测结果](contact_check/RESULTS.md) | 低阶 S/P 可显式使用 `gas14`。有限簇的单点保留至 14 Å，禁止在这个设置下推进时间 |
| 按元素、阶数、极化和穿透开关分别导表 | [43 离线选择](native_rank/README.md)、[原生输入](native_rank/NATIVE.md)、[真实几何](native_rank/CONTACTS.md) | 有限刚体簇，12 种纯静电单点，6 种附加 27A 短程作用的配置。图直径至多三条键 |
| 含远邻分子内项的有限刚性分子 | [46 离线扩展与原生示例](rank_cluster/README.md) | 关闭或开启偶极、四极、互诱导。只对固定位形减去孤立分子参考能。纯静电限单点，刚体轨迹须有短程项 |
| 二阶永久多极与配套短程表 | [61 的 60A 离线命令](rank_delivery/README.md)、[直接复跑](rank_delivery/NATIVE.md) | 固定穿透和二阶永久矩，S2 和 P2 在导表时选。关闭永久多极可另导出 27A 或 30A |
| 已核验的 60A 三水盒与混合盒 | [63 设置与完整计时](rank_solver/RESULTS.md)、[运行说明](rank_solver/NATIVE.md) | 不同盒长或精度目标先重新校验，保留严格导表默认值 |
| 频繁启动二聚体单点 | [70 拆表转换器](native_sections/README.md)和[实测](native_sections/RESULTS.md) | 只改变原生文本的组织方式。周期水盒未见加速，建议保留原表 |
| 在周期盒上开关永久偶极、四极和互诱导 | [44 离线扩展](rank_box/README.md)、[原生输入](rank_box/NATIVE.md)、[数值结果](rank_box/RESULTS.md) | 电中性小分子刚体盒，固定 27A S/P，10 个轨迹和 10 个平移、重排单点。只适用于固定构象 |
| 多中心柔性树、二面角与 1–4 缩放 | [79 导表](native_torsion/README.md)和[对照结果](native_torsion/RESULTS.md) | 宿主键角和每条路径一个谐波二面角。单键树最长四键。静电与穿透、排斥与色散分开缩放。原生 AMOEBA 和表势，积分时零次网络调用 |
| 单中心柔性分子的多极和互极化 | [76 的离线导表及现成输入](native_flexible/README.md)和[轨迹核验](native_flexible/RESULTS.md) | 只接受宿主提供谐振键、角的单中心中性单键树。精确传递局部轴，原生 LAMMPS NVE。未含约束、扭转、1–4 或面外项 |
| 含远邻分子内项的周期刚体 | [74 导出与重放](extended_box/README.md)与[数值验收](extended_box/RESULTS.md)，另有[快速重放](extended_solver/README.md) | 立方盒 (24, 32] Å，非线性中性刚体。30A P0、P1、S1 和 60A P2、S2，保留诱导响应。通过 65 个单点和十条短轨迹 |
| 比较 729 个水开启永久多极与互诱导的开销 | [45 六档原生计时](rank_cost/RESULTS.md) | 同一坐标和三组配对初速，单线程 LAMMPS。仅检查短时运行成本和转译一致性 |
| 729 个水的 298.15 K 稳定性检查 | [34 静态](liquid_check/RUN.md) 与 [38 互诱导](polar_liquid/RUN.md) | 密度 997 kg/m³ 是输入。初态远离平衡。短例只验证输入、引擎和输出 |

22 的电荷表支持 H、B、C、N、O、F、Si、P、S、Cl、Br、I。36、37、43、44 和 46 的联合非键表目前覆盖其中除 B、Si 外的 10 种元素。永久高阶多极由 43、44 和 46 独立导出。46 在有限簇中解除图直径三条键的限制，仍要求局部轴可表示，该轮短程参数未按高阶模型重训。60A 另行在二阶场下拟合。未知元素、开关组合与错误映射会被拒绝。B8-M 架构和 R1 权重已冻结，后续非键模型为实验版本。单独替换电荷可能破坏与原力场其他项的配平。

## 用一套参数读取多个坐标

[十二种配置的复核](cluster_transfer/README.md)使用同一组 1,536 帧。有限簇单点默认不自动扩展范围。源码中的 `gas14` 和 `gas16` 分别要求所有原子间距小于 14 或 16 Å，且大于 0.45 Å。每帧都要满足范围，程序在交给引擎前检查。两档只允许 `steps=0`。较早的 57 离线包只支持 `gas14`。

[52 的输入和说明](native_scans/README.md) 通过 `rerun` 依次读取同一固定构象分子对在两个方向、五个距离下的坐标。对同一个开关组合，十个构型共用一份表。用 MolPy 0.20.1 驱动同一 LAMMPS 可执行文件重放四对校准样例的 28 个输入，280 帧能量与直接运行一致，原子力文件逐字节相同。独立导出首尾两个构型的 48 个核验点，最大能量差 1.07×10⁻¹⁴ kcal/mol，最大原子受力分量差 1.43×10⁻¹⁴ kcal/(mol·Å)。这里只读预备坐标，没有时间积分。

```bash
(cd Br1-p1-p2 && OMP_NUM_THREADS=1 lmp -in system.in)
python run_molpy_scans.py Br1-p1-p2 result --lmp /path/to/lmp
```

[46 的 514 对结果](rank_cluster/RESULTS.md) 将总能对照和永久静电分开。高阶总能改善中存在误差抵消。用 [49 的距离检查](contact_coverage/README.md) 可在开始计算前核对训练接触覆盖。周期水的首批长轨迹和压力复核见 [34 的定容结果](liquid_check/RESULTS.md)。

## 直接复现

每个示例都在独立的新目录中解压。以下以 `general-ff-36-26A-lammps.zip` 的水三聚体为例，已经生成原生输入，运行不需要 Python。

```bash
sha256sum --check SHA256SUMS
cd 26A/water3-mutual
OMP_NUM_THREADS=1 lmp -in system.in
```

另一种入口是用 [MolPy 驱动](../../interface/tests/general_ff/run_with_molpy.py) 从解压根目录启动同一输入。要求已安装 MolPy 0.20.1，给 `--lmp` 指定带相关包的 LAMMPS 可执行程序。每次使用新输出目录。

```bash
python run_with_molpy.py 26A/water3-mutual trial --lmp /path/to/lmp
```

`system.data` 是初态和拓扑，`system.in` 包含原生势配置和 [rigid/nve 或 rigid/nvt 积分命令](https://docs.lammps.org/fix_rigid.html)。`system.table` 保存离线求得的径向能量和力。P 另有 `system.prm` 和 `system.key`，包括静态位点与 [AMOEBA](https://docs.lammps.org/pair_amoeba.html) 的求解设置。`log.lammps`、`frames.dump` 及可选的 `oxygen.dump` 是原生输出。没有 GPU 需求。

## 只使用需要的物理项

纯电荷有限簇单点在 43 选择 `permanent_rank=0`、`penetration=false`、`polarization=false`、`short_range="off"`、`steps=0`。原生文件里只有普通库仑，无高阶头、局部多极、短程表和诱导迭代。若保留用户已有柔性势中的有键与短程作用，改用 22 的电荷表。

43 和 44 的同几何分支使用 `r1` 表示保留到永久偶极，`r2` 表示保留到四极。S 关闭互诱导，P 开启。直接运行 44 的示例时，进入 `mix-r2-S` 或 `mix-r2-P` 后执行 `OMP_NUM_THREADS=1 lmp -in system.in`。读入数据后，刚体、长程静电、表势和诱导求解全部由 [LAMMPS](https://docs.lammps.org/pair_amoeba.html) 处理。单点的 `run 0` 不推进时间。验证代码只在引擎退出后读取轨迹。两种局部系在刚体运动下给出相同的能量、合力和力矩，不能据此认为变形时逐原子力相同。

## 已有柔性力场时

在 7,800 个原子的 R1 周期示例中，保留 GAFF2 有键及 Lennard-Jones 参数，只替换原子电荷。下载 `general-ff-22-native.zip`，解压后在根目录执行下列任意一条命令。第二条用 [MolPy 驱动脚本](../../interface/tests/general_ff/run_r1_molpy.py)，脚本读取原有输入，单独保存结果。

```bash
(cd effective/native && OMP_NUM_THREADS=1 lmp -in in.dynamics)
python run_r1_molpy.py effective/native result --lmp /path/to/lmp
```

这里的 MolPy 调用 `mp.engine.LammpsEngine`。LAMMPS 先用 FIRE 最小化，再以 0.25 fs 运行 4,000 步 `fix nvt` 和 4,000 步 `fix nve`。`mp.md.MD` 是 MolPy 另一个进程内积分入口。以上两条命令都由 LAMMPS 积分。水盒的原生多进程计时见 [1、2、4 个 MPI 进程对照](polar_liquid/MPI.md)，其吞吐只适用于该刚体算例。

## 用 MolPy 自己的积分器

[独立的双引擎示例](molpy_check/RUN.md) 从 R1 柔性体系重建同一份坐标与初速度。下载 `general-ff-40-molpy-md.zip`，解压后执行

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_inside_molpy.py inputs result --steps 64
```

[脚本](molpy_check/run_inside_molpy.py) 直接使用 MolPy 0.20.1。`mp.ff.PotentialCompiler` 从静态文本编译势参数。`mp.md.MD.run` 和 `VelocityVerlet` 在进程内推进。这个入口不依赖外部可执行程序。64 步后与独立 LAMMPS 对照，坐标分量最大偏差 3.63×10⁻⁷ Å，力分量 RMS 偏差 5.30×10⁻⁶ kcal/(mol·Å)。这里是两个独立积分器的一致性核对。原来 8,000 步的直接调用与 MolPy 启动 LAMMPS 的对照属于同一积分器复现，9 帧轨迹与 843 行热力学数据完全相同。

手头已有 MolPy Frame 时，可以用[离线电荷绑定](molpy_check/BIND.md)。[适配器](molpy_check/bind_frame.py) 检查显式 ID、元素、分子和拓扑，在副本中写入新电荷。随后再编译 MolPy 的势对象。`general-ff-41-bind-molpy.zip` 包含 7,800 个原子的原电荷初态、两种 R1 表和一步对照。

## 代码归属与数值复查

| 层次 | 做什么 | 入口 |
| --- | --- | --- |
| 分片与导表 | 选择真实的权重张量、复用不同的分子图、写引擎输入 | [分片](native_release/weights.py)、[刚体与静态周期导表](native_release/export.py)、[周期互诱导导表](polar_box/export.py) |
| 运行 | 使用 LAMMPS 二进制或 MolPy 的 `LammpsEngine` 启动同一引擎 | [原生短例](../../interface/tests/general_ff/native_switches.py)、[静态水盒](../../interface/tests/general_ff/native_liquid.py)、[极化水盒](../../interface/tests/general_ff/native_polar_liquid.py) |
| 独立核验 | 读取已保存的坐标，在相同几何上复算能量、力、维里和几何不变量 | [周期对照](polar_box/reference.py)、[质心压力](liquid_check/audit.py)、[网格误差](polar_liquid/validation.py) |
| 统计与回放 | 对固定轨迹计算分布与分块统计，生成无需联网的短轨迹查看器 | [静态统计](liquid_check/structure.py)、[匹配时段](polar_liquid/matched.py)、[回放](benchmarks_zh/engine.py) |

两个版本相关问题必须保留回归测试。LAMMPS 22 Jul 2025 Update 4 的周期互诱导算例在共用短程邻居表时会计入不应出现的分子内项。分开邻居表后若静电和极化共用 Ewald 分裂参数，能量偏差可低至 1.81×10⁻⁷ kcal/mol，同时力分量仍偏差 1.88 kcal/(mol·Å)。当前短程表按相同与不同类型拆成两个实例，采用 0.36 和 0.37 Å⁻¹ 独立求解。[保留的失败记录与源码定位](../../.claude/specs/general-ff-37-mesh.md) 给出复现依据。换版本与并行方式后应先核验能量和力。

已经验证模型导出到原生引擎的数值一致性。与独立量子参考的误差见 [ByteFF 同样本比较](benchmarks_zh/TRANSFER.md)。刚体示例没有训练柔性有键项，也没有验证任意溶液的物性。
