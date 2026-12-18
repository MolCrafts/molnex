# 729 个水分子的原生 LAMMPS 输入与定容压力拆分

先打开 `report.html`。页面支持在离线环境下看每条轨迹、比较模型与种子、对照压力和汽化焓估计、检查 O–O 径向分布及 48 帧上的场和短程拆分。`tables` 中保留全精度结果。

本包由 B8-M R1 对一个显氢水分子图计算一次后导出。60A 为两组短程参数。S2 保留电荷、偶极、四极和穿透，P2 另开互诱导并配自己的短程参数。输入文件不引用网络。积分由原版 MPI LAMMPS 的 `fix rigid/nvt molecule` 完成，离线分析用 MolPy 读日志。测试环境为 LAMMPS 22 Jul 2025 Update 4，MPICH 5.0.2 与 FFTW3，需要 MOLECULE、RIGID、KSPACE 和 AMOEBA 等包。使用与该程序匹配的 MPI 启动器。

## 第一次运行

解压后在包根目录用 Bash 执行。以下两个例子各 64 步，用相同的种子和初速度。每次请用新目录，避免覆盖已有记录。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1
cp -r native/S-64 trial-S
cp -r native/P-64 trial-P
(cd trial-S && mpiexec -n 8 lmp -in system.in)
(cd trial-P && mpiexec -n 4 lmp -in system.in)
```

查看 `log.lammps`、`oxygen.dump`、`frames.dump`。以 `reference/S-64` 或 `reference/P-64` 里的输出作对照。MPI 求和顺序、构建选项和硬件会影响末位，长时间的坐标会分离。

## 重放 65.536 ps

生产输入在 `native/{S,P}-{137,1137,2137}`。S 用 8 个 MPI 进程，P 用 4 个。每个例子耗时可达数小时。例子如下。

```bash
cp -r native/P-137 full-P
(cd full-P && OMP_NUM_THREADS=1 mpiexec -n 4 lmp -in system.in)
```

`system.data` 保存 2,187 个原子的拓扑、坐标和速度，`system.prm` 给出多极等参数，`system.key` 设置求解器，`system.table` 保存径向表。`system.in` 定义周期长程势、短程截断、刚体与温控、输出和重启。`reference` 保存实际日志、氧与全原子帧、原始状态记录。状态记录列出了计算机上的输入输出哈希，分发包省略平台相关的二进制重启文件。`proof` 保存单轨、汇总、补跑、CPU 放置诊断和数值预检记录。图中速度取生产轨迹的完整循环时间，包含实际机器负载和一次中途 CPU 绑定调整的影响。

## 复核单帧

快照目录按取样分支、种子、步数、诊断分支命名。可取任意 `tables/snapshots.csv` 中的组合。输入用摘要去重。下面使用 Python 标准库取出在 P2 轨迹上仅换短程表的输入。此处只运行 `run 0`，不更新坐标。

```bash
python3 snapshot.py P-137-36864-PS point
(cd point && OMP_NUM_THREADS=1 mpiexec -n 4 lmp -in system.in)
```

对照 `snapshots/P-137-36864-PS/log.lammps`。SS、SP、PS、PP 的首字母指定静态或互诱导，后一个字母指定短程表。S1、P1 屏蔽永久四极，S0、P0 再去掉永久偶极，均沿用原分支的短程表。互诱导开关和永久矩阶数独立。混用表及降阶仅用于诊断。快照速度置零，分子构型压力按原子力矩修正到分子质心。采样时的质心动能项另列。

## 读数边界

- 997 kg/m³ 为给定密度。目标温度 298.15 K，步长 1 fs，温控阻尼 100 fs。每条后半段取 (32.768, 65.536] ps，按种子等权。三种初速度给出三次重复。512 个热力学点和 128 帧氧坐标有时间相关性。区块为每 4.096 ps，前半与后半均指分析窗口内部。位置均方位移取 4.096 ps，减掉整体平移，不能据此直接估算扩散系数。
- `tables/statistics.csv` 给出整窗、半窗和区块的温度、分子压力、每分子势能、简化的汽化焓估计 `RT − U/N`、O–O 第一峰和 3.3 Å 内配位数等。`thermo.csv` 包含起始段，`selected` 标出分析时间。`raw_pressure_atm` 是引擎原始压力，主结果用 `com_pressure_atm`。`rdf.csv` 的半径是 0.02 Å 分箱的中点。
- `tables/decomposition.csv` 给出 P2 减 S2 的对称拆分。两种取样上分别取 PS−SS 和 SP−SS 再平均，得到直接场和短程项。结构项取 PP、SS 在 P 和 S 两种采样上的差值的均值。压力需加质心动能差。`replayed` 为四项和，`observed` 为原轨迹对应 48 帧的差，`window` 为较密的全部热力学点的差。`sampling_error` 是观测子集减整窗。`switches.csv` 列出逐种子、逐取样的结果。`energy` 单位为 kcal/mol 水，`pressure` 单位为 atm。
- `spline`、`mutual` 是 26A S、26A P。`lj` 为从单个水分子导出的 ByteFF-26 电荷和 LJ，电中性修正对氢不超过 2.98×10⁻⁸ e。`ewq`、`ewlj` 分别只换为 Ew 的电荷或 LJ，`ew` 两者都换。各组沿用本项目几何、截断和热浴。它们不代表官方建议的溶剂方案。本包未含这些旧组的可执行文件和输入。Ew 参数沿用 [Price 与 Brooks 的工作](https://doi.org/10.1063/1.1808117)与[后续汇总](https://pmc.ncbi.nlm.nih.gov/articles/PMC10945489/)所列的一组取值。压力与焓的参考来自 [NIST 298.15 K 饱和表](https://www.nist.gov/system/files/documents/srd/NISTIR5078-Tab1.pdf)，O–O 结构参考见 [Skinner 等](https://doi.org/10.1063/1.4790861)。参考线用于判断偏离方向。未验证平衡密度、气液共存或长时间稳定性。
