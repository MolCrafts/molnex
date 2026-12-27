# 柔性小分子的原生二面角与 1–4 非键项

这个目录提供 22 组可以直接运行的 LAMMPS 周期输入和 20 个单点导表请求。网络已经完成对两个分子模板的推断。每个模板有两份不同坐标和速度的副本。LAMMPS 自己计算多极、互极化、曲线、谐振键角和二面角。时间积分使用 `fix nve`。静态表运行期间不需要 Python、神经网络、模型插件或训练权重。

## 复跑一条轨迹

首次使用先校验完整性。在解压目录运行，使用具备 AMOEBA、MOLECULE 和原生 table 势的 LAMMPS。以下两种方式任选其一。MolPy 方式另需 molcrafts-molpy 0.20.1 和 NumPy，会核对读回的帧、文件完整性和相对参考日志的最大热力学差。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1
(cd native/ethanol-P2-256 && lmp -in system.in)
# 或由 MolPy 调用同一引擎
python run_with_molpy.py native/ethanol-P2-256 run1 --lmp /path/to/lmp
```

验证所用的原版 LAMMPS 是 22 Jul 2025 Update 4，单进程 FFTW。不要移除 `special_bonds`、`pair_modify`、AMOEBA 分组信息或更改邻居列表的拆分。不同 FFT 实现可能有浮点舍入差异。只运行来自可信来源且已核验的输入。

## 为另一个受支持的体系导表

已有 [61 版离线包](../general-ff-61-tables.zip) 时，在本目录可运行如下命令。示例把解压后的基础包路径写作 `../tables61`，需要 Python 3.12、CPU PyTorch、[配套的 MolPy](../MOLPY.md)、SciPy 和 NumPy。若使用整合包，可用其 `ff.py flexible` 和相同的 JSON 请求。

```bash
python flex79.py requests/ethanol-P2-256.json --base ../tables61 --plan
python flex79.py requests/ethanol-P2-256.json --base ../tables61 --slice selected
python flex79.py requests/ethanol-P2-256.json --base ../tables61 --weights selected --quick --out ethanol
python run_with_molpy.py ethanol run2 --lmp /path/to/lmp
```

- `--plan` 列出体系元素和所需权重。`--slice` 仅复制需要的文件。`--quick` 选择示例用 36³ 七阶 PME 和 10⁻⁶ 互诱导阈值，省略时为 64³ 八阶和 10⁻¹⁰。改变体系大小或状态点须重新检查数值误差。
- `templates` 每个模板含一个唯一名称、显氢映射 SMILES、按映射编号从 1 连续排列的分子坐标。`velocity_A_fs` 同顺序。使用 LAMMPS `real` 单位，立方盒边长大于 24 Å 且不大于 32 Å。禁止跨分子键和拆散的周期镜像。
- `harmonic` 按模板提供所有无向键、角和相隔三条键的路径。`bonds` 行是 `[i,j,K,r0]`，`angles` 为 `[i,j,k,K,theta0]`，角平衡值以度给出，角力常数以弧度计。势能是 K 乘偏差平方。`dihedrals` 行为 `[i,j,k,l,K,d,n]`，采用 K(1+d cos(nφ))。K 为 kcal/mol，d 为 ±1，n 为 1 至 6 的整数，每条路径只允许一个谐波。水的二面角数组为空。
- `scale14` 分别给出 `permanent_and_penetration` 和 `repulsion_and_dispersion`。示例为 5/6 与 1/2。1–2、1–3 排除，1–5 的永久项和径向项全开。每个分子形成一个极化组，主胞组内的直接场及做功场排除，诱导偶极仍互相耦合。`steps=0` 另可令两值均为零做诊断。每个类型对生成的曲线 A 为按两种因子加权的穿透与短程，B 为相应补项。1–4 只用 A，其他完整非键对用 A+B。裸永久多极由 AMOEBA 单独应用相同的静电比例。
- P0、S1、P1 采用 30A，S2 和 P2 采用配套的 60A。数字表示永久矩的最高阶，P 表示启用互诱导，S 关闭互诱导。只接受 `penetration=true`。取每种显氢图一次网络结果，积分时局部坐标轴随几何更新。
- 示例键、角和二面角系数取自本机 AmberTools `gaff2.dat`，独立于 R1。乙醇中 hc–c3–c3–h1 使用 X–c3–c3–X 的 1.4/9 通配项。示例没有复现 GAFF2 整套非键模型。网络原本用分子间数据拟合，分子内使用属于迁移试验。

## 验证边界

限定普通同位素、中性非线性闭壳层饱和单键树，键图直径不超过四条键。局部坐标轴限无方向、单 Z、Z 后 X 和平分线。范围外包括环、离子、约束、反常二面角、多重谐波或需要其他局部轴的分子。现有多中心示例为甲醇、乙烷、二甲醚和乙醇分别与水。另有单中心例子见 76 版。

`evidence/points.json` 与 `evidence/trajectories.json` 保留全部分项误差、1–4 开关对照、轨迹二面角、能量漂移和步长对照。`-256` 为 0.05 fs × 256 步，`-512` 为 0.025 fs × 512 步，物理时长均为 12.8 fs。这些是短时工程检查，无法据此确定扭转势的化学精度、体相性质或长期稳定性。
