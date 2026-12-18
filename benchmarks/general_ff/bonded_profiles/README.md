# 从分子图生成经典力场表

每个模板只在建表时调用图模型。程序生成完整的分子内键合项、点电荷和 LJ 12-6 参数。适用于 2 至 80 个显式原子、无形式电荷、闭壳层、每个原子至多四个邻居的小分子。支持 H、B、C、N、O、F、Si、P、S、Cl、Br、I。B、Si 和标为 S.O 的位点缺少本轮二聚体拟合覆盖，命令会报告使用初值的类型。输入原子序数、连接性、显氢映射及几何须一致。

研究用。随附输入用于非周期真空单点。未校准成键或断键、离子、过近重叠、长程周期、凝聚相或反应。内部表采用专用的有效点电荷，不能直接叠加物理多极、穿透、诱导或水盒的压力校正。GAFF2 和 OPLS-AA 指函数形式和约定，数值来自同一个内部表。投影是有损的。

## 同步与启动

用 rsync 同步同一批次的三个并列目录。`general-ff-classical` 提供经典势，`general-ff-compact-v2` 提供冻结的元素权重，`molpy-runtime` 提供本轮 MolPy。配套运行时面向 CPython 3.12 abi3、Linux x86-64 和 glibc 2.35 及以上。公开的同版本号不能证明具备新增接口，请核对配套目录的 SHA256SUMS。

在经典力场目录执行以下命令。`verify` 只用标准库。建议在干净的 Python 3.12 环境安装依赖，并让配套的 MolPy 先于系统包加载。每次使用新的输出目录。

```bash
python -ISB classical_ff.py verify
(cd ../molpy-runtime && sha256sum -c SHA256SUMS)
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/../molpy-runtime${PYTHONPATH:+:$PYTHONPATH}"
python classical_ff.py build --smiles CCO --profile internal --example --out ethanol
(cd ethanol/native && lmp -in system.in)
python classical_ff.py build --sdf input.sdf --profile gaff2 --out one
python classical_ff.py build --topology examples/topology.json --profile opls-aa --out table
python -B classical_ff.py render --table table --poses examples/poses.json --out mixture
(cd mixture && lmp -in system.in)
```

`--smiles` 可用普通 SMILES。未标号时由 MolPy 补氢并顺序编号，已有标号时所有原子包括氢都要给出唯一且连续的 1 到 N 映射。输出的 table.json 含映射后的 SMILES。`--example` 给单分子生成一个 MolPy 初始构象，坐标不参与图读出。`--sdf` 读一个三维分子，按 SDF 顺序编号并补缺失氢。`--topology` 读示例中的模板字典。可在 build 时加 `--poses` 一次写出静态表和原生目录。

`render` 和 `contacts` 仅读静态表、对应的 SHA256SUMS 和坐标。它们需要配套的 MolPy、NumPy、molcfg、mollog 及这些包的依赖，可在没有 PyTorch、SciPy 和 h5py 的环境运行。MolPy 核对原子映射、键图、已声明的立体化学、共价距离和非键接触。坐标 JSON 中每个实例指定模板和 `[映射号, 原子序数, x, y, z]` 行，坐标用 Å。模板可以重复，行按映射号匹配。原生文件为 system.data 和 system.in，运行需含 MOLECULE 的原版 LAMMPS。脚本使用完整的分子间和分子内非键和式，截断距离按输入包围盒对角线增加 5 Å，仅适用于这一构型。原子力在原生势内计算，无模型、坐标差分和轨迹依赖。

## 选择键合参数

`--readout spice` 为兼容已有表的默认值，使用 SPICE 构象能量和力校准。`--readout joint` 同时使用独立 THEMol 扭转扫描，在转换势函数前，以 25% 的 SPICE 读出和 75% 的联合读出混合内部线性系数。两种读出共享电荷、LJ 和拓扑约束。联合读出在开发集的扭转扫描误差更小，SPICE 上能量和力误差各增加约 2% 至 3%。二者仅在建表时有计算开销。

```bash
python classical_ff.py build --readout joint --smiles CCO --profile internal --example --out ethanol_joint
```

## 势函数和投影

键表为每条路径的原子映射号和参数向量。长度单位为 Å，能量为 kcal/mol，电荷为 e。内部 Morse 键按 D、α、r₀ 排列，势为 D[1−exp(−α(r−r₀))]²。两种投影采用 K(r−r₀)²。谐角表为 K、θ₀，平衡角以度存储，能量使用弧度之差的平方。正规扭转表是 cos(nφ) 的系数 aₙ。内部和 GAFF2 逐阶写为 |aₙ|[1+sign(aₙ)cos(nφ)]。OPLS-AA 写成四个 Kₙ = 2(−1)ⁿ⁺¹ aₙ。平面项按三个循环排列分摊，每行的系数乘 1−cos(2φ)。不同形式的能量常数不同，在同一分子内先去构象均值再比较。

| 形式 | σ 混合 | ε 混合 | 1–4 LJ | 1–4 Coulomb | 正规扭转 |
|---|---|---|---:|---:|---|
| internal | 算术 | 几何 | 1/2 | 2/3 | 1–6 |
| gaff2 | 算术 | 几何 | 1/2 | 1/1.2 | 1–6 |
| opls-aa | 几何 | 几何 | 1/2 | 1/2 | 1–4 |

最短共价路径为 1 或 2 的原子对不计非键，每个 1–4 对只计一次。默认投影使用热位移近似、1–4 傅里叶补偿和有限几何修正，OPLS-AA 另使用按接触频率投影的 σ。给目标形式加 `--calibration poses_for_fit.json` 可按模板提供至少两个无标签的几何。输入为模板名到形状为 [构象数, 原子数, 3] 的坐标数组的字典，按映射号依次排列。只拟合内部表的能量与力，不用量化标签。输出中标记的拟合内残差不可代替留出评估。

### 只在建表时使用键长分布

`--projection standard` 保持原有输出。两种谐键形式还可显式选择研究用的 `moments`。程序根据分子图预测每组等价键的长度均值与方差，再近似该分布上的 Morse 力。提供校准构象时，均值由图给出 75%，其余取实测值，方差仍来自图。内部势不能使用该开关。

```bash
python classical_ff.py build --smiles CCO --profile gaff2 --projection moments --example --out ethanol_moments
(cd ethanol_moments/native && lmp -in system.in)
```

256 个另取骨架上的转换综合误差降低了约 31% 至 37%，加构象校准后仍为样本内最小二乘下限的 1.272 至 1.284 倍，未达 1.25 倍目标。对原量化面板的回顾性检查中，八组力误差均降低。`joint` 在 SPICE 上的能量跨度误差增大，其中 OPLS-AA 的相对能误差也从 2.416 升至 2.488 kcal/mol。保留原默认值。随附 validation.json 记录本次独立编译、校准输入检查和原生引擎复核。历史精度来自独立评估。

### 分离非键修正

`--projection separated` 仅用于带 `--calibration` 的 `gaff2` 或 `opls-aa` 表。每个模板都需提供校准构象，另留构象做评价。OPLS-AA 达到转换误差阈值，GAFF2 未达到。该选项用于研究，默认仍为 `spice` 与 `standard`。

## 独立测量分子间相互作用

以下两个命令对同一份内部表求真空中不同实例间的相互作用能。只读静态表和坐标，计算过程中不写轨迹。默认使用 LJ 12-6 和点电荷。可选的 inner 在半径小于 0.84σ 的重原子对和小于 0.78σ 的含氢原子对上使用连续短程修正。修正只用于此处的分子间单点。不要把它的总能再叠加到原生输入。

```bash
python classical_ff.py build --profile internal --topology examples/topology.json --out cluster
python -B classical_ff.py contacts --table cluster --poses examples/poses.json
python -B classical_ff.py contacts --table cluster --poses examples/poses.json --core inner --forces
```

能量单位为 kcal/mol。力为 kcal/(mol Å)，依次按实例顺序、实例内映射号升序输出。此命令没有截断，适合小团簇。仍不适用于严重原子重叠或反应。
