# 可选扭转修正 · R1 / 60A P2

用于检查显氢小分子中羟基与碳链转动的实验插件。只在导表时使用已经导出的原子电荷和键图。导表后，LAMMPS 的 `dihedral_style multi/harmonic` 直接计算键内修正，其他项不变。没有神经网络回调。关闭该项时直接使用原始导表目录即可，原表不会被覆盖。

## 先用原生 LAMMPS 复算

在解压目录执行。验证使用 LAMMPS 22 Jul 2025 Update 4、FFTW、单进程，编译包为 MOLECULE、KSPACE、AMOEBA 和 RIGID。两套例子各有两个乙醇和两个水，共 24 个原子。quick 使用 36³ 网格、7 阶插值，full 使用 64³、8 阶。初始速度、步长 0.05 fs、NVE 256 步相同。12.8 fs 只能验证实现，不能说明长期稳定性或物性精度。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd examples/quick && lmp -in system.in)
```

也可用 molcrafts-molpy 0.20.1 和 Python 3.12 运行 `python run_with_molpy.py examples/quick replay --lmp /path/to/lmp`。脚本预设 120 秒，较慢机器或 full 示例请从命令行直接运行 LAMMPS。已验收的输出放在 `reference/`，供对照。运行用的目录应保持独立。

## 重新导出

先用配套 B8-M 离线工具在 CPU 上导表。以下命令从本插件的根目录执行。将 `KIT` 换成离线工具的绝对路径，使用其 Python 环境。输出路径应尚不存在。`--quick` 可省略。

```bash
KIT=/absolute/path/to/offline-kit
python "$KIT/ff.py" flexible "$KIT/requests/ethanol-P2-256.json" --quick --out base
PYTHONPATH=src python -m bond_harmonics.apply base augmented --weights fit.json
diff -qr examples/quick augmented
(cd augmented && lmp -in system.in)
```

`diff` 用于同一套环境和示例。不同平台的浮点末位可能不同。核对 `parameters.json` 里的 `torsion_residual`、`inference.json` 的 `additional_graph_calls=0` 和 `graph_calls_per_step=0`。每个扭转路径保留原 K、符号与三重谐波，叠加按中心键归一化的一、二、三重余弦项。甲基端只允许三重项。LAMMPS 系数按 cos(φ) 的 0 到 4 次幂排列，最后一项为零。

## 边界与数据

- 仅限原始 R1 + 60A、二阶永久多极、穿透和互诱导均开启。静电和短程 1–4 比例分别固定为 5/6 和 1/2。只接受原有柔性入口已能导出的分子。`bond_harmonics.apply` 额外检查每条路径的 K、符号、频率和图结构。其他宿主系数、质子化状态及拓扑未获验证。请勿绕过检查直接调用内部写表函数。
- 拟合使用甲醇、乙烷、二甲醚、乙醇 4 图 5 个转轴共 120 点。新图为丙烷、异丙醇、叔丁醇。允许水共存。转轴扫描是固定其他内坐标的相对能量，不能代表弛豫或溶液自由能。36 个线性系数的数据秩仅 11。对近邻以外的化学环境没有泛化保证。
- 新图按分子等权，能量 MAE 从 0.457 降至 0.091 kcal/mol，扭矩 MAE 从 1.046 降至 0.213 kcal/(mol·rad)。乙醇 12 × 8 二维表有残余的转轴耦合误差。完整曲线、评分和验证记录见 `evidence/`。`base` 表示 60A P2，`control` 只调三重项，`multiple` 对应该插件，`ff` 与 `pol` 为比较对象。所有检查均保持非键项不变。
- 不包含通用键角模型，未改变默认发行配置。只需数值表时不需要装 PyTorch、MolPy 和推理工具。
