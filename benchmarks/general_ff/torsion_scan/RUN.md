# 同角度气相扭转对照

打开 `report.html` 即可查看五条扫描。主模型、对照和路径可切换。滑动扭转角或点击曲线可查看对应构型。另一个滑块只改变查看方向。数字与构型已嵌入，无需联网。

本例用于判断固定几何下的分子内相互作用误差。没有做构象优化。输入由 79 的给定 GAFF2 键合项与 B8-M R1 离线非键参数生成。每张表只计算一次分子图。LAMMPS 读每个构型，直接算能量与原子力，不在时间上推进。高阶多极局部轴和径向表均由原版引擎处理。

## 直接复核

解压后进入根目录。可用以下两条命令核对归档和指标。第二条只用 Python 3 标准库，建议 Python 3.12。它会逐帧检查 780 个原生读数、两个副本、原子坐标和受力投影，并从 1,440 行数据重算能量与扭矩 MAE。独立使用原生输入不需要 Python。

```bash
sha256sum --check --quiet SHA256SUMS
python3 recheck.py
```

在新目录复跑。使用 LAMMPS 22 Jul 2025 Update 4，含 AMOEBA、MOLECULE 和表势等所需支持，OMP 单线程。已用 MolPy 0.20.1 的 LammpsEngine 验证。

```bash
cp -r native/ethanol-P2 example
(cd example && OMP_NUM_THREADS=1 lmp -in system.in)
```

对照 `reference/ethanol-P2/log.lammps` 和 `frames.dump`。输入含两个几何相同、相距超过截断的副本。任意两副本间最近距离在 `case.json` 的 `min_cross_A` 中。能量取热力学表 `PotEng` 的一半，力取第一个副本。程序已核对副本间力的一致性。`system.in` 用 `rerun poses.dump dump x y z box no` 读所有位置，固定非周期边界和截断。输入中的 NVE 固定器用于引擎初始化，未作积分。第 0–23 帧是 0° 到 345°，第 24、25 帧为 45° 减、加 0.0001 rad。乙醇同一份输入包含两条扫描，各 26 帧，先 C–C 再 C–O。

## 数据

- `curves.csv` 每条路径、每种方法各 24 个角度。能量字段为每分子 kcal/mol。跨方法只比较分别减去本扫描均值后的能量。原始电子总能与经验势的零点不同。扭矩字段为 kcal/(mol·rad)，沿从第二到第三原子的右手轴。由被转动一侧各原子力矩的轴向投影相加得到。`axes.csv` 和 `macro.csv` 分别列出逐轴与等权误差。势垒使用实际网格的最大值减最小值。
- `qm` 为 130 个解析梯度记录，含独立差分用的 10 个附加点。CPU PySCF 2.15.1，闭壳层 RKS ωB97M-V/def2-TZVPD，密度拟合，积分网格与辅助基响应开启。`evidence/geometry.json` 记录显氢映射。`path` 从 1 编号，`moving` 与 `bonds` 为从 0 开始的数组索引。`parameters` 记录原生表参数。`evidence/spec.md` 是计算前固定的口径。
- `P2`、`S2` 使用 60A。`P0`、`P1`、`S1` 使用 30A。`off14` 是关闭 1–4 的 P2。`host` 仅有宿主键合项。分子内静电与穿透的 1–4 缩放为 5/6，排斥色散为 1/2，1–5 保留。一个分子一个极化组，真空单分子的直接诱导场为零。P 和 S 各有独立的短程表。
- `ff` 是 ByteFF‑26 五个成员的平均参数，用原版势函数计算。`pol` 是 ByteFF‑Pol‑25。`host_ff` 和 `host_pol` 仅取这两个模型的官方非键层与相同的宿主键合项相加，用于归因。固定的发布版本、参数摘要及计算结果在 `evidence/external.json`。包内不含对方模型、源码或训练集。
- 甲基有近似对称的重复位置，乙醇含两根轴。四个小分子的结果不能外推到新化学空间、弛豫扫描或液体。气相键合项来自给定参数，本实验没有重新训练。
