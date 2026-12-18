# B8-M · 已导出的原生算例

解压 `general-ff-57-native.zip` 后在根目录执行 `sha256sum -c --quiet SHA256SUMS`。本包没有模型权重。运行 LAMMPS 只需要对应目录内的 `system.*` 文件和支持所列势函数的引擎。请在副本中试跑，避免覆盖参考文件。

## 柔性固定点电荷

`charge/R1`、`charge/physical`、`charge/24A` 使用同一 7,800 原子体系、初态和其余势函数，按 ID 写入三种不同电荷。保留了测试体系的键合、LJ、1–4 缩放、介电常数和网格设置。只有固定电荷来自此次导表。用 LAMMPS 22 Jul 2025 Update 4 的完整构建，需 MOLECULE、EXTRA-MOLECULE、KSPACE 等及 Fourier 二面角。可用 `lmp -h` 核对。以下对照还需 Python、NumPy 和 molcrafts-molpy 0.20.1。

```bash
cd charge/R1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
cp -R inputs lammps
(cd lammps && lmp -in system.in)
python run_inside_molpy.py inputs mp0 --steps 0
python run_inside_molpy.py inputs mp64 --steps 64
python compare.py lammps mp0 mp64 my-comparison.json
```

`run_inside_molpy.py` 调用 `molpy.md.MD`。这条路径不启动 LAMMPS。`compare.py` 比较两套积分器在 0 和 64 步的势能、动能、位置、速度和力，并对照预先设置的限值。`comparison.json` 是本次实测记录。0.25 fs × 64 = 16 fs，只检查短时实现一致性。输入带校验，换数据后不能直接沿用对照程序的签名和验收限。

## 有限簇与周期盒

刚体样例在 `cluster/*`、`box/*` 下。`s` 表示关闭诱导，`p` 表示开启诱导，27 和 30 对应短程读出，`r0/r1/r2` 表示单极、再加偶极、再加四极。`cluster/charge` 只做库仑单点。`cloud/31B` 是含电荷穿透的气相静电单点。有限簇的相互作用比较应使用日志末尾扣除孤立参考的数值。

```bash
cp -R cluster/p30r2 test-cluster
(cd test-cluster && lmp -in system.in)
cp -R box/mix-r2-P test-mix
(cd test-mix && lmp -in system.in)
```

有限簇测试使用 LAMMPS 30 Sep 2026，周期盒使用 22 Jul 2025 Update 4。刚体运动需要 RIGID，分子模板与高阶多极还可能需要 MOLECULE、AMOEBA、KSPACE 及 FFT 支持。`box/water-r0-S` 和 `box/mix-r0-S` 走 `hybrid/molecular` 表和 Ewald。周期高阶实例用 AMOEBA、PME 和叠加表。已给出 2 个盒 × 6 种档位的 30A 输入。它们是原生文件核查用的小型低密度算例，不用于估计液体密度或介电常数。

也可在根目录通过 MolPy 启动 LAMMPS，下面的路径应换成本机的可执行文件。此处的积分由 LAMMPS 完成。启动器检查文件、警告、步数、原子 ID、轨迹有限性，有参考日志时还检查热力学量。

```bash
python run_with_molpy.py box/mix-r2-P my-mix --lmp /absolute/path/to/lmp
```

## 如何看精度

`evidence` 存放签名、原生算例误差和分组指标。`metrics.csv` 比较固定的 512 个分子对、每对三个距离。能量的单位为 kcal/mol，力指标取分子间合力误差的向量范数，单位为 kcal/(mol·Å)。这批有机体系含压缩构型，与水盒、柔性测试和卤素接触确认集分开统计。`ff` 和 `pol` 分别表示 ByteFF-26 与 ByteFF-Pol。原生计算和独立势函数参考之间的数值偏差、不同模型与量化数据之间的误差属于两种问题。具体统计定义、重采样方式、失败恢复和适用范围请看附带的报告。
