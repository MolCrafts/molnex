# 用同一份非键参数读取十个刚体构型

每个目录是一套可直接运行的 LAMMPS 输入。`system.data` 保存原子顺序、类型和拓扑信息，`system.in` 指定能量函数和 [rerun 指令](https://docs.lammps.org/rerun.html)，`poses.dump` 保存十组坐标。27A 的径向表是 `system.table`。带永久多极或极化的目录还需 `system.prm` 与 `system.key`。坐标切换不改变势函数，网络调用为零。

## 直接运行

以下命令在解压后的根目录运行。使用 LAMMPS 22 Jul 2025 Update 4，包含 MOLECULE、AMOEBA 及表格势。此处读取的都是有限簇，没有周期性边界和长程网格。

```sh
sha256sum -c SHA256SUMS
(cd Br1-p1-p2 && OMP_NUM_THREADS=1 lmp -in system.in)
(cd Br1-p1-s0 && OMP_NUM_THREADS=1 lmp -in system.in)
(cd Br1-p1-ff26 && OMP_NUM_THREADS=1 lmp -in system.in)
```

`Br1-p1-p2` 使用电荷、偶极、四极和互诱导，`Br1-p1-s0` 保留单极并关闭诱导。27A 的六个分支都有穿透和配套排斥、色散表。名称末尾 s 为静态，p 为极化，0、1、2 代表保留到电荷、偶极、四极。`ff26` 使用 ByteFF-26 的电荷、LJ 和算术 σ 混合，显式排除所有分子内非键项。原子顺序与原始表相同。该对照未调整电荷，不建议直接转用于周期盒。

## 通过 MolPy 启动相同的输入

安装 MolPy 0.20.1、NumPy 和 Python 3.11 以上版本。输出路径应尚不存在。

```sh
python run_molpy_scans.py Br1-p1-p2 replay --lmp /path/to/lmp
python run_molpy_scans.py . all-results --all --lmp /path/to/lmp
```

脚本用 `mp.engine.LammpsEngine` 运行同一个可执行文件，由 MolPy 读回能量和受力。`identical_dump` 表示力文件是否与已验证构建逐字节相同，编译环境差异可能改变末位。`case.json` 提供十个原生相互作用能、原子序数、分子界线与输入校验和。`reference.csv` 提供逐帧能量。数值来自已导出参数，未附任何可训练网络。

## 读数范围

- 输出 `Step` 0–4 的 C–X–P 角为 180°，5–9 为 130°。每组的 X–P 距离依次为 2.50、2.90、3.30、3.90 和 5.00 Å。相同距离的两方向共享每个单体的固定内部几何。选自 50 的四对拟合区校准构型，自建坐标。每一行是独立构型，步号仅标记数据序号。
- 27A 读 `v_interaction`，已经从 `PotEng` 扣除了刚体中远邻的恒定分子内静电项。`ff26` 读 `PotEng`。能量为 kcal/mol，`frames.dump` 的原子力为 kcal/(mol·Å)。参考表用同一程序输出，验证的是参数导出、开关和引擎复现。量化误差需另行评价。
- 适用于固定构象能量扫描。更换分子、原子次序、键拓扑或改变内部构象，都应重新评估适用性。全体距离须在表的 0.45 至 14 Å 范围内。此处没有执行时间积分。实际轨迹见 22 的柔性固定电荷示例或 45 的周期刚体示例。

对照模型使用 [ByteFF2 官方仓库](https://github.com/ByteDance-Seed/byteff2) 的 ByteFF-26 参数。代码许可见 LICENSE。
