# 用 LAMMPS 运行 729 分子刚体水的参数对照

解压后可直接在独立目录运行。每个目录的 `system.data` 已经包含质量、电荷、分子分组、显式原子、位置、速度和成键关系。`system.in` 定义原生势与 `fix rigid/nvt molecule` 积分器。26A S 另读 `system.table`。只需要支持 MOLECULE、KSPACE 和 RIGID 的 LAMMPS，核对版本为 22 Jul 2025 Update 4。使用可信输入。下列两条示例请各用一份新解压的副本，避免覆盖输出。

```bash
sha256sum -c SHA256SUMS
(cd spline-137 && OMP_NUM_THREADS=1 lmp -in pilot.in)
(cd ew-1137 && OMP_NUM_THREADS=1 lmp -in system.in)
```

种子 137 提供 `pilot.in` 和原始 `reference.log`，从与正式输入相同的初态积分 1024 步，仅供核对读取、输出和运行环境。所有 15 套均附 262144 步正式输入。三组种子为 137、1137、2137。同种子使用相同晶格、取向和初速度。每步 1 fs，温度设为 298.15 K，固定密度 997 kg/m³。长程静电用 PPPM，网格 36³，七阶。无诱导、永久高阶多极、柔性与长程色散补偿。

| 目录前缀 | H 电荷 e | 非静电参数 |
| --- | ---: | --- |
| spline | 0.41774156549 | 26A S，含近场电荷穿透、排斥、色散的径向表 |
| lj | 0.40891304612 | ByteFF-26 单水分子 LJ |
| ewq | 0.415 | ByteFF-26 单水分子 LJ |
| ewlj | 0.40891304612 | TIP3P-Ew 氧 LJ |
| ew | 0.415 | TIP3P-Ew 氧 LJ |

氧电荷为负二倍 H 电荷，ByteFF-26 原始 H 电荷为电中性微调至多 2.98×10⁻⁸ e。ByteFF-26 的 O 与 H 都有 LJ 位点。这里只检验该参数导出分支。Ew 对照采用 [Price 和 Brooks](https://doi.org/10.1063/1.1808117) 对应的 [0.415 e、3.188 Å 和 0.102 kcal/mol 参数](https://pmc.ncbi.nlm.nih.gov/articles/PMC10945489/)，沿用本对照的几何、截断、移位与热浴。注意 [LAMMPS 文档中的另一列取值](https://docs.lammps.org/Howto_tip3p.html) 为 0.417 e。ewq 和 ewlj 是人为交换单项的诊断组，不能当成已验证的水模型。

## 用 MolPy 调度同一份输入

可选。Python 环境需 MolPy 0.20.1 和 NumPy。`mp.engine.LammpsEngine` 启动外部 LAMMPS，MolPy 解析日志和氧坐标。指定可执行文件时用绝对路径。每次写入新目录。

```bash
python run_water_molpy.py ew-137 out-ew --lmp /path/to/lmp
python run_water_molpy.py lj-2137 out-lj --lmp /path/to/lmp --full
```

短跑默认记录与原始热力学数字、氧轨迹及全原子快照的一致性。单进程且编译和运行环境完全相同时可加 `--strict` 逐项核对热力学数字、逐字节核对轨迹。`--full` 执行正式输入，导出保留段的均值与简化焓估计。平台、线程、FFT 和浮点舍入都可能引起轨迹分离。

## 如何看输出

正式统计保留 (65536, 262144] 步的 3072 条热力学记录与 768 帧氧坐标。`Press` 是引擎原生压力，`v_pcom` 用质心速度、作用力和实空间与倒空间维里还原分子压力，单位 atm。初始晶格会明显升温，第 0 步刚体约束维里也有启动偏差。避免从启动段或 1024 步样例读取平衡性质。每个水分子的简化气化焓估计为 RT 减去盒内平均势能除以 729，忽略柔性、气相非理想和量子修正。密度是输入，结果不能作常压密度预测。
