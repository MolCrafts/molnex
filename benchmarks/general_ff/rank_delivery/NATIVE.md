# 30A 与 60A 的原生输入和复跑记录

这份压缩包无需推理环境、模型权重或训练数据。每个算例放在单独目录，复制到可写目录运行，避免覆盖结果。使用启用 AMOEBA、MOLECULE、RIGID、KSPACE 等所需包的 LAMMPS。有限簇验证用 30 Sep 2026，周期盒用 22 Jul 2025 Update 4。运行前执行 `sha256sum --check --quiet SHA256SUMS`。

```bash
cp -R cluster/cluster-60A-P local-cluster
(cd local-cluster && /path/to/lmp-2026 -in system.in)
cp -R box/mix-60A-S local-box
(cd local-box && /path/to/lmp-2025 -in system.in)
```

可选的 MolPy 0.20.1 启动器直接调用外部 LAMMPS，读取轨迹并比较热力学列，依赖 NumPy。输出目录须尚不存在。

```bash
python run_with_molpy.py box/mix-30A-P result-30 --lmp /path/to/lmp-2025
python run_with_molpy.py box/mix-60A-P result-60 --lmp /path/to/lmp-2025
```

每个版本有六种输入，每种各含 S 和 P。两档都包含电荷穿透和永久多极到四极。S 关闭互极化，P 打开互极化，配套的短程系数随档位改变。30A 是原有零阶训练表直接开启二阶。60A 在固定二阶永久场下重新拟合短程项。

- `cluster/cluster-…` 为 17 原子有限簇。`box/mix-…` 为 33 原子混合盒，`box/water-…` 为 9 原子水盒。三者分别执行 128 步刚体 NVE，步长 0.1 fs。周期算例每 8 步存一次，有限簇每步存一次。
- `cluster/far-…` 为开发组长距离单点，仅测试 `gas16` 边界。`box/shifted-…` 和 `box/reordered-…` 分别为平移和重排单点。所有单点仅计算初始构型。
- `reference.log` 为封存的引擎记录，`report.json` 包含输入与轨迹摘要和独立核验。`measurements.csv` 汇总所有案例。`max_site_error` 为最大原子力分量差，单位 kcal/(mol·Å)。`max_energy_error` 与 `max_drift` 为 kcal/mol，漂移的归一化方式见 `drift_basis`。`seconds` 是日志内单次循环耗时，含输出开销。不同体系和编译选项不能直接外推。
- 运行短轨迹验证引擎、刚体和力表一致性。不能用能量守恒代替量化误差、液相热力学和长时稳定性验证。对模型选择请同时查看 59 的新配对结果。
