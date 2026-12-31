# 用 LAMMPS 直接运行 729 个刚性水分子

这里是 34 号液态水压力诊断的实际输入，使用 B8-M R1 的静态电荷、球形穿透和 26A S 短程系数。离线脚本已用 MolPy 生成并回读核对数据文件。运行阶段只需要支持 MOLECULE、KSPACE、RIGID 及这些原生命令的 LAMMPS。核对版本为 22 Jul 2025 Update 4。请在新目录解压，每次运行使用独立目录以免覆盖轨迹。

```bash
sha256sum --check SHA256SUMS
OMP_NUM_THREADS=1 lmp -in pilot.in
```

`pilot.in` 为已跑完的 1,024 步工程检查，原始日志在 `reference/pilot.log`。核对版本、原子数、刚体数、网格、初始温度、能量、输出帧和退出状态。硬件和编译方式会影响计时与轨迹。第 0 步的 `Press` 使用刚体初始化估计，不能作为平衡压强。`v_pcom` 用引擎的质心速度、实空间和倒空间维里及原子外力重算分子压力。

完整输入在 `system.in`，包含每 8,192 步交替写出的二进制断点，和上述检查共享初始坐标与速度。下列命令运行种子 137 的 262,144 步模拟。另两个种子各有独立的初速度，本包只附一个。

```bash
OMP_NUM_THREADS=1 lmp -in system.in
```

- `system.data` 含盒子、质量、原子、分子编号、键、电荷、已投影到刚体的初速度。`reference/charges.tsv` 为便于查阅的电荷表副本。
- `system.table` 含按同分子和异分子划分的径向能量及力。`pair_style hybrid/molecular`、`kspace_style pppm`、分裂参数 0.36、特殊键缩放及分子编号必须配套使用。运行时没有模型、插件或 Python 回调。
- `fix rigid/nvt molecule` 完成积分和恒温。步长 1 fs，298.15 K，固定密度 997 kg/m³。`oxygen.dump` 每 256 步一帧，`frames.dump` 每 4,096 步一帧。正式区间为 (65536, 262144]。
- 本算例只用于检验从通用参数表到刚性水体系的迁移性。无多极、极化、柔性或长程色散修正。密度是指定值。不能据此把它当作已验证的水模型。
