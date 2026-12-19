# 水盒的原生 LAMMPS 复算

这个目录包含 729 个刚性水分子的两套静态输入。S2 使用 R1 二阶永久场、穿透和 60A 静态短程表。P2 使用同一永久场，启用互极化并改用配对的 60A 短程表。每条轨迹在原生 LAMMPS 中完成。执行时不需要模型、PyTorch 或网络服务。

## 复现一条轨迹

先在本目录运行 `sha256sum -c SHA256SUMS`。参考构建是 LAMMPS 22 Jul 2025 Update 4、双精度 FFTW3 和 MPICH。`proof/build.sh` 和 `proof/build` 记录了构建与链接信息。编译时需要 AMOEBA、KSPACE、RIGID 等依赖。可执行文件由使用者的环境提供。使用 8 个 MPI 进程，每个进程一个线程。以下命令在单独目录执行 64 步的极化检查。

```bash
export OMP_NUM_THREADS=1
cp -R native/P-64 replay-P
(cd replay-P && mpiexec -n 8 lmp -in system.in)
```

`native/S-64` 是对应的静态检查。完整目录为 `S-137`、`S-1137`、`S-2137` 和相同种子的 P 分支。每次选择空白运行目录，原生程序会创建日志、轨迹和重启文件。`reference` 保留原始日志、氧原子和全原子快照，`proof/trials` 保存分段统计和文件摘要。参考计算经过退出码、步数、数值和压力检查。体系依赖于编译环境和并行归约次序，跨构建的长轨迹可能分离。

## 核查一个压力分项

```bash
python3 snapshot.py S-137-36864-PS replay-case
(cd replay-case && mpiexec -n 4 lmp -in system.in)
```

这里取自 S 的 137 号种子，第 36,864 步。PS 的第一位表示开启互极化，第二位表示选择 S 的短程表。SS 和 PP 使用配对表。SP、PS、S0、S1、P0 和 P1 只用于固定构型诊断。允许的步数从 36,864 到 65,536，间隔 4,096。脚本只读取标准库，核对摘要后还原五个输入文件。所有 384 份输入都经过逐字节回读。单点的速度被清零，比较原轨迹时需要加回质心动能贡献。

## 读数

- `tables/thermo.csv` 每隔 64 步记录原生温度、能量和压力。`com_pressure_atm` 是刚体分子质心压力，`raw_pressure_atm` 为原始原子统计。`selected` 标记分析窗口。
- `tables/statistics.csv` 包括 3 个种子各自以及合并的等时间结果。步长为 1 fs，分析时段为 (32.768, 65.536] ps，分为八个 4.096 ps 区块。每分子势能以 kcal/mol 计。`tables/rdf.csv` 记录氧氧径向分布。
- `tables/snapshots.csv`、`tables/switches.csv` 和 `tables/decomposition.csv` 分别列出每个原生单点、固定取样的作用项差和两组取样的对称分解。`field` 和 `table` 分别为同结构切换场和短程表的直接差。`structure` 来自两套轨迹对相同势的取样差异，`kinetic` 来自质心动能。四项相加等于 `replayed`。另列 `observed` 的原快照均值差和 `window` 的完整时间窗均值差。
- 这些是 298.15 K、固定体积的短 NVT 诊断。不能据此推断平衡密度、自由能或其他温压条件的性质。历史 KISS 运行未并入本批六条轨迹。
