# 63 · 两个已核验小盒的 LAMMPS 加速输入

本包只适用于随附的三水盒和八分子混合盒。如要加减分子、改变盒子、相互作用或初态，须重新导出并核验。两组均为 60A 离线表，S 保留二阶永久多极和穿透，P 另开互极化。短程表按分支配套。每步不调用网络。这里只调整求解器，默认导出仍采用 61 的严格设置。

## 复跑

在解压目录下核对 SHA-256。示例需要启用了 AMOEBA、KSPACE、RIGID、MOLECULE 等相应包的 LAMMPS，验收版本为 22 Jul 2025 Update 4，单进程单线程。目录名可将 `mix` 换为 `water`，`P` 换为 `S`。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1
cp -R mix-60A-P run-mix
(cd run-mix && /path/to/lmp -in system.in)
```

也可用 Python、NumPy 和 molcrafts-molpy 0.20.1 调同一引擎，读取力、位置和热力学列。输出目录需尚不存在。启动器会报告与对应参考日志的热力学最大绝对差。在其他编译器和机器上逐字节相同没有保证。

```bash
python run_with_molpy.py mix-60A-P checked-mix --lmp /path/to/lmp
```

## 读结果

- `results.json` 记录 36 次单点、54 次计时的汇总和逐项精度限值。`timings.csv` 每行一次计时。`step_ms` 来自 LAMMPS Loop time，`seconds`、`Mpole`、`Induce` 和 `Polar` 为 128 步内的秒数，`cpu` 为引擎报告的 CPU 占用百分数。`ratio` 是三次同轮严格对照耗时除以该配置耗时的中位数。
- 设置名为分支加每轴网格数。64 为八阶，48 与 36 为七阶。P 最后的 10 或 6 对应 `polar-eps` 10⁻¹⁰ 或 10⁻⁶。选择 S36 和 P36-6。唯一改变的物理引擎输入文件为 `system.key`。`request.json` 描述原导表请求，重导会恢复严格求解器。
- 能量误差单位为 kcal/mol，位点力误差为 kcal/(mol·Å)，漂移为 kcal/mol 每分子。每条轨迹是 128 步刚体 NVE，步长 0.1 fs，输出 17 帧。重复相同初态只用于计时。每条轨迹与独立能量和力计算比对，完全相同的轨迹和热力学列复用首轮核验。加速倍率只对这两个小盒的本次运行成立。
- 原 61 原生输入包 SHA-256 为 `9f626009758ad72f6a10b39ae57de1485155b11248b4ba9bf414cafe9ad61ea7`，含严格对照。
- 修订版 2 的 `inference.json` 直接关联快速网格的 `deck.json`。`report.json` 的 `parent_deck` 保留严格网格摘要。数值输入和原始测量均未改变。
