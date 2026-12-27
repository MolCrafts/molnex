# 44 · 周期刚体多极与互诱导，直接用 LAMMPS 运行

解压在新目录。需要 LAMMPS 22 Jul 2025 Update 4，单进程，含 AMOEBA、KSPACE、RIGID、MOLECULE 及 table 支持。运行阶段不需要 Python、模型权重或自定义势。此包给出 10 个演示。若使用导表工具，直接在生成的目录执行最后一行。

```bash
sha256sum --check SHA256SUMS
cd mix-r2-P
OMP_NUM_THREADS=1 lmp -in system.in
```

| 前缀或后缀 | 说明 |
|---|---|
| `mix` | 32 Å 周期盒，水 4、甲醇 2、铵根 1、甲酸根 1，共 33 原子 |
| `water` | 26 Å 周期盒，3 个水分子，仅作周期与多极数值核验 |
| `r0-P` | 原 37 的零阶极化对照，永久点电荷和互诱导 |
| `r1-S` 和 `r1-P` | 永久电荷与偶极，S 关闭、P 打开互诱导 |
| `r2-S` 和 `r2-P` | 永久电荷、偶极及无迹四极，S 关闭、P 打开互诱导 |

各分支保留单极穿透、排斥和色散的原生样条表。短程 S 和 P 是 27A 的两个冻结读出。P 使用元素极化率和 Thole 阻尼。S 的 `pair_style` 没有 `polar`，引擎原样打印的初始化参数中仍可能出现默认极化网格，实际诱导能为零。所有实例的原子类型、模板映射和永久电荷见 `charges.tsv`。AMOEBA 的 `system.prm` 中局部矩按原生约定换算，物理量与局部轴见 `parameters.json`。

### 运行与观察

周期 PME、短程表、局部轴转动、P 的互诱导求解以及 `fix rigid/nve molecule` 全部由 LAMMPS 执行。初速度为零。测试 0.1 fs × 16 步，每 2 步记录，`frames.dump` 共 9 帧。`log.lammps` 中 `PotEng` 为总势能，`c_parts[4]`、`c_parts[5]` 和 `E_vdwl` 分别为永久多极、互诱导、径向表。径向表含电荷穿透修正，`E_vdwl` 不能单独解释为色散。示例以 `reference.log` 保留验证时的输出。

也可在包根目录用 MolPy 0.20.1 启动 LAMMPS。

```bash
python run_with_molpy.py mix-r2-P replay --lmp /path/to/lmp
```

此处 `LammpsEngine` 调用外部引擎，随后通过 MolPy 读回日志与原子轨迹。数值证据见 [RESULTS.md](RESULTS.md)。柔性体系的 MolPy 进程内积分另有固定电荷示例。本包没有在柔性、变盒、液体平衡或多进程上验收。
