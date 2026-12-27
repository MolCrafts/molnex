# 原生 LAMMPS 多极与极化开关

示例包含纯文本参数和 64 组已检查的输入。所有算力项和时间积分由 LAMMPS 执行。直接运行不需要模型、Python 或 MolPy。测试过 LAMMPS 22 Jul 2025 Update 4，建议使用单进程构建，并确认提供 AMOEBA、MOLECULE、RIGID 及 table 支持。在新目录解压后运行。

```bash
sha256sum --check SHA256SUMS
cd ionic-r2-P-cp-27
OMP_NUM_THREADS=1 lmp -in system.in
```

若从导表包生成输入，直接在 `--out` 指向的目录运行最后一行。验证数据和示例名称指预生成的 LAMMPS 包。

### 选择物理项

| 名称片段 | 物理内容 |
|---|---|
| `neutral`、`ionic` 和 `halogen` | 三类有限簇各有全套 18 个开关组合 |
| `r0`、`r1`、`r2` | 永久电荷，电荷加偶极，电荷加偶极加四极 |
| `S` 和 `P` | 关闭或打开互诱导 |
| `-cp` | 为电荷对叠加球形穿透修正 |
| `-27` | 另加与 S 或 P 分别配套的 27A 排斥和色散 |
| `water`、`linear` | 水三聚体和线性分子检验 |
| `turned`、`swapped`、`reordered` | 旋转平移、等价氢交换、拷贝次序检查 |

- `neutral-r0-S` 只使用电荷和 `coul/cut`。`neutral-r2-S` 只使用永久多极。`neutral-r2-P-cp` 加球形穿透和互诱导。纯静电输入缺少排斥和色散，只允许 `run 0`。`fix evaluate all nve` 在零步调用时不会推进时间。
- `ionic-r0-S-cp-27` 到 `ionic-r2-P-cp-27` 及对应的 `neutral` 示例采用 `fix rigid/nve molecule`，0.1 fs 步长，零初速，共 128 步。用于数值验证，不代表热平衡。开关 S 和 P 的短程参数分别拟合，同时改变了诱导与短程作用。
- `system.in` 为主文件，`system.data` 为拓扑和坐标。按需生成 `system.prm` 与 `system.key` 供 [AMOEBA](https://docs.lammps.org/pair_amoeba.html) 使用，`system.table` 供原生样条势使用。起始时只需要 `deck.json` 的 `files` 所列文件。`reference.log` 是已记录的原生运行，`frames.dump` 是新运行的坐标和力。
- 可用 MolPy 0.20.1 的 `LammpsEngine` 调用同一二进制。带 `-cp` 的示例在包根目录运行 `python run_with_molpy.py ionic-r2-P-cp-27 replay --lmp /path/to/lmp`。脚本要求存在径向表，按原始记录核对热力学列并检查轨迹。它只负责启动和读取。没有要求 MolPy 自身的积分器支持 AMOEBA。

### 适用范围

全部为非周期有限刚体簇。包中默认算例的原子间距始终应在 (0.45, 12) Å 内。径向表在 9 至 12 Å 平滑，AMOEBA 在 12 至 14 Å 平滑。在导表工具的 `gas14` 单点模式中，所有原子间距必须在 (0.45, 14) Å 内。此模式的径向表和 AMOEBA 从 14 Å 开始平滑，在 17 Å 截止。局部参考轴依据初始几何重表达，不能将这些表直接用于柔性运动。高阶点多极没有针对短程单独阻尼和重新拟合。切勿据此推断材料性质精度。详见 [RESULTS.md](RESULTS.md)。
