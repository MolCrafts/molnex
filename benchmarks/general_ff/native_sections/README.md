# 让 LAMMPS 更快读入静电与短程参数表

这个工具适用于已导出的 MolNex LAMMPS 输入。它将 `system.table` 的每条曲线单独保存，把相邻且内容相同的类型对合并为通配符范围。程序按原顺序复原原始文件并校验 SHA-256，再逐类型对验证曲线、指令槽和映射。它不改变节点、插值、势函数、积分器、步长和边界条件。

## 快速使用

解压后在顶层执行。转换需要 Python 3.11 或更高版本的标准库。新目录必须不存在。任选 `cluster-60A-P`、`mix-60A-P` 或 `water-60A-S`。每个目录有一套 128 步刚体输入。运行需要原生 LAMMPS，带 AMOEBA、MOLECULE、RIGID 和 KSPACE 等所需包。验证用的构建为 30 Sep 2026。

```bash
sha256sum --check --quiet SHA256SUMS
python3 tables.py examples/cluster-60A-P prepared
python3 tables.py examples/cluster-60A-P prepared --mode verify
(cd prepared && lmp -in system.in)
```

- 用自己的文件时替换第一个目录。输入需有 `deck.json` 和里面列出的原始文件。程序仅识别此导表器的固定格式。不支持手改的混合脚本或任意势表。验证用原始目录应保留到检查完成。
- 默认 `--mode both`。只想减少文件扫描，可用 `--mode split`。只想减少重复的 `pair_coeff` 并保留单个表文件，可用 `--mode ranges`。`--mode verify` 使用转换记录自动识别模式。
- 计算时在输出目录执行 `lmp -in system.in`，确保所有相对路径都能解析。MD 步中不加载网络、Python 或转换器。多个进程并发时每个进程用单独工作目录。
- 示例是导表、启动与轨迹复现实例。水盒和混合盒只用于短程运行核验。不能由此认定任意体相或长时间动力学精度。

## 如何选用

大量不同原子类型、频繁冷启动的有限分子单点最受益。32 组二聚体的原生进程用时中位数从 12.475 秒降到 1.024 秒。含转换与文件准备时，逐体系加速比的中位数为 9.73 倍。长轨迹里这部分成本只付一次。曲线很少的水盒没有稳定收益，建议保留原文件。共享文件系统上大量小文件可能抵消收益。

完整测量与数值一致性见 `RESULTS.md`。下载包还提供逐次计时 `measurements.csv` 和各例中位数 `cases.csv`。没有训练数据、私有分子结构、网络权重或引擎二进制。
