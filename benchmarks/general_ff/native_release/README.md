# 切出当前体系需要的网络，再一次性生成 LAMMPS 参数表

这是一个离线参数化工具。给定显氢映射图和初始坐标，它按元素加载 R1 和一个已封存的短程读出，为每个不同的映射分子图调用一次网络，写出纯文本输入。`NATIVE.md` 说明原生运行条件与边界，`RESULTS.md` 列出可用研究版本。没有默认替换任何已发布模型。

## 最短路径

在新目录解压，在该目录中使用 Python 3.12、PyTorch CPU、NumPy、SciPy 和[配套的 MolPy](../MOLPY.md)。示例环境使用 PyTorch 2.14、NumPy 2.5.5 和 SciPy 1.18.1。语法中的 `26A` 是示例，必须显式选取已列出的版本。所有输出目录须为新目录。

```bash
sha256sum --check SHA256SUMS
python tables.py requests/water3-mutual.json --version 26A --plan
python tables.py requests/water3-mutual.json --version 26A --slice only_ho
python tables.py requests/water3-mutual.json --version 26A --weights only_ho --out system
cd system
OMP_NUM_THREADS=1 lmp -in system.in
```

`--plan` 只读清单，列出需要的权重及参数量。`--slice` 将实际用到的张量、变换和清单复制到单独目录。单独分发时可仅保留该目录、源代码与启动文件。也可跳过分片复制，直接 `--out`。同一模板的所有拷贝使用同一张原子表。在参数化阶段不需要永久偶极头或四极头。目标包含短程作用，计算这些系数仍需要有效电荷作为输入特征。相同的原生参数文件与离线加载了多少权重无关。

## 自己准备输入

- 先看 `requests`。每个 SMILES 的每个原子含显式氢，都有从 1 到 N 的唯一映射号。坐标按映射号排列，Å 为单位。每个片段要求至少三个原子的连通、无自由基分子。正步数的刚体和周期输入还要求非线性和稳定的转动惯量。支持 H、C、N、O、F、P、S、Cl、Br、I。须自行确定合适的质子化状态、键级、立体化学和初态构型。
- 有限刚体簇含字段 `mode`、`steps`、`molecules`。`mode` 取 `static` 或 `mutual`。每个分子有 `smiles` 和 `xyz`。`steps` 为 0 到 4096 的整数。至少两个分子。簇总直径小于 12 Å，输入表半径下限 0.45 Å。有限簇按跨分子原子对分配曲线，重复曲线共用文件段，但引擎内存仍可能按原子对数增长。此方式仅在小簇验证。
- 当前版本允许在有限簇上指定 `"profile":"gas14"` 及 `"steps":0`。此时所有原子间距须在 (0.45,14) Å 内，原生表从 14 Å 开始平滑，在 17 Å 截止。默认表在 9 至 12 Å 平滑。有限簇单点不建立刚体惯量，允许线性分子。早期 26A、27A 的独立压缩包未包括这个可选字段。
- 周期盒参看 `requests/mix.json`，`mode` 固定 `static`，`method` 固定 `molecular`，`solver` 取 `ewald` 或 `pppm`。边长 `box_A` 大于 24 Å。每项模板有名称、映射图和一个或多个完整且未展开断裂的坐标副本。盒内净电荷必须为零。刚体内最长原子间距小于 12 Å。`steps` 和 `save_every` 决定演示步数及输出间隔。
- 如果仅需电荷参数，请使用 R1 单独的电荷导出。这里的 `static` 仍包含穿透与短程项。不能用纯静电无排斥的设置直接模拟液体。带静态穿透的独立电荷修正与总能读出分开评测。
