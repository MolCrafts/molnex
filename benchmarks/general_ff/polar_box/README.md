# 37 的周期互诱导导表入口

解压在空目录。仅含离线导表器及示例请求，使用 36 参数包中的 `weights`，源码已随本目录备齐。导表需要 Python 3.12、PyTorch CPU、NumPy、SciPy、[配套的 MolPy](../MOLPY.md)，依赖版本同 36。原生运行要求见 `NATIVE.md`。

```bash
sha256sum --check SHA256SUMS
python polar.py requests/mix.json --version 26A --weights ../tables/weights --plan
python polar.py requests/mix.json --version 26A --weights ../tables/weights --slice mix_weights
python polar.py requests/mix.json --version 26A --weights mix_weights --out box
cd box
OMP_NUM_THREADS=1 lmp -in system.in
```

将 `../tables/weights` 换成已解压的 36 权重目录。版本须同时存在于权重目录及本程序的可选项。`--slice` 只复制当前元素和物理分支必需的权重、元数据及变换。可省略该步骤，直接从 36 的权重目录执行 `--out`。使用新的输出目录。重复分子写入同一模板的 `copies`，每个不同的映射图执行一次网络。

仅接受 `mode=mutual` 和 `solver=amoeba-pme`。`box_A` 是大于 24 且不超过 32 Å 的立方盒边长。分子需显氢、按序映射、无自由基、连通、非线性、至少三个原子，任意两原子之间最短路径最多三条键。每份坐标按映射号排序，保持完整分子，单位 Å。体系至少两个分子且总电荷为零。`steps` 为 0 至 4096 的整数，`save_every` 为正整数且须整除步数。仅含单极和各向同性诱导偶极，无永久高阶多极、柔性有键项或独立水模型。表内半径从 0.45 Å 起，极端构型可能超界或极化不收敛。图、坐标和质子化态需由使用者核实。
