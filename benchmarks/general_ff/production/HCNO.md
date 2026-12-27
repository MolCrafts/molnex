# B8-M-R1 · HCNO 有效点电荷

本包只含 H、C、N、O 需要的 6 个权重分片，共 20,445,184 个参数。它适合离线输出固定电荷。含其他元素的图、物理单极、多极、穿透和极化请求请使用完整包中相应的已支持路径。独立评估结论和适用限制见 [RESULTS.md](RESULTS.md)。

在本目录使用 Python 3.12、PyTorch CPU、NumPy 和 [配套的 MolPy](../MOLPY.md) 运行。

```bash
sha256sum --check --quiet SHA256SUMS
python src/export_system.py examples/box-table.json work/table --model b8m
python src/bind_charges.py work/table examples/box/system.data examples/box-types.json work/charged.data
```

用自己的体系时请对照 `examples/box-table.json` 写入每种分子的显式氢映射 SMILES、每份拷贝的引擎 ID 和总电荷。`ids` 中的每一行按原子映射号从 1 开始排列。`examples/box-types.json` 中的数值类型与原子序数只适用于随包示例。

`work/table/records/charges.tsv` 给出按原子 ID 排列、单位为 e 的静态电荷。LAMMPS 可以从写好的 `work/charged.data` 加载，或者在读入原数据后 `include` 对应的 `native/charges.in`。两种方法只需选一种。绑定只需要 配套的 MolPy 和 NumPy，会检查 ID、分子、元素和键图。请额外核对化学身份、单位、1–4 缩放、排除和非静电项。在 MD 时间步中没有网络调用。

复现导出使用的模型版本见 `proof/release.json`。`weights/selection.json` 记录真实文件和参数量，`manifest.json` 包含完整模型的文件索引，未选文件并未随包分发。
