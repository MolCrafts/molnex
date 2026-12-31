# B8-M · H/C/N/O 有效点电荷

仅保留 H、C、N、O 的 4 个元素分片、共享主干和有效读出，20,445,184 个参数。完整清单仍在目录中，其他权重均已移除。选中的文件和摘要在 `weights/selection.json`。此包适用于固定拓扑、无显式极化的离线研究，不能用于任何需要其他元素、物理读出或高阶势的请求。

```bash
sha256sum --check --quiet SHA256SUMS
python src/slice_medium.py examples/box-table.json --model b8m --plan
python src/export_system.py examples/box-table.json work/q --model b8m
```

命令在解压目录执行。示例使用 Python 3.12、CPU PyTorch、NumPy 和 [配套的 MolPy](../MOLPY.md)。完整模型指南中的 12 原子示例含氯，在此裁剪包中请改用 `box-table.json`。输出目录须为新目录。

`work/q/records/charges.tsv` 按引擎 ID 列出静态电荷，单位 e。`work/q/native/charges.in` 供匹配的 LAMMPS 体系在 `read_data` 后读取。一个 7,800 原子盒子的 4 张分子图只做一次合批前向。引擎每步不需要本模型。新体系要提供含全部氢的映射 SMILES、准确的原子 ID 和形式电荷。核对 `charges.tsv` 与拓扑的原子顺序后再加载。电荷表不包含力场中其他项。盒子示例的原始数据在 `examples/box`，可用同一份 MolPy 直接重写该盒子。

```bash
python src/export_system.py examples/box.json work/box --model b8m --input examples/box
```

研究适用范围、独立验证和局限见同包 `RESULTS.md`。已核验输出的摘要在 `proof/`。
