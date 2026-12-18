# 从映射共价图导出 24A 点电荷

24A 为可选的候选读出，适用于已有力场、只希望替换点电荷的离线测试。首构象精度有回退，完整条件见 [RESULTS.md](RESULTS.md)。当前源码使用 Python 3.12、CPU PyTorch 2.14、NumPy 2.5 和[配套的 MolPy](../MOLPY.md)。没有运行时网络，MD 引擎只读静态输入。

## 用样例启动

从解压根目录依次运行。每次选择新的输出目录。大体系示例含 7,800 个原子，1,000 份分子和离子。先看需要哪些分片，再物理裁出 H、C、N、O 和有效电荷头。导出时只读取裁好的目录。

```bash
sha256sum --check --quiet SHA256SUMS
python charges24.py examples/box-table.json --plan
python charges24.py examples/box-table.json --slice small
python charges24.py examples/box-table.json --weights small --out box
python src/bind_charges.py box examples/box/system.data examples/box-types.json charged.data
```

`--plan` 不做推理。示例保留 20,445,184 个网络参数，原联合模型有 37,689,356 个。24A 覆盖最后 768 个有效电荷投影系数。每张不同的图推理一次。`--slice` 拷贝适用权重，保留清单与被选分片的摘要。缺元素、哈希错误或不支持的开关会停止导出。可以省略裁剪步骤直接指定 `--out`。

`box/records/charges.tsv` 给出每个原子的 ID、元素、电荷、模板、副本和映射号。`box/export.json` 记录实际打开的分片、图数和总电荷。若已将电荷写入 `charged.data`，直接用它替代原来的 `system.data` 即可。也可保留原输入，在 LAMMPS 执行 `read_data` 后用 `include box/native/charges.in`。两种接入方式择一。

## 用自己的体系

参考 `examples/table.json`。模板给出唯一名称、显式氢与从 1 连续编号的映射 SMILES、每份副本按映射顺序排列的原子 ID。全局 ID 从 1 到 N，每个只出现一次。声明的净电荷须与各副本形式电荷相符。只支持 H、B、C、N、O、F、Si、P、S、Cl、Br、I，拒绝同位素。`permanent_rank` 设为 0，`polarization` 和 `penetration` 设为 false。需要多极或极化时另用经验证的原生导出分支，不能把有效点电荷和这些项重复叠加。

绑定程序要求 real 单位、full 原子样式和显式的原子类型到原子序数表。检查编号、连接关系、元素和分子归属。还要根据真实体系核实键级、手性、质子化、1–4 规则、混合规则和原力场各项。电荷表不生成有键或 LJ 参数。使用不同拓扑和编号时请重新导出。
