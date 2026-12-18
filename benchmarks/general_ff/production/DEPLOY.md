# B8-M-R1 静电参数导出

这份独立工具使用 R1 的第 24 轮权重。每种不同的固定分子图只做一次离线参数化。相同分子的复制通过编号映射完成。MD 积分由引擎的原生势函数计算，每步调用网络 0 次。适用范围和独立测试结论见 [RESULTS.md](RESULTS.md)。

## 导出第一张表

从解压目录运行。示例环境为 Python 3.12、PyTorch 2.14 CPU、NumPy 2.5.5 和 [配套的 MolPy](../MOLPY.md)。固定电荷表和拓扑绑定路径不需要 GPU。请使用新的输出目录，保留原体系副本。

```bash
sha256sum --check --quiet SHA256SUMS
python src/slice_medium.py examples/box-table.json --model b8m --plan
python src/slice_medium.py examples/box-table.json work/hcno --model b8m
python src/export_system.py examples/box-table.json work/table --weights work/hcno --model b8m
```

在 `work/table/records/charges.tsv` 查看逐原子结果。`records/templates.json` 保存图模板和参数，`export.json` 记录模型、读出、实际使用的分片、推理数及文件校验值。`native/charges.in` 仅设置电荷，在相同原子 ID 的 LAMMPS 体系中放在 `read_data` 后面读取。可直接用完整权重目录导出，请求仍只会读取所需分片。

处理已有 LAMMPS real 单位、`atom_style full` 的数据文件时，也可以将电荷一次性写入新文件。该步骤只用 配套的 MolPy 和 NumPy 核对拓扑和写入参数，不加载网络或引擎。

```bash
python src/bind_charges.py work/table examples/box/system.data examples/box-types.json work/charged.data
```

绑定工具用显式的原子类型与原子序数映射，检查原子 ID、分子归属、元素和成键关系。数值类型名、键级、手性、质子化状态、排除与 1–4 规则、非静电参数、周期拆分及单位仍由体系提供者核实。重新排序、更换成分或改变拓扑后需要重新导出。

## 换成自己的体系

将 `examples/table.json` 或 `examples/box-table.json` 复制为新的请求。下面是两个水分子和非顺序原子 ID 的示例。

```json
{
  "profile": "lammps-real-fixed-table-v1",
  "net_charge": 0,
  "electrostatics": {
    "permanent_rank": 0,
    "polarization": false,
    "penetration": false
  },
  "templates": [
    {"name": "WAT", "smiles": "[O:1]([H:2])[H:3]", "ids": [[1,2,3],[6,4,5]]}
  ]
}
```

每个模板用一个连通、显式氢、带映射号的闭壳层分子表示。每一行按映射号从 1 开始列出一份拷贝在引擎中的实际原子 ID。此例第二个氧的 ID 为 6。ID 需要无重复覆盖 1 到体系原子数，净电荷应与各图的形式电荷之和一致。独立导出表时不读取坐标或外部拓扑，请自行复核编号与元素对应关系，或再执行拓扑绑定。

## 选择物理项与元素

在本包中，`b8m` 和 `b8m-physical` 是 CLI 选项名，两者均固定到 R1 的权重清单。旧版的导出程序和几何校正头各有自己的检查点约束，请保持版本隔离。支持 H、B、C、N、O、F、Si、P、S、Cl、Br、I。CLI 根据请求中的分子图自动识别元素。

| 目的 | 请求 | 模型选项 | 范围 |
|---|---|---|---|
| 只用有效点电荷 | `box-table.json` | `b8m` | 把部分高阶效应折入电荷，积分只需单极 |
| 只用物理电荷 | `box-table.json` | `b8m-physical` | 可与开启穿透的同一物理单极配对 |
| 继承周期体系 | `box.json` | `b8m` 或 `b8m-physical` | 保留体系原有非静电项 |
| 周期球形穿透 | `box-cloud.json` | `b8m-physical` | 物理电荷和球形价层修正，`--compact` 选择较短的表 |
| 非周期永久多极 | `dipole.json`、`quadrupole.json` | `b8m-physical` | 仅限已实现的弯曲 XH₂ 示例，局部轴由引擎计算 |
| 中性小分子响应 | `neutral.json`、`response.json` | `b8m-physical` | 开启时加载单独的响应头，诱导由引擎求解 |
| 特定水模型与双片段 | `water-fixed.json`、`water-point.json`、`water-cloud.json` | `b8m-physical` | 仅限示例声明的参数和势能项 |

通用表只接受零阶、关闭极化与穿透的请求。周期导出支持零阶及可选球形穿透，暂不支持通用周期多极和极化的组合。`b8m` 遇到穿透请求会走物理分支。非周期分项示例只覆盖相应静电项，不能直接充当完整力场。训练的 37,689,356 个参数包含固定的两组父模型参数，另训的 16,519 参数响应头单独计数。

## 原生复核

周期完整文件的生成与全例复核另需项目配套的 MolPy。只运行已导出的 MD 例子，可以直接使用 `general-ff-22-native.zip`。引擎为 LAMMPS 22 Jul 2025 Update 4，具体请求分别依赖 KSPACE、AMOEBA 等相应功能。包内不含引擎。

```bash
python src/export_system.py examples/box.json work/full --model b8m --input examples/box
python src/export_system.py examples/box-cloud.json work/cloud --model b8m-physical --input examples/box --compact
python check_examples.py work/examples --slice
python -m pytest -q interface/tests/general_ff
```

`check_examples.py` 逐一复核 15 个示例。加 `--slice` 时，每次只保留该请求需要的权重。完整回放会做逐字节比较，依赖版本与数学库差异可能影响浮点末位。`proof/release.json` 标明训练来源与权重清单。`proof/engine.json` 记录 11 份可独立运行的原生输入，另 4 份为需要已有拓扑的电荷表。

只在本包目录内调用上述脚本。训练源码位于冻结记录包，R1 导出脚本使用了本次发布的清单摘要。
