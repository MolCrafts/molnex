# B8-M 单卡静电参数化模型

B8-M 是第一阶段的 Medium 研究模型。给定体系的固定化学拓扑，它为每种分子图生成一套静态参数。重复分子共享计算结果。导出完成后，MD 引擎按原生势函数计算能量和力。每个积分步的神经网络调用次数为零。

训练和独立判定见同目录的 [RESULTS.md](RESULTS.md)。完整周期多极、通用周期诱导、反应体系和生产级物性尚未通过验证。独立电荷表可用于已有的 MD 体系。新体系需自行核对原子映射、拓扑、短程参数、排除和单位。

## 最短路径

命令从 `general-ff-18-medium.zip` 解压根目录执行。所有输出目录都应是新目录。示例使用 Python 3.12、PyTorch 2.14 CPU、NumPy 2.5.5 和[配套的 MolPy](../MOLPY.md)。独立电荷表和周期数据文件的读写都使用 MolPy。导表无需安装 MolNex 或 MD 引擎。使用已导出的文件可直接解压 `general-ff-18-native.zip`。引擎及其二进制依赖未随包分发。

```bash
sha256sum --check --quiet SHA256SUMS
python src/slice_medium.py examples/table.json --model b8m --plan
python src/slice_medium.py examples/table.json work/small-weights --model b8m
python src/export_system.py examples/table.json work/small --weights work/small-weights --model b8m
```

打开 `work/small/records/charges.tsv` 查看按引擎 ID 排序的原子电荷，单位 e。`work/small/records/templates.json` 按模板给出参数，`work/small/export.json` 记录实际读取的权重和引擎依赖。`work/small/native/charges.in` 是可在 LAMMPS 的 `read_data` 后读取的 `include` 文件。它只设置电荷，不含建盒、长程、截断、排除或积分命令。

若仅在本机导出，直接传完整权重目录也只会读取所需的模型分片。`--plan` 查询文件清单与容量，实际切分时会复制并校验选中的文件。移走其余分片仍可导出同一请求。模型默认从解压包的 `weights/` 读取。仓库内执行时，脚本在 `benchmarks/general_ff/`，用 `--weights` 显式指定解压后的权重目录。

## 用自己的原子 ID 生成固定电荷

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
    {
      "name": "WAT",
      "smiles": "[O:1]([H:2])[H:3]",
      "ids": [[1,2,3], [6,4,5]]
    }
  ]
}
```

每个模板使用显式氢、闭壳层、单个连通分子的映射 SMILES。每行表示一个实际分子，按映射编号 1 至原子数排列。上面的第二个氧对应引擎 ID 6。ID 必须恰好覆盖 1 到体系原子数，模板名唯一，体系总电荷必须与形式电荷一致。不同映射的同一图会重新对齐。

此路径不读坐标，也不读取引擎的拓扑文件。它能检查分子图、重复或缺失的 ID、原子数和净电荷。它无法发现总原子数不变时，外部体系中的氧与氢被错误对调。请在应用前逐行比对原子序数、编号和电荷。更换拓扑、质子化状态、分子组成或 ID 编排后重新导出。单个离子能满足电荷约束，本例未验证特定盐溶液的物性。

## 周期体系和物理开关

```bash
python src/export_system.py examples/box.json work/q --model b8m --input examples/box
python src/export_system.py examples/box.json work/physical --model b8m-physical --input examples/box
python src/export_system.py examples/box-cloud.json work/cp --model b8m-physical --input examples/box --compact
```

| 需要的原生势 | 输入与模型 | 实际物理含义 |
|---|---|---|
| 有效点电荷 | `box.json` 或 `box-table.json` 配 `b8m` | 高阶静电效应部分折入电荷，只计算单极 |
| 物理单极 | 上述请求配 `b8m-physical` | 单独使用物理电荷读出，可和穿透开关前后直接配对 |
| 周期电荷穿透 | `box-cloud.json` 配 `b8m-physical` | 物理单极加球形价层修正。`b8m` 收到穿透请求也路由到物理分支 |
| 非周期永久多极 | `dipole.json`、`quadrupole.json` 配 `b8m-physical` | 在弯曲的水和硫化氢小体系中测试局部轴，最高到四极 |
| 水的继承响应 | `water-fixed.json` 配 `b8m-physical` | 在永久矩上使用继承的水响应参数 |
| 小型中性分子响应 | `neutral.json`、`response.json` 配 `b8m-physical` | 关闭时不读取 `response.pt`，开启时使用单独训练的响应头，诱导偶极由引擎求解 |
| 非周期球形穿透 | `water-point.json`、`water-cloud.json` 配 `b8m-physical` | 仅在支持的双片段静电分项上回放 |

有效点电荷和物理电荷二选一。周期盒目前只支持永久秩 0 和可选的球形穿透。非周期响应和穿透分项限 H/C/N/O/S/Cl 中性显氢小分子，图直径至多 3 条键。这些分项可用于核对原生 AMOEBA 或 HIPPO 接口。它们不构成任意分子的通用成套力场。

`examples/box/` 包含 real 单位、正交盒、full 原子风格、固定拓扑与 AMBER 风格 1–4 设置。对应 JSON 包含带映射的分子模板、原子类型和实例映射信息。`box-table.json` 是同盒逐份给出 ID 的版本。四种模板、1,000 个分子、7,800 个原子只需一次批量前向。批量上限按 512 个原子分组，超过上限的单个分子独立成批。换一套势文件格式时，请先核对所用单位和各势项，或只用固定电荷表路径。

## 原生运行

```bash
cd work/q/native
lmp -in system.in
lmp -in ../../../examples/in.dynamics-point
```

从可写的 `native/` 中运行。`system.in` 是单点，积分 fix 缺失的提示仅允许出现在配套周期示例的 `run 0`。`in.dynamics-point` 才运行短轨迹。`work/cp/native` 使用 `../../../examples/in.dynamics-cloud`。这些轨迹脚本按配套盒子设置，换体系时请保留已验证的长程、积分、约束和温压控制。穿透开关沿用物理电荷、相同的 LJ 和分子内排除，`--compact` 仅把运行时样条节点数从 16,385 调至 2,049，磁盘上的原始表不变。数值验证使用 LAMMPS 22 Jul 2025 Update 4，部分分项要求 AMOEBA 或 HIPPO 功能。

只需向 MD 进程提供 `native/` 下的文件。在原有业务代码中直接读表时，还可使用 `records/` 中的映射和数值。`export.json` 区分静态表、原生文件和校验记录。导出器在 `records/manifest.json` 里保留原文件名，实际引擎输入已移动到旁边的 `native/`。

## 模型大小与校验

单卡训练目标为 A100 PCIe 80 GB。联合模型共 37,689,356 个参数，可训练 36,487,430 个。冻结的共价编码器、键电荷流和历史读出保留在网络内。新增上下文为 8 层、宽 512、元素变换秩 256。每种元素有独立的输入列和八层变换，异种原子沿真实化学键传递信息。开关可以省去整个不使用的输出分支。

| 权重 | 参数数 |
|---|---:|
| `shared.pt` 共享主干 | 11,592,960 |
| 每种元素的 `z*.pt`，12 种可选 | 2,097,408 |
| `effective.pt` 有效点电荷 | 462,592 |
| `charge.pt` 物理单极 | 264,704 |
| `local.pt` 局部参数公共部分 | 197,120 |
| `cloud.pt` 价层 | 514 |
| `dipole.pt` 偶极 | 1,028 |
| `quadrupole.pt` 四极 | 1,542 |
| `response.pt` 另训响应头，单独计数 | 16,519 |

12 种元素为 H、B、C、N、O、F、Si、P、S、Cl、Br、I。选择 H/C/N/O 并仅输出有效电荷时，需 6 个权重文件，共 20,445,184 个参数。物理单极用 20,247,296 个，球形穿透用 20,444,930 个。参数量是装载口径，整个 MD 轨迹都不加载模型。

```bash
python check_examples.py work/rebuild --slice
python -m pytest -q interface/tests/general_ff
```

第一条命令为 15 个示例逐个建立只含所需分片的权重目录，对照 `proof/` 里的导出记录核验每个输出。第二条命令运行包内的接口测试。不同依赖版本、平台和线性代数实现可能带来末位浮点差异，逐字节校验以本次记录的环境为准。引擎校验程序在 `interface/tests/general_ff/native_export_system.py`，使用 `--medium` 复核 11 组自带几何的算例。独立电荷表需要与已有几何合并，另有 7,800 原子的双路径能量和力校验。
