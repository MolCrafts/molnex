# B8-M R1 · 一次导出，交给原生引擎

`ff.py` 在 CPU 上读取分子图和体系配置，按元素及物理项选取权重。重复分子按模板推理。导出后，LAMMPS 只读普通数据、势函数参数和输入脚本。电荷表也可以写回已有的全原子体系。已有的柔性体系和下面的刚体算例使用不同的哈密顿量。

## 先选用途

| 用途 | 请求示例 | 得到什么 |
|---|---|---|
| 已有键、角、扭转、LJ 及拓扑，只想换电荷 | `charge requests/box-charges.json` | 按原子 ID 的电荷表和 LAMMPS 设置片段。可校验再写回 data 文件 |
| 只要静态电荷与电荷穿透参数 | `cloud requests/cloud.json` | 31B 位点表。`cloud-energy.json` 另含气相单点输入 |
| 指定孤立刚体簇的相互作用 | `cluster requests/cluster-30A.json` | 含刚体约束的 LAMMPS 文件，给出扣除孤立刚体的相互作用能 |
| 周期刚体盒 | `box requests/box-30A.json` | 带分子 ID、实空间表、周期长程求和与刚体积分的输入 |

`charge` 是给已有柔性体系的入口。31B 为独立静电试验，未与 27A 或 30A 的短程参数联合标定。刚体分支只覆盖分子间非键项，不能自行生成任意新分子的柔性键合参数。所有数值采用 LAMMPS `real` 制，距离用 Å、能量用 kcal/mol、电荷用 e。

## 快速使用

先解压 `general-ff-57-tables.zip` 并进入解压目录。测试用 Linux x86-64、CPython 3.12、PyTorch 2.14.0 CPU、NumPy 2.5.5、SciPy 1.18.1、[配套的 MolPy](../MOLPY.md)。导出可离线完成。以下每个输出目录都应尚不存在。

```bash
sha256sum -c --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ff.py charge requests/box-charges.json --model R1 --out charge-table
python src/bind_charges.py charge-table examples/system.data examples/types.json charged.data
python ff.py cloud requests/cloud.json --out cloud-sites
python ff.py cluster requests/cluster-charge.json --out coulomb
python ff.py box requests/water-30A-static.json --plan
python ff.py box requests/water-30A-static.json --slice water-weights
python ff.py box requests/water-30A-static.json --weights water-weights --out water
(cd water && lmp -in system.in)
```

`charged.data` 保留源文件的几何和拓扑。`bind_charges.py` 校验原子 ID、分子 ID、显式类型到元素的映射及连通性。请按自己的拓扑填 `examples/types.json` 对应的类型表，并核对键级、立体化学、单位及分子内缩放。`records/charges.tsv` 可供其他程序读取。使用已经写入电荷的 data 文件时无需再次应用 `native/charges.in`。`examples/system.data` 只示范写回。配套 `general-ff-57-native.zip` 另有含速度和势函数的 7,800 原子柔性输入。

`--model R1` 选择有效点电荷，`physical` 选择物理电荷，`24A` 是实验性修正。只有 `charge` 接受此选项。请在已有的势函数和目标体系上另验精度。切换到物理电荷会改变与已有短程势的配合。

新体系按示例提供显式氢、连续映射号的 SMILES 和对应顺序的坐标或原子 ID。多个分子实例放在模板的 `copies` 或 `ids` 中。每个局域坐标系必须有足够的几何信息，周期高阶模板的不同副本须能由平移和正旋转重合。体系总电荷、距离范围、局域轴或网格检查不通过时应先查清原因。只有在显式支持的近轴对称直线分子上才允许微小投影。

## 用 JSON 控制计算项

| 字段 | 可选值和约束 |
|---|---|
| `permanent_rank` | 0 为单极，1 加永久偶极，2 再加永久四极 |
| `polarization` | `false` 关诱导，`true` 开相互诱导。S 和 P 分别表示这两种情况，后面的数字是阶数 |
| `penetration` | 控制电荷穿透。27A 与 30A 均要求 `true` |
| `short_range` | `"27A"` 或 `"30A"` 选对应静态或极化的排斥、色散读出。有限簇可选 `"off"`，这时只做 `steps=0` 单点 |
| `steps` | 原生引擎的步数。修改后重新导出，避免输入与清单不一致 |

`cluster-charge.json` 设为 0、false、false、off，只算库仑单点。若需要用点电荷长期跑已有体系，请用 `charge` 并保留原有排斥及色散。`water-30A-static.json` 是关闭多极和极化的周期刚体水，保留穿透与短程。`water-30A.json` 开到 S1，`box-30A.json` 为混合体系 P2。周期盒目前限电中性立方盒，边长大于 24 Å。S0 走按分子区分的表和 Ewald，其余走 AMOEBA 的 PME 及配套表。高阶可用性取决于构型和引擎。切换阶数后精度可能变化，参数一致性与物理精度请分别检查。

## 真正裁掉了什么

`--plan` 列出实际需要的元素分片和读出。`--slice` 只复制选中权重，缺片会报错。原包中 12 种元素为 H、B、C、N、O、F、Si、P、S、Cl、Br、I。共享表示宽度仍为 1,024，未做低秩压缩。R1 总计 37,689,356 个参数。上述水 S0 请求保留 16,712,706 个，混合盒 P2 保留 20,910,092 个。全包权重约 289.32 MiB，两个请求约为 128.11 和 160.15 MiB，含所选读出文件。分片主要减少一次性读盘和内存，MD 步速由原生势函数、表和长程求解决定。

对 `cluster` 和 `box`，把 `deck.json` 中 `files` 列出的文件带到计算节点即可。`system.in` 包含原生势函数设置。保留其他 JSON、TSV 便于追溯。使用可选的 MolPy 启动器时还要保留 `deck.json`，并安装 molcrafts-molpy 0.20.1。

```bash
python run_with_molpy.py water water-run --lmp /absolute/path/to/lmp
```

启动器调用 MolPy 的 LAMMPS 接口并检查实际输出。独立的 MolPy 原生 MD 对照见配套原生算例包。跨引擎验证只覆盖柔性固定电荷算例。刚体短轨迹检验文件、能量与力，无法据此推断长时稳定性或凝聚相物性。
