# Medium 静电参数导出

**一个拓扑只参数化一次。** 先把同一个分子的多份拷贝映射到同一模板，只加载需要的元素和读出分片，再按原子 ID 写出一张固定电荷表。MD 只需要原生数据文件和势设置。后续轨迹没有神经网络调用。盒中键、角、扭转、LJ、排除和 1–4 等参数继续由原力场提供。

优先按输入条件选择路径。完整数值和适用范围见 [验证报告](RESULTS.md)。

| 手里有哪些信息 | 离线命令 | 建议 |
|---|---|---|
| 只有分子图和 ID，随后要做一般 MD | `src/export_system.py --model b8m` | Medium 的纯图候选。无需生成构象。之前已验证的 B7-S 路径也继续保留 |
| 已有明确参考几何，目标是该构象附近的有效点电荷 | `src/export_reference.py` | 显式启用 B8-M-G 校正。只验证了同构象的双指标改善，几何变化时需复核 |
| 希望选择物理电荷、永久多极、响应或穿透 | 完整包的 `src/export_system.py` | 按 `MEDIUM.md` 的已验证组合使用。校正头仅支持有效点电荷 |

没有通过独立构象迁移判据。请勿把自动生成的坐标、周期盒中碰巧选中的第一份分子或轨迹的每一帧当成通用参考。C8 与 C8-A 属于诊断，未接入导出器。

## 选择文件

| 压缩包 | 内容 |
|---|---|
| `general-ff-19-medium.zip` | 全部 12 元素、Medium 的有效与物理读出、独立响应头和参考几何校正。保留 18 的 15 个导出示例 |
| `general-ff-19-hcno.zip` | H/C/N/O 有效电荷与参考校正，7 个权重文件。纯图路径只读其中 6 个。可运行本文的盒子示例 |
| `general-ff-19-adapter.zip` | 仅新增校正权重，附导出器与示例。使用者须已有 18 完整包的 `weights/b8m` |
| `general-ff-19-native.zip` | 现成的原生盒子、两种读入方式、参数与核对结果。无需 Python 或模型 |
| `general-ff-19-evidence.zip`、`general-ff-19-holdout.zip` | 用 NumPy 复核独立指标和留出分组，无需训练或重新做 QM |

压缩包各自解到**独立目录**。在模型包根目录运行 `sha256sum --check --quiet SHA256SUMS`。只有增量包需要补齐父权重。如果 18 的完整包解压在同级的 `general-ff-18-medium`，在增量包根目录执行下面的命令。也可复制已裁出的父分片，但请求只能使用已有元素和有效读出。

```bash
cp -R ../general-ff-18-medium/weights/b8m weights/b8m
```

## 从 7,800 原子示例开始

命令从模型包解压目录执行。使用 Python 3.12、PyTorch 2.14、NumPy 2.5.5 和[配套的 MolPy](../MOLPY.md)。下述电荷导出不依赖 GPU、MolNex 原生算子或引擎安装。写入器使用 MolPy 和 NumPy。新输出目录和文件必须尚未存在。

**只有拓扑时**可以直接运行第一段。`box-table.json` 与 `reference-box.json` 的原子映射和分子身份相同。

```bash
python src/export_system.py examples/box-table.json work/graph --model b8m
python src/bind_charges.py work/graph examples/box/system.data examples/box-types.json work/graph.data
```

**有可信参考几何时**，下面依次列出本次实际需要的文件，复制成可独立使用的子网，再只从子网目录导出。若无需单独打包，可跳过前两条，第三条去掉 `--weights work/selected` 即可。

```bash
python src/export_reference.py examples/reference-box.json --plan
python src/export_reference.py examples/reference-box.json work/selected --extract
python src/export_reference.py examples/reference-box.json work/reference --weights work/selected
python src/bind_charges.py work/reference examples/box/system.data examples/box-types.json work/reference.data
```

在 `work/reference/` 中检查以下记录。

- `records/templates.json` 按模板列出 `q_e`、图对照 `graph_q_e` 和电荷修正 RMS。`records/charges.tsv` 每个引擎 ID 一行，依次为 ID、原子序数、电荷、模板、拷贝序号和模板映射编号。电荷单位为 e。
- `export.json` 列出实际权重、文件摘要、原子数、分子份数、唯一模板数和批次数。此例为 1,000 份分子、4 个唯一模板、1 个批次。切分后有 20,625,679 个参数，含 180,495 个校正参数。
- `native/charges.in` 可在 LAMMPS 的 `read_data` 之后通过 `include` 加载。它会检查原子数，无法独自检查逐个 ID 和成键映射。数据文件较大时建议直接使用写入器。

### 使用写好的数据文件

写入器流式读取 `Atoms # full` 格式，将每行的第 4 列替换为输出电荷。保留其余字节、行序、注释、图像标记和速度。写入前检查表格与收据、原子 ID、各组分分子 ID、元素对应和全部共价键。所有检查通过后才把临时文件发布为新的数据文件。原文件保持不变。类型表 `examples/box-types.json` 的键是原子类型号，值为原子序数，例如 `{"1": 8, "2": 1}` 可表达一种氧类型和一种氢类型。须与实际文件一致。键阶、手性、类型参数、排除、单位和势函数仍需结合输入拓扑复核。

对于随包盒子，用生成的数据文件替换示例中的 `system.data`，在工作目录执行原生单点。下面以参考表为例。`examples/box/system.in` 是原始盒子的单点输入，单独执行它不会加载新电荷。完整包和精简包的 `examples/box/` 都保留原始拓扑。

```bash
mkdir -p work/native
cp examples/box/system.in.init examples/box/system.in.settings work/native/
cp work/reference.data work/native/system.data
sed '/^kspace_style/i fix hold all nve' examples/box/system.in > work/native/in.single
(cd work/native && lmp -in in.single)
```

已有原生示例包还可直接运行 `direct/in.compare`、`include/in.compare` 和各自的 `in.dynamics`，详见该包自带说明。原生单点使用 LAMMPS 22 Jul 2025 Update 4。预先写入电荷与读取 `charges.in` 二选一。输入设置为 real 单位。使用自己的体系时沿用已经验证的势、周期边界、长程、电荷约束、积分及温压控制。

## 自定义参考模板

```json
{
  "profile": "lammps-real-reference-charge-v1",
  "net_charge": 0,
  "electrostatics": {
    "permanent_rank": 0,
    "polarization": false,
    "penetration": false
  },
  "templates": [{
    "name": "WAT",
    "smiles": "[O:1]([H:2])[H:3]",
    "ids": [[1,2,3], [6,4,5]],
    "reference_angstrom": [[0.0,0.0,0.0], [0.9572,0.0,0.0], [-0.23999,0.92663,0.0]]
  }]
}
```

1. 一个模板对应一个显式氢、闭壳层、无同位素标签、连通的分子。映射号从 1 连续编号。每个实例由一行 ID 给出，按模板映射号排。上例第二份氧的 ID 为 6。全体系 ID 恰好覆盖 1 至原子数，无重复。
2. 每种分子仅给一组参考坐标。按映射号排序，单位 Å，先将跨周期边界的分子展开。不得传入单位为 nm 的原始数组。导出器会中心化。坐标只参与一次导表。重复拓扑建议放在同一模板的 `ids` 里。
3. 参考路径限制为每个分子 1–70 个原子。最近原子间距须至少 0.35 Å，键长须在 0.4–4.0 Å 内。这是粗检，无法发现所有单位、映射或构象错误。盐、高净电荷和大幅构象变化需另作独立校验。
4. 纯图请求将 `profile` 改为 `lammps-real-fixed-table-v1`，删除 `reference_angstrom`，使用 `src/export_system.py --model b8m`。支持的全部元素为 H、B、C、N、O、F、Si、P、S、Cl、Br、I。超出已提取分片、缺失文件、校验失败或不支持的交互组合会报错。
5. 同样的模板表可以跨多个同拓扑坐标文件复用，但更换原子编号、分子组成、键连接、质子化状态或指定的参考条件后要重新导表。参考校正对几何敏感，请独立评估所需的轨迹与性质。

## 复现示例

```bash
python check_reference.py work/verified --case reference-box
```

该命令用当前权重及新提取的子集分别导出，核验每个文件的摘要，并单独重放纯图电荷。完整包与补齐 18 完整父权重后的增量包可以省略 `--case reference-box`，再验证一个含氯的示例。完整包另含 `check_examples.py`，高级相互作用、依赖和示例边界见 `MEDIUM.md`。旧的监控标注、物理头和周期设置保持固定。仓库中使用 `benchmarks/general_ff/` 代替包内的 `src/`，通过 `--weights` 指向解压后的权重目录。
