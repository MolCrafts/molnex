# 96 · 离线包 v2 的单点原子力

[规格](../../../.claude/specs/general-ff-96-axis-delivery.md) · [离线命令](../rank_delivery/INTEGRATED.md) · [图轴写表](../offline/graph_axes.py) · [测试输入](examples.py)

甲醇、甲醇和乙炔组成同一有限簇。逆转分子顺序和原子编号，再对齐原子。旧包的相互作用能最大差只有 1.55×10⁻¹⁵ kcal/mol，原子力最大差达 **0.223149 kcal/(mol·Å)**。直接沿图轴求导得到的原子力差为 2.31×10⁻¹³。旧实现把给定构型的多极矩先旋入两根键建立的刚体坐标。选轴可以依赖编号，旋转后的矩在这个点不变，局部坐标随原子位移的导数已经改变。只看整分子合力和力矩会漏掉这个错误。

## 改动与限制

在 `cluster` 或有坐标的 `electrostatics` 零步请求中，逐位点将局部矩和轴的原子索引写入原生多极表。支持无方向、单轴、依次指定 z 和 x 轴、角平分线。重建实验室系的矩并核对。需要逐原子力时用 `--axes graph`。下例沿用包内的请求，计算阶段只调用 LAMMPS。

```bash
python ff.py cluster requests/cluster-60A-point.json --axes graph --out rigid-point
python run_export.py rigid-point result --lmp /path/to/lmp
```

默认 `--axes auto` 对缺少稳定原生表示的位点保留刚体投影。在 `inference.json` 的 `axes.projected` 查看受影响原子。水和线性 CO₂ 案例的第 5 个原子被标明，严格模式拒绝发布该表。`--axes projected` 可复原旧结果。零阶请求没有需要旋转的永久矩。此项修改不涉及盒子与积分，零步导表也不构成可用于柔性积分的参数化。

## 重放

独立解包，用 MolPy 调用原生 LAMMPS。28 个单点中，20 个使用图轴，5 个零阶，2 个复现旧投影，1 个演示局限。后 3 个只核对相应刚体约定。能量单位 kcal/mol，力单位 kcal/(mol·Å)，力矩单位 kcal/mol。

| 检验 | 最大绝对差 |
| --- | ---: |
| 重编号后相互作用能，0、1、2 阶各开关互极化 | 3.11×10⁻¹⁵ |
| 对齐编号后的原子力，同上 | 2.45×10⁻¹⁵ 以下 |
| 原生与对应参考的相互作用能及各分项 | 3.59×10⁻¹⁰ 以下 |
| 原生与对应参考的原子力 | 8.69×10⁻¹⁰ 以下 |
| 片段合力与力矩 | 9.42×10⁻¹⁰ 与 3.38×10⁻¹⁰ 以下 |
| 裁剪、自动和严格、同表复算等九组一致性检查 | 0 |

v1 与 v2 的所有权重逐字节相同。清单中变化的文件只有 `ff.py`、`src/offline/graph_axes.py`、`requests/cluster-60A-point.json`、`sources.json` 和 `README.md`。两版及原生输出独立留档。

| 记录 | SHA-256 |
| --- | --- |
| v1 重编号 | `527cac6c391e91d2bd0a39406573410cf42c6946aa2549693be253ededd91b0c` |
| v2 ZIP | `58b1fc7e0e6cc80eb98fc33dada19c15643037c266e0225feb473c96fb625a5e` |
| 28 个原生单点 | `f867a0683aa79c27628cd2088973c287c1e51632f8be0901af7050c24444fc72` |
| 测试输入与原生输出存档，排除重复的权重子集 | `17b31678a00e99fd998f1b0145e6fa2077a9e7ca053c4a477bd5372d3bc3b68c` |
