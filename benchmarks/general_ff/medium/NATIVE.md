# B8-M · 静态参数和 LAMMPS 原生输入

本包没有神经网络权重。每个目录只对应一种导出。请在相应的 `native/` 内运行，保留相对路径。`records/` 是独立的人读表与原子映射，`export.json` 提供来源和摘要。示例用 real 单位，点电荷为 e，距离为 Å，能量为 kcal/mol，时间为 fs。多极文件保留各自引擎原生约定。核验环境为 LAMMPS 22 Jul 2025 Update 4。长程静电、AMOEBA 和 HIPPO 需要相应编译功能。二进制和依赖需自行提供。

```bash
sha256sum --check --quiet SHA256SUMS
(cd effective/native && lmp -in system.in)
(cd box-table-effective/native && lmp -in in.compare)
(cd effective/native && lmp -in in.dynamics)
```

第一条模拟读入 7,800 原子盒子并做静态计算。第二条在原盒子上加载有效电荷 `charges.in`，同时写出含电荷和力的 `out.dump`。第三条从原始几何启动最小化、1 ps NVT 和 1 ps NVE。轨迹会在工作目录中产生，重复运行请使用副本。固定初速、短时积分和非独占 CPU 计时只用于集成核验。

| 目录 | 可直接使用的输入 |
|---|---|
| `effective` | 有效点电荷的周期盒，`system.in` 或 `in.dynamics` |
| `point` | 同盒单独使用物理单极 |
| `cloud` 与 `compact` | 同盒物理单极与球形穿透，分别使用 16,385 或 2,049 个运行时样条节点 |
| `box-table-effective` 与 `box-table-point` | `charges.in` 和 `records/charges.tsv` 构成独立电荷表。附原盒和 `in.compare` 回读示例 |
| `table-effective` 与 `table-point` | 水、铵、氯的 12 原子编号示例，只有电荷表，没有几何 |
| `dipole` 与 `quadrupole` | 弯曲分子局部轴与永久多极 |
| `water-fixed` | 水分子继承响应参数 |
| `neutral` 与 `response` | 小中性分子的固定和诱导响应示例 |
| `water-point` 与 `water-cloud` | 非周期物理单极与球形穿透示例 |

后七个非周期示例使用 `system.in`，只检查给定几何。不得把不同目录的电荷、极化和短程项任意相加。模拟体系的原子数、原子顺序、质子化和键连必须与映射匹配。请在迁移到新体系前重新建表。这些示例不提供通用物性保证。
