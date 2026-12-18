# 在 LAMMPS 直接运行静态参数表

运行所需的文件已按版本和算例分开。所有示例以 LAMMPS 22 Jul 2025 Update 4 单进程验算。先在新目录解压，校验摘要。每个子目录可单独复制到您的运行环境。整个 MD 阶段不加载 Python、PyTorch 或任何神经网络。

```bash
sha256sum --check SHA256SUMS
cd 26A/water3-mutual
OMP_NUM_THREADS=1 lmp -in system.in
```

| 子目录 | 物理设置 |
|---|---|
| `water3-static` 和 `water3-mutual` | 同一组三个水分子，关闭和打开互诱导 |
| `ionic-static` 和 `ionic-mutual` | 水、甲醇、铵根、甲酸根各一个，关闭和打开互诱导 |
| `mix` 和 `mesh` | 相同中性混合物周期盒，Ewald 和 PPPM，均为静态 S |

## 输入与核验

- `system.in` 指定原生势、积分器、步长和输出。`system.data` 提供初始坐标和拓扑，`system.table` 提供相互作用的径向能和力。原生 `fix rigid/nve molecule` 推进自由刚体，步长 0.1 fs。每个刚体的内部几何保持固定。示例是对数值转译的短程核验，使用零初速度，不应用作热平衡轨迹。
- `static` 采用物理单极、球形穿透、排斥和阻尼色散。`mutual` 由 [LAMMPS AMOEBA](https://docs.lammps.org/pair_amoeba.html) 逐步求诱导偶极。另需 `system.prm` 与 `system.key`。永久电荷在 `system.prm` 中，`system.data` 相应位置留零，避免重复计入。两档短程系数分别训练，必须整套切换。
- 引擎须带 MOLECULE、RIGID、KSPACE 及所用的 AMOEBA 等原生样式。`reference.log` 是已实测的日志，`report.json` 列出逐帧数值复核的最大差异，`parameters.json` 保留静态站点参数。单位为 Å、e、kcal/mol、fs。参考日志中的步速受硬件与负载影响。
- 周期盒的分裂常数、[hybrid/molecular](https://docs.lammps.org/pair_hybrid.html) 分表、[特殊键缩放](https://docs.lammps.org/special_bonds.html)、分子编号和 [kspace](https://docs.lammps.org/kspace_modify.html) 设定是一套配套参数。有限簇使用固定边界，所有原子间距应保持在 (0.45,12) Å 内。对外报告有限簇相互作用能时，从势能中扣除元数据给出的刚体内部常数 `bare_internal`。
- 不适用于未验证的周期极化与柔性拓扑，也不构成凝聚相物性保证。请阅读 `RESULTS.md` 的适用范围和证据。训练使用 D. E. Shaw Research 的 [DES370K](https://zenodo.org/records/5676266)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）中的一部分相互作用能及本项目的量化记录。包中无外部力场权重、外部训练记录或软件二进制。
