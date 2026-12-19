# 26A · 原生刚体演示

`mix` 是含水、甲醇、铵根和甲酸根的周期混合盒。`ethanol` 还覆盖乙醇内部的 1–5 排除。`water` 是 729 个水分子的周期盒。`pair` 和 `polar` 是相同初始几何的两个非周期水二聚体，分别关闭或开启互诱导极化。示例全用理想化初始坐标，适合核对实现。

解压并从包根目录运行。建议从混合盒开始。

```bash
sha256sum --check --quiet SHA256SUMS
cd mix
OMP_NUM_THREADS=1 lmp -in system.in
```

测试引擎为 LAMMPS 22 Jul 2025 Update 4。周期盒需要 MOLECULE、RIGID、KSPACE 和原生 `hybrid/molecular`、`table` 支持。`polar` 另需 AMOEBA。进入相应子目录执行同一条 `lmp` 命令即可。请在新副本中运行，避免覆盖上次的日志和轨迹。所有输入都使用 real 单位、0.1 fs 步长、零初速度的刚体 NVE。引擎只读取 `system.in`、`system.data`、`system.table`，开启互诱导的二聚体还读取 `system.prm`、`system.key`。引擎不加载 PyTorch、Python 或网络权重。

## 核对结果

- `request.json` 是导出输入。`parameters.json` 是原子表和模板映射。周期盒内 `charges.tsv` 给出原子编号、模板、图映射、类型和电荷。`inference.json` 列出模型、选取的分片和推理次数。`deck.json` 记录引擎文件的 SHA256 和表大小。`proof/` 提供验收指标。与原始单体图相同的多个拷贝复用同一组系数。
- 运行后 `log.lammps` 的 `PotEng` 是总势能。`frames.dump` 保存抽样坐标和力。周期盒中 `E_vdwl` 包括实空间静电、穿透、排斥和色散，`E_long` 为倒空间项。不能只看 `E_coul` 读出静电能。`polar` 只在引擎内迭代诱导偶极，永久多极最高阶为 0。
- 周期分表的内外作用通过分子 ID 分开。表与 `kspace_modify gewald 0.36`、特殊键缩放、12 Å 截断、电荷、原子类型和分子 ID 必须成套使用。禁止把一个盒子的 `system.table` 挪到另一个体系。动力学中如果站点距离低于 0.45 Å，表格超出定义域。

## 解读边界

这里给出物理静电和短程势的数值验证。各分子保持刚性，未拟合柔性有键项、相变、密度或溶剂化自由能。百飞秒量级的示例不能作为长期稳定性或物性准确性的证据。26A S 的精度随化学环境变化，26A P 未通过独立 NCIAtlas 的改进判据。两者均为研究参数，不改变原有 R1 发行设置。

本实验引用 D. E. Shaw Research 的 [DES370K](https://zenodo.org/records/5676266)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。以其部分构型的相互作用能训练 26A 短程系数。包中不包含 DES370K 原始档案、ByteFF 代码或权重。分表实现见 [LAMMPS 分子内外混合势](https://docs.lammps.org/pair_hybrid.html)、[径向表](https://docs.lammps.org/pair_table.html) 和 [倒空间参数](https://docs.lammps.org/kspace_modify.html)。
