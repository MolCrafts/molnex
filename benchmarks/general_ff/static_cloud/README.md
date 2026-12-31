# 31B 静态静电表

31B 离线预测每个原子的净电荷、有效核电荷和一个价层指数。分子内的电荷修正之和为零。输入不含搭档、构象或轨迹时也能出表。使用时必须同时考虑模型的点电荷和穿透校正。静电之外的多极高阶、极化、排斥、色散和有键项都不在此模型中。只需物理点电荷的用户可继续用 22 的物理导出。若要直接积分，需先验证完整力场与电荷的配平。

## 先出参数表

解压自包含的 `general-ff-47-tables.zip`。验证环境为 Python 3.12、PyTorch 2.14 CPU、NumPy 2.5、SciPy 1.18、[配套的 MolPy](../MOLPY.md)。包里已经包含 31B 投影、读出、按元素分片的 R1 和所需代码。计算不需要训练集、量化软件、GPU 或仓库副本。

```bash
sha256sum --check SHA256SUMS
python cloud.py requests/graphs.json --plan
python cloud.py requests/graphs.json --slice selected
python cloud.py requests/graphs.json --weights selected --out table
cat table/sites.tsv
```

`graphs` 是显式氢、带连续原子映射号的 SMILES 列表，每项是单个连通分子。支持 H、C、N、O、F、P、S、Cl、Br、I，至少两个非同位素标记的原子。元素存在于模型接口不能保证训练数据覆盖相应化学环境。所有输出目录都须尚不存在。按当前请求选权重，复用裁剪目录时缺少元素会报错。`--plan` 只给出分片计划，`--slice` 和 `--out` 还会核对实际张量文件。

- `sites.tsv` 中 graph 和 map 从 1 开始，分别表示本次请求中首次出现的映射图编号和原子映射号。Z 是原子序数，q_e 为原子净电荷，core_e 为有效核电荷，population 为价层电子数，exponent_Ainv 为径向指数（Å⁻¹）。价层电子数等于有效核电荷减去原子净电荷。
- `sites.json` 中 index 把原输入的每一项映射到位点表。示例有四条输入及三张表，完全重复的映射图共享一张表。重排原子映射会产生新表，按元素与映射对齐后参数应一致。
- `inference.json` 记录权重、摘要、元素、读出和实际图推理次数。磁盘只需请求涉及的元素和共享头。内存中按当前分子的元素重新组装输入列，最近两个元素组合共享主干张量。重复图只做一次图推理。无高阶张量输出或短程总能权重。

## 做一次原生 LAMMPS 静电单点

已有 `general-ff-47-lammps.zip` 时，在解压目录直接使用以下命令。实测版本为 LAMMPS 22 Jul 2025 Update 4。为分子内排除和混合势准备 MOLECULE、`coul/cut`、`table` 及 `hybrid/overlay` 支持。只需该子目录下的 system 文件，Python 和神经网络均可离线。

```bash
sha256sum --check SHA256SUMS
cd water
OMP_NUM_THREADS=1 lmp -in system.in
```

从导表包重新生成该输入时，使用以下命令。

```bash
python cloud.py requests/water.json --out water_run
cd water_run
OMP_NUM_THREADS=1 lmp -in system.in
```

按原始的 `input.json` 或导表包中的 `requests/water.json` 修改。至少两个分子，每个包含 smiles 与按映射号递增的 xyz，单位 Å，steps 固定为 0。分子间和分子内所有原子对距都须在 (0.45, 14) Å。无周期镜像，14–17 Å 为表的平滑段。`run 0` 只做初始化和力能计算，不推进时间。输出 `PotEng` 为分子间静电总能，单位 kcal/mol，`E_coul` 为点电荷项，`E_vdwl` 是 table 累计的穿透修正。这里没有色散和排斥。`frames.dump` 包含分子间作用的原子力，单位 kcal/(mol·Å)。避免重复叠加电荷项。

## 验证与限制

- 原有开发集包含 336 个独立图和 22,286 帧，其中新有机分子 512 对、1,536 帧。裁剪后的位点和离散指数复现封存读出，独立公式的能量与封存预测最大差 1.85×10⁻¹³ kcal/mol 以内。对 DES 和新有机分子各占一半的开发评分，平均绝对误差为 0.81764 kcal/mol，逐对均方根误差的均值为 1.25092 kcal/mol。23 个开发单体上，偶极向量误差为 0.505 D，高于有效点电荷的 0.257 D 与原物理分支的 0.462 D。
- 18 个 LAMMPS 单点预检包含双原子、离子、多分子、原子映射、分子重排和旋转等核对。相同常数下与独立微分计算的最大能量差 7.44×10⁻¹⁰ kcal/mol，最大力分量差 1.89×10⁻⁹ kcal/(mol·Å)。与另一套使用更精细库仑常数的独立 NumPy 公式比较，能量最大差 1.05×10⁻⁶ kcal/mol 以内。这里只评估导表数值和开发集再现，未对未公开的确认组作判断。
- SHEF1552 的编号和坐标来自 Nash、Brammer 和 Hill 的[论文](https://doi.org/10.1039/D6CP04299F)与[几何集](https://doi.org/10.15131/shef.data.33269589.v1)。论文按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 共享，几何按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 共享。此处筛选、增加显式原子映射、格式转换并添加模型结果。
