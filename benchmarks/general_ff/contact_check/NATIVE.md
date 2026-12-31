# 27A 离线参数表与 LAMMPS 气相单点

本包包含 11 个真实分子对，每对有 `static` 和 `mutual` 两套独立输入。两套都使用 B8-M R1 和冻结的 27A 短程参数。S 包含固定电荷、球形电荷穿透、排斥与色散。P 使用自己的短程参数和 AMOEBA 互诱导。这里的永久多极阶数均为零。运行时不加载神经网络，不需要 MolNex、MolPy 或外部模型权重。

## 直接运行

在解压目录检查文件并执行。使用 LAMMPS 22 Jul 2025 Update 4，支持分子拓扑、表势和混合势。互诱导要求 AMOEBA 包。这里是非周期单点，不需要倒空间网格。

```bash
sha256sum --check --quiet SHA256SUMS
cd cases/1325-mutual
OMP_NUM_THREADS=1 lmp -in system.in
python3 ../../check_output.py .
```

最后一步可选，只用 Python 3.10 及以上标准库读取执行结果，并将能量、分项和原子力与 `recorded` 内的原始日志和力快照对比。可改选 `158-static` 等目录。每个目录包含完整的 `system.in`、数据和势表，互诱导另带 `system.key` 与 `system.prm`。`request.json` 保存映射图、初始坐标和模式，`parameters.json` 保存导出参数、常数与单位。`recorded` 保留参考运行，没有修改分析输入。

原生输出中的 `PotEng` 减去 `parameters.json` 里的 `bare_internal` 才是可比较的相互作用能。单位为 kcal/mol，距离为 Å，力为 kcal/(mol·Å)。#1325 的 P 能量约为 +42.584，量化参考为 −40.274。模型在该接触的误差很大。重现该数值只能验证转译一致。单个能量值无法判断受力方向。

- 只执行 `run 0`。LAMMPS 初始化 `fix nve`，评测后移除。时间步不前进。没有柔性键角势，**请勿把运行步数改成正数**。做动力学应从专用的刚体或带完整有键参数的柔性模板重新导出。
- 气相选项要求全簇任意两原子距离严格位于 (0.45, 14) Å。短程表在 14–17 Å 平滑关闭，因此本算例的相互作用没有穿过平滑区。默认单点的平滑区为 9–12 Å。两种设置的逐样本误差分列。
- 10 个基本案例是各受检元素组里 27A P 的最大误差及接近中位数的例子。另加一个全簇直径最大的 #297。选择只用于演示，统计使用全部 514 个无序分子对。#158 在刚体初始化时出现近线性主惯量问题，单点不需要定义刚体转轴。#298 的气相曲线要求扩大网格候选范围，完整评估没有跳过这条记录。

## 如何读结果

- `shef.csv` 是量化参考与各模型未截尾结果。`ff` 为 ByteFF-26 五成员，`pol` 为官方单精度 ByteFF-Pol-25，空值表示未覆盖。`total` 为反平衡校正的 PNO-LCCSD(T*)-F12b 相互作用能。`sapt`、`coulomb`、`reference_*` 是 SAPT2 与分项。`seen` 为非键拟合的 6,100 对中见过的单体数。`label` 为数据源使用的受检元素，`nearest` 是实际最近跨分子原子间距。
- `native.csv` 每个分子对有 S、P 与常规、气相两两组合的四行。`excluded` 记录 26 个常规单点因全簇过长未执行的原因。`dynamics_rejection` 是对满足常规单点条件的分子另做正步数输入检查时的拒绝理由，空值不代表通过了动力学验证。
- `engine` 为扣除 `offset` 后的相互作用能。`energy`、`parts` 和 `force` 为 LAMMPS 与相同截断、常数和拓扑的独立数值实现所得的总能、分项和逐原子力分量最大绝对差。`total_force` 为体系合力最大绝对分量。`delta` 为原生相互作用能减去相同模型未截尾的能量，`net` 是右侧分子合力与未截尾值的差向量模。`switched` 是位于短程平滑区的跨分子原子对数。`model_minus_CC` 是模型相对量化参考的有符号偏差。
- `all-native.json` 包含所有检查和输入摘要，`SHA256SUMS` 用于核对包内文件。原生单点精度要求为匹配的能量差、分项差、原子力差与总合力最大分量均不超过 10⁻⁵。气相输入同未截尾结果的能量差及片段合力差要求不超过 10⁻⁴。上述均非量化参考精度指标。

## 来源

Nash、Brammer 和 Hill 的 [SHEF1552 论文和补充数据](https://doi.org/10.1039/D6CP04299F) 按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 署名。[ORDA 分子坐标](https://doi.org/10.15131/shef.data.33269589.v1) 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。这里按独立无序对筛选，补充分子图和原子映射，转换坐标格式，计算模型预测和派生统计。原始参考值未参与本轮拟合。[ByteFF 官方实现](https://github.com/ByteDance-Seed/byteff2/tree/663451d65c72d6c1d556494ab8c0897bbdc0383a) 用于本地复算。此包不含第三方模型权重。
