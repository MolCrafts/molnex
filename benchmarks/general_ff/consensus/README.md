# 跨构象共用一张静态电荷表

本目录只复核实验 20、21 的方案。冻结的父网络是 [A100 Medium](../medium/README.md) 和 [可选的参考几何校正](../conditioned/README.md)。所有求解发生在离线阶段，MD 过程中电荷不变。原生导出仍由前述两个目录负责。模型、比较和局限见[验证报告](../conditioned/RESULTS.md)。

## 对照如何构造

1. `coordinates.py` 和 `generate.py` 确定八次嵌入的种子、构象有效性和几何距离。`candidate.py` 和 `prepare.py` 对同一拓扑复用一次图上下文，保存图基线、单构象与等权平均等对照。
2. `project.py` 在等价约束、总电荷约束下求解凸二次问题。C8 用图电荷作为先验。原子项和偶极项的尺度均来自之前冻结的训练记录。另用 KKT 方程复核解。生成成功不足两次时显式记录回退。`measure.py` 比较原有的双构象组和 19 的新组。
3. `anchored.py` 将先验换为源构象电荷，得到 C8-A。`distinct.py` 根据距离登记第二构象子集，另作等价原子换位诊断。`target_qm.py` 独立计算用于判定的目标。`transfer.py` 保持源、目标共用一套参数，禁用读取目标构象后重新生成的电荷。
4. `diagnose.py` 对原误差和校正方向做事后分析。按每项独立求解的拟合下界依赖测试目标，只供分解。没有将测试目标的拟合结果写入参数文件。

## 重算统计

将 `general-ff-19-evidence.zip` 解压，在根目录运行 `python benchmarks/general_ff/conditioned/recheck.py`。这会用 `statistics_c8.py`、`statistics_transfer.py` 和 `error_budget.py` 从逐条记录重新计算区间与平方误差分解，所需依赖仅为 NumPy 和 Python 标准库。若需重新嵌入、运行网络或计算量化参考，另需模型权重、原始分子清单、相应依赖及计算环境。
