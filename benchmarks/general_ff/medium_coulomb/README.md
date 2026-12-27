# 71 · 中型分子冻结密度静电参考

[预先固定的方案](../../../.claude/specs/general-ff-71-isolated-coulomb.md) · [几何与孤立密度来源](../medium_contacts/README.md) · [独立静电分支](../../../.claude/specs/general-ff-72-static-rank.md)

这里单独评估两个未受对方扰动的电子密度之间的静电作用。它可以检验单极、永久偶极和四极导表，不承担色散、交换排斥或诱导能。训练总相互作用的 65 不读取这些值。数据源仅限内部研究，报告和示例不分发 THEMol 结构、几何或密度。

## 物理量与性能

沿用 64 的中性孤立单体 ωB97M-V/def2-TZVPD 密度。没有 ghost 基。每个朝向存一份收敛的实对称密度矩阵。三个相对位移不改变单体内部坐标。程序先检查原子轨道顺序、对称性、电子数和限制性闭壳层的幂等关系 `D S D = 2 D`。

每帧静电能取核核项、两项跨分子的电子核吸引与电子电子库仑项之和。投影使用联合 def2-universal-jkfit 辅助基。对 A 侧密度，先缓存它在 A 侧辅助基上的投影，再按位移计算它在 B 侧辅助基上的投影。B 侧同理。按原始顺序拼接后求解完整二聚体的库仑度量，核对双向收缩、残差与能量换算。保留全部四个分量，单位为 Hartree。总和乘 627.5094740631 得到 kcal/mol。每个图的偶极验证以同一朝向和原点进行，单位为 D。

六个校准帧只来自拟合集，AO 数为 631 至 710。对常规四中心积分的最大绝对差为 0.0013163 kcal/mol，RMSE 为 0.0007039 kcal/mol。对 PySCF 联合密度拟合实现的最大差为 9.99 × 10⁻¹⁰ kcal/mol。六帧均通过，校准进程峰值约 607 MiB。实际并发为四个单线程 CPU 进程。上述误差衡量数值近似，不能解释成模型预测精度。

## 复核顺序

1. 在 64 运行目录保留 `qm/isolated.json` 和对应的原始矩阵。71 的 `evidence/spec.md` 必须与方案逐字节相符。使用 PySCF 2.15.1，令 OMP 和 BLAS 各用一个线程。`basis.py` 只接受已锁定的密度清单和分区。独立数值测试见 [check_medium_coulomb.py](../../../interface/tests/general_ff/check_medium_coulomb.py)。
2. 从 0 到 5 分别执行 `python -m medium_coulomb.pilot ROOT R64 INDEX --exact` 与 `python -m medium_coulomb.project ROOT R64 INDEX`。按编号交替传入 exact 和 project 的 SHA-256 给 `python -m medium_coulomb.approval ROOT R64 H0 H1 … H11`。
3. 在运行目录中按开发、拟合顺序分别运行 `python -m medium_coulomb.batch ROOT R64 SPLIT APPROVAL`。每个方向和分子对分别落盘。进程重启时复核已有记录，遇到未通过检查的构型即报错。完整分区由 `qm/SPLIT/index.json` 封存。
4. 确认集还需 `--seal PREDICTIONS`。先锁定 72 的全部权重、开发选择、原生 LAMMPS 复核和预测，随后才允许执行确认集计算。`ledger.extract` 可在普通分析环境中逐项复验记录，不调用 PySCF。完整性检查与数值检查分别执行。
