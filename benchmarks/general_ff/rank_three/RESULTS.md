# 永久矩升阶能否改善三体作用

[67 的设计](../../../.claude/specs/general-ff-67-rank-nonadditive.md)逐个核对了 23 个晶体的 69 组三聚体。**互诱导明显优于把三体项置零。永久四极在三体项上未显示优于永久单极或 ByteFF-Pol-25。** 60A P2 的三聚体总相互作用能误差较低，主要收益来自二体部分。

## 分开看三体和总能

下表为 MAE，单位 kcal/mol，每个三聚体等权。用 3B-69 的 CCSD(T)/CBS 三体参考。总能参考用同几何的三对二体参考加三体参考重建。两列总能口径均供回顾。详细来源和替代记录见 [35](../../../.claude/specs/general-ff-35-nonadditive.md)。

|方法|三体项|二体和|重建总能|去掉两例后，三体项|去掉两例后，总能|
|---|---:|---:|---:|---:|---:|
|ByteFF-26|0.45997|2.77952|2.85913|0.46861|2.88664|
|ByteFF-Pol-25|0.13189|3.04461|3.06214|0.13351|3.06237|
|30A S0|0.45997|2.16702|2.32210|0.46861|2.35791|
|30A P0|0.10962|2.01955|2.03123|0.10785|2.06916|
|互诱导，永久至偶极|0.12106|—|—|0.11934|—|
|60A S2|0.45997|2.00948|2.15256|0.46861|2.19190|
|60A P2|0.11824|1.59926|1.62219|0.11764|1.65656|

S 关闭互极化，P 启用，数字为永久矩的最高阶。静态成对势三体项为零，其 MAE 就是参考绝对值的均值。永久至偶极一行只测了诱导。`12c`、`19a` 沿用补全坐标，敏感性检查统一剔除这两例。69 组均保留在主表。

|配对 MAE 差|估计值|按晶体重采样 95% 区间|
|---|---:|---:|
|三体 P2 − 零|−0.34173|[−0.4934, −0.2130]|
|三体 P2 − P0|+0.00862|[−0.0115, +0.0303]|
|三体 P2 − ByteFF-Pol-25|−0.01365|[−0.0434, +0.0178]|
|总能 60A P2 − 60A S2|−0.53037|[−0.9430, −0.1563]|
|总能 60A P2 − 30A P0|−0.40904|[−0.9825, +0.1065]|
|总能 60A P2 − ByteFF-26|−1.23694|[−2.0204, −0.5750]|
|总能 60A P2 − ByteFF-Pol-25|−1.43995|[−2.5468, −0.4628]|

用种子 137，配对抽取晶体 4,096 次。每个晶体的构型一起进入重采样。这里比较两套完整表时，静态和互诱导各用配套短程参数。两套表的总能差也含短程重拟合的影响。此结果尚不能推断液相压力或长时动力学的准确性。

## 原生复算

MolPy 启动原版 LAMMPS 30 Sep 2026，读取一次导出的 AMOEBA 参数及可选径向表。每个三聚体在固定坐标上分别计算 ABC、AB、BC、CA 的相互作用能。全簇相互作用减三对相互作用得到非加性三体能。`gas22` 在 22 Å 内无切换，24 Å 截断，最长距离 21.2492 Å，只供 `run 0`。本轮未积分任何时间步。

- 五组各 276 个原生单点，共 1,380。三组只变永久矩阶数，另两组使用 60A 完整表。静态永久项和短程项三体抵消余量最大 4.55×10⁻¹³ kcal/mol。全表与对应纯诱导或零三体项最大偏差 1.36×10⁻¹² kcal/mol。P0 与 35 独立结果差不超过 6.21×10⁻¹¹ kcal/mol。
- 对照[独立静态求值和有限差分](../rank_cluster/validation.py)，相互作用能最大偏差 1.63×10⁻⁸ kcal/mol，原子力分量最大偏差 3.99×10⁻⁸ kcal/(mol·Å)，刚体力矩最大偏差 2.62×10⁻⁷ kcal/(mol·rad)。诱导矩阵逐例正定，求解残差 ≤10⁻¹⁰。
- [引擎入口](../../../interface/tests/general_ff/native_rank_three.py)对每个分支先 `pilot`，后 `full --proof`，实际参数排列见下。所有子簇保留分项、力、日志、输入摘要和图调用证据。为节省空间，扫描后只保留 `03b` 的大型曲线文件供逐字节抽查。原始几何与引擎输入仅在许可的内部目录中使用。

### 重放

`OUT` 为新运行目录，`SRC` 为 `benchmarks/general_ff`，`R35` 是含参考与旧对照的 35 运行目录。`WEIGHTS` 包含 [61 的权重目录](../rank_delivery/README.md)。在同版本原生环境执行。

```bash
set -euo pipefail
mkdir -p "$OUT/records" "$OUT/evidence" "$WORK"
cp "$ROOT/.claude/specs/general-ff-67-rank-nonadditive.md" "$OUT/evidence/spec.md"
export PYTHONPATH="$SRC:$ROOT/interface/tests/general_ff:$ROOT/src:$PYTHONPATH"
driver="$ROOT/interface/tests/general_ff/native_rank_three.py"
for profile in P0 P1 P2 S60 P60; do
    python "$driver" "$OUT" "$R35" "$WORK" "$WEIGHTS" "$LMP" pilot "$profile"
    proof=$(sha256sum "$OUT/records/$profile-pilot.json" | cut -d' ' -f1)
    python "$driver" "$OUT" "$R35" "$WORK" "$WEIGHTS" "$LMP" full "$profile" --proof "$proof"
done
python -m rank_three.measure "$OUT" "$R35" "$WORK" "$driver" "$WEIGHTS" 60A \
    $(sha256sum "$OUT"/records/{S60,P60}-full.json | cut -d' ' -f1)
```

[评分入口](measure.py)固定本轮 P0、P1、P2 的收据。不同机器重跑会改变日志，需在新目录单独核查运行证据，再独立签发新的三份收据。原记录保留。本轮 `records/results-60A.json` 的 SHA-256 为 `485e7240e847e4319be8d5721881a0ac61791556f9fea8fd44bcf9fd0ba253e9`。

## 65A 补充

沿用 69 个三聚体及相应三对二聚体，每个分支复算 276 个原生输入。65A 的永久多极与极化参数同 60A。只有成对短程变化，因此同几何上二体短程在三体差分中消去。65A P2 与单独 P2 的三体能最大差为 1.34×10⁻¹² kcal/mol 以内。S2 保持为零。三体项不能靠重新拟合成对短程表修正。

总相互作用能 MAE 从 60A P2 的 1.622 变为 65A P2 的 1.652，从 60A S2 的 2.153 变为 65A S2 的 2.033 kcal/mol。同几何 ByteFF-26 和 ByteFF-Pol-25 分别为 2.859、3.062。这里不按微小差距选新参数。环境极化率的另一项干预见 [83](../r1_response/RESULTS.md)。
