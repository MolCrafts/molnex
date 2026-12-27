# 复核 Medium 的精度、显卡与原生参数表

先读 [结论与适用范围](benchmarks/general_ff/conditioned/RESULTS.md)。离线交互页为 `general-ff-19.html`，对应数据为 `general-ff-19.json`。模型、原生输入和留出集明细各自独立分发，避免在统计复核时加载网络或原始数据库。

## 最小复核

在解压根目录使用 Python 3.12 和 NumPy。包里的签发文件保留原始 SHA-256 字段。默认命令从保存的单分子误差、单对误差和遥测重建统计，计算 4,096 次按骨架配对的重采样区间。第三条命令可选，把路径替换为完整模型包或 H/C/N/O 包的解压目录。

```bash
sha256sum --check --quiet SHA256SUMS
python benchmarks/general_ff/conditioned/recheck.py
python benchmarks/general_ff/conditioned/recheck.py --kit ../general-ff-19-medium
```

在同一目录中，以下命令只用 Python 标准库即可从证据重建页面。最后两步逐字节核对 JSON 和 HTML。

```bash
python benchmarks/general_ff/conditioned/report_page.py evidence evidence/20 evidence/21 general-ff-18.json rebuilt
cmp rebuilt/general-ff-19.json general-ff-19.json
cmp rebuilt/general-ff-19.html general-ff-19.html
```

可选的全组合核对需要完整模型包、模型导出依赖和 Node.js 的 `playwright-core`。设置环境变量 `CHROME` 指向本机 Chromium 程序。第一条命令利用实际导出器的分片规则和权重清单生成 28,665 份清单。第二条命令在浏览器里逐一切换，并检查文件名、参数量和体积。该过程不会为各个元素组合构造化学体系或运行 MD。

```bash
python benchmarks/general_ff/conditioned/check_sizes.py ../general-ff-19-medium general-ff-19.json --save plans.json
node benchmarks/general_ff/conditioned/check_sizes.cjs general-ff-19.html plans.json
```

额外的 `general-ff-19-holdout.zip` 中含 643,430 条误差与几何检查记录。在它的根目录运行 `python audit_coverage.py`，重算 53 个分组与 8 项检查。实际重训、重做独立量化计算、重跑引擎和重建完整训练缓存还需要相应软件与独立取得的输入数据，本包没有包含这些原始数据或二进制程序。

## 证据目录

以下均相对 `evidence/`。主研究为 19。20 和 21 只对已经冻结的图模型与几何校正做离线试验。

| 位置 | 可核对的内容 |
|---|---|
| `initial-spec.md`、`evidence/`、`20/initial-spec.md`、`21/initial-spec.md` | 原始方案、申请训练时的约束、补充问题、离线诊断规则。`21/diagnostics.md` 明确记录追加分析时已知的结果 |
| `training.json`、`split-*.json`、`resident/manifest.json` | 训练划分、缓存、标签约定和血缘。训练原始标注与 18 共用 |
| `calibration/b8mg/` | 逐项对齐、64 分子过拟合、性能扫描、512 步验证、恢复和签发。配置中的 `code` 固定 45 个训练相关源文件 |
| `runs/b8mg/`、`telemetry/`、`analysis/frozen.json` | 训练日志、全量回算、训练窗口内 GPU 采样及冻结权重摘要 |
| `analysis/usage.json` | Lavas 资源与服务端结束、释放时间。CPU 作业与 GPU 作业分开计量。TTL 以分钟计 |
| `analysis/independent*.json` | 19 的 1,808 个构象、独立 QM 摘要、所有逐样本误差、分子身份和配对判定。旧构象与新主组分开 |
| `analysis/graph-only.json` | 对 18 与 19 两组中 B8-M、B7-S 和 B7-E 的事后比较。合并结果不改变 18 的预定判定 |
| `analysis/training-tail.json`、`geometry/`、`grouping/rejected.json`、`coverage/` | 极端键长和偶极核查、导表拒绝清单、骨架及分子等权的同源指标。训练配置里的 held 表示 14,450 条训练监控，另有 643,430 条留出覆盖 |
| `dimers/` | 逐对静电能误差、单体去重、总体与子组。静电穿透为历史对照 |
| `proof/`、`native/`、`scale/` | 原生输入摘要、单点能量和力、短轨迹漂移、6.24 万和 97.5 万原子的放大复核 |
| `analysis/export-cost.json`、`results/` | 三种导表进程各 6 次、引擎内读入和完整进程成本、流式写入前后各 4 次的时间和内存 |
| `20/analysis/` | 生成构象统计、约束残差、预先冻结的静态表、672 个分子的 816 个构象分数和三项判定 |
| `21/probes/`、`21/analysis/` | 423 个分子的源表、预定的 126 个第二构象、对称性复核、逐样本误差和事后平方误差分解 |
| `quality/` | 仓库测试、模型包重放、浏览器检查和所有读出组合的清单核对 |

## 单独检查没有参考构象的决策

已知 21 的迁移判定后，另用完全相同的 126 对分子复核不使用坐标的 B8-M 与 B7-S。原始评分位于 `21/analysis/transfer-records.json`，事后配对比较见 `quality/graph-transfer.json`。源构象上，B8-M 相对 B7-S 的 ESP 均差为 −0.02630，偶极均差为 −0.00395 D。第二构象上，ESP 均差为 −0.02132，95% 区间 [−0.03800, −0.00773]，偶极均差为 +0.00274 D，区间 [−0.00773, +0.01405]。两帧平均的 ESP 区间仍低于零，偶极区间仍含零。此分析支持保留原通用默认，不能改变实验 18 或 21 的验收判定。

## 运行环境

仓库在加载训练与评分依赖后运行 301 个相关测试，全部通过。精简环境默认选择下有 165 个通过、89 个跳过。两次都提示未找到可选 Molix 原生算子库。交付模型包另跑 71 项测试，全部通过。静态电荷导出用禁用 GPU、拦截可选原生依赖的独立进程复核。11 个可直接执行的高级及周期示例在独立 LAMMPS 进程重放，结果与模型包的 `proof/engine.json` 相同。四个仅做单点计算的原始周期输入使用 `run 0`，预期会提示没有积分器。参考电荷的单点和短轨迹均未出现此提示。

`benchmarks/general_ff/conditioned/` 包含模型、训练、安全检查、量化任务、分子和二聚体评分、打包与复核程序。`consensus/` 包含数据生成、静态二次求解、对照与误差分解。`interface/tests/general_ff/` 包含运行独立 LAMMPS 进程的复核程序。原始完整内存写入器保存在 `evidence/evidence/old-loader/bind_charges.py`，新版本位于 `benchmarks/general_ff/bind_charges.py`。模型训练和网络导出都不会启动 MD 进程。

## 如何理解统计

- 平均 ESP 是逐分子网格 RMSE 再等权平均。主尺度为 1.6 倍半径，单位 kcal/(mol·e)。偶极是向量差的模，单位 D。分子坐标原点为几何中心。方向和电势按同一个原子映射核验。
- 双指标通过要求两个配对差的 95% 区间上端都小于零。多构象试验给每个骨架一票，先在同一分子内平均。表中一个判据通过不等于另一个场景通过。多次研究之间没有作多重比较修正。
- `budget-*.json` 使用误差平方，和主指标的平均误差区分。`overlap` 为原始残差与电荷修正产生的响应内积的两倍。`step_mse − overlap` 等于误差平方的变化。`cosine` 为汇总后归一化内积。`opposed` 为内积为负的比例。下界只用于诊断，不能作为可部署成绩。
- 复核程序不重建电子密度，也不重新选择最优权重。它验证原记录之间的一致性。MD 物性需在真实目标体系上另行检验。
