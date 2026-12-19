# B8-M-R1 · 训练和验收证据

打开 [本地交互页](delivery/index.html) 或阅读 [完整报告](delivery/RESULTS.md)。页面内嵌所有展示数据，支持切换样本、对照、训练指标、元素组合和读出，按需下载逐轮 CSV。页面内的选择只改变展示。

## 本地重算

在解压目录执行。建议 Python 3.12 和 NumPy 2.5，最低 Python 3.11 和 NumPy 2.0。第一条命令使用 GNU Coreutils。全部复核不需要 GPU 或联网。验证前，请先用独立提供的归档 SHA-256 核对下载文件。

```bash
sha256sum --check --quiet SHA256SUMS
python -m production.verify_contract .
python -m production.recheck .
```

如果也解压了完整的模型包，最后一条可加上 `--medium ../medium`，路径指向含 `weights`、`proof` 和 `src` 的模型包根目录。程序会额外比对主模型的 19 个文件、独立响应头和导出程序。请把两个包放在各自的目录。

- `FREEZE.md` 和 `initial-spec.md` 描述架构签发与训练范围，`evidence/acceptance.md` 为独立量化验收登记。`src` 是按训练配置锁定的 39 个执行文件，`calibration` 包含单卡校准证据。已有训练数据集与父权重由摘要指认。
- `analysis/pilot-history.jsonl`、`analysis/pilot-contacts.json` 与 `analysis/pilot-matched.json` 来自此前 B8-M 的证据包。程序比对新旧二聚体计算的基准文件、几何数、评分代码和对照参数。`runs/b8mr1` 提供初始状态、逐轮分项、训练集重放和末步选择依据。`analysis/replay-*.json` 保存真实断点副本在独立 CPU 进程中恢复后的核对记录，对应摘要应与逐轮文件在该步的前缀一致。`telemetry` 是 200 ms 设备采样，逐轮统计排除每段首秒的重叠。`analysis/resources.json` 是根据作业时间戳和 Pod 状态取得的分配记录。`jobs/r1fit.log` 和 `logs/r1qm2.log` 分别是正式训练和独立量化作业输出。
- `cpu/references.json` 记录 1,440 个新目标的原始结果摘要、电子数误差、网格点数和最高占据轨道诊断。`analysis/records.json` 是 3,248 个构象的逐模型误差。顺序见 `analysis/molecular.json` 的 `columns`。同一分子的两帧保留同一编号和骨架号。按 `group` 配对、按哈希排序再重采样。程序重算全部统计量、置信区间和判定，包含历史面板。另用 288 对的逐构象误差重算换构象前后的相对误差变化。这项事后诊断只在最终报告中展示。
- `analysis/diagnostic-records.json` 与 `analysis/diagnostics.json` 给出平方误差分解和点电荷下限。重算时逐条对照已发布的构象误差，并复核三种约束的嵌套关系。直接求出的最优诊断电荷没有保存。
- `analysis/selected.json` 保留 115 种元素组合的权重选择。`analysis/roundtrip.json` 核对独立主组打乱编号的两份电荷表，只保留导出回执与最大偏差。`proof` 是 15 个独立示例的导出回执。`profiles` 保存非周期路径的逐组误差和完整输出摘要。`periodic`、`matched`、`table`、`scale` 为原生验证记录。`coverage` 和 `contacts` 分别为同源留出和分子间静电汇总。
- `production` 包含本次分析、复核和报告代码。`checks` 保存外部引擎测量与部分测试代码供审阅。原始测量程序依赖原项目中的其他模块和数据，仅重算上面的数值汇总可使用这个独立包。

原始分子坐标、量化表面与密度标签、优化器断点、训练语料及引擎二进制文件未随包分发。重算使用存档的逐构象误差和测量记录，不重新生成量化目标、训练权重或 MD 轨迹。要重放实际导出和原生输入，请使用对应的 Medium 或 LAMMPS 原生包。
