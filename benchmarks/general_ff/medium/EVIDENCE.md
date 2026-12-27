# B8-M 训练和独立验收记录

本文档对应 `general-ff-18-evidence.zip`。先从解压根目录读取 [结果](benchmarks/general_ff/medium/RESULTS.md) 与 [实验登记](.claude/specs/general-ff-18-medium.md)。单独安装 Python 3.12 和 NumPy 2.0 以上版本 即可重新聚合主要结论。完整导出包和原生输入分别在 `general-ff-18-medium.zip` 和 `general-ff-18-native.zip`。

```bash
sha256sum --check --quiet SHA256SUMS
python benchmarks/general_ff/medium/recheck.py .
python benchmarks/general_ff/medium/recheck.py . --kit ../medium
```

第三条可选，假定完整模型解压在 `../medium`。脚本逐项检查校准数据、35 份训练源码、配置、冻结记录、步数、吞吐、峰值分配和主组锁定摘要。从每个构象保存的分数重算 5 个大组的均值、中位数、P90 和最大值，并重算主组两条路径的配对区间和结论。传入完整模型时还核对 19 份权重文件及独立响应头。

## 读数入口

以下相对路径以 `evidence/` 为根目录。

| 路径 | 记录 |
|---|---|
| `initial-spec.md`、`change-02.md`、`stream-plan.md`、`grouped-plan.md` | 初始设计、校准变更与后续同卡测试。实验后补充见上方实验登记 |
| `calibration/b8m` 和 `calibration/b8m2` | 未通过的首次小集检查与第二次正式签发。配置标识覆盖固定训练代码 |
| `runs/b8m2`、`telemetry`、`jobs` | 训练曲线、最终完整性摘要和 GPU 原始采样。`telemetry` 时间为 UTC Unix 秒，`jobs` 的 nvidia-smi 文本时间为 UTC+8 |
| `analysis/frozen.json`、`shards/b8m/manifest.json` | 冻结的联合模型、每个权重分片的哈希与大小 |
| `analysis/resources.json` | 本轮作业的实际分配、开始、结束、删除和计时来源。外部账号任务不在本包中 |
| `stream` | GPU 受限分配器的 CPU 分批供数与分组测试 |
| `analysis/primary-references.json` | 第 7 轮保存的 576 条独立参考摘要 |
| `analysis/references.json`、`analysis/molecular*.json` | 全部面板的量化计算摘要、逐构象误差和区间。列顺序见 `columns` |
| `analysis/point_bounds.json`、`analysis/residuals.json` | 单极约束的事后解析下界和模型对源表示、源表示对 QM 的向量误差分解 |
| `coverage/report.json`、`coverage/scaffolds.json` | 同源留出集检查，不能替代独立量化计算 |
| `analysis/selected.json`、`analysis/cpu.json`、`table` | 分片等价性、离线计算速度以及已建体系通过独立电荷表加载的校验 |
| `periodic/analysis`、`profiles`、`proof` | 原生引擎的单点、轨迹、计时、开关与示例 |
| `contacts`、`matched`、`matched/analysis/trace.json` | 分子间静电、配对总能与力。参考数据、分子组合和单位分别记录 |
| `quality` | 导出复查、代码测试及报告页面检查的摘要 |

## 复现边界

本包以已保存的逐分子评分重算统计，未分发原始训练数据、初始父模型、优化器、完整波函数、外部数据集、训练集缓存和引擎二进制。训练及独立量化计算的完整重放需要同版本输入、依赖、设备和相应算力。`recheck.py` 不会提交作业或执行 MD。重新生成数据、重训或修改超参时，请使用独立目录，复做校准和检查。绝对路径与队列配置留在原工作区。

- 训练源来自 [THEMol 的固定版本](https://huggingface.co/datasets/ByteDance-Seed/THEMol/tree/e029fa677b2638b29efa5930a1173d4e41abcab8/MBIS)。数据准备沿用 [09](benchmarks/general_ff/scaling/README.md) 的 8 个 MBIS 分片、骨架划分和审计。训练用母模型和数据摘要见配置与训练清单。
- 量化计算用 PySCF 2.15.1。`medium_panel.py` 固定抽样，`medium_qm.py` 调用 `transfer/challenge_qm.py`。重算需要既有面板、原始电子参数、几何和采样点。旧组的另一构象无同构象完整源表示，单列。
- 独立二聚体的外部数据来自 Steven Spronk、Zachary Glick、Derek Metcalf、C. David Sherrill 与 Daniel Cheney 的 [Splinter v1，Figshare 2023](https://doi.org/10.6084/m9.figshare.22196992.v1)，依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。沿用前轮筛选与原子映射，重新计算静态电荷和穿透项，按距离和分子对聚合相对 SAPT0 一级静电项的误差。报告为派生统计，未附原始档案。
- 完整原生核验需要配套 LAMMPS 22 Jul 2025 Update 4、引擎输入、原项目及前轮冻结材料。引擎调用独立保留在 `interface/tests/general_ff`。输入导出方法见 [Medium 指南](benchmarks/general_ff/medium/README.md)。
