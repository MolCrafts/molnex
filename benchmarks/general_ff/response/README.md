# 从化学图到静态极化率表

实验 14 使用 [QM7b 和 AlphaML v3](https://archive.materialscloud.org/records/rmp9p-1k216) 的分子偶极极化率张量。原始数据由 Yang、Lao、Wilkins、Grisafi、Ceriotti 与 DiStasio Jr. 发布，见[数据论文](https://doi.org/10.1038/s41597-019-0157-8)。遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本工作转换单位、恢复化学图、划分数据、训练和评估原子极化率，另将部分单体变换并组合成原生验证场景。所有单位和失败样本见 `general-ff-14-response.md`、`analysis/graphs.json`。

## 快速核对

原生演示的最短步骤见 `native-readme.md`。以下命令在完整实验包解压后的根目录运行。仓库内的响应脚本位于 `benchmarks/general_ff/response`。完整包保留签发时的平铺脚本位置。首次运行前使用 `sha256sum --check --quiet SHA256SUMS`。CPU 环境为 Python 3.12、NumPy 2.5.5、PyTorch 2.14、[配套的 MolPy](../MOLPY.md) 与配套 MolNex 源码。将 `MOLNEX` 设为仓库根目录。独立验证已有张量只需要 NumPy。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python src/response_verify.py analysis checked.json
cmp checked.json analysis/response_report.json
```

`analysis/response_tables.json` 包含 3 组各 7,250 张静态位点表和训练代码给出的分子张量。验证器只从 α、坐标和独立的未缩放场矩阵重建张量。评分使用 4,096 次骨架重采样。选中的 `context` 与 B5-all 搭配，独立测试 2,460 个分子平均相对张量误差 4.23%。大分子扩展集的误差显著增大。高阶电荷和诱导不应与 B7 的有效电荷叠加。

## 对一个体系建表

```bash
export PYTHONPATH="$PWD/src:$PWD/src/amoeba:$PWD/src/scaling:$MOLNEX/src:$PYTHONPATH"
PARENT=runs/b5all/model.pt
python src/response_native.py inputs/water2/r0-p0/base/request.json "$PARENT" q-only
python src/response_native.py inputs/water2/r0-p1/base/request.json "$PARENT" polar --response runs/context/model.pt
cmp q-only/system.data inputs/water2/r0-p0/base/system.data
cmp polar/system.prm inputs/water2/r0-p1/base/system.prm
(cd q-only && lmp -in system.in)
(cd polar && lmp -in system.in)
```

- 输入见示例中的 `request.json`。每个组分用一个名称、一条单分子显氢映射 SMILES 和对应的坐标表示。映射从 1 起连续，原子表按映射顺序输出。重复实例沿用名称和映射式。`electrostatics.polarization` 只能是布尔值。关闭时使用原生点电荷，不读取 α 权重。开启时应用指定标量 α 及 Thole 系数 0.39。
- 仅需模板表时加 `--tables-only`，此时允许省略坐标 `xyz_A`。读出文件是 `sites.json`，含原子序数、键、图直径、静态电荷 e，以及可选的极化率 Å³。此模式不写引擎输入。导出器接受 H/C/N/O/S/Cl 构成的显氢单连通中性分子，含氢共 3 至 23 个原子。训练样本实际为 5 至 23 个原子。3 原子水、硫化氢等用作数值例。只接收已核定的母模型和学习头。极化关闭与开启的电荷一致，B5-all 对每个模板只计算一次图编码。
- 完整的演示输入另需每个分子图直径不超过 3 条键和有限的非重叠几何，最远距离 11.5 Å。这样可以通过排除 1–2、1–3、1–4 的直接项排除全部分子内直接场。这里未接入 Lennard-Jones 或成键力。求解器按积分坐标更新诱导偶极，不调用网络。

## 重建与回放

以下在干净副本上执行。独立复算不需要更新权重。`parent.pt` 为 B5-all 的校验副本。解压后的 `cache` 保留了签发时的冻结编码，允许从三个学习头重新生成完整结果。在同一环境中可逐字节比较。原始训练作业的模板包含共享存储路径，移植时应使用新目录。不要向原始签发目录写入结果。

```bash
sha256sum --check --quiet preflight-source.sha256 score.sha256 data.sha256 submission.sha256 release.sha256
cp analysis/response_tables.json expected.json
python src/response_export.py .
cmp expected.json analysis/response_tables.json
python interface/tests/general_ff/native_response.py export . runs/b5all/model.pt rebuilt
diff -rq inputs rebuilt
python interface/tests/general_ff/native_response.py replay rebuilt /path/to/lmp replay.json
cmp analysis/native.json replay.json
```

`replay` 只传入原生输入，使用干净进程运行引擎。若需要额外动态库，给出 `--library-path`。若本地有带函数符号的同版引擎和 gdb，可选运行 `python interface/tests/general_ff/native_counts.py inputs /path/to/gdb /path/to/lmp counts.json --rank-zero-only`。原始 CCSD 压缩档和引擎二进制没有打入包。按 `source/sources.json` 的 URL 与哈希可取回原始参考，`python fetch.py` 会核对 MD5 和文件长度。`python src/tensor_source.py .` 可重新审计。若要重建骨架交集及编码，`python src/site_data.py . "$SCALE"` 还需要 09 的完整运行目录和原始数据清单。
