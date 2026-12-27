# MolNex 09 · 训练后的永久静电模型与原生体系

本页记录第 09 轮。运行当前代码请使用 [MolPy 全量重建](../MOLPY.md)，训练候选来自八个分片的统一骨架划分。历史权重、已冻结探针与原报告各自保留原始签名。

网络只在参数化时执行。一个体系包含多个相同拓扑时，先确定每个组分的参考构象和原子顺序，再给所有副本分配同一张电荷表。模拟进程只使用 LAMMPS 原生势函数。第一版通过显式映射更换固定电荷，成键、Lennard-Jones、混合、排除与 1–4 规则从给定的力场继承。

## 先查看结论

- 打开 `results.html` 查看训练曲线、独立 QM 误差、逐个分子的电荷表和短程动力学。所有数据均已内嵌。实验设置与最终使用建议见 [09 训练记录](general-ff-09-scaling.md)。
- `analysis/scale_report.json` 的 `primary.preferred` 是按 192 个独立分子预登记双指标选择的投影路线。`b5x` 为原小规模对照，`b5all` 为 8 个分片的新模型。两者采用相同的 b5 架构。最终权重与同目录下的 `complete.json` 需要一起保留。
- `external` 存放 192 个原构象、48 个额外构象、探针和独立 QM 结果。`analysis/scale_records.json` 存放逐项误差、直接电荷与投影电荷。同一张表用于同一分子的两种构象。标记为 refit 的条目只量化重新拟合参考构象的影响。
- `analysis/held_report.json` 是与独立 QM 无骨架交集的 12,552 条同源平衡诊断。`analysis/coverage_report.json` 包含全部 643,430 条留出和预留分子，按真实丰度加权。前者和 14,450 个历史留出均为后者的子集。这些诊断使用 MBIS 参考值，和独立 QM 的数值口径不同。
- `analysis/bulk` 保留原协议的短轨迹记录，`analysis/restart` 保留更严格的力阈值与步长对照。原始静态输入位于 `examples` 和 `bulk`。只想用 LAMMPS 的用户可单取 native 包，按其中说明运行。

## 校验结果

以下命令从 experiment 包的解压根目录执行，建议先保留只读原件并用副本复算。静态电荷独立复核只依赖 Python 3.12 和 NumPy。它从电荷表、原子坐标、探针和 QM 电势重新计算 6,000 个标量，检查电荷守恒、等价性、汇总值和骨架配对区间。

```bash
sha256sum --check --quiet SHA256SUMS
python src/scaling/verify_scale.py "$PWD"
```

从权重重新评分需另有匹配的 MolNex 源码和环境。以下假定 `MOLNEX` 指向本仓库，已安装 Python 3.12、PyTorch、NumPy、TensorDict 和配套的 MolPy。加载已生成的参数表无需这些推理依赖。运行目录中包含数据、模型和脚本时可采用以下设置。

```bash
export EXP="$PWD"
export SRC="$EXP/src"
export S9="$SRC/scaling"
export CHECKS="$EXP/interface/tests/general_ff"
export PYTHONPATH="$MOLNEX/../corpora/runtime/general-ff-delivery/molpy-runtime:$S9:$SRC:$CHECKS:$MOLNEX/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$S9/audit_external.py" "$EXP"
python "$S9/scale_report.py" "$EXP"
python "$S9/verify_scale.py" "$EXP"
python "$S9/view.py" "$EXP" "$EXP/local-results.html"
```

不同库版本可能改变浮点末位、文件时间或序列化结果。计算前用 SHA256 确认原件，在副本上复算后按数值容差对比。评分脚本会校验训练签发和完整轮次。`analysis/verification.json` 是原交付的复核结果。

## 为单个体系导出

默认示例为 39 原子的静电覆盖。使用交付包时 `EXP` 指向解压根目录，`SRC` 和 `PYTHONPATH` 按上一节设置。仓库中直接运行时使用 `SRC=$MOLNEX/benchmarks/general_ff`。可在实验包根目录解析推荐模型，也可明确指定候选 `b5all` 或对照 `b5x`。

```bash
ARM=$(python -c 'import json; print(json.load(open("analysis/scale_report.json"))["primary"]["preferred"])')
EXAMPLE="$EXP/examples/$ARM/mixture"
MODEL="$EXP/runs/$ARM/model.pt"
OUT=$(mktemp -d)
python "$SRC/parameterize.py" "$EXAMPLE/original" "$EXAMPLE/templates.json" "$MODEL" "$OUT/projected"
(cd "$OUT/projected" && lmp -in system.in)
```

`project_body` 在参数化时先得到原子电荷、壳层与局部永久矩，再用随分子转动的表面点拟合等价类和分子净电荷受约束的点电荷。旋转同一分子的副本可复用投影表。内部表本身没有被交给 LAMMPS。若离线也需完全关闭高阶项，显式选择 `direct`，可再只保留本体系使用的元素列和电荷头。

```bash
REQ="$EXAMPLE/direct-catalogue.json"
python "$SRC/specialize.py" "$MODEL" "$OUT/hcno" --request "$REQ"
python "$SRC/parameterize.py" "$EXAMPLE/original" "$REQ" "$OUT/hcno/model.pt" "$OUT/direct"
(cd "$OUT/direct" && lmp -in system.in)
```

- `system.data` 的原子电荷是引擎实际读入的值。`charges.tsv`、`mapping.json`、`request.json` 和 `manifest.json` 记录每个原子前后电荷、模板、参考几何与模型哈希。原生入口为 `system.in`，另需 `system.in.init` 和 `system.in.settings`。
- 使用 `atom_style full`、`units real`，长度 Å，电荷 e。模板给出显氢映射 SMILES、原子类型到元素的映射、参考实例及有序原子编号。每个副本使用同一有序拓扑和化学状态。模板未覆盖、同一有序拓扑有多种无法区分的声明、总电荷不匹配或缺原子时拒绝。输入参考分子应保持完整，不跨盒折叠。立体状态、键级和化学环境需由调用方准确声明。
- 可显式用 `interactions=["electrostatics"]` 及 `electrostatics={"permanent_rank":0,"penetration":false,"polarization":false}` 限定替换范围。请求原生多极、穿透或极化将报错。若要求关闭全部高阶计算，配置中还需选择 `mode="direct"`。直接物理单极与投影表的误差分别报告。
- 对自备体系先核对原力场、覆盖范围、类型、排除、混合、扭转补偿及拓扑状态。输入范例限固定拓扑闭壳层分子，元素表为 H、B、C、N、O、F、Si、P、S、Cl、Br、I。包含某个元素不等于已验证任意配位环境。参数化程序只写文件，请检查任何外部来源的引擎脚本之后再运行。

## 全量数据与训练复现

### 当前 MolPy 输入

从仓库中运行 [rebuild.py](rebuild.py)。它从原始 HDF5 重算特征和标签，逐项核对旧面板和分片来源，审核所有分片的电荷后生成训练块，最后检查训练清单的 SHA-256。下方命令只做复核，退出时清理临时目录。继续训练时请把 `--verify-only` 换成尚未创建的输出目录路径，并保留只读源目录。

```bash
export SRC="$MOLNEX/benchmarks/general_ff"
export RT="$MOLNEX/../corpora/runtime"
export PYTHONPATH="$RT/general-ff-delivery/molpy-runtime:$SRC:$SRC/scaling"
"$MOLNEX/.venv/bin/python" -B "$SRC/scaling/rebuild.py" --verify-only --runtime "$RT" --workers 16
```

### 第 09 轮历史操作

下方使用该轮归档脚本与原始划分，`SRC` 和 `S9` 指向归档中的源码。重新生成的 MolPy 训练目录有独立签名，不与历史缓存混用。

交付物未附带约 29.6 GB 的原始 HDF5、完整缓存、优化器状态或执行环境。完整运行记录在共享目录 `corpora/runtime/general-ff-09-20261212T1145Z`。CPU 评分原始环境为 PyTorch 2.14.0、NumPy 2.5.5。单卡环境见 `gpu-requirements.txt` 和 `calibration/b5all/config.json`。独立计算为 PySCF 2.15.1。

使用 `source/inventory.json` 的 [THEMol 固定版本](https://huggingface.co/datasets/ByteDance-Seed/THEMol/tree/e029fa677b2638b29efa5930a1173d4e41abcab8/MBIS)，分片文件按 `source/mbis-i/mbis_i.h5` 放置。每个目录还要有 `index.csv` 和配套的 `source.json`，与源版本及索引哈希一致。原始索引拆分后的 `mbis_i.h5.csv` 和 `inventory.json` 放在 `INDEXES`。沿用 [08 数据准备](general-ff-08-readme.md) 的缓存、划分、第 0 分片普查与训练扩展、独立面板、B5x 权重及历史对照。为新运行建立空目录 `RUN`，加入原有 `cache`、`density`、`extra`、`extension`、`split.tsv`、`split-check.json`、`ion_qm`、`qm`、`runs/b5x`、`runs/e1`、`runs/e2` 和上述 `source`，只读引用即可。

```bash
set -e
python "$S9/census_all.py" "$RUN" "$INDEXES"
python "$S9/scale_panel.py" "$RUN" select "$RUN/source/mbis-7/index.csv"
python "$S9/seal_splits.py" "$RUN" "$INDEXES"
python "$S9/scale_panel.py" "$RUN" prepare "$RUN/source/mbis-7/mbis_7.h5"
python "$S9/audit_charges.py" "$RUN" "$RUN/source" 0 1 2 3 4 5 6 7
for i in 1 2 3 5 6 7
do
  part="$RUN/source/mbis-$i"
  python "$S9/prepare_all.py" "$RUN" "$i" "$part/index.csv" "$part/mbis_$i.h5"
done
python "$S9/prepare_eligible.py" "$RUN" 4 "$RUN/source/mbis-4"
python "$S9/seal_training.py" "$RUN"
python "$S9/coverage_panel.py" "$RUN"
```

第 4 分片有一条电荷与电子壳层一致地偏离整数的源记录，仅训练侧按 0.05 e 原阈值隔离。保留源记录与审核文件。在独立的 PySCF 环境下按 `qm_reference.py "$RUN/external"` 生成独立计算。重建缓存若与登记的哈希不同，先查明原因并重新登记，再做对应校准。直接用已签发的运行目录重做正式训练会因已有输出被拒绝。

在同型号 A100 上使用与记录一致的 GPU 环境，依次执行校准、独立进程恢复，审查签发后再执行正式训练。实际调度文件在 `jobs`。代码按设备、配置、代码哈希和数据摘要核验签发，发生中断时通过 `resume` 恢复同一训练。评分和可视化在 CPU 环境运行。

```bash
PYTHONPATH="$SRC:$S9" "$GPU_PY" "$S9/train_scale.py" "$RUN" calibrate
PYTHONPATH="$SRC:$S9" "$GPU_PY" "$S9/train_scale.py" "$RUN" recover
python "$S9/review_calibration.py" "$RUN"
PYTHONPATH="$SRC:$S9" "$GPU_PY" "$S9/train_scale.py" "$RUN" train
python "$S9/scale_report.py" "$RUN"
python "$S9/scale_held.py" "$RUN" --sources "$RUN/source"
python "$SRC/density_report.py" "$RUN" b5x b5all
python "$SRC/projection_report.py" "$RUN" b5x b5all
python "$S9/coverage_scores.py" "$RUN" --sources "$RUN/source"
python "$S9/coverage_report.py" "$RUN"
```

全留出诊断的逐分子 NPZ、历史诊断 JSONL 和汇总另存 evidence 包。逐分子评分的列顺序、原子序数与分组编码见 `analysis/coverage/manifest.json`。重算全留出统计需完整的 Python 环境，逐项复算独立 QM 的静态电荷则只需 NumPy。
