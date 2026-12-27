# 通用力场的静电参数化

**[架构审查与后续优先级](ARCHITECTURE.md)**　安装依赖、训练准入、内存和实验接口的风险及验收条件。

**[参数优化器进度清单](ROADMAP.md)**　查看研究版与工程版交付状态、同一批分子上的精度、未通过的候选和适用范围。

**工程版入口**　[使用说明](engineering/USAGE.md)覆盖导表、SDF、LAMMPS、微调和续训。[模块与算子说明](../../src/molzoo/specs/general_ff.md)列出调用约定，[初步基准](engineering/README.md)给出版本、时间、内存、误差及复现方法。新项目直接使用 `molzoo.general_ff`，历史目录用于复核和对照。

**当前入口**　[MolPy 前处理与复核](MOLPY.md)介绍环境、全量重建、数据隔离与签名。[经典势导表](bonded_profiles/README.md)和[静电导表](effective_point/README.md)共用配套的 MolPy。下文带轮次的记录和压缩包名保留原实验的用法。部分交付说明会被复制到归档根目录，其中的本地链接以解压后的文件结构为准。归档、权重和原始数据需另行提供。

**参数选择**　[第 152 至 160 轮复核](bonded_profiles/CONFIRMATION.md)保留第 140、144 轮读出。更新 MolPy 后，第 156 轮在新扫描组的力误差下降 12.8%，在新 SPICE 组上升 4.2%。B、Si 和氧化硫的短程参数均未达到替换条件。静电主干沿用已有 A100 权重。

**按拓扑建表**　[永久静电导表](permanent_export/README.md)支持点电荷、偶极、四极与可选 [NH₂ 面外读出](pyramidal/RESULTS.md)。同一张表可无权重装配多个实例。[原生图导数](nitrogen_axis/RESULTS.md)补齐幅度随坐标的变化，[导出复核](permanent_export/RESULTS.md)区分内部原子力和刚体合力，[筛查](connectivity_audit/RESULTS.md)阻止明显的分子图与几何冲突进入新输入。

**位点等价**　[平面键两侧的物理电荷](planar_roles/RESULTS.md)核实图上的同值约束。分开学习两侧的电荷差后，物理电荷与有效点电荷仍有明显的方向冲突。保留原有效点电荷表。

**独立静电与总势**　[研究导表入口](isolated_contact/README.md)将仅有冻结密度监督的 J 与 S、P 分开选择。新增接触项不会进入完整势。[权重与原子映射复核](isolated_contact/RESULTS.md)覆盖 255 种元素子集和 116 份原生输入。

**原子力核验**　[可选 LAMMPS 局部轴扩展](graph_frame/README.md)恢复原本需要刚体投影的图导数。[复核](graph_frame/RESULTS.md)记录 63 个投影输入及 812 帧扰动。默认 v3 保持原有刚体边界。

**离线使用**　[统一导表命令与示例](rank_delivery/README.md)支持按体系元素、永久多极阶数、互极化及穿透设置裁剪。在已有柔性体系上可以只写入电荷。完整非键表的原生运行包括指定刚体域及下述柔性小分子。[两种引擎的核验结果](offline/RESULTS.md)分别说明 LAMMPS 和 MolPy 的支持范围。

**二阶短程表**　[60A 训练](rank_fit/RESULTS.md)固定了 R1 主干，为静态和互极化重新拟合短程项。[新分子对](rank_validation/RESULTS.md)上能量和片段合力优于 30A P0。[公开验证组](rank_public/RESULTS.md)上，60A P2 的能量 MAE 仍比 ByteFF-Pol-25 高 0.0331 kcal/mol。可直接[运行已导出的 LAMMPS 输入](rank_delivery/NATIVE.md)，另有[两个小盒的求解器对照](rank_solver/RESULTS.md)。

**多中心柔性分子**　[含二面角和 1–4 缩放的输入](native_torsion/README.md)支持甲醇、乙烷、乙醇和二甲醚分别与水组成的周期盒。宿主给定键合参数。多极、穿透和短程、互极化由原生势处理。[88 个单点与 22 条轨迹](native_torsion/RESULTS.md)验证了实现和等时长步长收敛。[固定几何的真空扭转对照](torsion_scan/RESULTS.md)显示五条路径上 P2 能量 MAE 为 0.317 kcal/mol，ByteFF-26 为 0.115，主要差距在乙醇。

**柔性多极**　[原生柔性导表](native_flexible/README.md)把单中心分子的宿主谐振键角与 R1 局部多极和互诱导相结合。[局部帧检验](native_flexible/RESULTS.md)覆盖 100 个单点、14 条原生短轨迹和四组步长对照。没有预测有键项。

**周期刚体**　[长分子与水的组合](extended_box/README.md)可导出含远邻分子内项的高阶周期表。[验证](extended_box/RESULTS.md)覆盖九种有机分子、65 个单点与 10 条原生短轨迹。[小盒计时](extended_solver/RESULTS.md)中 P2 的配对加速为 21.89 和 23.41 倍。

**势表读入**　[拆表和合并类型范围](native_sections/README.md)在 32 组二聚体单点上，计入转换后中位加速 9.73 倍。[40 组原生输入复核](native_sections/RESULTS.md)中坐标、力与热力学量一致。周期水盒未见加速。

**跨域检验**　[DES、SPLINTER 和 NCIAtlas 的静电与总能](rank_transfer/RESULTS.md)分开列出主组和共同覆盖组。含 Br 或 I 的 407 对上，60A P2 相对 30A P2 的总能误差变大。[原生三体复算](rank_three/RESULTS.md)支持保留互诱导，未显示四极在三体项上稳定胜过单极。

**近场静电**　[同一组权重的静电分项复核](shell_contact/RESULTS.md)中，同时校正电荷与偶极和四极的穿透后，四极静电在中型分子开发集上的 MAE 降低 0.0830 kcal/mol，近场仍弱于单极。此项只用于诊断。

**此前验证**　[同一批分子的十二种物理配置](cluster_transfer/RESULTS.md)给出近、中、远程的误差差异。[Br/I 与 P 的专项修正](directional_fit/RESULTS.md)只配套 27A P2 使用，可按[原生开关说明](directional_release/README.md)复跑。

[本轮 27A、30A、31B 对照](benchmarks_zh/TRANSFER.md) 汇总 512 对独立分子的能量、片段合力、静电和对 ByteFF 的差距。另见 [24A 跨构象验证](multiframe/RESULTS.md)、[水盒对照](water_control/RESULTS.md) 和[高阶多极的适用范围](rank_cluster/RESULTS.md)。

**使用入口**　已有体系只换电荷，先看 [R1 离线导表](production/DEPLOY.md)。查看静态、互诱导和周期小分子算例，先看 [LAMMPS 和 MolPy 运行指南](ENGINE.md)。[ByteFF 同样本比较](benchmarks_zh/RESULTS.md) 汇总静电、总能、转移、三体能和运行速度。正式训练和架构冻结见 [R1 结果](production/RESULTS.md)。

第一阶段的模型为单张 A100 上训练的 [Medium](medium/README.md)。给已有体系生成静态电荷，可从[按原子 ID 写入数据文件](conditioned/README.md)开始。只有拓扑时用纯图路径。已有可信的参考构象时可以显式启用 B8-M-G，但跨构象收益尚未确立。网络只在离线导表时运行。

[实验 18](medium/RESULTS.md) 覆盖单卡资源、独立 QM 精度和原生 MD 导出。[实验 19–21](conditioned/RESULTS.md) 进一步检查参考构象、静态表的可迁移性、实际加载的权重和 97.5 万原子单点。

先看[技术验收与已知限制](RESULTS.md)和[统一导出指南](EXPORT.md)。下面保留实验 08 的第一轮复现说明，文中“首选”仅指该轮的两个模型。后续实验 09 至 17 使用了更大的训练集和新的验证体系。

## 第一轮静电训练

这里存放可重现的实验和离线导出工具。模型从显氢共价图预测静电参数，同一拓扑在一个体系内只推理一次。模型在准备阶段退出。LAMMPS 只读取原生参数和输入脚本。

本目录是研究实验。完整实验包中 `results.html` 可离线查看，`general-ff-08-training.md` 给出数据隔离方式、验收口径与结论。`runs/b5x` 是 340,723 个分子的基线模型。`runs/b6` 冻结该模型，增加离子修正层。在 64 个新离子的独立 QM 检验中，B6 静电势误差下降，偶极未通过。示例首选 B5x。替换路径中的 `b5x` 为 `b6` 可复核实验对照。两版都只覆盖永久静电。所用 12 个元素为 H、B、C、N、O、F、Si、P、S、Cl、Br、I，训练集中覆盖某元素不能保证任一化学环境都可靠。

## 运行一个已经导出的体系

在交付包中进入 `examples/b5x/mixture/package`、`examples/b5x/mixture/direct` 或 `examples/b5x/scale/package`，从该目录执行以下命令。此步骤只需要支持输入脚本中各原生势函数的 LAMMPS。验收使用 22 Jul 2025 Update 4。运行会在当前目录生成日志和轨迹。

```bash
lmp -in system.in
```

混合体系含两份乙醇、二甲醚、铵离子和乙酸根。GAFF2 的成键、LJ、混合规则、排除和 1–4 沿用 AmberTools 生成的原始测试体系。新电荷与其余项的物理相容性尚未得到验证。非周期示例用于读回和五步 NVE 冒烟测试。另有 200 fs 的周期盒短轨迹供核对时间步收敛。周期长程的独立静态例在 `examples/b5x/periodic/project_body`，执行 `lmp -var accuracy 1e-10 -in system.in`。

## 重新生成点电荷

从仓库根目录设置以下路径。使用交付包时把 `SRC` 设为包内的 `src`，`CHECKS` 设为包内的 `interface/tests/general_ff`，`RUN` 设为包根目录。其余环境指向本机完整源码和依赖。当前源码推理依赖 Python 3.12、PyTorch、NumPy 和[配套的 MolPy](MOLPY.md)。投影另外需要本仓库的 MolPot、Molix 和 TensorDict。训练和量化环境也要能加载配套的 MolPy 及其配置依赖。原生 MD 进程无需安装这些 Python 依赖。

```bash
export SRC="$PWD/benchmarks/general_ff"
export CHECKS="$PWD/interface/tests/general_ff"
export RT="${RT:-$PWD/../corpora/runtime}"
export RUN="$RT/general-ff-08-20261212T0949Z"
export PY="$PWD/.venv/bin/python"
export PYTHONPATH="$RT/general-ff-delivery/molpy-runtime:$SRC:$SRC/scaling:$CHECKS:$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

### 完整示例目录

以下命令将对样例中每个不同的分子图各推理一次，按参考分子的几何投影。结果包括原生入口、参数、逐原子映射和电荷变化。目标目录必须尚不存在。对照实验可选 `runs/b6/model.pt`。

```bash
EXAMPLE="$RUN/examples/b5x/mixture"
MODEL="$RUN/runs/b5x/model.pt"
"$PY" "$SRC/parameterize.py" "$EXAMPLE/original" "$EXAMPLE/templates.json" \
    "$MODEL" "$PWD/exported-system"
(cd "$PWD/exported-system" && "$RT/lammps-env/bin/lmp" -in system.in)
```

`parameterize.py` 支持本实验的 MolPy 输入格式。原目录包含 `system.in`、`system.in.init`、`system.in.settings`、`system.data`，前面三个保持原样。脚本只读写文件。仅运行你信任、能够理解且已核对的引擎输入。生产体系还需核对力场项相容性、单位、原子映射和参考几何。

每个 `templates` 条目只指定一次名称、显氢映射 SMILES 和参考实例的 `reference_ids`。各分子必须有独立的正整数 molecule ID，复制时按原子 ID 升序保留拓扑顺序。程序核对类型序列、共价连通关系和净电荷，要求每种有序拓扑只匹配一种模板。模板声明者须确保每个匹配项具有相同的化学和立体状态。类型和连通性相同的不同异构体、不同质子化状态或原子顺序不一致时，用显式 `components` 文件。不能靠类型和几何自动推断键级或立体化学。

### 只覆盖数据文件

`overlay.py` 接收原有 `atom_style full` 数据文件、明确映射的 JSON、权重文件和新的目标目录。输出的 `system.data` 仅改动原文件每条原子记录的电荷字段。保留原输入脚本、系数及边界设置。配套的 `charges.tsv` 可检查前后数值，`mapping.json` 记录一一对应的原子 ID、模板、参考坐标、等价组和降阶残差。保留权重同目录下的 `complete.json`，载入时校验其与权重文件是否一致。

```bash
EXAMPLE="$RUN/examples/b5x/mixture"
"$PY" "$SRC/overlay.py" "$EXAMPLE/original/system.data" "$EXAMPLE/project_body.json" \
    "$RUN/runs/b5x/model.pt" "$PWD/exported"
```

- 请求中的 `atom_types` 将数据文件的类型编号映射到原子序数。`components` 每项声明唯一名称、从 1 开始逐原子映射的 SMILES 和引擎 ID 列表。第 k 个 ID 对应映射号 k，氢原子也必须显式给出。所有原子恰好出现一次。出错时不会签发半份参数表。
- `direct` 只走电荷分支。`project_body` 使用内部电荷、壳层、局部永久偶极和四极，在参考构象上拟合守恒的等价点电荷。按规范化分子图去重，投影参考取同拓扑实例名按字典序排在最前者。指定模板时优先取声明的参考实例。不同参考构象需分别参数化。`project` 保留原始评估固定的球面格点，旋转后重新拟合会有离散偏差。实际跨方向复算优先用 `project_body`。两种方法导出的电荷在 MD 中均固定。传入完整、未被周期盒切断的分子坐标。键长检查只用于发现明显的单位或折叠错误。
- 当前仅支持静态电荷覆盖。输入为 real 单位且初始分子电荷和与声明相符，容差为 1e−4 e。缺失键、虚拟位点、金属配位、自由基和未验证的高级开关均超出此接口范围。核对元素、键级、电荷态和坐标原点。仅凭原子类型无法恢复全部化学信息。
- `export_lammps.py` 用于非周期 `atom_style charge` 库仑分项的静态核对。只运行 `in.static` 的 `run 0`，没有键或短程排斥。切勿把这个例子直接用于积分。
- `specialize.py` 生成可单独加载的静电单极子网，删去未使用的元素列和壳层、多极读出。元素集必须覆盖体系包含的每个原子。子网只支持 `direct`。保留稠密主干与全部化学特征。

```bash
"$PY" "$SRC/specialize.py" "$RUN/runs/b5x/model.pt" "$PWD/hcno" 1 6 7 8
"$PY" "$SRC/overlay.py" "$EXAMPLE/original/system.data" "$EXAMPLE/direct.json" \
    "$PWD/hcno/model.pt" "$PWD/exported-direct"
```

### 自动裁剪与相互作用选择

以完整的体系清单推导元素集合。目录名 hcno-auto 只描述本例，用于裁剪的元素来自清单和显氢分子图。

```bash
EXAMPLE="$RUN/examples/b5x/mixture"
"$PY" "$SRC/specialize.py" "$RUN/runs/b5x/model.pt" "$PWD/hcno-auto" --request "$EXAMPLE/direct-catalogue.json"
"$PY" "$SRC/parameterize.py" "$EXAMPLE/original" "$EXAMPLE/direct-catalogue.json" "$PWD/hcno-auto/model.pt" "$PWD/trimmed-system"
```

清单中的以下字段声明网络替换的相互作用和原生 MD 最终读取的阶数。其余字段见示例目录。两组开关一起提供，未知组合会报错。

```json
{
  "mode": "direct",
  "interactions": ["electrostatics"],
  "electrostatics": {
    "permanent_rank": 0,
    "penetration": false,
    "polarization": false
  }
}
```

direct 在参数化时也关闭高阶头。使用 project_body 时提供完整权重，离线投影后同样只交付点电荷。此处兼容的原生输入为受检的 lj/cut/coul/cut 或整体中性的周期 lj/cut/coul/long 加 Ewald。新参数与继承项的物理搭配需要单独评估。

### 运行已导出的周期输入与重放

以下命令使用解压后的完整实验包，后两条分别复核全部输入与重新构建六条 200 fs 轨迹。单独解压原生输入包时，将重放命令的第一个路径参数改为解压根目录。可直接使用系统的 LAMMPS 可执行程序。如需动态库，可给检查脚本加 `--library-path`。

```bash
LMP="$RT/lammps-env/bin/lmp"
(cd "$RUN/examples/nve/coarse/b5x" && "$LMP" -in system.in)
"$PY" -I -S "$CHECKS/verify_decks.py" "$RUN/examples" "$LMP" "$PWD/replay.json"
"$PY" "$CHECKS/periodic_md.py" "$RUN/examples" "$RUN/runs" "$PWD/repeated-nve" "$LMP"
```

## 用交付包复核独立 QM 和构象复用结果

完整实验包带有固定的 QM 探针与参考值，无需下载训练集或重新求解电子结构。在新解压的副本中运行，报告会覆盖其副本中的同名文件。下列操作不需要 GPU。核验文件哈希应在改写前进行。

```bash
(cd "$RUN" && sha256sum --check --quiet SHA256SUMS)
"$PY" "$SRC/qm_report.py" "$RUN"
"$PY" "$SRC/orientation.py" "$RUN"
"$PY" "$SRC/ion_report.py" "$RUN"
"$PY" "$SRC/transfer_report.py" "$RUN"
"$PY" "$SRC/dashboard.py" "$RUN" "$PWD/review.html"
```

## 从原始数据重建

运行当前源码时，先使用上面的环境设置。以下命令用 MolPy 重建并校验训练集，随后清理临时目录。若要继续训练，把 `--verify-only` 换成一个尚未创建的输出目录路径，程序会保留该目录。只核对交付结果时可直接[复核回执](MOLPY.md#只用交付文件和回执复核)。

```bash
"$PY" -B "$SRC/scaling/rebuild.py" --verify-only --runtime "$RT" --workers 16
```

### 第 08 轮归档操作

以下命令对应第 08 轮原始实验包内的脚本、面板和训练环境。复核这次历史运行时将 `SRC` 指向该包的 `src`。当时的划分和权重摘要只用于历史复核。请将归档输出与上方生成的训练目录分开。

已完成的运行目录为只读参考。用新的输出目录 `OUT` 重建。训练数据、旧对照和运行环境位于共享存储，未随小型交付包分发。缓存固定了来源、代码、标签版本和分块 SHA256。新环境的重建结果若变动，需要先核对来源、单位、分割、数值和版本，再登记新缓存并重新校准。单纯复制旧的验收标记无效。

```bash
OUT=$(mktemp -d "$RT/general-ff-repro-XXXXXXXX")
INDEX="$RT/census/mbis-0/index.csv"
H5="$RT/census/mbis-0/mbis_0.h5"
"$PY" "$SRC/prepare.py" "$RT" "$OUT/cache" --workers 16
"$PY" "$SRC/check_split.py" "$OUT" "$INDEX"
"$PY" "$SRC/panel.py" "$RT" "$OUT"
"$PY" "$SRC/check_split.py" "$OUT" "$INDEX"
env -u PYTHONPATH "$RT/qm-venv/bin/python" "$SRC/qm_reference.py" "$OUT/qm"
"$PY" "$SRC/density_cache.py" "$OUT/cache" "$OUT/density"
"$PY" "$SRC/shard_census.py" "$OUT" "$INDEX"
"$PY" "$SRC/extend_density.py" "$OUT" "$INDEX" "$H5" "$OUT/extra"
"$PY" "$SRC/report.py" "$OUT" --archived
"$PY" "$SRC/ion_panel.py" "$OUT" "$RT/census/MBIS.csv"
env -u PYTHONPATH "$RT/qm-venv/bin/python" "$SRC/ion_reference.py" "$OUT/ion_qm"
```

在同型号 A100 上依次进行校准、独立进程恢复和训练。每一步要求前一步通过。记录在 `calibration` 和 `runs`。恢复命令使用同一个完整的训练配置，把 `train` 替换为 `resume`，只指定中断的实验。B5x 采用与 B5 相同的网络结构，权重中的架构标识仍为 b5，实验目录与配置指纹区分数据规模。

```bash
GPU="$RT/general-ff-08-20261212T0949Z/gpu-env/bin/python"
for action in calibrate recover train
do
    env -u PYTHONPATH "$GPU" "$SRC/train.py" "$OUT" "$action" e1 e2 || exit 1
done
for program in train_permanent train_expanded
do
    for action in calibrate recover train
    do
        env -u PYTHONPATH "$GPU" "$SRC/$program.py" "$OUT" "$action" || exit 1
    done
done
```

B6 和新增骨架复核锁定了本次实际父权重。浮点运算或序列化差异可能使重新训练的权重哈希不同。要复核本次 B6，请在新的运行目录中使用已核验的 B5x 权重和两组固定面板，依次运行下列命令。若使用新训练的父模型，应另立一组实验并重新登记父模型及面板。

```bash
for action in calibrate recover train
do
    env -u PYTHONPATH "$GPU" "$SRC/train_ion.py" "$OUT" "$action" || exit 1
done
```

事后配对诊断额外需要 [THEMol 第二个 MBIS 分片](https://huggingface.co/datasets/ByteDance-Seed/THEMol/blob/e029fa677b2638b29efa5930a1173d4e41abcab8/MBIS/mbis_1.h5) 和原始分片索引。把 `H51` 设为 `mbis_1.h5` 路径，把 `INDEX1` 设为 `$RT/census/official-indexes/MBIS/mbis_1.h5.csv`。它们只被 `transfer_panel.py conformers` 读取。两组独立评估和网络训练不需要第二分片的电子结构标签。交付包已含配对诊断使用的 64 个构象与参考值。

以下报告分别使用旧的单极加偶极诊断目标、完整 MBIS 目标、独立面上的投影，以及最后的独立 QM 密度。各口径之间的绝对数值不宜直接相减。单位约定为 Å、e、e·Å、e·Å²、kcal/(mol·e)、D。电势误差先在单分子表面求 RMSE，再对分子等权平均。偶极误差为差向量的范数，带电分子使用几何中心。置信区间以完整骨架为重采样单位。

```bash
"$PY" "$SRC/report.py" "$OUT"
"$PY" "$SRC/density_report.py" "$OUT" b5 b5x
"$PY" "$SRC/projection_report.py" "$OUT" b5 b5x
"$PY" "$SRC/qm_report.py" "$OUT"
"$PY" "$SRC/force_check.py" "$OUT" --arm b5x
"$PY" "$SRC/force_check.py" "$OUT" --arm b6
"$PY" "$SRC/orientation.py" "$OUT"
"$PY" "$SRC/unseen.py" "$OUT" "$INDEX" "$H5"
"$PY" "$SRC/ion_held.py" "$OUT" "$INDEX" "$H5"
"$PY" "$SRC/ion_report.py" "$OUT"
"$PY" "$SRC/transfer_panel.py" "$OUT" match "$H5"
"$PY" "$SRC/transfer_panel.py" "$OUT" conformers "$INDEX1" "$H51"
env -u PYTHONPATH "$RT/qm-venv/bin/python" "$SRC/qm_reference.py" "$OUT/transfer_qm"
"$PY" "$SRC/transfer_report.py" "$OUT"
"$PY" "$SRC/dashboard.py" "$OUT" "$OUT/results.html"
"$PY" -m pytest -q "$CHECKS/test_general_ff.py"
```

以下命令使用完整源码树、MolPy 相邻仓库和本机的 AmberTools。生成的混合物保留原 AM1-BCC 数值和逐组分修正记录。程序另行保留每种原生文件路径的读回误差，检查几何梯度和非目标项的恒等性。

```bash
LMP="$RT/lammps-env/bin/lmp"
MODEL="$OUT/runs/b6/model.pt"
"$PY" "$CHECKS/native_check.py" "$MODEL" "$OUT/native" "$LMP"
"$PY" "$CHECKS/inherit_check.py" ../molpy "$MODEL" "$OUT/opls" "$LMP"
"$PY" "$CHECKS/mixture.py" "$OUT/amber" "$MODEL" "$OUT/mixture" "$LMP" --build "$RT/amber/bin"
"$PY" "$CHECKS/periodic_check.py" "$OUT/mixture" "$OUT/periodic" "$LMP"
"$PY" "$SRC/subset_bench.py" "$OUT" b6 "$OUT/mixture" "$OUT/specialized"
"$PY" "$CHECKS/scale_check.py" "$OUT/mixture" "$MODEL" "$OUT/scale" "$LMP"
"$PY" "$SRC/time_export.py" "$OUT/scale" "$MODEL" "$OUT/scale/timing.json"
```

## Lavas 占用核验

本实验的 Lavas Job 清单采用 JSON 格式，文件扩展名为 `.yaml`。成功和失败后的 `TtlAfterSucceeded` 与 `TtlAfterFailed` 都填整数 `1`，按分钟保留。Shell 的 `timeout` 单位为秒，控制运行时长。两者单独配置。仓库内的 `lavas_job.py` 仅校验清单和读取作业状态。检查清单本身无需安装 SDK，检查线上作业需使用安装了 Lavas 的环境。

```bash
python "$SRC/lavas_job.py" "$MANIFEST"
python "$SRC/lavas_job.py" "$MANIFEST" --inspect "$JOB_ID"
```

提交前须同时完成相应实验的科学验收。读回时检查服务端两个 TTL、退出状态、Pod 状态与用户配额。`SUCCEEDED` 和 `End Time` 只能说明计算已退出。等待 `Finish Time` 以及 Pod 删除，再核对晚于释放时间的配额快照。检查脚本在释放尚未确认时以 2 退出，计算成败另见 `success`。配额包含同账号的其他任务。

2026-12-12 当天的早期任务误设了 86,400。原始记录另存，交付的可提交模板已统一改为 1，模型与计算结果不变。已完成作业手动释放后，控制台会显示 `CANCELLED`。原始成功状态、结束时间、回收时间和资源计数见 `general-ff-gpu-reclamation.json`。
