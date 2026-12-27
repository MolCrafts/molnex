# MolPy 前处理与复核

2026 年 12 月 17 日，第二版。经典力场参数优化器和静电训练共用 MolPy。本地前处理和导表可在没有 RDKit 的 Python 环境运行。外部 ByteFF 对照保留其原始环境，早期文件中的软件名、版本和散列用于识别原始记录。

MolPy 负责分子图、映射和补氢、共振与环、骨架与等价类、构象和局部轴、距离和拓扑排除、探针、密度壳与静电特征，以及分子和引擎文件的读写。MolNex 定义抽样协议、标签约定、训练和导表策略。h5py 读取原始数组，PySCF 计算电子结构，PyTorch 训练并评估能量模型。独立数值验算和 LAMMPS 用来检验输出。导出的经典势每步调用网络零次。

## 使用已交付的参数

从 MolNex 仓库根目录运行。日常复核直接读[经典势](bonded_profiles/README.md)、[静电表](effective_point/README.md)及同批次的原生扩展。只需检查已交付的版本时，设置环境后运行[回执复核](#只用交付文件和回执复核)，无需重建训练数据。

```bash
export MOLNEX="$PWD"
export RT="$(realpath "$MOLNEX/../corpora/runtime")"
export SRC="$MOLNEX/benchmarks/general_ff"
export KIT="$RT/general-ff-delivery"
export PY="$MOLNEX/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 RUFF_NO_CACHE=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$KIT/molpy-runtime:$SRC:$SRC/scaling"

molnex_check_in_tempdir() {
    "$PY" -B -c '
import os, subprocess, tempfile
with tempfile.TemporaryDirectory(prefix="molnex-check-") as work:
    subprocess.run(["bash", "-eu"], env=dict(os.environ, TMPDIR=work), check=True)
'
}
```

下列命令直接验证交付目录。迁移时可事先将 `DEST` 设为新的目标目录，通过 `rsync -rlt "$KIT/" "${DEST:?请设置目标目录}/"` 同步后，让 `KIT` 指向目标目录再验证。

```bash
(
    set -eu
    for part in general-ff-classical general-ff-compact-v2 molpy-runtime
    do
        (cd "$KIT/$part" && sha256sum --check --quiet SHA256SUMS)
    done
    (cd "$KIT/general-ff-classical" && "$PY" -ISB classical_ff.py verify)
    (cd "$KIT/general-ff-compact-v2" && "$PY" -ISB compact_ff.py verify)
)
```

在新机器上，`PY` 指向装有交付目录 `requirements.txt` 所列依赖的 Python 3.12。配套的 MolPy 0.20.1 为 Linux x86-64 的 CPython 3.12 abi3 构建。请校验文件，比对版本号不足以识别新增接口。这里使用 NumPy 2.5.5、h5py 3.16.0 和 PyTorch 2.14.0 CPU。

```bash
export PYTHONPATH="$KIT/molpy-runtime:$SRC:$SRC/scaling"
"$PY" -B -c 'import molpy as mp; print(mp.__version__, mp._core.__file__)'
molnex_check_in_tempdir <<'CHECK'
(cd "$KIT/general-ff-classical" && "$PY" -B classical_ff.py build \
    --smiles CCO --profile internal --example --out "$TMPDIR/ethanol")
(cd "$TMPDIR/ethanol/native" && "${LMP:-lmp}" -in system.in)
CHECK
```

最后一步使用含 MOLECULE 的标准 LAMMPS。在本工作区，可先设置 `export LMP="$RT/lammps-env/bin/lmp"`。此示例是非周期单点。两套表都是研究用产物，保留已有的冻结权重和支持范围。静电表和完整势的电荷约定见各自的 README。

## 从八个原始分片重建训练集

在上面的环境中使用 [scaling/rebuild.py](scaling/rebuild.py)。输入目录只读，每个阶段在独立进程中运行。工作盘要能容纳约 32 GiB 的训练数据，另建常驻数组还需约 28 GiB，另留临时空间。按用途选一条路径即可。

**只复核全量重建**　用 `TMPDIR` 指定工作盘。命令在新建的临时目录中重算并校验训练清单，正常结束、校验失败或收到 Ctrl+C 时会清理本次生成的数据。强制终止进程或机器掉电可能留下目录。

```bash
"$PY" -B "$SRC/scaling/rebuild.py" --verify-only --runtime "$RT" --workers 16
```

**继续训练或做断点恢复**　先将 `OUT` 设为新的训练目录路径。显式指定的目录始终保留，不能同时传 `--verify-only`。

```bash
: "${OUT:?请设置新的训练目录路径}"
"$PY" -B "$SRC/scaling/rebuild.py" "$OUT" --runtime "$RT" --workers 16
(cd "$OUT" && sha256sum --check training.sha256)
```

- `general-ff-18-20261212T1700Z/source` 提供八个 MBIS HDF5、分片登记和原始索引。`census/official-indexes/MBIS` 提供官方 CSV。可用 `--source` 和 `--indices` 指定本地镜像。输出中的 `source` 是软链接，后续回读时需保留原始输入。
- `general-ff-08-20261212T0949Z` 提供已签发的前缀划分、缓存清单和两个 QM 面板。第 18 轮的 `external` 提供原始独立面板定义和探针。重建复用这些登记文件，重新读入分子、计算特征、检查电荷和签发训练清单。历史训练权重和全部量化结果不随之复制。
- `general-ff-157-20261216T1840Z/resources/molpy-20261217-r2/scaffold-index.bin` 将已登记的旧编号映射到 MolPy 骨架及其所有历史用途。可以用 `MOLNEX_SCAFFOLD_INDEX` 指定相同文件的其他位置。SPICE 使用同目录下的 `spice-index.bin` 和 `general-ff-132-20261216T0010Z` 的历史登记，分别可用 `MOLNEX_SPICE_INDEX` 和 `MOLNEX_SPICE_HISTORY` 指定。索引内容均受 SHA-256 约束。

| 核对对象 | SHA-256 |
| --- | --- |
| `molpy/_core.abi3.so` | `2a69b87256bd529c036e0c17ded4a6d2a960ba0ad9427aa0ec81415ea1703750` |
| `scaffold-index.bin` | `b64ef33a6a33a2689ccfc7f2dffd03965f72f9166d62a93ee19e0c2d1fc3aea1` |
| `spice-index.bin` | `9bb447fd8bf8d078c729ebc335d903c3179fecd2ca48bc3170f4c63ab19b652c` |
| `split-all.json` | `2cc38aa5cc1800f7b55f2101eb7c7b36c706369a12106cb12cd231a6cfb100f9` |
| `training.json` | `67ba7b250538de5b2260c8a8ead5e1f215e6ed0923302730c7933e0279398972` |

## 从登记来源重建两份索引

训练时可直接读上述两份索引。独立重建时，`--previous` 指向上一版 MBIS 索引，仅用于继承隔离记录。下列命令在临时目录中重建、逐字节比对，退出时清理副本。需保留 `$RT` 下原始数据、分片清单和各轮登记文件。

```bash
molnex_check_in_tempdir <<'CHECK'
STUDY="$RT/general-ff-157-20261216T1840Z"
LOOKUP="$STUDY/resources/molpy-20261217-r2"
IDX="$RT/census/official-indexes/MBIS"
HIST="$RT/general-ff-18-20261212T1700Z"
R125="$RT/general-ff-125-20261215T2305Z"
R132="$RT/general-ff-132-20261216T0010Z"
R135="$RT/general-ff-135-20261216T0034Z"
AUDIT="$TMPDIR/audit"
mkdir -p "$AUDIT/records" "$AUDIT/resources"
for i in 0 1 2 3 4 5 6 7
do
    "$PY" -B -m scaffold_audit "$HIST" "$IDX" "$AUDIT/mbis" "$i"
done
"$PY" -B -m scaffold_index "$IDX" "$AUDIT/mbis" "$R125" "$R132" "$R135" \
    "$RT/general-ff-140-20261216T1353Z" "$RT/general-ff-143-20261216T1500Z" \
    "$RT/general-ff-152-20261216T1723Z" "$RT/general-ff-156-20261216T1827Z" \
    "$AUDIT" --previous "$STUDY/resources/scaffold-index.bin"
cmp "$AUDIT/resources/scaffold-index.bin" "$LOOKUP/scaffold-index.bin"
MOLNEX_SCAFFOLD_INDEX="$AUDIT/resources/scaffold-index.bin" \
    "$PY" -B -m scaffold_spice "$RT/spice2/SPICE-2.0.1.hdf5" "$R125" "$R132" "$R135" "$AUDIT"
cmp "$AUDIT/resources/spice-index.bin" "$LOOKUP/spice-index.bin"
CHECK
```

## 划分与准入

历史分组保留原始标识。抽取新样本时，先用 MolPy 骨架合并所有来源，再判断用途、排除关系及重复项。不同来源若在同一骨架上存在用途冲突，整组隔离。旧随机划分仅能用原编号复核。`prepare.py --replay` 的输出仅供历史复核，训练入口会拒绝它。

| 用途 | 骨架数 | 分子数 |
| --- | ---: | ---: |
| 训练候选 | 472,153 | 2,168,896 |
| 全局留出 | 116,263 | 564,351 |
| 混合用途隔离 | 3,915 | 348,446 |
| 预留 | 108 | 458 |
| 总计 | 592,439 | 3,082,151 |

新旧索引的 616,490 条登记映射中，81 条的骨架编号改变。9 个原混合用途骨架拆分后，25 个新骨架若只看当前成员会被误判为单一用途。沿用旧登记后，其中 82 个原训练来源分子和 123 个原留出来源分子均继续隔离。全部登记用途和训练顺序保持不变。SPICE 的 27,553 个有效分子对应 21,869 个 MolPy 骨架，12 个键值更新，用途不变。原始中性磷价态异常的 `135090282` 仍未通过图检查。

训练与留出骨架交集为零。首批 70,000 个分子中有 49,463 个训练样本、12,707 个监测样本和 7,830 个隔离样本。加入第零分片中另外 253,682 个训练样本后，B5x 共有 303,145 个训练样本。历史独立 QM 面板的 192 个分子都可用于复核，按新用途判定其中 181 个可用于独立评估。

第 4 分片中 `923eff5f047452b194e5ea47f140c101` 的形式电荷为零，原始 MBIS 电荷和为 −0.83726 e，超出 0.05 e 阈值，已单独隔离。B5-all 通过电荷检查的 2,168,895 个训练分子共有 68,079,069 个原子、70,769,225 条键。

## 图和构象修复的影响

- MolPy 对桥连环按消去共享边后的闭环检查芳香性。八片共比较 98,478,398 条键，420 个分子的键特征和 418 个分子的原子特征变化，原子映射和等价编号不变。402 个分子恢复到输入的芳香标注，18 个识别出额外的芳香环。另有 13 个 SPICE 分子和 8 个扫描分子发生变化。每个变动分子做 12 次重排和读写，5,292 次检查均通过。
- 第 125 轮冻结 R1 的 1,794 个图共有 67,714 个原子。等价编号和局部轴均与历史表一致。图 250 的特征差异可用图自同构解释。图 611（`135077168`）新增 14 条芳香键，图 1427（`135095246`）恢复 10 条芳香键。两者的最大原子电荷变化分别为 0.02340 和 0.10064 e，共涉及 68 个原子。其余 1,792 个图的 518 维状态最大绝对差为 1.87 × 10⁻¹⁴ 以内。[力和能量复核](bonded_profiles/CONFIRMATION.md)保留原评分和新结果。
- 构象生成新增碰撞检查。三配位硫等中心的立体约束计入孤对电子位置，双键端的立体判断也检查取代基是否可区分。两例 N=P 假阳性消失。硫中心修复改变了一个替代构象和一个离子构象。用原子映射和邻居有向体积独立核实，旧坐标与声明的手性相反，新坐标恢复正确方向。

## 复核训练入口

下列各步在新建的训练目录上依次运行。`medium/cache.py` 写入常驻数组并执行生产训练用的几何筛选。B5x 和 B5-all 的 CPU 校准各用自身的训练清单。

```bash
"$PY" -B "$SRC/medium/cache.py" "$OUT"
"$PY" -B "$SRC/train_expanded.py" "$OUT" calibrate --device cpu
"$PY" -B "$SRC/train_expanded.py" "$OUT" recover --device cpu
"$PY" -B "$SRC/scaling/train_scale.py" "$OUT" calibrate --device cpu
"$PY" -B "$SRC/scaling/train_scale.py" "$OUT" recover --device cpu
"$PY" -B "$SRC/scaling/review_calibration.py" "$OUT"
```

常驻数组的 24 个字段和 17 个批次已回读。按 0.4–4.0 Å 检查共价键，291 个训练分子有 340 条超长键。筛选后生产训练索引有 2,168,604 个分子，监测集仍为 12,707 个。异常键从原始 HDF5 再读的最大差为 7.11 × 10⁻¹⁵ Å。

如果要另按经典导表限制做[事后检查](connectivity_audit/RESULTS.md)，在生成常驻数组后运行下列命令。输出文件须是新路径。检查会重新读取八片原始 HDF5，保留可疑分子的编号和原因，不改写已登记的训练索引。

```bash
"$PY" -B -m connectivity_audit.training "$OUT" "$OUT/../export-screen.json" --workers 8
```

两组 CPU 校准均在 64 个训练样本上运行 2,048 步，损失从 15.6238 降至 0.7845。两组均在第 160 步保存并恢复，恢复数值差为零，随后运行至第 320 步。两份 `signoff.json` 的结论均为 `GO`，仅覆盖数据链路和优化器。机器没有可用 GPU，本轮未进行完整 GPU 重训。历史 A100 结果和正式权重沿用原实验记录。

交付时从空目录重建得到 2,427 个文件，共 32,696,982,265 字节。其中 2,317 个数据块占 32,305,799,073 字节。全部文件都与按阶段生成的同版结果逐字节相同。两份数据各自执行了一次 `audit_dataset`，检查结果一致。恢复校验依赖的 54 份原始 PBE0 参考数组均已按摘要核对，共 705,228 字节。

清理后用 `--verify-only` 在内存文件系统中重跑全部 16 个阶段。另按交付清单逐个核对 2,317 个数据块和 110 个其余文件，全部摘要一致。程序退出后，工作目录及其中的训练数据已自动清除。

## 复核结果与边界

- 与上一版比较，训练及历史复核共 2,454 个数据块、34,005,350,956 字节。2,271 个块逐字节相同。其余 183 个块中，张量变化仅涉及原子与键的图特征，前缀块同时更新对应的输入摘要和训练分组编号。逐一对照变动分子的两版分子图，训练集涉及 176 个分子，监测集 3 个。坐标、物理标签、等价编号、局部轴和掩码保持一致。
- [量化面板](scaling/scale_panel.py)的 192 个分子及 48 个替代构象对应 960 组网格、388,655 个探针。原面板的 `45767776294857a2b21118b557bc3b08_base` 存在 B···S 短接触（1.961 Å），保留并标记。另有 4 个含硼候选缺少 MMFF 参数，另用 UFF 验证可收敛，未混入 MMFF 组。
- 另外三组面板各有 54、64、64 个分子，共 764 组网格、325,061 个探针。两次生成的四组面板逐字节一致。中性、正、负电荷共 5 个 PBE0 样本复算中，能量和偶极保持一致，探针电势最大绝对差小于 4.72 × 10⁻¹²。第 128 轮 306 个参考构型、153 对输入的四套统计复核通过。
- MBIS 与 SPICE 的骨架索引从登记来源重建后，均与交付索引逐字节一致。SPICE 和扭转扫描共检查 22,896 个图的 861,118 帧，逐帧筛选结果保持一致。另核对 22,767 个图中 827,126 个原子的 28 种 LJ 类型，结果一致。
- NCI Atlas 的 19,565 个原始构型中，15,407 个符合原协议，去除 D1200 和 D442×10 之间的 255 个重复项后，15,152 个构型与独立计算逐一吻合。DES370K 的 3,691 个体系共 370,959 帧、5,485,042 个原子，几何读入结果一致。
- 多帧训练抽样复核使用第 22 轮登记的训练顺序和排除项。用原始目录重建四个索引字段后逐一核对摘要。抽取的 4,224 个候选对应 4,224 个不同的 MolPy 训练骨架。第 24 轮完整历史目录在此机器上缺失，未重新签发其历史结果。独立量化进程可用 `MOLPY_RUNTIME` 及 `MOLPY_SITE` 分别指定交付运行时和包含 molcfg、mollog 的依赖目录。
- 经典势由标准 LAMMPS 复核 270 个单点和 45 条各 512 步的短轨迹。最大能量差低于 1.18 × 10⁻¹³ kcal/mol，最大力差低于 2.99 × 10⁻¹³ kcal/(mol·Å)。小型静电表另有 20 套输入、4,892 帧。引擎一致性不代表对量化数据的预测精度。
- 第 156 轮复评中受图变化影响的 8 个分子共 348 帧，均通过立体检查。各取首帧，用两套读出分别从映射 SMILES 和 SDF 导表，另跑了 32 个单点。与对应的离线参考相比，最大能量差低于 7.96 × 10⁻¹³ kcal/mol，最大力差低于 3.81 × 10⁻¹³ kcal/(mol·Å)。逆序提交带映射的坐标，生成的 LAMMPS 文件相同。
- SDF 写入会使坐标舍入，另以读回的 SDF 坐标为准补做 16 个对照单点。两条输入路径按原子映射对齐后，图特征相同，键的遍历顺序有差异。单精度读出只有 improper 系数出现数值差异，最大为 2.39 × 10⁻⁷ 以内。相同坐标下，能量分项和力的最大差分别为 6.38 × 10⁻⁷ kcal/mol 和 9.86 × 10⁻⁷ kcal/(mol·Å) 以内。只将读出改为双精度复算，两者均降至 4 × 10⁻¹³ 以内。交付参数沿用原精度。

MolPy 的 4,811 项 Rust 单元测试和 `molci verify --full` 的 19 项检查通过。独立安装的 wheel 在带 OpenMM 的测试环境中通过 2,797 项，3 项因运行时间短而跳过。将负荷加大后单独复测释放 GIL 的 6 项检查，全部通过。OpenMM 仅用于 MolPy 兼容性测试。第二版交付时 MolNex 的 `general_ff` 测试通过 1,106 项。交付后补充临时目录、引擎复算和化学工具导入检查，共 1,114 项通过。历史清单中的源码摘要对应交付时的版本。

交付根目录下每个子目录都有 `SHA256SUMS`。两种导表目录的 `validation.json` 记录引擎和验收条件。复核结果在 `$RT/general-ff-157-20261216T1840Z` 下的 `records/molpy-20261217-r2` 和 `evidence/molpy-20261217-r2`。CPU 校准只保留结果、恢复误差和检查点摘要。实际推理用的权重随交付目录提供。

## 验收后保留的文件

| 位置 | 大小 | 用途 |
| --- | ---: | --- |
| `general-ff-delivery` | 48.2 MB | 运行两套导表程序、冻结参数和配套 MolPy |
| 第 157 轮 `resources/molpy-20261217-r2` | 40.8 MB | 记录 MBIS 和 SPICE 的骨架用途，隔离训练集与留出集 |
| 第 157 轮新版 `records` 和 `evidence` | 4.5 MB | 复核摘要、数值、异常分子和验收回执 |

表中不计原始数据、历史版本及已有运行环境。新版记录内的 `training/cache` 和 `training/resident` 只含清单和检查结果。显式指定的训练目录 `OUT` 可能包含唯一断点，需等训练结束、权重和恢复结果核验完毕再清理。

第 09 轮的 52 个 LAMMPS 示例从原输入复算，移除旧轨迹和日志后仍与原回执完全一致。[规模测试](../../interface/tests/general_ff/scale_check.py)在独立临时目录中运行 39 原子和 7,800 原子体系，保留输入和 `checks.json`，退出时清除轨迹与引擎日志。

## 只用交付文件和回执复核

下列命令核对证据清单，并在临时目录还原验收前的文件。它读取两轮各 11 份回执，检查程序、模型、运行时和数值结果的对应关系，无需重新训练或保留轨迹。运行依赖本版 MolNex 源码、配套的 MolPy、NumPy 和 rsync。

```bash
STUDY="$RT/general-ff-157-20261216T1840Z"
export PYTHONPATH="$KIT/molpy-runtime:$SRC:$SRC/scaling"
(cd "$STUDY" && sha256sum -c --quiet evidence/molpy-20261217-r2/SHA256SUMS) &&
"$PY" -B -m acceptance.molpy_readback "$KIT" \
    "$STUDY/records/molpy-20261217-r2/delivery" \
    a3c6a74da81c099fea51d912187d1d9c81d4598d4fe6e7722abb80f957ac7b8d
```

在两套实际 LAMMPS 环境中复算乙醇 SMILES、三维 SDF、混合物拓扑和小型点电荷示例，四个单点的输出能量逐项相同。另有 96 个常规输入通过构象、SDF 往返和导表检查。原有 31 份权重和参数文件保持不变，另加入已登记的 `models/separated.json` 供研究用投影使用。用临时副本测试了错误的校验值、改动后的对照文件、两轮回执、生成程序、权重和运行时，共 7 种情形，均触发拒绝。
