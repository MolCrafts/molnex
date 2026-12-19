# 28 Å 周期刚体示例的快速重放

每个子目录对应一个通过核验的原生 LAMMPS 输入。和 `general-ff-74-box.zip` 相比只改动 `system.key` 的数值设置。保留原始物理参数和初始条件。严格对照为 64³、8 阶，互极化容限 10⁻¹⁰。此处用 36³、7 阶，互极化容限 10⁻⁶。静态配置不启用极化。配置仅用于当前两组小盒。不可作为其他几何、精度要求或真实液体模拟的默认值。

## 单线程复跑

解压后在根目录运行。建议使用与记录相同的 LAMMPS 22 Jul 2025 Update 4，含 RIGID、MOLECULE、AMOEBA、串行 FFTW。输出为 128 步 NVE，步长 0.1 fs。首帧和之后每 32 步均存坐标、电荷和原子力。只有参数导出时使用过模型。纯原生运行不需要 Python、训练数据或权重。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1
(cd ether-P2 && lmp -in system.in)
```

可改用 MolPy 0.20.1 启动同一 LAMMPS 并核对热力学表。目标目录需尚未存在。

```bash
python run_with_molpy.py ether-P2 rerun --lmp /path/to/lmp
```

每盒含两份水和两份丁烷或二乙醚。后缀中 S 表示静态，P 表示互诱导。0、1、2 分别为单极、偶极、四极上限。低两阶用 30A，二阶用 60A。两类短程各自与激活的物理项配套。`PotEng` 含固定的主胞内部贡献，最后输出的 `Rigid interaction kcal/mol` 扣除 `parameters.json` 中 `interaction.reference_pe`，保留了互诱导及周期镜像项。仅适用于示例的固定构象。

`index.json` 列出通过全套验收且有加速的设置，`timings.csv` 列出各次配对计时，单位 ms/步。加速比为严格设置除以快速设置。同一设置的重复时间没有参与数值筛选。`points.json` 包含所有单点及对称性检查。`timings.json` 给出分项误差和三次配对值的中位数，`native.json` 记录启动顺序和原始输出摘要。计时只包含实际积分循环，不包含导表和启动。在共享主机上复跑，绝对时间会有波动。
