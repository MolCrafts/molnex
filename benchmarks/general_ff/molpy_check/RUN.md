# 同一张 R1 电荷表，两个独立的 MD 引擎

7,800 个原子、1,000 个分子和离子，44 Å 正交周期盒。GAFF2 柔性有键和 Lennard-Jones 参数保持不变。R1 只提供一次性有效电荷。`inputs/system.data` 含初态、初速度、电荷、质量、拓扑和镜像编号，`inputs/system.in.settings` 是共享的力场系数。两种运行方式各自独立。复现无需训练数据或模型权重。

## 只用 MolPy

使用 molcrafts-molpy 0.20.1 与 NumPy。`run_inside_molpy.py` 通过 `mp.io` 解析文本表，设置长程参数，调用 `mp.ff.PotentialCompiler.compile_typed` 和 `mp.md.MD.run`。六类势、邻居表和 VelocityVerlet 都在 MolPy 内部执行。无需安装 LAMMPS。

```bash
sha256sum --check SHA256SUMS
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_inside_molpy.py inputs result --steps 64
```

结果保存在新的 `result` 目录中。`summary.json` 含势能、动能、列名与版本。`state.npy` 保存全部原子的 ID、分子编号、类型、电荷、坐标、速度和力。脚本只接收这份已核对的输入，并检查文件哈希。

## 只用 LAMMPS

用 22 Jul 2025 Update 4 的 `lmp`，带 MOLECULE、KSPACE 与所需的有键势样式。`fix nve` 负责积分。无需 Python。

```bash
cp -R inputs direct
(cd direct && OMP_NUM_THREADS=1 lmp -in system.in)
```

## 两条轨迹对照

将上述两条命令都跑完后，可用下列命令比较初态与第 64 步。也可直接核对随包的原始结果，执行 `python compare.py reference/lmp64 reference/mp0 reference/mp64 supplied.json`。每次使用新的输出路径。

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_inside_molpy.py inputs initial --steps 0
python compare.py direct initial result checked.json
```

0.25 fs，NVE，10 Å 截断，LJ 势平移，2 Å 邻居层，80³ 六阶网格，0.32 Å⁻¹ 分裂参数，采用相同的 1–4 缩放和介电常数。MolPy 使用 PME，LAMMPS 使用 PPPM。MolPy 第 0 步只报告势能和力，因此初始动能从相同的质量和速度计算。运动后读取引擎动能并复核。坐标按最近周期像比较。

| 对应步 | 全盒势能绝对差 (kcal/mol) | 最大坐标差 (Å) | 最大速度差 (Å/fs) | 力分量最大差 / RMS [kcal/(mol·Å)] |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.002810 | 0 | 0 | 3.14×10⁻⁵ / 5.17×10⁻⁶ |
| 1 | 0.002827 | 3.59×10⁻¹⁰ | 2.83×10⁻⁹ | 3.14×10⁻⁵ / 5.14×10⁻⁶ |
| 64 | 0.003440 | 3.63×10⁻⁷ | 4.49×10⁻⁸ | 6.36×10⁻⁵ / 5.30×10⁻⁶ |

所有步的报告项均指表内三个对应时刻。初态取自另一次 R1 轨迹第 8,000 步，重新抽取 298.15 K 初速度。两端总能每原子变化分别为 MolPy 0.00020451 和 LAMMPS 0.00020457 kcal/mol。第一次准备数据时只折回坐标，遗漏跨边界分子的镜像编号，LAMMPS 报警，弃用该次输出。现用未折回的坐标重建镜像编号，原始 ID 与拓扑逐行保持一致。新记录中无引擎警告。`reference/check1.json` 和 `reference/check64.json` 保留预设阈值和实测值。该例验证 16 fs 的积分与导表一致性，未评估长时稳定性、平衡性质、穿透或互诱导。
