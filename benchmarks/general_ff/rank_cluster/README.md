# 直接用 LAMMPS 运行固定构象分子，核对分子间能量

这里有两个独立用途。`general-ff-46-lammps.zip` 已含 LAMMPS 原生输入，适合直接运行。`general-ff-46-compiler.zip` 为离线导表扩展，配合 `general-ff-43-tables.zip` 使用。两种方式运行 MD 时的网络调用次数均为零。

## 跑一对丁烷与水

解压原生输入，在解压根目录执行。核对版本为 LAMMPS 22 Jul 2025 Update 4，单线程。需要 MOLECULE、RIGID、AMOEBA 和 table 等对应样式。

```bash
sha256sum --check SHA256SUMS
cd butane-r2-P-cp-27
OMP_NUM_THREADS=1 lmp -in system.in
```

固定丁烷的构象，用 `fix rigid/nve molecule` 跑 128 步，步长 0.1 fs。最后一行 `Rigid interaction kcal/mol` 对应最后一帧的相互作用能。每步 `PotEng` 是引擎的原始势能。减去 `inference.json` 中的 `interaction.reference_pe` 得到每一帧的分子间能量。单体参考能按导出几何计算一次。不要从原子力中扣除单体内项。力和力矩对照见 `pilot.json`，`reference.log` 是原始引擎输出。

| 示例目录 | 作用项 | 用法 |
|---|---|---|
| butane-r0-S | 仅 R1 物理电荷 | `coul/cut` 单点，无额外穿透、高阶多极或诱导 |
| butane-r2-S-cp | 电荷、偶极、四极和单极穿透 | 纯永久静电单点 |
| butane-r0-S-cp-27 | 物理电荷、穿透、27A S 排斥和色散 | 静态刚体短轨迹 |
| butane-r2-P-cp-27 | 增加偶极、四极和互诱导，使用 27A P | 极化刚体短轨迹 |
| 158-p2 | 含远邻分子内项的 SHEF 接触 | `gas14` 单点 |
| 1325-p0、1325-p1、1325-p2 | 同一 Br–P 接触，永久阶数 0、1、2 | `gas14` 单点，模型失效例 |

全部 18 种丁烷开关可通过名称组合选择。`r0/r1/r2` 为电荷、再加偶极、再加无迹四极。`S/P` 关闭或开启 Thole 互诱导。`cp` 只修正单极的近程密度重叠。`27` 还加入与 S/P 配套的短程参数，须同时开 `cp`。关闭短程时只允许单点。两套短程参数均在零阶永久项下拟合。高阶组合用于诊断。

## 为自己的有限体系导表

将 43 的表解压到 `../tables43`，将 46 的扩展另行解压并进入扩展根目录。已验证 CPU PyTorch 2.14、Python 3.12、NumPy 2.5、SciPy 1.18、[配套的 MolPy](../MOLPY.md)。无需仓库的工作副本。请在独立环境中先校验两份清单，保持输出路径不存在。

```bash
sha256sum --check SHA256SUMS
(cd ../tables43 && sha256sum --check SHA256SUMS)
python cluster.py --base ../tables43 requests/butane-r2-P-cp-27.json --plan
python cluster.py --base ../tables43 requests/butane-r2-P-cp-27.json --slice selected
python cluster.py --base ../tables43 requests/butane-r2-P-cp-27.json --weights selected --out system
cd system
OMP_NUM_THREADS=1 lmp -in system.in
```

`--base` 提供经校验的共享代码和默认权重。`--weights` 指向裁剪后的分片时只加载选中的权重。单份模板的所有氢显式列出，SMILES 的映射号从 1 连续排列。每个分子的 `xyz` 按号列出，单位 Å。相同图只推理一次，按各刚体坐标换算局部轴。只支持 H、C、N、O、F、P、S、Cl、Br、I。局部轴必须可表示，积分时惯量张量须非奇异。默认要求所有原子对距在 (0.45,12) Å，9–12 Å 短程表平滑截断。`profile=gas14` 只接受 (0.45,14) Å 的零步输入，在 14–17 Å 平滑。有限簇没有周期边界。积分期间仍须检查表范围。

相隔五条键及以上的分子内对，在 AMOEBA 永久能和极化做功场中仍然存在。孤立刚体的直接场为零。投影的局部轴只在保持内部几何时等价。禁止据此宣称柔性原子力有效。这里不提供柔性分子的有键力场。

## 已知失败与来源

编号 1325 的主要参考相互作用能为 −40.274 kcal/mol。极化表依次给出 +42.584、+41.538、+38.765。该例的吸引与排斥平衡严重失准。原生能量同一几何对照通过，不能将这些表直接用于该类强接触的定量预测。

丁烷结构用 RDKit 生成，水为固定几何。SHEF 编号 158 与 1325 源于 Nash、Brammer 与 Hill 的 [SHEF1552 论文](https://doi.org/10.1039/D6CP04299F)及[几何集](https://doi.org/10.15131/shef.data.33269589.v1)。论文按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 共享，数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 共享。此处选取结构、增加原子映射并转为 LAMMPS 输入，同时附上模型结果。`index.json` 收录 126 次预检的证据索引，包内只放 22 个可直接重放的示例。
