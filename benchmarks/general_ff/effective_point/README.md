# 小型分子静电导表包 · 第二版

图模型只在准备阶段工作。它为每个不同的映射分子图生成一次静态表。一个输入里可以重复装配相同的模板。LAMMPS 在原生势中读参数和坐标，每步神经网络调用为零。

**研究用途，仅测试非周期分子间永久静电的零步能量和力。** 本包没有键合势、色散、排斥、穿透、诱导极化或长程求和，不能直接用于液体模拟、压力计算或完整轨迹。形变指永久偶极随分子内几何变化，不含来自其他分子的诱导偶极。参数来自固定的小先验和两种形变拟合，没有载入 B8-M R1。示例的数值复现不等于量化精度验证。

## 先选择电荷含义

- **只要点电荷**时，设置 `permanent_rank=0`、`--variant effective --motion off`。这条路径在公共图编码器上加入上下文校正，分子内沿键转移电荷。电荷已尝试近似完整的静电势，禁止再叠加多极、形变、穿透或诱导极化。
- **需要偶极或四极**时，用 `physical` 或 `shared`。零阶 `physical` 仅用于检查删掉高阶项的后果。两种零阶表有不同的格式和电荷，不能只改表头。切换时从子网重新导表。
- **核对适用范围**时，可参考历史的 373 个代表中性单体。在 1.6 倍半径表面，逐分子电势 RMSE 的平均值分别为 1.470（有效点电荷）、2.089（物理电荷单独使用）、1.048（物理电荷、偶极与四极）。单位为 kcal/(mol·e)。这批结构用于发现问题，不能代表全新体系的盲测表现。作为孤立分子电势对照也不能直接判断分子间能量。

## 三分钟核验

用 rsync 同步 `general-ff-compact-v2` 和同级的 `molpy-runtime` 目录。在包含 `compact_ff.py` 的目录运行。下方有效点电荷示例只需原版 LAMMPS。下列命令将可执行文件的路径保存在 `LMP` 中，写入全新的目录。输出文件不覆盖原示例。

```bash
python -ISB compact_ff.py verify
(cd ../molpy-runtime && sha256sum -c SHA256SUMS)
LMP=$(command -v lmp)
rsync -rc examples/effective-0-off/off/ point-example/
(cd point-example && "$LMP" -in system.in)
```

在 LAMMPS 30 Sep 2026、CPU 单进程、`units real` 下，四个实例共 38 个原子的有效点电荷能量约为 −0.158830951130 kcal/mol。`frames.dump` 中的力用 kcal/(mol·Å)。单独保留物理电荷约为 −0.177326892317 kcal/mol。有效点电荷的 229 次核验摘要在 `validation.json`，原有 19 组物理示例在 `validation-physical.json`。SHA-256 用来发现内容改变，使用前请从可信来源核对目录清单摘要。

## 自己生成一个子网和静态表

分子图、显氢映射、几何筛查和原生输入装配都走 MolPy。配套构建使用 CPython 3.12 abi3、Linux x86-64、glibc 2.35，需按目录摘要核对。同版号的公开包未必含有这些接口。`verify` 只用标准库。建表环境实测 Python 3.12、NumPy 2.5.5、PyTorch 2.14.0 CPU、SciPy 1.18.1、h5py 3.16.0、molcfg 1.5.1 和 mollog 1.3.1。无需训练集、量化程序或主仓库。重做示例时使用新输出目录。

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/../molpy-runtime${PYTHONPATH:+:$PYTHONPATH}"
TOP=examples/effective-0-off/topology.json
python compact_ff.py plan "$TOP" --variant effective --motion off
python compact_ff.py slice "$TOP" --variant effective --motion off --out point-net
python compact_ff.py infer "$TOP" point-net --out point-table
python compact_ff.py render point-table examples/poses.json --motion off --out point-input
(cd point-input && "$LMP" -in system.in)
```

`plan` 只读索引与图。`slice` 仅读所选权重文件并写入独立的 `subset.pt` 及其摘要。`infer` 只需要该子网和拓扑，不读原权重目录。`render` 只需要带摘要的表和坐标，不打开任何模型权重。最后两步仍需 Python 图和装配代码。将生成的 `system.*` 文件复制给 LAMMPS 后不需要 Python。已提供 12 组已计算的表、20 组原生输入，以便跳过模型侧步骤。使用不同数值库时，比较数值误差比对比末位字节更合适。

| 拓扑的 permanent_rank | 切片选项 | H/C/N/O 参数及拟合系数 | 功能 |
| --- | --- | ---: | --- |
| 0 | effective / off | 1,132,544 | 专用有效点电荷 |
| 0 | physical / off | 934,656 | 物理点电荷消融 |
| 1 | physical / off | 1,000,962 | 增加局部偶极 |
| 2 | physical / off | 1,001,733 | 增加四极 |
| 2 | physical / all | 1,011,515 | B5 特征及完整形变 |
| 2 | shared / all | 1,217,851 | B5 与 B7 特征及完整形变 |

表格不计 0、2 或 5 个固定缩放值。`physical` 只用 B5 图特征，`shared` 在启用形变时还使用 B7。两者的基础电荷和多极一致。`--motion local` 保留键长和键角等局部项，`all` 还包括分子内电场和偏置等项。`off` 删除形变参数。点电荷只接受 `off`。装配时 `--motion on` 使用表中指定的形变版本，`off` 临时关闭它。允许对已覆盖的元素子集重复使用同一子网。超出覆盖范围或更改永久阶数时要重新切片。

## 输入约定

- 参照 `examples/shared-2-all/topology.json`，用带显式氢、从 1 到原子数连续映射的 SMILES 提供命名模板。每个分子是 2 到 80 个原子的中性闭壳层单连通图。各原子形式电荷均为零，无同位素，度不超过 6。元素范围为 H、B、C、N、O、F、Si、P、S、Cl、Br、I。稀有元素的精度没有保证。`nh2`、`penetration`、`polarization` 必须为 false，`short_range` 为 `"off"`。不支持特殊 NH₂ 振幅读出或三等价邻居专用轴。
- 参照 `examples/poses.json`，`steps` 固定为 0。`instances` 至少有两个分子，`template` 指向名称，`atoms` 各行依次为映射号、原子序数、x、y、z。坐标用 Å，行顺序可变。所有原子对间距小于 22 Å，分子间大于 1.8 Å。普通共价几何筛查会拒绝异常键长、接触和奇异轴，不能检出所有同元素错配。引擎按实例次序、再按实例内映射号从 1 连续编号。示例为乙酰胺、氨基乙醇和两个乙醇。
- `parameters.json` 的 `bonds` 与 `recipe` 在模板内使用从 0 开始的下标。电荷用 e，局部偶极用 e·Å，四极用 Buckingham 约定的 e·Å²。`coeff` 必须结合局部基计算。形变表含每点 7 个系数、参考键长和角余弦。原生势在实际坐标上计算偶极增量及相应的力。参数表内不存每帧坐标或网络。

## 使用可选的原生扩展

所有非零阶示例请使用扩展版。只在独立、可丢弃的 LAMMPS 30 Sep 2026 源码副本中操作，工具会核对涉及的原始文件。需要 C++17、CMake、Ninja 与 FFTW3。实测源码压缩包的 SHA-256 为 `56e6670161cc0e4c5a4816a95edc80c00c9507a98445d0756b9ad8b5eb29748e`。这里提供生成扩展的代码与自写头文件，LAMMPS 本体和可执行程序另备。

```bash
L="$PWD/lammps-stable_30Sep2026"
python compact_ff.py overlay "$L/src/AMOEBA" --out overlay
rsync -c overlay/amoeba_file.cpp overlay/amoeba_utils.cpp overlay/amoeba_multipole.cpp overlay/pair_amoeba.cpp overlay/mnx_frame.h overlay/mnx_nh2.h overlay/mnx_three.h overlay/mnx_deformation.h "$L/src/AMOEBA/"
cmake -S "$L/cmake" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MPI=OFF -DBUILD_OMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DPKG_MOLECULE=ON -DPKG_AMOEBA=ON -DPKG_KSPACE=ON -DPKG_RIGID=ON \
  -DFFT=FFTW3 -DCMAKE_CXX_FLAGS_RELEASE="-O3 -ffp-contract=off -DNDEBUG"
cmake --build build --target lmp --parallel 2
EXT="$PWD/build/lmp"
TOP=examples/shared-2-all/topology.json
python compact_ff.py slice "$TOP" --variant shared --motion all --out full-net
python compact_ff.py infer "$TOP" full-net --out full-table
python compact_ff.py render full-table examples/poses.json --motion off --out fixed
python compact_ff.py render full-table examples/poses.json --motion on --out responsive
(cd fixed && "$EXT" -in system.in)
(cd responsive && "$EXT" -in system.in)
```

本例在同一组坐标和静态表下，禁用与启用形变的分子间能量分别约为 −0.022391710853 与 +0.055808079143 kcal/mol。该差异用于识别开关，不代表后者更接近真实能量。保持生成的 `pair_style`、实空间截断、表和排除规则不变。不要把这些项重复加入已含永久静电的总势中。
