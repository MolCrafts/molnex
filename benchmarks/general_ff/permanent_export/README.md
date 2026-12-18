# 用一张分子图生成可重复装配的永久静电参数表

本研究包验证 B8-M R1 的分子图裁剪、物理电荷和多极阶数开关，以及中性 NH₂ 的可选面外偶极。**只做非周期分子间永久静电零步复算。** 给了五份示例表和两份可运行输入。读取现有参数表或运行 LAMMPS 都不需要 R1 权重。使用新分子图建表时，需要已解压的 general-ff-offline-kit-v3 的 `weights/b8m` 目录。

## 先复现示例

在压缩包解压目录中执行。第一条检查交付文件，第二行切换到预先生成的甲胺和水输入。只需要命令行可用的原版 LAMMPS 30 Sep 2026，启用 MOLECULE、KSPACE 和 AMOEBA。

```bash
sha256sum --check --quiet SHA256SUMS
(cd ready/stock && lmp -in system.in)
```

`ready/stock` 中原版引擎将偶极和四极写在参考构型的刚体局部轴上。用它检查当前几何的相互作用能、整分子合力与力矩。内部逐原子力需要下方的精确图轴版本。`deck.json` 记录这个区别、开关、参数表校验值、输入行到引擎编号的映射和文件清单。`system.data`、`system.in` 及多极模式的 `system.key`、`system.prm` 是引擎所需的全部文件。

### 用同一张表装配不同副本

Python 入口使用 Python 3.12、PyTorch CPU、NumPy、[配套的 MolPy](../MOLPY.md) 和 SciPy。命令行中的新目录需尚未存在。`saved` 下五个子目录各有 `parameters.json` 和对应的 `parameters.sha256`。示例中两个分子模板保持不变，可以增减副本或改变构型。

```bash
python permanent_ff.py --from-tables saved/rank2-nh2 --geometry examples/copies.json --engine stock --out copies
python permanent_ff.py --from-tables saved/rank2-nh2 --geometry examples/inverted.json --engine stock --out inverted
python permanent_ff.py --from-tables saved/rank0 --geometry examples/bent.json --engine stock --out charge
(cd charge && lmp -in system.in)
```

`copies.json` 中有两个甲胺和一个水。第二个甲胺的原子行顺序颠倒，程序依据映射号恢复顺序。装配不会再推理网络。`examples/plane.json` 和 `examples/inverted.json` 是人为构造的几何检验，不能解释为稳定构象。原版投影每次须从原参数表针对指定几何生成，不能直接拿已有刚体投影做柔性运动。

## 为新体系建表

以下示例假设 v3 在同级目录 `../kit-v3`。可使用其中完整权重，或只保留自己需要的切片。所有示例都在 CPU 推理，演示命令只读写参数与文本。MD 进程无需 Python 模型。

```bash
K=../kit-v3
R=examples/rank2-nh2.json
python permanent_ff.py --kit "$K" --request "$R" --plan
python permanent_ff.py --kit "$K" --request "$R" --slice selected
python permanent_ff.py --weights selected --request "$R" --tables my-table
python permanent_ff.py --from-tables my-table --geometry examples/bent.json --engine stock --out from-table
python permanent_ff.py --kit "$K" --request "$R" --geometry examples/bent.json --engine stock --out direct
cmp from-table/parameters.json direct/parameters.json
```

- `templates` 是模板名到映射 SMILES 的对象。每个分子须连通、中性、闭壳层、无同位素与形式电荷，2 至 80 个原子。氢须全部单列，原子映射号从 1 连续到该模板的原子数。不同名字对应同一映射图时，复用该图。模板不接受坐标。所有副本共用模板系数。
- `permanent_rank` 取 0、1、2。0 仅用物理电荷，1 加偶极，2 再加四极。物理电荷与拟合有效电势的点电荷模型不同。`nh2` 为布尔值，只有 1、2 阶且至少存在一个合格位点时可选 true。启用后在所有合格位点加 γ t n，分子图只预测 γ。`polarization` 和 `penetration` 须为 false，`short_range` 须为 `"off"`。本包不拼接互极化或短程总势。其他物理模式继续用 v3 的相应命令。
- `instances` 按分子实例列出 `template` 和 `atoms`。每一行依次为局部映射号、原子序数、x、y、z，长度用 Å。全体系至少两个分子，所有原子对距离须小于 22 Å，不同分子的原子间距须大于 1.8 Å。`steps` 固定为 0。引擎排除所有分子内对，不用这个能量评估内构象。
- 若图内键与坐标明显冲突会给出映射号。具体检查为键长与共价半径和之比在 0.65 至 1.30 之间、绝对长度在 0.55 至 2.8 Å 开区间、同分子非键距离不小于半径和的 1.10 倍。检查用于普通共价小分子，可能排除特殊配位。坐标满足距离筛查也不能证明所有同元素原子的立体映射正确。请沿用源体系的映射号。
- `parameters.json` 里的 `bonds`、`recipe` 和 `sites` 使用模板内从 0 起算的数组下标。`deck.json` 里的引擎编号和输入映射号从 1 起算。电荷单位 e，偶极与 γ 为 e·Å，四极为 e·Å²，Buckingham 约定。`coeff` 是局部基系数，禁止当作实验室系张量直接使用。

## 精确图轴与幅度导数

`--engine graph` 输出图定义的局部轴及静态 γ。`requires_extension` 为 true 时必须使用本包的扩展。点电荷不需要扩展。以下命令只对独立的 LAMMPS 30 Sep 2026 源码副本操作。准备 C++17、CMake、Ninja、FFTW3。源码补丁先检查原始文件哈希。包中没有 LAMMPS 二进制。

```bash
L="$PWD/lammps-stable_30Sep2026"
PYTHONPATH="$PWD/src" python -m nitrogen_axis.overlay "$L/src/AMOEBA" overlay
cp overlay/amoeba_file.cpp overlay/amoeba_utils.cpp overlay/amoeba_multipole.cpp overlay/mnx_frame.h overlay/mnx_nh2.h "$L/src/AMOEBA/"
cmake -S "$L/cmake" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MPI=OFF -DBUILD_OMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DPKG_MOLECULE=ON -DPKG_AMOEBA=ON -DPKG_KSPACE=ON -DPKG_RIGID=ON \
  -DFFT=FFTW3 -DCMAKE_CXX_FLAGS_RELEASE="-O3 -ffp-contract=off -DNDEBUG"
cmake --build build --target lmp --parallel 2
LMP="$PWD/build/lmp"
(cd ready/graph && "$LMP" -in system.in)
python permanent_ff.py --from-tables saved/rank2-nh2 --geometry examples/plane.json --engine graph --out plane-on
python permanent_ff.py --from-tables saved/rank2 --geometry examples/plane.json --engine graph --out plane-off
(cd plane-on && "$LMP" -in system.in)
(cd plane-off && "$LMP" -in system.in)
```

在此共面例上，开关不改变能量，但 `frames.dump` 的最大力分量变化约 0.350143 kcal/(mol·Å)。弯曲和反转例上的能量改变量分别约 +0.103769 和 −0.103769 kcal/mol。图轴分支中相同模板次序的三个构型共用同一份 `system.prm`。当前检查覆盖单进程 CPU、非周期、实空间、分子间永久静电。数值导数一致性和量化精度分开评价。本包不证明周期体系、完整力场或液体性质已通过。

`validation.json` 给出测试范围，`sources.json` 与 `SHA256SUMS` 可用于核验文件和版本。未包含训练结构或量化电子密度。
