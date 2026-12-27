# 给 LAMMPS AMOEBA 保留图局部轴

这是可选的源码扩展，针对 30 Sep 2026 版中两个经过 SHA-256 校验的源文件。使用图定义的轴和解析力矩分配，恢复刚体投影丢失的逐原子力导数。LAMMPS 仍然负责相互作用、极化迭代和力计算。运行时只读原生参数文件，无网络推理。本包不带 LAMMPS 源树或二进制文件。

**使用边界**　本次只核对非周期、单进程、零步二聚体和基于固定参数表的坐标扰动。没有验收柔性分子的成键模型、周期晶胞、MPI、倒空间压力或生产轨迹。原版 LAMMPS 可继续读旧表。含 `multipole-mnx-` 关键字的表必须交给本扩展引擎。

## 从源码构建

在本包解压目录运行。准备一份可写的独立 LAMMPS 源码副本，勿指向现有安装。需要 Python 3.12、C++17、CMake、Ninja 和 FFTW3，转换脚本还用到 NumPy。以下命令仅对源码副本进行替换。

```bash
sha256sum --check --quiet SHA256SUMS
L="$PWD/lammps-stable_30Sep2026"
python build.py --source "$L/src/AMOEBA" --out overlay
cp overlay/amoeba_file.cpp overlay/amoeba_utils.cpp overlay/mnx_frame.h "$L/src/AMOEBA/"
cmake -S "$L/cmake" -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_MPI=OFF -DBUILD_OMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DPKG_MOLECULE=ON -DPKG_AMOEBA=ON -DPKG_KSPACE=ON -DPKG_RIGID=ON \
  -DFFT=FFTW3 -DCMAKE_CXX_FLAGS_RELEASE="-O3 -ffp-contract=off -DNDEBUG"
cmake --build build --target lmp --parallel 2
```

若本地已有本次使用的静态 Ninja 构建布局，可另选 `python build.py --stock /path/to/original/build --out isolated`。此路径保留原构建，先用原编译参数重建两个对象并验证基准可执行文件的 SHA-256，再在新目录输出 `isolated/graph/lmp` 和 `isolated/build.json`。要求有原始对象、源码、编译工具及可复现的链接结果。其它布局使用上面的源码方式。

## 转换离线参数表

先用 v3 或独立 J 导表器生成 `gas16`、二阶永久场、`steps=0`、`--axes auto` 的目录。保留平铺的 `system.table`，不要启用 `--compact`。下例假定 J 扩展位于相邻的 `addon-J`，v3 位于相邻的 `kit-v3`。可换成 S 或 P，命令中的输出目录都要使用新路径。

```bash
python ../addon-J/contact.py --kit ../kit-v3 J ../addon-J/requests/case-2599.json --axes auto --out original
python convert.py original graph-table
LMP="$PWD/build/lmp"
(cd graph-table && "$LMP" -in system.in)
```

`convert.py` 不加载任何模型。它检查既有的表和文件清单，只在需要时替换 `system.prm` 中投影过的多极行，并更新 `parameters.json`、`deck.json` 和 `inference.json`。`system.in`、`system.table`、`system.data`、`system.key` 保持原样。`axes.recovered` 列出恢复的原子，`requires_graph_frame` 表明是否需要修改版引擎。只使用由可信导表器产生的整套输入。内部清单可发现文件变化，无法认证自行改写整套清单的来源。

## 轴和力

- PAIR 的 z 指向主邻居。x 从另两个归一方向之差去掉 z 分量后归一化。允许轴向偶极和双轴四极。
- LINE 使用两个单位方向之差，NORMAL 使用三个单位方向端点平面的法线。两者只保留轴向四极。THREE 使用三个单位方向之和，允许轴向偶极与轴向四极。
- `mnx_frame.h` 通过旋转虚功把 AMOEBA 的力矩分配给构成局部轴的参考原子及中心，并把同一导数送入原有维里累加。无效引用、禁用分量和未定义的坐标轴会报错。原有 AMOEBA 多极行仍走官方代码路径。

复核用到 116 组 J、S、P 原生输入，其中 63 组原来依赖刚体投影。所有原表在两种引擎上的坐标和力输出逐字节一致。恢复图轴后，全批原子力分量与图导数的最大差为 2.44×10⁻⁸ kcal/(mol·Å)。另有 528 帧扰动、真实 LINE 的 56 帧、构造 NORMAL 和 THREE 的 228 帧。示例证明执行的一致性，不能据此判断量化参考精度。
