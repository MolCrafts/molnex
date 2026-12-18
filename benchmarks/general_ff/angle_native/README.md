# LAMMPS 中的方向项与截断核验

这里用 [hbond/dreiding/morse 原生形式](https://docs.lammps.org/pair_hbond_dreiding.html) 的三个类型槽位表示 C、P 以及与 C 直接成键的卤素 X。LAMMPS 按真实分子拓扑和显式类型选取 C–X–P。径向变量为 C 到 P 的距离，角度顶点在 X。没有修改元素、质量或连接关系。这只是函数形式复用，试值不代表某种化学键的参数。

## 2025 版的范围

用 [22 Jul 2025 Update 4](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/MOLECULE/pair_hbond_dreiding_morse.cpp#L173-L198) 扫描角度与距离，计算 20 个几何的所有笛卡尔分量及其中心差分，每组共 380 个输入点。D 为 8 kcal/mol，α 为 1.6 Å⁻¹，R₀ 为 4.2 Å，角度余弦指数为 8。采用 10⁻⁵ Å 差分间距。只执行 `rerun`。

| 内外截止 Å | 公式对势能的最大差 kcal/mol | 公式对力的最大差 kcal/(mol·Å) | 原生力对自身能量差分最大差 kcal/(mol·Å) |
| --- | ---: | ---: | ---: |
| 14、17 | 7.55×10⁻¹⁵ | 2.49×10⁻¹⁴ | 1.84×10⁻⁹ |
| 4、6 | 8.44×10⁻¹⁵ | 2.65184 | 2.65182 |

在 C–P 同样为 5 Å、开关内外截止分别为 4 和 6 Å 时，共线情形的差为 2.14×10⁻¹⁰，130° 时增至 2.33747 kcal/(mol·Å)。设径向势为 H，角度乘子为 a，距离开关为 S。此版本对激活的三元组，额外切换力系数少乘了 a。将 H(1−a)(−S′) 沿 C−P 单位向量投影到 C 和 P，解释全部实测差值至 2.49×10⁻¹⁴。第一轮分析曾对角度不大于 90° 的未激活三元组也计算这项偏差，修正分析掩码后全量复跑。未改引擎和试值，未用预测偏差修正引擎输出。

在 52 的四对预检分子上，该工程测试限制所有原子距离在 (0.45, 14) Å，内外截止固定为 14 和 17 Å，逐一验证 S0、P2 两种原生叠加输入。原来的刚体和柔性 MD 都没有使用这个方向项。旧版方向项始终限制在经检查的固定几何，避免将其引入自由演化轨迹。

[30 Sep 2026 稳定版](https://github.com/lammps/lammps/blob/stable_30Sep2026/src/MOLECULE/pair_hbond_dreiding_morse.cpp#L179) 的源码在开关导数项中包含角度因子。[构建配置](configure.sh) 使用官方标签压缩包、禁用 MPI 和线程 FFT，打开 MOLECULE、KSPACE、RIGID 和 AMOEBA。实际可执行程序由该版本自行编译。


## 53B 复核及复现

同一对原生输入在新版本的最大力与有限差分偏差，平坦区为 1.84×10⁻⁹，切换区为 1.70×10⁻⁹ kcal/(mol·Å)。在 C–P 为 5 Å、偏转至 130° 的对照点上，误差从 2.33747 降至 1.29×10⁻¹⁰。新旧版本中 4 对、S0 和 P2 共 80 帧的基准能量、力一致。新版在同一批几何上叠加参数，剔除基准后的能量与方向项最大差 1.71×10⁻¹⁴ kcal/mol，新增力最大差 1.43×10⁻¹⁴ kcal/(mol·Å)。这些只验证原生实现。没有用例中任意参数去拟合分子。

复现包包含 `flat` 和 `transition` 两组输入、两版引擎的原始日志和力输出。先直接检查已有输出，再用本机带 MOLECULE 的 LAMMPS 测试。`inspect_output.py` 只读文件，用 Python 标准库将 20 个中心点的 9 个受力分量和两侧势能差分配对。误差达到 10⁻⁵ 会返回状态 1，旧版切换区预期出现该状态。

```bash
sha256sum --check --quiet SHA256SUMS
python -IS inspect_output.py reference/2026/transition
(cd transition && OMP_NUM_THREADS=1 lmp -in system.in)
python -IS inspect_output.py transition
```

`fix evaluate all nve` 供 LAMMPS 在读取坐标时进行力评估。终止命令是 `rerun` 后接 `unfix`，没有 `run` 或时间积分。原始记录摘要为 `5e24e4bd0d1a22f470dae04c3d714326490d5cdd713f51e594063e686d591424`。
