# 42B · 区分非周期单点与刚体积分

2026-12-13 22:57 UTC。延续[异常接触核对](general-ff-42-shef-native.md)。首轮 20 个单点输入中 18 个通过。158.xyz 的两种模式均在刚体初始化时触发 `Bad principal moments`。首轮保留，摘要 `a3e4b0fb460da854a1081225f207c2973bcf76e0c829798fd2199ad3c1183890`。1325 的两种引擎已通过，单列复核 `234c0f012330ca8adf4d3804f6de319b5d5dacade00c7338885baa3c00291974`。

- 158 中 Cl–C≡C–Cl 的最小惯量约 1.86404×10⁻⁵ u Å²，最大约 362.49473，比例 5.14225×10⁻⁸。[此版本 LAMMPS](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/RIGID/fix_rigid.cpp#L1951-L1959) 把小于 10⁻⁷ 倍最大值的主惯量置零，随后[重算并按绝对误差核对](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/RIGID/fix_rigid.cpp#L2127-L2148)，[容差](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/RIGID/rigid_const.h#L37-L38) 为 10⁻⁶。仅检测坐标矩阵秩不足以预防该失败。原始坐标、引擎和模型不应改变。
- 仅对没有周期盒的单点输入，使用[原生零步能量与力评测](https://docs.lammps.org/run.html)。声明普通 nve 以符合 Verlet 初始化约定，执行 `run 0` 后移除，不发生位移。正步数仍只允许刚体积分。导表前按实际质量检测失效区间，拒绝有问题的输入。周期输入保持线性限制。现有正常几何的正步数文件逐字节核对。
- 重跑原 10 个构型的两种单点输入，逐字节比对数据、曲线和 AMOEBA 文件，158 常规和 FFTW 均验。所有 514 帧继续保留。对所有适用的非周期单点进行同样的引擎与独立能量、力核对，逐例记录失败，记录切换函数对未截尾结果的偏差。每个样本的单点核对仍要求各项绝对差 ≤10⁻⁵。不得按得分删样本或动用新参数。
