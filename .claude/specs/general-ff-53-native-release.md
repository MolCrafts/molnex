# 53B · 以新版官方 LAMMPS 检查过渡区

2026-12-14 12:39 UTC。旧版 22 Jul 2025 Update 4 按 [53](general-ff-53-angle-native.md) 验证了平坦区。过渡区内，最大力偏差达 2.65184 kcal/(mol·Å)。初次诊断对 90° 以下未触发该项的样本错误地预测了偏差，已经按引擎角度判断修复误差公式。独立能量差分、原子力及原始结果不变。第二次验证摘要 `3acf35f65f70de6f0ef4d9c992a6c78737492c8770fca006e309e5757958aee4`，平坦区 8 套真实构型结果 `fd78f9375fffb8c2df361e0cbdcb6246b3f3219e870b438a2ee324af32629119`。

[官方稳定版 30 Sep 2026](https://github.com/lammps/lammps/releases/tag/stable_30Sep2026) 在 [Morse 切换力系数](https://github.com/lammps/lammps/blob/stable_30Sep2026/src/MOLECULE/pair_hbond_dreiding_morse.cpp#L179) 处已乘角度因子。另建目录从未修改的官方源代码构建可执行文件，保留编译选项、版本、输出摘要。只用于新对照。旧模型、旧输入和计时均按原有版本。源码归档来自 [公开标签](https://codeload.github.com/lammps/lammps/tar.gz/refs/tags/stable_30Sep2026)，提交 `8de817dd79bfe4525d5d39246a212d833e6dee07`，压缩包 SHA-256 `56e6670161cc0e4c5a4816a95edc80c00c9507a98445d0756b9ad8b5eb29748e`。另从 raw 独立下载的函数文件摘要 `6e2ba7a5f25957be28c2e3b6e5584ab9eaf24cfb97ba54f93597ff743af37abe`，应与解压所得一致。

用 MolPy 0.20.1 的 `LammpsEngine` 运行相同的两组各 380 个点，要求全部输入文件一致、解析能量及原子力、中心差分、自身合力和力矩分别符合原阈值。已知针对旧引擎的偏差公式不用于修正任何输出。随后复测四对真实几何的 S0、P2 基线与叠加前后差。若新版尚有问题，记录并保留 gas14 平坦区限定。若通过，后续方向模型的训练和发布仍需另行冻结方案。
