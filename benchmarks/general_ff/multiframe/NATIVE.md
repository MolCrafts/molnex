# 同一张 24A 表交给两个独立的 MD 引擎

这个 7,800 原子的周期体系沿用 40 的 1,000 份柔性分子与离子、44 Å 立方盒、速度和 GAFF2 其余项。只替换有效点电荷。`inputs` 内是静态表与初态。运行下述任一引擎无需神经网络或额外模型插件。

直接用带 MOLECULE、KSPACE 和所需键势的 LAMMPS 运行。核对版本为 22 Jul 2025 Update 4。

```bash
sha256sum --check --quiet SHA256SUMS
cp -R inputs direct
(cd direct && OMP_NUM_THREADS=1 lmp -in system.in)
```

单独用 MolPy 0.20.1 运行需要 NumPy。脚本经 `mp.io` 读取相同文件，调用 `mp.ff.PotentialCompiler.compile_typed` 和 `mp.md.MD.run`。力、邻居表和 VelocityVerlet 由 MolPy 实现。

```bash
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_inside_molpy.py inputs result --steps 64
```

如果两个都运行了，用 `python compare.py direct reference/mp0 result check.json` 比对。也可以直接核验已有输出。

```bash
python compare.py reference/lmp64 reference/mp0 reference/mp64 supplied.json
```

两条轨迹各跑 64 步、步长 0.25 fs。第 64 步的最大坐标分量差为 3.61×10⁻⁷ Å，速度分量差为 4.47×10⁻⁸ Å/fs，力分量的最大差和 RMS 差分别为 6.24×10⁻⁵ 和 5.25×10⁻⁶ kcal/(mol·Å)，全盒势能差 0.00358 kcal/mol。每原子总能的起止变化分别为 MolPy 0.00020456、LAMMPS 0.00020461 kcal/mol。

这些数据只验证这套输入和 16 fs 短轨迹的一致性。未验证热力学质量、长时稳定或重新拟合过的完整 GAFF2。MolPy 脚本只接受这一套经过验证的输入。通用点电荷生成和绑定另见导表包。
