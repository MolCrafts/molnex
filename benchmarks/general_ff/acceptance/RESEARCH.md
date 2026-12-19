# 经典力场参数优化器研究版

交付版本 `molpy-20261217-r2`，2026-12-18 独立复核。请同时保留三个并列目录。可用 `rsync -rltc` 同步，不需要压缩或复制训练数据。

| 目录 | 用途 |
| --- | --- |
| [general-ff-classical](general-ff-classical/README.md) | 从 SMILES、三维 SDF 或分子模板生成键合项、静态点电荷、LJ 和 LAMMPS 输入 |
| [general-ff-compact-v2](general-ff-compact-v2/README.md) | 按元素裁剪的冻结权重和独立的非周期分子间永久静电示例 |
| `molpy-runtime` | 经验证的 MolPy 原生实现，处理分子图、映射、构象、几何与引擎读写 |

## 验收

在本目录执行。第一步只需 Python 3.12 标准库，检查 410 个文件。完整复核请使用 Linux x86-64、glibc 2.35 以上、Python 3.12、兼容的 CPU 版 PyTorch 及支持 MOLECULE 的 LAMMPS。

```bash
python -ISB quickcheck.py
python -m pip install -r general-ff-classical/requirements.txt
python -B quickcheck.py --lmp lmp
```

第二项命令适用于新环境。最后一项在临时目录重建乙醇、装配混合物，另跑有效点电荷示例。三个单点的势能应分别为 10.8707045144、−49.4924113256 和 −0.1588309511 kcal/mol。退出后不保留轨迹。

## 生成自己的第一张表

```bash
export PYTHONPATH="$PWD/molpy-runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python general-ff-classical/classical_ff.py build --smiles CCO --example --out ethanol
(cd ethanol/native && lmp -log none -in system.in)
```

使用新的输出路径。默认选第 140 轮 `spice` 和 `internal`。偏重扭转扫描可选第 144 轮 `--readout joint`。两种投影 `gaff2`、`opls-aa` 仅匹配函数形式，转换有损。

**使用边界**　经典势只覆盖固定拓扑、显氢后 2–80 个原子、无原子形式电荷、闭壳层、每原子最多四个邻居的指定小分子。B、Si、氧化硫仍用 LJ 初值。示例为非周期单点。独立静电表不可叠加到经典势上。未验证通用凝聚相、离子或反应体系。
