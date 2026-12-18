# 单独导出冻结密度库仑相互作用

和 `general-ff-offline-kit-v3.zip` 配合使用。B8-M 对每个分子图离线求一次参数。每对分子只选择一种物理量，导出的 LAMMPS 输入不包含神经网络。当前入口只做已知中性二聚体的气相零步计算。

| 模式 | 计算内容 | 模式专用权重 |
| --- | --- | --- |
| J | 72A 永久多极到四极及穿透，加独立拟合的接触库仑修正 | 114J，共享投影、所选元素中心与无序元素对块 |
| S | v3 静态完整非键相互作用 | 78A 静态短程表 |
| P | v3 互极化完整非键相互作用 | 78A 互极化短程表和极化参数 |

**三个输出互斥。** J 已包括整套冻结密度静电贡献。将它叠加到 S 或 P 会重复计入相互作用。J 不能用作点电荷、单体电势、极化输入或液体总势。S 和 P 没有启用新增接触修正。若只需要有效点电荷，使用 v3 原来的低阶入口。

## 从解压目录运行

准备 Python 3.12、PyTorch CPU、NumPy、SciPy 和 [配套的 MolPy](../MOLPY.md)，版本与 v3 一致。将两个压缩包解到各自的空目录。以下命令在本扩展的根目录执行，假定 v3 在相邻的 `kit-v3` 目录。输出路径必须不存在。

```bash
sha256sum --check --quiet SHA256SUMS
KIT="$(cd ../kit-v3 && pwd)"
(cd "$KIT" && sha256sum --check --quiet SHA256SUMS)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python contact.py --kit "$KIT" J requests/case-2599.json --plan
python contact.py --kit "$KIT" J requests/case-2599.json --slice selected-J
python contact.py --kit "$KIT" J requests/case-2599.json --weights selected-J --out example-J
(cd example-J && lmp -in system.in)
```

用 `S` 或 `P` 替换模式时，为每个模式分别切出新目录，不能混用子网。选定模式后也可省略 `--slice` 和 `--weights`，直接用 `--out`。计划中 `retained_r1_parameters` 只统计保留的 R1 部分。2599 用到 H、C、N 三种元素，R1 保留 18,812,684 个参数，J 的对称径向读出保留 420 个独立系数，另有 2,816 个固定环境投影和中心数值。原始 24 通道读出有 1,200 个独立系数。

LAMMPS 需支持 AMOEBA、KSPACE、MOLECULE 和 table。本轮用 30 Sep 2026 版单进程复核。`system.in` 只执行 `run 0`，日志末尾的 `Rigid interaction kcal/mol` 已扣除两侧孤立参考能。原子编号依次对应两张图的映射顺序。`parameters.json`、`inference.json` 和 `deck.json` 是可核对的元数据，原生计算只需要 `system.in` 及其引用的文件。`--compact` 可在导表时拆分去重后的径向曲线，减少 LAMMPS 的文本扫描。需要接入单独的图局部轴扩展时请保留默认未压缩格式。

## 输入范围

示例仅含坐标和带显式氢、连续原子映射的 SMILES，不含参考标签。`molecules` 为两个对象，每个对象只有 `smiles` 和按映射顺序的 `xyz`，单位 Å。顶层另外两个字段必须是 `"profile": "gas16"` 和整数 `"steps": 0`。不接受其它字段。保留示例坐标精度。

- J 限两张不同的已登记刚性模板。511 张模板各含 10–17 个原子，仅含 H、C、N、O、F、P、S、Cl。映射检查绑定带键图、两两距离和有向体积符号，距离按 10⁻⁵ Å 取整，体积符号在 10⁻³ Å³ 内视作零。旋转和平移、图和坐标一致的重排可用。近取整边界或受截断的坐标可能被拒绝。摘要只供固定模板核验，不能代替新化学空间的验证。
- 两分子间最近距离至少 1.40 Å，所有跨分子原子对的距离与两半径之和的最小比值在 [0.60, 1.32) 内，还须符合 v3 的有限体系距离限制。S 和 P 继承 v3 的输入约束，无需读取或安装 J 专用权重。
- `--axes auto` 默认对原生 AMOEBA 无法直接表达的位点使用刚体投影。`inference.json` 中 `axes.projected` 非空时，只可比较刚体能量、片段合力和力矩。若必须逐原子复现原始图导数，可用 `--axes graph` 使原版拒绝此类表，或对默认导出的表使用 `general-ff-graph-frames.zip` 中的独立转换工具和匹配的扩展引擎。

这些结果只说明推理、权重选择、表和引擎的一致性。未验证生产液体、未知分子或柔性轨迹精度。
