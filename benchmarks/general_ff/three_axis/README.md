# 永久静电表第二版补充说明

沿用第一版的输入、权重和命令。新导出器对三个等价邻居的 THREE 局部轴使用连续的法向和幅度。已提供的新包对其他局部轴沿用原处理。图轴表出现 `multipole-mnx-three-c2` 时，必须使用本版的 AMOEBA 源码扩展。原版 LAMMPS 仍可读取 `--engine stock` 生成的刚体投影。原来以 `multipole-mnx-three` 写出的引擎文件保持旧语义。要复用已有拓扑表，直接用下方 `--from-tables` 重新装配。

**限定用途**　这项修改消除了过平面时的数值跳变。现有物理电荷和中心偶极幅度仍可能给出错误方向。尤其是三氟化氮和三氟化磷在非共面探针上存在明显的总偶极反向。不能根据此次力与能量的内部一致性认定这些分子的物理参数可靠。保留原模型，研究选项不自动进入完整势。

## 一张表复算四个构型

示例是合成的氨与水，固定键长并改变氢相对于氮的高度。已有的 `inversion/saved` 包含这两张分子图的静态参数，不需要模型权重。任一调用只装配指定几何。原版引擎输入可在 `inversion/stock-plane` 直接运行。

```bash
(cd inversion/stock-plane && lmp -in system.in)
python permanent_ff.py --from-tables inversion/saved --geometry inversion/up.json --engine graph --out raised
python permanent_ff.py --from-tables inversion/saved --geometry inversion/plane.json --engine graph --out flat
python permanent_ff.py --from-tables inversion/saved --geometry inversion/down.json --engine graph --out lowered
cmp raised/system.prm flat/system.prm
cmp lowered/system.prm flat/system.prm
```

用本版扩展编译后，进入每个输出目录执行 `"$LMP" -in system.in`。参考相互作用能依次为 +0.0570243、+0.3406535 和 +0.5605666 kcal/mol。`inversion/saturated.json` 对应 −0.3110882 kcal/mol。原版刚体使用时更换几何后须重新装配。图轴版本允许由同一份多极表在引擎中复算不同位置。这里只验证零步静电和固定表的多帧导数。

## 与第一版的构建差异

使用下方通用说明中的独立源码副本和构建命令。第二版会复制三个头文件。新关键字的局部 z 槽存储图模型输出 m。由三个单位键向量 u、v、w 得 n = unit((u − v) × (w − v))，s = n·(u + v + w)。将 s 截断到 [−1, 1] 得到 x。引擎将 m 乘以 (15x − 10x³ + 3x⁵)/8，作为沿 n 的偶极。四极保留原来的轴向标量，轴取 n。原生力包含幅度变化对三个方向及其单位化的导数。方向重合、未支持的周期、极化分支会被拒绝。
