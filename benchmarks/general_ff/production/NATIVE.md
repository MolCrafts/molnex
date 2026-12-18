# B8-M-R1 · 预导出的 LAMMPS 原生输入

本包只含静态参数、输入文件和复核记录，不加载 PyTorch。使用 real 单位，点电荷单位为 e，距离为 Å，能量为 kcal/mol，时间为 fs。多极和极化文件遵循对应引擎格式。复核环境为 LAMMPS 22 Jul 2025 Update 4，具体功能需要相应的 KSPACE、AMOEBA 等组件。

以已有的 7,800 原子体系为例，从解压目录运行下面的单点和短时动力学输入。

```bash
cd effective/native
lmp -in system.in
lmp -in in.dynamics
```

若要复核把电荷表读入原始拓扑的路径，在 `box-table-effective/native` 中运行 `lmp -in in.compare`。该脚本在读入原始数据之后加载 `charges.in`。物理单极的对应目录为 `point` 和 `box-table-point`。`cloud` 与 `compact` 使用带穿透修正的周期静电势和不同长度的表。请保留所有相对路径。

`table-effective` 和 `table-point` 是用于其他原子 ID 的独立电荷表示例，不能直接应用到大盒子上。每份 `export.json` 标明分子请求、实际权重来源和输入文件。`records` 中是逐原子电荷、图模板或其他离线审计信息，`native` 只放引擎要用的文件。引擎无需网络权重。

其余七组输入仅测试各自支持的非周期静电分项、局部轴和响应。带极化的例子由引擎求解诱导。短时积分与单点重放用于核对实现，不能证明长时间稳定性、物性精度或通用周期多极力场已经可用。详情见 [RESULTS.md](RESULTS.md)。
