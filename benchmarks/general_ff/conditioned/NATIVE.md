# 原生静态电荷示例

这个示例将同一张 B8-M-G 有效电荷表用于 7,800 个原子、1,000 份分子和 4 个模板。每种模板使用同一套参考构象生成的参数。此包没有模型、Python 或引擎二进制。积分时无需调用网络。这里只展示已验证的读表接口。转移到其他构象或别的体系时应另做验证。

在解压根目录执行，要求本机有支持分子拓扑、长程静电和相应势函数的 LAMMPS。验证版本为 22 Jul 2025 Update 4。两份文件夹内的输出文件会由 LAMMPS 创建。

```bash
sha256sum --check --quiet SHA256SUMS
(cd direct && lmp -in in.compare)
(cd include && lmp -in in.compare)
(cd include && lmp -in in.dynamics)
```

- `direct/system.data` 已包含导出的电荷，读取后无需再次设置。通常选这一种。
- `include/system.data` 保留原始电荷，必须运行配套的 `in.compare` 或 `in.dynamics`。两份输入均在 `read_data` 后使用 `include charges.in`。勿直接用原始数据文件计算。
- `in.compare` 固定坐标并运行单点，向 `out.dump` 写出逐原子电荷、坐标与力。`in.dynamics` 从同一初始盒开始，先最小化，再在 0.25 fs 下分别跑 4,000 步 NVT 和 4,000 步 NVE。单点使用 Ewald，短轨迹用 PPPM，不应横跨两套精度直接比较能量。
- `records/charges.tsv` 列出每个 ID 的元素、电荷、模板、拷贝和映射编号。`records/templates.json` 中的 `q_e` 是写入的电荷，`graph_q_e` 是图对照。`records/request.json` 完整保留参考坐标与映射。`export.json` 是导出收据，`verification.json` 是原生验收记录，`bound.json` 是直接写入记录。

检查结果仅适用于随包文件。使用 real 单位，原子 ID 连续，盒中键、排除、1–4、短程和长程方案固定。没有为其他 LJ、压强、密度或长时间能量守恒给出保证。请勿按原子数相同直接套用这里的参数。
