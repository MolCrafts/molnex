# 17 · 分子对总相互作用

从 16 的实际周期表复用 GAFF2 类型、LJ 系数、物理单极和价层参数，从 10 的周期文件复用 B7-S、B7-E。原始表保留。所有相互作用都只在两个片段之间计算。非周期输入只用于单点，省略分子内项。详见同包 `general-ff-17-matched.md`。

## 使用压缩包

以下从解压根目录执行。`source/blocks` 为 11 审计后可与四个模板匹配的全部三组几何，`source/components.json` 为原始头信息中的 4 组 SAPT0 分量，`source/history` 为与 11 和 15 对照的对应记录。`analysis` 中 `mapping.json` 是全部等价映射检查后的唯一参数分配，`476.npz` 等是解析能量和力，`report.json` 是分组结果。`native` 目录保存 15 组 LAMMPS 输入、日志和 2,200 次单点数值。

```bash
set -eu
sha256sum --check --quiet SHA256SUMS
python src/matched_report.py . checked.json
cmp analysis/report.json checked.json
```

以上只需 Python 3.12 与 NumPy。独立生成解析值需另有 PyTorch、SciPy、[配套的 MolPy](../MOLPY.md)。使用同版本 LAMMPS 22 Jul 2025 Update 4 做原生核对。设 `LMP` 为可执行文件绝对路径，若需要设置 `LIBDIRS` 为动态库目录列表。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p rebuilt/analysis
cp -R source rebuilt/
python src/matched_pairs.py rebuilt
cmp analysis/records.json rebuilt/analysis/records.json
cmp analysis/mapping.json rebuilt/analysis/mapping.json
python interface/tests/general_ff/native_matched.py rebuilt "$LMP" rebuilt/native --library-path "${LIBDIRS:-}"
cmp native/checks.json rebuilt/native/checks.json
python src/matched_report.py rebuilt rebuilt/analysis/report.json
diff -rq analysis rebuilt/analysis
python -m pytest -q interface/tests/general_ff/test_matched_pairs.py
```

只有 `cloud` 需要表文件。单独运行时复制对应目录到可写位置，再把 `source/box/tables` 复制为该目录下的 `tables`。运行 `lmp -in system.in`。每次运行前使用新目录，轨迹采用追加写入。原生表项记录在 vdW 能量栏中，报告已重组。跨编译版本的二进制标识、数值舍入和线程行为可能变化。

## 数据来源

[Spronk 等，Splinter v1](https://doi.org/10.6084/m9.figshare.22196992.v1) 在 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 下提供。作者对字段的说明见[论文表 6](https://www.nature.com/articles/s41597-023-02443-1#Tab6)。本包筛取匹配单体和对应构型，重排为 JSON 和 NumPy 表，增加静态参数、重算力与分析。若需从原归档复核源分量，在前述重建目录使用 `python src/matched_source.py rebuilt /原始数据/dimerpairs.3.tar.gz`，再与 `source/components.json` 比较。该命令会核对完整文件 SHA256、分子顺序、元素、几何和已有参考字段。

本次比较只含乙醇与乙醇、乙酸根或二甲醚的几何。按总能正负分组属于补充分析。所有原始强压缩构型保留，不能将全体平均数当成平衡态势能误差。
