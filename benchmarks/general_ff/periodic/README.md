# 16 · 周期体系一次参数化

输入是 MolPy 生成的正交、周期、real 单位、full 风格 GAFF2 文件和带显氢原子映射的模板请求。冻结 B5-all，从每种唯一分子图得到静态电荷，默认点电荷不计算壳层。开启穿透时还生成核心电荷、价层指数和交叉表。给定文件必须使用原来的 LJ 混合、排除和 1–4 缩放，其他格式会拒绝。未启用高阶永久矩和极化。

## 从解压后的实验包运行

Python 3.12，PyTorch、NumPy、SciPy、[配套的 MolPy](../MOLPY.md) 及仓库同版本依赖。`native-readme.md` 给出仅运行 MD 所需的文件。`request` 是原始体系及两个 JSON，`decks` 是引擎直接读取的成品。请不要覆盖旧的输出目录。

```bash
set -eu
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/src/scaling:$PWD/src/routed${PYTHONPATH:+:$PYTHONPATH}"
W=runs/b5all/model.pt
python src/periodic_cloud.py request request/point.json "$W" new/point
python src/periodic_cloud.py request request/cloud.json "$W" new/split --split-control
python src/periodic_cloud.py request request/cloud.json "$W" new/cloud
python src/periodic_cloud.py request request/cloud.json "$W" new/compact --compact
diff -rq --exclude='in.*' decks new
python src/periodic_verify.py decks analysis/static check.json
cmp analysis/compare.json check.json
python src/periodic_contacts.py decks analysis/dynamics contact.json
cmp analysis/contacts.json contact.json
python -m pytest -q interface/tests/general_ff/test_periodic_cloud.py
```

静态核验使用独立最小镜像邻居搜索、键图最短路和 PyTorch 自动微分。`src/molpot/potentials/elec/slater.py` 是从仓库复制的独立闭式库仑核。`--compact` 只改变引擎内部的网格长度，两个目录下的表文件应当逐字节相等。`--split-control` 是拆分类型的对照，只用于核验。`in.static` 和 `in.dynamics` 是附加的验收脚本。

## 原生数值复算

设置 `LMP` 为 LAMMPS 22 Jul 2025 Update 4 的完整可执行文件路径，必要时设置 `LIBDIRS` 指向动态库。下面的独立进程只接收导出的原生输入。驱动器会在新的导出副本添加验收脚本。重跑长轨迹会花费较长 CPU 时间。

```bash
B=interface/tests/general_ff
for arm in point split cloud compact
do
    python "$B/native_cloud.py" static "new/$arm" "$LMP" "verify/static/$arm" --library-path "${LIBDIRS:-}"
done
python src/periodic_verify.py new verify/static verify/compare.json
for arm in point cloud
do
    python "$B/native_cloud.py" dynamics "new/$arm" "$LMP" "verify/dynamics/$arm" --library-path "${LIBDIRS:-}"
done
python src/periodic_contacts.py new verify/dynamics verify/contacts.json
```

`analysis/grid` 保存 3 个筛选构型和穿透末帧、全部成功和失败的网格、5 次交错计时。`analysis/steps` 保存两档网格和两个时间步的原子状态与热力学数据。`step-check.md`、`addendum.md` 记录每项补充的范围和阈值。使用下列命令可从原始轨迹复核，计时请为 `CPU_ID` 指定一个本机允许的处理器编号。

```bash
python "$B/native_grid.py" select decks analysis/dynamics "$LMP" verify/grid --library-path "${LIBDIRS:-}"
python "$B/native_grid.py" holdout decks analysis/dynamics "$LMP" verify/grid --library-path "${LIBDIRS:-}"
taskset -c "$CPU_ID" python "$B/native_grid.py" timing decks analysis/dynamics "$LMP" verify/grid --library-path "${LIBDIRS:-}"
python "$B/native_grid.py" check decks analysis/dynamics "$LMP" verify/grid
python "$B/native_cloud_steps.py" decks verify/grid "$LMP" verify/steps --library-path "${LIBDIRS:-}"
```

坐标、版本、随机种子、邻居表顺序、浮点环境和精度均影响复现。先核对静态量和输入哈希，换机器后不能要求轨迹或壁钟时间逐项相同。高精度原档与缩表的区别见 `general-ff-16-periodic.md`。
