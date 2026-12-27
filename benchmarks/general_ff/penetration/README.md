# 15 · 用同一次静态预测恢复近场电荷穿透

配套规格 `.claude/specs/general-ff-15-penetration.md`。按已有 B5-all 冻结权重导出物理单极、核心电荷和最外层电子云指数。`penetration=false` 只输出点电荷，`true` 加价层穿透，两者都不引入永久多极或诱导。原生示例限制为显氢映射的 H/C/N/O/S/Cl 中性闭壳层小分子，每个单体 3–23 原子，分子内图直径至多 3 条键。输入必须指明所有开关。不能将 B7-S 的有效单极与本云模型混用。

## 随包重放

以下从 `general-ff-15-experiment.zip` 解压根目录运行。Python 3.12，PyTorch CPU、NumPy、SciPy、mpmath、[配套的 MolPy](../MOLPY.md)。采用与训练相同的化学图和特征代码。`native-readme.md` 说明引擎输入。原生回放需带 AMOEBA 包的 LAMMPS 22 Jul 2025 Update 4，设置 `LMP` 为其可执行文件绝对路径。若依赖动态库另设置 `LIBDIRS` 为所需库路径列表。

```bash
set -eu
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/src/response:$PWD/src/amoeba:$PWD/src/scaling:$PWD/src/routed${PYTHONPATH:+:$PYTHONPATH}"
python src/penetration_report.py . checked.json --high-precision
cmp checked.json analysis/penetration.json
python src/native_spherical.py inputs/pair-90/cloud/forward/request.json runs/b5all/model.pt new
cmp new/system.prm inputs/pair-90/cloud/forward/system.prm
python interface/tests/general_ff/native_penetration.py export . runs/b5all/model.pt rebuilt
diff -rq inputs rebuilt
python interface/tests/general_ff/native_penetration.py replay rebuilt "$LMP" rerun.json --workers 4 --library-path "${LIBDIRS:-}"
cmp rerun.json analysis/native.json
python -m pytest -q interface/tests/general_ff/test_penetration.py
```

单独导出一个请求时 `new` 只包含初始构型。可加 `--tables-only` 单独保留参数。批量回放时由试验驱动器写入其余 17 个构型。所有动力学引擎调用位于 `interface/tests/general_ff`。跨机器、版本的二进制和舍入可能变化，比较时应先确认 SHA 与环境，再用规格中的数值范围核对。

## 核验数据

- `analysis/penetration.json` 中 `scan` 为新增 91 对的独立 RHF 冻结密度参考。`external` 为 [Splinter](https://doi.org/10.6084/m9.figshare.22196992.v1) 的事后分析。`stats.native` 使用与 HIPPO 文件一致的网格价层参数，整批外部数据用解析式计算。实际原生验收为新扫描的 6,552 次单点。两者不混合。`analysis/sites.json`、`density` 和 `dimer` 保留独立检查所需数据。
- 重新计算扫描参考时，把 `probes` 复制进新目录，使用 PySCF 2.15.1 环境运行 `python src/frozen_coulomb.py 新目录 --workers 12 --threads 1`。保留相同的几何、基组、线程、程序及数值库。独立取向面板来自 `python src/pair_panel.py 14的inputs目录 面板目录`，只读取几何、映射和名称。
- 若重算所有外部逐构型能量，另外需要 10 的完整训练产物和 11 的 `interaction` 树及经 11 核验的原始分块缓存。将新目录设为 `RUN`，10 的根目录设为 `TRAIN`，11 缓存设为 `CACHE`。创建 `$RUN/analysis`，在完成前述量化后依次运行 `python src/penetration_sites.py "$RUN" "$TRAIN"` 和 `python src/penetration_eval.py "$RUN" "$TRAIN/interaction" "$CACHE" --workers 10`。随包提供逐例结果，可直接做统计和高精度核对。原始大库和 GPU 训练数据不随包分发。
- 近场只比较永久静电分量，过度吸引与外推风险详见配套规格。后续周期实验验证原生求和、排除和短时数值稳定性。
