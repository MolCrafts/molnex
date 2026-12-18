# 13 · 稀有元素、较大分子和二价离子

独立的气相单点复算和静态参数表诊断。面板来自 [THEMol MBIS](https://huggingface.co/datasets/ByteDance-Seed/THEMol) 留出侧，含 160 条、160 个骨架。保持源几何，独立生成 PBE0 探针和偶极。样本按十组等量挑选。请把本组与 10 的主测试区分。二价阴离子全部显示正的最高占据轨道能，不可据此认定孤立气相中的稳定性。具体数值和风险见同包 `general-ff-13-transfer.md`。

## 解压后复核

`probes` 存量化结果和原始面板，`analysis` 存七组电荷、指标、分组及重算结果。`route` 内的 `probes` 属于 10，供独立核对来源。四个冻结模型、分片、训练记录和校准证据足以重建评分。本轮未拟合参数。

```bash
set -eu
sha256sum --check --quiet SHA256SUMS
export PYTHONPATH="$PWD/src:$PWD/src/scaling:$PWD/src/routed${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/audit_challenge.py .
mkdir -p rebuilt/analysis
cp -R probes rebuilt/
python src/challenge_report.py rebuilt route
diff -rq analysis rebuilt/analysis
python -m pytest -q interface/tests/general_ff/test_challenge.py
```

`audit_challenge.py` 仅需 NumPy。完整重建使用 Python 3.12、PyTorch、NumPy、SciPy、[配套的 MolPy](../MOLPY.md)、h5py 和与主仓库一致的 molnex 环境。维持已冻结的参考文件和版本才能逐字节核对。不同平台有舍入差异时可先核对数据摘要，再逐例比较误差。

## 重算量化参考

在独立的 PySCF 2.15.1 环境下，用 `mkdir fresh` 后复制 `probes/panel.json`、`probes/selection.json` 和 `probes/points.npz` 到 `fresh`，运行 `python src/challenge_qm.py fresh --workers 9 --threads 4`。这会启动最多 36 条 CPU 线程，内存需求较高，机器资源不足时请降低并发。缺失或失败的分子应保留原身份。已有参考文件会走缓存。改变数学库或并行度时，不应依赖逐字节一致性。重算前需要明确区分本轮发布的原始参考和另行生成的参考。

若要从原始源数据重新选取分子，`src/challenge_panel.py` 依次接受目标运行根目录、09 完整运行、10 完整运行和原始 THEMol 分片目录。原始分片不在压缩包内。
