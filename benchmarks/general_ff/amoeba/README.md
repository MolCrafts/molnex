# 受限三原子分子的静电分项

适用 O–H₂ 和 S–H₂ 的有限簇，中心原子排在两个氢之前，需满足代码中列出的短程、尺寸和非退化条件。只允许水采用指定外部极化率。非周期。详见 general-ff-12-native-moments.md 及 native-readme.md。单独的静电核不足以构成完整力场。

## 复验

使用解压后的实验包。仅重放所附的可信原生输入。建议在全新副本上运行。环境版本见 environment.json。原生运行无需 Python，独立核对程序需要 Python 3.12、CPU PyTorch 和 NumPy。新导出另需 [配套的 MolPy](../MOLPY.md)。

```bash
sha256sum --check --quiet SHA256SUMS
export PYTHONPATH="$PWD/src/amoeba:$PWD/src:$PYTHONPATH"
export CHECKS="$PWD/interface/tests/general_ff"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LMP=$(command -v lmp)
arm=b5x
python "$CHECKS/native_switches.py" replay "inputs/$arm" "$LMP" local-replay.json
python src/amoeba/native_moments.py "inputs/$arm/water2/r2-p1/base/request.json" "runs/$arm/model.pt" output
cmp output/system.prm "inputs/$arm/water2/r2-p1/base/system.prm"
(cd output && "$LMP" -in system.in)
```

如需在自定义动态库目录运行，重放命令可传 `--library-path`。调用次数统计使用可解析 C++ 方法名的相同原生 LAMMPS 二进制和 GDB。统计过程会启动单独的测试进程，避免将调试开销混入原生运行。固定水极化率、局部多极和适用范围见附带规格。

```bash
python "$CHECKS/native_counts.py" "inputs/$arm" "$(command -v gdb)" "$LMP" local-counts.json
python "$CHECKS/native_switches.py" prepare fresh-inputs "runs/$arm/model.pt"
```

独立物理诊断采用 PySCF 2.15.1。可新建一个目录，复制 qm/geometry.json 后用 `python src/amoeba/finite_field.py 新目录` 重新计算。得到的 pbe0.json 在实验包已有副本。`python src/amoeba/fixture_accuracy.py "$PWD" "$arm"` 会重建该组 accuracy 文件，请在副本运行。其评估是两个几何上的数值诊断。未训练极化网络，也未验证电荷穿透、液态水物性、跨力场相容性或一般有机分子的 AMOEBA 导出。
