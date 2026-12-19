# 729 个水分子的 LAMMPS 复现输入

两份示例均为 26A 的实验性刚体水盒，使用相同的初始位置、速度与盒子。S 为带穿透修正的静态非键表，P 为带 AMOEBA 互诱导的非键表。它们各自拟合了短程系数。输入文本已就绪，无需 Python、模型文件或 GPU。LAMMPS 需要 RIGID、KSPACE、MOLECULE 等相关包，P 还需要 AMOEBA。测试版本为 22 Jul 2025 Update 4 和 MPICH 5.0.2。并行运行使用与 LAMMPS 兼容的 MPI 启动器。

先校验文件。进入所选的目录后从初始状态执行 64 步 1 fs 的刚体 NVT。以下以 S 和 P 各运行一次为例。

```bash
sha256sum --check SHA256SUMS
(cd S && OMP_NUM_THREADS=1 lmp -in system.in)
(cd P && OMP_NUM_THREADS=1 mpiexec -n 4 lmp -in system.in)
```

`log.lammps` 为引擎记录。`frames.dump` 与 `oxygen.dump` 在第 0、64 步输出。`reference` 里的编号依次为模型、轮次与 MPI 进程数，0 为预检，1 至 3 为计时。每个目录包括原始日志、输出和哈希，通用输入只在根目录下的 S 或 P 留一份。`measure.json` 给出 24 次运行的计时和数值偏差。浮点并行加总顺序会影响末位。两次短例用于核对启动与数值，密度是输入，不能据此推断平衡液体性质。
