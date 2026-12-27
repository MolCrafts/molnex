# 用 LAMMPS 运行 729 个刚性水分子的周期互诱导

本目录含 B8-M R1 与 26A P 已导好的参数。原子、键、坐标、初速度在 `system.data`。位点与极化率、求解选项、短程径向函数分别在 `system.prm`、`system.key`、`system.table`。运行只需 LAMMPS。无需加载网络、安装 MolNex 或使用自编积分器。已测试 LAMMPS 22 Jul 2025 Update 4，含 MOLECULE、KSPACE、RIGID、AMOEBA，单进程、单线程、本机构建、FFTW3。`lmp -h` 可检查安装的包。

## 直接使用 LAMMPS

解压到新目录，先核对文件。短例与长例分别使用单独的工作目录。复核命令使用 Bash，执行后可看 `log.lammps` 中循环时间、温度与能量。短例每 64 步输出一行，初态加 4 行。日志在 `reference/pilot.log`。

```bash
sha256sum --check SHA256SUMS
mkdir trial
cp system.{data,prm,key,table} pilot.in trial/
(cd trial && OMP_NUM_THREADS=1 lmp -in pilot.in)
```

长例 65,536 步，时间步长 1 fs。单核可能需要十几小时。每 8,192 步交替输出二进制重启文件，每 256 步保存氧坐标，每 4,096 步保存全部原子坐标、速度和受力。

```bash
mkdir main
cp system.{in,data,prm,key,table} main/
(cd main && OMP_NUM_THREADS=1 lmp -in system.in)
```

默认使用种子 137。`velocities/1137.data` 和 `velocities/2137.data` 是另外两份完整初态，需要在新的工作目录中复制为 `system.data` 后再启动。三组输入的拓扑、坐标与参数相同。

## 可选的 MolPy 入口

安装 molcrafts-molpy 0.20.1 和 NumPy。用 LammpsEngine 运行同一短例，读取原生日志，输出每列相对参考日志的最大偏差，详见 `trial-molpy/pilot.json`。工作目录必须尚不存在。若 `lmp` 已在 PATH 上可省略 `--lmp`。

```bash
python run_liquid_pilot.py --lmp /path/to/lmp --out trial-molpy
```

## 如何解读

- 原生 `fix rigid/nvt molecule` 负责积分与温控。使用 298.15 K 和给定的 997 kg/m³。初态远离平衡，最初数百步会升温。短例用于工程核验。不同二进制或并行方式可能产生轨迹差别，不能按长时轨迹逐字节相同来要求异平台的可复现性。
- `pair_style hybrid/overlay` 中 AMOEBA 负责永久单极和互诱导。`c_parts[4]`、`c_parts[5]` 是相应能量。两套原生样条表实现穿透修正、短程排斥和阻尼色散。保留两个独立样条实例和 0.36、0.37 Å⁻¹ 两个分裂参数。改成单表或相同参数可能使此版本上的能量或力失真。
- `v_pcom` 使用引擎输出的质心动能、维里与外力计算分子压力。`Press` 是引擎原始压力，初始步的刚体设置值不能作热力学估计。`reference/pressure.json` 含两套固定几何的有限差分压力与网格检查。
- 无柔性有键能、永久高阶多极或长程色散补偿。仅作数值与液态水迁移诊断。没有对该水体系专门拟合。不要把给定密度当成预测。
