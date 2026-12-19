# 固定构象有机分子的周期高阶导表

本工具为 B8-M R1 的 61 离线包增加一个独立入口。支持中性、显式标氢的刚体模板，包括键图直径超过三条键的分子。表内含电荷、可选永久矩、可选互极化和相配的短程项。只在导表时用模型，LAMMPS 逐步执行原生势和积分。短程实验表和这组人为构造的小盒用于核对工程实现。没有拟合柔性有键参数或平衡溶液性质。

## 已导出的输入

直接解压 `general-ff-74-box.zip`。原生重放无需权重、Python 或插件。示例用原版 LAMMPS 22 Jul 2025 Update 4，启用 AMOEBA、RIGID、MOLECULE 和 FFTW。保留周期盒、特殊邻居和两个独立的表邻居列表。重现本包数字时使用单进程、单线程及同一构建。不同 FFT 或编译选项可造成末位差异。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1
(cd native/ether-P2 && lmp -in system.in)
(cd native/butane-S2 && lmp -in system.in)
```

也可在空的输出目录用 MolPy 0.20.1 启动 LAMMPS。脚本会读回热力学量和轨迹，检查单点与步数，并列出同随附参考日志的最大热力学差值。

```bash
python run_with_molpy.py native/ether-P2 reproduced --lmp /path/to/lmp
```

`native` 包含丁烷和二乙醚各两份刚体与两份水的十套输入。不同后缀对应不同开关。每次运行 128 步，步长 0.1 fs，初速度仅包含平动。`deck.json` 中 `files` 标识五个原生文件。`request.json` 是原始请求，`inference.json` 记录网络、元素和切分，`parameters.json` 是有单位的完整表，`charges.tsv` 给出每个原子到模板位点的对应。`reference.log` 与 `report.json` 供核对。

|后缀|短程|永久最高阶|互诱导|
|---|---|---|---|
|P0|30A|单极|开|
|S1|30A|偶极|关|
|P1|30A|偶极|开|
|S2|60A|四极|关|
|P2|60A|四极|开|

所有设置都启用单极穿透。30A 在零阶下拟合，升到一阶用于检验开关。60A 在二阶下拟合。S 和 P 的系数各自学习，切换配置须重新导表。若只想向已有柔性力场写入电荷，使用 61 的 `charge`。静态单极周期表用 61 的 `box`，设 `permanent_rank=0`、`polarization=false` 并配 30A 或 27A。仅有静电、没有排斥的设置不能用本入口推进轨迹。

## 新体系

先在另一个目录 `../tables61` 解压 `general-ff-61-tables.zip`。核对原包的 `SHA256SUMS`，使用其 README 列出的 CPU 依赖。`box74.py` 也接受显式的 `--base` 路径。示例在本包根目录运行，输出目录必须尚不存在。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python box74.py requests/ether-P2.json --plan
python box74.py requests/ether-P2.json --slice selected
python box74.py requests/ether-P2.json --weights selected --out cell
python box74.py requests/benzene-S2-point.json --out single
(cd cell && lmp -in system.in)
```

`--plan` 列出所需权重和参数量。`--slice` 只复制需要的元素、阶数和分支。`--weights` 配合 `--base` 的程序即可在另一台 CPU 离线导表。后续新元素或开关可能需要不同分片。`requests` 中另有 45 份单点请求。

- `box_A` 是周期立方盒边长，范围 (24,32] Å。`steps` 为 0 到 4,096 的整数，0 表示单点。`save_every` 为正整数且须整除步数。当前短轨迹检验只覆盖 128 步。设置原生 NVE，不能把短轨迹等同于长时间稳定性验证。
- `templates` 中每条包含唯一的 `name`、显氢映射 `smiles` 和 `copies`。每种模板只列一次，每份坐标按映射号从 1 开始，单位 Å。使用完整、未折回的分子内坐标，跨边界时也保持键相连。所有副本须为同一构象的平移和正旋转。例子的 `velocity_A_fs` 可选，按模板名给每份副本一个质心速度，单位 Å/fs。省略时使用零初速度。
- 仅适用非线性的中性分子，每种模板至少 3 个原子，盒内至少 2 份分子。要求可表示的局部轴、支持的普通同位素原子、分子内全部距离小于 12 Å、最近镜像间距大于 0.45 Å。当前演示只涉及 H、C、N、O、F、P、S、Cl。用户须为目标体系核对覆盖与原生力。输入通过检查不能证明化学精度。
- `PotEng` 是原生总势能。原子键图上相隔四条键及以上的分子内对可贡献径向能，五条键及以上还可贡献永久静电与极化做功场。只扣除刚体的固定自能，保留与周围分子有关的诱导项和周期镜像。最后一行 `Rigid interaction kcal/mol` 已扣除 `interaction.reference_pe`。其他帧可从对应的 `PotEng` 减去相同常数。不得在原子力上扣除此常数。

`index.json` 记录单点和轨迹验证的输入及结果标识。`evidence` 保留逐例误差和筛选证据。每个盒的四份分子只需两次图推理。轨迹运行时为零次。
