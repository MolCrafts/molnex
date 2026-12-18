# 柔性小分子的原生多极导表

此扩展从显式氢映射图一次性导出 R1 的非键参数，并接收宿主提供的谐振键与角。相同映射图的不同分子副本可以有不同的键长和键角。每步由 LAMMPS 原生更新局部坐标轴、求解互诱导、计算力和积分。没有在线网络或 Python 力回调。模型不预测成键项。

## 运行已经导出的轨迹

解压 `general-ff-76-flexible.zip`，在包根目录核对清单。使用原版 LAMMPS 22 Jul 2025 Update 4，包含 AMOEBA、MOLECULE、FFTW。实测为单进程单线程。运行原生输入不需要 Python、权重或 MolNex 插件。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1
(cd native/chloromethane-P2-256 && lmp -in system.in)
(cd native/chloromethane-P2-512 && lmp -in system.in)
```

也可在一个尚不存在的目录通过 MolPy 0.20.1 启动同一个 LAMMPS，再用 MolPy 读回并比较热力学表。相同的构建、线程数和平台上还可逐字节比较坐标、电荷和受力。

```bash
python run_with_molpy.py native/methane-S2-256 result --lmp /path/to/lmp
cmp result/frames.dump native/methane-S2-256/reference.dump
```

`native` 有两组混合盒，各两份水和两份甲烷或氯甲烷，均为 28 Å 周期立方盒，16 个原子。后缀 256 表示 0.05 fs × 256 步，512 表示相同总时长内以 0.025 fs 运行 512 步。每条 12.8 fs，含初态共九帧。`PotEng` 是包含键角的总势能。`E_mol` 等于 `E_bond` 加 `E_angle`。这些分子的任意两原子至多隔两条键，原生分子内非键和周期镜像处理不需要再扣刚体内能常数。

|设置|最高永久阶|互诱导|短程表|
|---|---|---|---|
|P0|单极|开|30A|
|S1|偶极|关|30A|
|P1|偶极|开|30A|
|S2|四极|关|60A|
|P2|四极|开|60A|

五档均启用单极穿透，随开关使用各自的短程表。30A 在零阶下拟合，切到一阶用于核对开关。`parameters.json` 记录每张表的物理量、哈希、局部轴、谐振项及副本。`charges.tsv` 逐原子给出模板、映射号和 q。`deck.json` 标识五个原生输入。`request.json` 是可读的完整请求。

## 用自己的体系导表

另将 `general-ff-61-tables.zip` 解压到 `../tables61` 并验证该包哈希，按其 README 准备 CPU 依赖。也可显式传 `--base`。在本包根目录执行以下命令。新输出目录必须还不存在。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python flex76.py requests/chloromethane-P2-256.json --plan
python flex76.py requests/chloromethane-P2-256.json --slice selected
python flex76.py requests/chloromethane-P2-256.json --weights selected --quick --out cell
python flex76.py requests/water-S2-point.json --out water
(cd cell && lmp -in system.in)
```

`--plan` 列出所需的 R1 元素分片和物理分支，`--slice` 只复制所选权重。同一种模板只推理一次。`--weights` 指向分片目录时只需父包代码和清单。`--quick` 调整求解设置，不改权重或成键参数。默认 64³、8 阶，互极化容限 10⁻¹⁰。包内 14 条轨迹使用经前置单点核验的 36³、7 阶、10⁻⁶。新几何应先核对数值精度和原生受力。`requests` 中另有 25 个严格设置的单点输入，含水、甲烷、氯甲烷、硫化氢和四氟化碳。

- `templates` 每项需唯一 `name`、带完整原子映射的 `smiles`，以及按映射号从 1 起排列的 `copies`。坐标为 Å，每份副本给出分子内部未折回的坐标。`velocity_A_fs` 可选，按模板名、份数、原子序、三分量给 Å/fs，省略时全零。
- `harmonic` 按模板名列出完整的 `bonds` 和 `angles`。键行 `[i, j, K, r0]` 中 K 为 kcal/(mol·Å²)，r0 为 Å。角行 `[i, j, k, K, θ0]` 中 j 在中心，K 为 kcal/(mol·rad²)，θ0 输入为度。两个能量函数均为 `K (q − q0)²`，角差用弧度。不能重复输入正反两条，已含二分之一因子的系数可直接传入。
- 限中性闭壳层单键分子，有一个中心原子和至少两个只与中心相连的端点。需提供全部键和相邻键的所有夹角。局部帧支持无固有矩、单轴、先 z 后 x 和角平分线。不能表达的帧或近共线输入会被拒绝。没有 1–4 缩放、约束、环、扭转、面外项或交叉项。不能直接将该入口用于任意有机分子、离子或水溶液物性预测。
- `box_A` 为 (24,32] Å。`steps` 为 0 至 4,096 的整数，0 为单点。`save_every` 正整数且整除步数。`timestep_fs` 取 0.05 或 0.025。实际检验的短轨迹只到 512 步，不能据此认定长时稳定。
- 示例只借用了本机 AmberTools `gaff2.dat` 的相应键角条目作为宿主输入，未取用其非键参数。新组合的化学精度需另行评估。`evidence` 保留了单点和存帧的显式 Ewald、位移差分、合力及力矩等检查。
