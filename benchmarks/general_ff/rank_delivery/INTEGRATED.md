# B8-M 离线导表工具

这个目录用于在 CPU 上处理一个给定的 MD 体系。先选模型和物理项，然后按元素取权重。相同模板复用一次图计算。交给 LAMMPS 的文件中只有数值参数、拓扑和原生势指令，积分过程中没有模型回调。运行高阶项需要支持 AMOEBA 等所选势的 LAMMPS，本包中的 MolPy 入口负责调用引擎和读取轨迹。

## 先跑一个例子

在解压后的根目录执行。导表用 Python 3.12、PyTorch CPU、NumPy、SciPy 和 [配套的 MolPy](../MOLPY.md)。完整环境版本在 [基础包说明](README-61.md)。运行阶段可只用 LAMMPS，也可以让 molcrafts-molpy 0.20.1 启动它。以下两种运行方式请选择一种。所有导出目录都要用新的路径。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ff.py flexible requests/chloromethane-P2-256.json --plan
python ff.py flexible requests/chloromethane-P2-256.json --slice chosen
python ff.py flexible requests/chloromethane-P2-256.json --weights chosen --quick --out example
(cd example && lmp -in system.in)
# 或从本目录执行
python run_export.py example result --lmp /path/to/lmp
```

`--plan` 列出该体系采用的文件和参数量。`--slice` 物理复制子集，可在另一台 CPU 上结合代码导表。`--out` 从原权重或已裁剪权重导出结果。有 `deck.json` 的请求可以交给引擎。`inference.json` 记录图调用数、选择的元素和导出设置。请只运行自己生成或已核验来源的原生输入。

## 用原生局部轴计算单点原子力

有限簇的 `cluster` 和带坐标的 `electrostatics` 在 `steps=0` 时优先写入网络指定的局部轴。相同的多极矩投影到任意两条键上，可能保留刚体的能量、合力和力矩，同时改变各原子间的力分配。需要逐原子力时用 `--axes graph`。

```bash
python ff.py cluster requests/cluster-60A-point.json --axes graph --out rigid-point
python run_export.py rigid-point rigid-result --lmp /path/to/lmp
```

示例须为零步输入。支持无方向、单一 z 轴、依次 z 与 x 两轴以及角平分线。零阶请求无永久多极矩，沿用原输出。默认 `--axes auto` 对没有稳定原生表示的位点保留旧刚体投影，并在 `inference.json` 的 `axes.projected` 逐一列出全局原子 ID。若列表非空，该表的动力学解释仅限刚体合力与力矩。严格模式 `--axes graph` 遇到这些位点时报错，不创建目标目录。`--axes projected` 可以复现旧表。三个选项只用于有坐标的有限体系零步导出。使用 `--compact` 时同样有效。

只保留到偶极时，两个等价邻居的方向差不再参与 PAIR 位点的偶极，可直接写 z 轴。LINE、NORMAL 的偶极恒为零，写无方向。二阶仅在对应系数严格为零时作同样处理。`axes.reduced` 列出这些精确变换。其他二阶 PAIR、LINE、NORMAL 及不稳定轴仍遵守上面的刚体限制。几乎共线的 z 和 x 引用会导致不稳定的导数，请先检查构型。

统一入口保留原子 ID 和文件布局。周期、积分、已有体系写电荷与纯位点请求沿用原路径。修正只涉及局部参考系，不会改变权重、短程拟合或物理项开关。

## 按用途选入口

| 入口 | 示例请求 | 覆盖范围 |
| --- | --- | --- |
| `charge` | `box-charges.json` | 给已有的柔性分子拓扑填电荷。默认 R1 有效点电荷，不计算偶极、四极和极化 |
| `cloud` | `cloud.json` | 独立的 31B 穿透静电表，无短程和极化 |
| `cluster` | `cluster-60A-P.json` | 有限刚体系统。`--compact` 将单表拆成原生曲线文件并合并等价类型区间，数值不变 |
| `box` | `water-60A-P.json` | 周期刚体。`--quick` 可用于 AMOEBA PME 分支 |
| `extended-box` | `butane-S2.json`、`ether-P2.json` | 较长中性分子，显式固定刚体构象并保留所需分子内项 |
| `flexible` | `methane-P2-256.json` | 单中心星形分子，用户提供谐振键角参数和速度 |
| `flexible` 带 `scale14` | `ethanol-P2-256.json` | 多中心中性饱和单键树，最长四条键，宿主给出每条三键路径的谐振二面角和 1–4 缩放 |

模板、映射和坐标须同步给出。LAMMPS 使用 `real` 单位。`--quick` 将已验证的周期 AMOEBA 网格从 64³、8 阶改为 36³、7 阶，互极化收敛阈值切为 10⁻⁶。该配置供示例尺度的盒子使用。新盒长、体系、状态点应先与严格网格对照能量、力、压强和能量漂移。`--compact` 与 `--quick` 只配合 `--out` 使用。

要开关相互作用，先修改请求再重新导表。`permanent_rank` 的 0、1、2 分别表示保留到电荷、偶极、四极。`polarization` 控制互极化。27A、30A 支持多阶，60A 的两套短程表只配套二阶和 `penetration=true`。`S` 代表关极化，`P` 代表开极化。关闭某一项可能改变所选的短程参数。不要手工删表。具体限制和旧版命令见 [61](README-61.md) 与 [57](README-57.md)。

多中心示例需要所有的 `bonds`、`angles` 和 `dihedrals`，有序映射与坐标须一致。仅支持 5/6 静电与穿透和 1/2 排斥色散的组合，单点还可全关 1–4。其余限制、单位和极化组处理见 [二面角输入说明](TORSIONS.md)。

## 研究分支

仅 `sources.json` 的 `additions` 列出的分支可用。研究分支须显式选择，保留上表默认行为。限内部非商业研究。包中不含训练图或量化标签。

- 若已安装 65A，`cluster` 的 `cluster-65A-P.json` 和 `cluster-65A-S.json` 仅用于 `gas16` 单点比较。两者共用固定的 R1 二阶永久场，分别配套互极化和静态短程读出。
- 若已安装 72A，`electrostatics` 的 `sites-72A-r2.json` 导出静电位点表，`energy-72A-r2.json` 生成有限体系单点。可选 r0、r1 或 r2。零阶同时校正电荷与指数，一阶和二阶只校正指数。该分支没有排斥、色散和互极化，只允许单点。
- 65A 使用原始 R1 永久场。请勿自行拼接独立训练的永久表和短程表。`development` 记录开发集筛选结果，独立测试需另外核验。

若已安装 72A，以下示例只取水和氢分子所需的元素与阶数。只要求球形穿透静电时可以改用 `sites-72A-r0.json`，每次重新选择并使用新目录。

```bash
python ff.py electrostatics requests/sites-72A-r2.json --plan
python ff.py electrostatics requests/sites-72A-r2.json --slice static-weights
python ff.py electrostatics requests/sites-72A-r2.json --weights static-weights --out static-sites
```

`sites.tsv` 列出电荷、核电荷、价层电子数和指数。偶极、四极与局部轴定义在 `sites.json`。相同的带映射显氢图复用一次，索引保留原请求顺序。用 `--compact` 需改用带坐标的 `energy-72A-r2.json`，并对实际元素集合重新裁剪。

这些示例只验证相应引擎和选项。短时稳定性不能证明长时间尺度的体相性质。分子键合参数来自宿主拓扑，网络当前处理分子间非键参数。

### 需要配套的永久场和短程表时

若已安装 78A，使用以下气相单点路径。78A 固定 72A 二阶分支，配套重训了两套短程参数。`polarization` 的布尔值选择 78A 静态或互极化。编译器逐项验证权重及其父表，裁剪时只复制启用的一个短程头。单独静电用同一永久分支的 `electrostatics` 命令。`charge` 仍然给出仅含有效点电荷的输出。

```bash
python ff.py cluster requests/cluster-78A-P.json --plan
python ff.py cluster requests/cluster-78A-P.json --slice chosen78
python ff.py cluster requests/cluster-78A-P.json --weights chosen78 --axes graph --out paired78
python run_export.py paired78 calculation78 --lmp /path/to/lmp
python ff.py cluster requests/cluster-78A-S.json --axes graph --out static78
python ff.py electrostatics requests/energy-72A-r2.json --axes graph --out only72
```

`cluster-78A-P.json` 和 `cluster-78A-S.json` 的体系与 `energy-72A-r2.json` 一致。仅支持中性片段、`profile=gas16`、`steps=0`、`permanent_rank=2`、`penetration=true`。两套短程表使用同一组固定的 R1 位点特征，均配套 72A 的穿透指数。导出中查看 `inference.json` 的 `static_readout`、`short_range`、`arm`、`short_arm` 和 `files`。`--axes` 和 `--compact` 的限制与其他刚体单点一致。现有周期及柔性命令不加载 78A。
