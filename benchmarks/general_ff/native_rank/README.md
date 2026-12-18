# 先选分片，再为体系生成一次 LAMMPS 参数表

本入口在 CPU 上用 B8-M R1 生成电荷、可选的局部偶极和四极。球形穿透、互诱导和 27A 短程头另有开关。每个不同的显氢映射图在导出阶段只推理一次。多份相同分子的矩按各自坐标系换算。LAMMPS 每步只读原生数据。定量核对见 [RESULTS.md](RESULTS.md)。适用范围见 [NATIVE.md](NATIVE.md)。

### 使用

在新目录解压。验证环境包括 Python 3.12、CPU PyTorch 2.14、NumPy 2.5.5、SciPy 1.18.1、[配套的 MolPy](../MOLPY.md)。需要的代码和模型分片均在包内。命令中输出路径必须尚不存在。

```bash
sha256sum --check SHA256SUMS
python ranks.py requests/neutral-r0-S.json --plan
python ranks.py requests/neutral-r0-S.json --out charge
python ranks.py requests/ionic-r2-P-cp-27.json --slice selected
python ranks.py requests/ionic-r2-P-cp-27.json --weights selected --out system
cd system
OMP_NUM_THREADS=1 lmp -in system.in
```

第一条请求只产生电荷和 `coul/cut` 单点。第二条请求只保留 H、C、N、O 与所需读出，再导出四极、互诱导、单极穿透和 27A P 短程项的 128 步演示。`--plan` 打印分片清单和参数量。`--slice` 会复制选定文件和校验清单。`--weights` 可直接指向这份裁剪目录。再次请求未包含的元素或物理头会报缺失，不会退回到原权重树。`--out` 生成的目录可以单独给 LAMMPS 使用。

### 请求格式

按 `requests` 的 JSON 修改。每个分子有 `smiles` 和 `xyz`，须列出所有氢和从 1 开始连续的原子映射号，坐标按号递增，以 Å 计。每个拷贝独立列一次。

| 字段 | 允许值 | 含义 |
|---|---|---|
| `permanent_rank` | 0、1、2 | 物理点电荷，依次增加偶极和无迹四极 |
| `penetration` | `true` 或 `false` | 仅对单极间的球形密度重叠作修正 |
| `polarization` | `true` 或 `false` | 迭代求解 Thole 互诱导偶极，采用元素极化率 |
| `short_range` | `"off"` 或 `"27A"` | 关闭时仅算静电。打开时必须同时开穿透，按极化开关选 S 或 P 读出 |
| `steps` | 非负整数 | 0 为单点。正步数须打开 27A，限有限簇短程刚体核验 |
| `profile` | 省略或 `"gas14"` | 可选非周期单点。将径向表及原生多极的平滑起点移到 14 Å，截止 17 Å，要求所有间距小于 14 Å |
| `molecules` | 分子数组 | 不支持周期盒和柔性分子 |

`parameters.json` 记录每个位点的分子参数、初始坐标、开关与单位。原子矩在 `frames` 中用 e·Å 和 e·Å²，四极为 Buckingham 约定。导出器换算后写入 `system.prm`。`inference.json` 记录真实选用的元素、读出、文件摘要、图调用数和拷贝数。参数总量只统计 R1，不含 27A 附加读出。不会随氧化态或近邻变化而在动力学过程中自动重新选模型。

### 限制

支持 H、C、N、O、F、P、S、Cl、Br、I，至少三个原子的连通小分子，任意两原子的最短图距离不得超过三条键。遵守输入解码器的映射、拷贝和范围检查。默认初始及运行时所有原子间距须在 (0.45, 12) Å 内，径向表在 9 至 12 Å 平滑。需要不截尾的小簇单点时，参照 `requests/gas14-r2-P-cp-27.json`。正步数需可用的刚体惯量。原生键轴无法稳定表示所需矩时拒绝导出。体系扩大、含长链或需要柔性时须另行验证。高阶与 27A 的组合用于研究，只对零阶训练过配套短程头。
