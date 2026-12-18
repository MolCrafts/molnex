# B8-M R1 与 26A · 离线生成原生参数表

先选体系的元素和需要的相互作用，为每个不同的显氢映射图推理一次，再把结果写成分子动力学输入。模型权重只在参数化阶段读取。同一张输入图的所有拷贝复用一张原子表。MD 中网络调用次数始终为零。

## 复核运行示例

从解压目录运行，输出路径应为新目录。验证环境为 Python 3.12、PyTorch 2.14 CPU、NumPy 2.5.5、SciPy 1.18.1 和[配套的 MolPy](../MOLPY.md)。独立原生输入包可跳过整个 Python 环节。

```bash
sha256sum --check --quiet SHA256SUMS
python tables.py requests/mix.json --plan
python tables.py requests/mix.json --slice subset
python tables.py requests/mix.json --weights subset --out run
cd run
OMP_NUM_THREADS=1 lmp -in system.in
```

`--plan` 只读清单。`--slice` 复制当前图域和一个短程读出的实际权重，在离线机器只留下该目录也能运行。可跳过复制，直接用 `--out` 从原始权重按需加载。H/C/N/O 选取 20,907,522 个 R1 参数，张量文件 167,330,240 字节。R1 全模型为 37,689,356 个参数，301,630,586 字节。另有约 0.55 MB 的 26A 投影与系数。减少文件体积不代表按同一比例加快 MD。

## 怎么选输入

| 样例 | 使用范围 | 开启项 |
|---|---|---|
| `requests/mix.json` | 水、甲醇、铵根、甲酸根，中性周期盒 | S，按分子分表，Ewald |
| `requests/ethanol.json` | 乙醇、水，含 1–5 内部原子对 | S，按分子分表，Ewald |
| `requests/ethanol_mesh.json` | 同一乙醇水盒 | S，按分子分表，PPPM |
| `requests/water.json` | 729 个水分子 | S，按分子分表，PPPM |
| `requests/pair.json` | 非周期水二聚体 | S |
| `requests/polar.json` | 同一二聚体 | P，原生互诱导 |
| `requests/overlay.json` | 兼容旧的 1–4 排除样例 | S，分开算库仑和短程项 |

静态 S 与极化 P 分别训练了短程读出。切换 `mode` 要重新导出，不能沿用另一档的径向系数。这里所有永久项最高阶均为 0，均含球形穿透、排斥和阻尼色散。有效电荷只作为预测短程系数的描述符，远程使用物理电荷。模型无需加载偶极和四极文件。纯点电荷、独立永久多极和一般已有拓扑的电荷绑定沿用 R1 静电导出包，这份扩展不改变它们。

### 周期刚体

- 字段与样例完全一致。`mode` 取 `static`，`method` 建议明确写 `molecular`，`solver` 可取 `ewald` 或 `pppm`。`box_A` 为立方体边长，必须大于 24 Å。`steps` 为非负整数，`save_every` 是能整除步数的正整数。每份 `templates` 条目有独立名称 `name`、映射图 `smiles` 和单个或多个 `copies`。每个拷贝给出完整的、未按周期切开的分子坐标，单位 Å，行顺序为原子映射 1 到 N。导出时按模板、拷贝、映射顺序连续分配引擎 ID。
- 每个模板必须是单个闭壳层分子，所有氢显式列出，支持 H/C/N/O/F/P/S/Cl/Br/I，至少三个非共线原子。不能含同位素标记。至少两个分子，总形式电荷为零。每个刚体内最大原子间距小于 12 Å。程序能检查映射、部分几何和电荷，化学结构、手性和质子化态应与坐标相符。
- `molecular` 的 1–2、1–3、1–4 和更远分子内主像作用由同分子表统一扣除。`overlay` 或省略 `method` 时使用早期兼容路径，仅接受最远键路径不超过三条边的图，使用原生特殊键排除。两种路径的输入指令不同。请勿混搭。
- 每个模板内部的图等价位点共享类型。曲线数随类型数的平方增长，和模板拷贝数无关。距离下限 0.45 Å 是数值表边界，不是近距离精度保证。不要把高能重叠构型当作稳定初态。

### 有限二聚体

`molecules` 中给两个 `smiles` 和各自的 `xyz`。所有原子间距在 (0.45, 12) Å 内。`mode` 取 `static` 或 `mutual`。最多 4,096 步，边界、截断和运动范围都需要核对。`parameters.json` 中 `bare_internal` 是刚体内保留的恒定永久能量，计算相互作用能时应扣除。P 仅在有限刚性二聚体演示，未开放周期极化。

## 证据和范围

核对 [引擎使用与数据署名](NATIVE.md) 和 [实验记录](RESULTS.md)。`proof/` 含已验收的数值误差、计时和未通过的尝试。`weights/b8m/manifest.json` 保留 R1 原清单，供摘要校验，其中未装入的硼、硅、偶极和四极不会被访问。`weights/release/manifest.json` 固定 26A 的两套读出。该短程模型只做研究试验，不会替代既有发行版或预测柔性有键项。
