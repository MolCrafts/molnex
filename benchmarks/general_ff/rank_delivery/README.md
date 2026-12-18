# 离线静电导表和二阶短程参数

建议先根据用途选择模型。现有柔性力场只替换电荷用 `charge`。气相或周期刚体需要二阶永久多极时，可显式选择实验性 `60A`，用 `polarization` 在各自拟合的静态 S2 和互极化 P2 之间切换。这次没有改变默认表。各类设置的限制与兼容性见下表。

| 需求 | 配置 | 范围 |
|---|---|---|
| 保留现有键合与 LJ 参数，只写电荷 | `charge` 的 R1、physical 或 24A | 先核对显式氢、原子 ID、映射、分子电荷和原力场的单位 |
| 只导出静电位点 | `cloud` 或 `cluster` 的 `short_range="off"` | 31B 是单独的静态穿透模型。有限簇可以独立指定极化、穿透和多极最高阶。没有短程排斥时只允许单点 |
| 分子间作用，可关永久多极 | `cluster` 或 `box` 的 27A、30A | 启用穿透，永久最高阶可选 0、1、2，极化可选。原有命令和请求在 [57 版说明](README-57.md) |
| 二阶永久多极配套的短程表 | `cluster` 或 `box` 的 60A | 只接受 `permanent_rank=2` 且 `penetration=true`，极化可开关。其他阶须改用配套版本重新导出 |

## 生成参数

先在解压目录下运行。下面的导出过程只需要 CPU。测试环境为 Python 3.12、PyTorch 2.14.0 CPU、NumPy 2.5.5、SciPy 1.18.1、[配套的 MolPy](../MOLPY.md)，Linux x86-64。目标目录应尚不存在。

```bash
sha256sum --check --quiet SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ff.py box requests/mix-60A-P.json --plan
python ff.py box requests/mix-60A-P.json --slice selected
python ff.py box requests/mix-60A-P.json --weights selected --out mix-p2
python ff.py box requests/mix-60A-S.json --out mix-s2
python ff.py cluster requests/cluster-60A-P.json --out cluster-p2
python ff.py cluster requests/far-60A-S.json --out far-s2
```

查看 `--plan` 中的元素、所选文件、保留的 R1 参数量和读出名称。`--slice` 抽出该配置必需的文件，适合同元素与开关的后续离线导表。权重分片未改网络内部宽度。更换元素、极化状态或短程版本时，应重新规划所需文件。关极化后会移除诱导求解。静态与互极化的短程读出不同，不能在已有输入上直接删掉极化命令。

## 原生运行

```bash
(cd mix-p2 && lmp -in system.in)
(cd cluster-p2 && lmp -in system.in)
python run_with_molpy.py mix-s2 run-s2 --lmp /path/to/lmp
```

上面前两行使用各目录对应的 LAMMPS 版本。周期算例核验用 22 Jul 2025 Update 4，有限簇用 30 Sep 2026。后一个命令演示由 MolPy 开启 LAMMPS。两种方式都由 LAMMPS 完成积分。只需把 `deck.json` 的 `files` 指定的文件交给 LAMMPS，保留 `parameters.json`、`inference.json`、`request.json` 和 `deck.json` 方便复查。运行目录不需要神经网络、权重文件或 Python 力回调。

周期示例为 Å 和 LAMMPS `real` 制，侧长须大于 24 Å 且不超过 32 Å，模板映射和刚体内部几何须一致。周期盒目前只支持所实现的中性小分子刚体及有限的图直径。`gas16` 仅限有限簇单点，全部原子间距须大于 0.45 Å 且小于 16 Å。`far-60A-*.json` 是超过 14 Å 的边界测试。`shifted` 与 `reordered` 只用于周期对称性检查。

60A 只重新拟合了刚性分子之间的短程非键项，未生成柔性键、角和扭转。独立精度依据 59 的同组对照，原生复跑详见配套的 `general-ff-61-native.zip`。压缩接触上的平均误差、气相构型和 128 步短轨迹不足以证明宏观物性或长时间稳定性。
