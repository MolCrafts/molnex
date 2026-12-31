# B8-M 分项导表示例

限内部非商业研究。内含 24 个已导出的刚体气相单点，演示一张图只算一次、按需要开关物理项、用原生 LAMMPS 读表。仅有零步能量和力检查。这些参数尚未通过液体和可迁移性检验。它们使用研究分支 88 的权重，与离线工具 v2 默认分支分开。包中没有训练数据、训练脚本、神经网络权重或 LAMMPS 二进制。

## 复算

需要支持 AMOEBA 和这些输入中 pair style 的 LAMMPS。复算基准用 30 Sep 2026 的本地构建和双精度。请在解压目录执行。校验脚本只依赖 Python 3.10 或以上版本的标准库。脚本调用 LAMMPS，每个算例开一个新目录，从原生力文件恢复输入编号并与参考比较。

```bash
sha256sum --check --quiet SHA256SUMS
python replay.py check-one --case P-abc --lmp /path/to/lmp
python replay.py check-all --lmp /path/to/lmp
```

也可直接运行一个原生输入。

```bash
cd P-abc
lmp -in system.in
```

## 读输出

| 分支 | 原生计算 |
|---|---|
| J | 二阶永久场及近程静电校正，关闭配套短程和互极化 |
| S | J 加静态短程 |
| P | J 加配套短程和全体系互极化 |

`abc` 是两个甲醇和一个乙炔。`ab`、`bc`、`ca` 是其子二聚体。`remap` 改变编号和分子顺序，`rotated` 施加刚体变换。`www` 为三水，`bw` 是丁烷与水。目录中的 `parameters.json` 保存原子映射、离线参数和内部能零点，`inference.json` 记录实际调用次数与分支。`frames.dump` 是引擎编号，`checked.json` 里的力按原始请求排列。

- 在日志中看 `Rigid interaction kcal/mol`。丁烷内有远邻贡献，原生总势能需减去 `interaction.reference_pe`。脚本和输入文件均按此约定。
- 全部运行后，比较 `abc` 减去三个子二聚体的相互作用能。J 和 S 应接近零，P 约为 0.02888872 kcal/mol。这一项来自全体系诱导偶极的响应。
- 核对相互作用能差 <10⁻⁵ kcal/mol、最大原子力分量差 <10⁻⁴ kcal/(mol·Å)。没有模型运行时依赖。本例中的固定原子表仅用于给定构型。
