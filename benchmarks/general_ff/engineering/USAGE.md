# 经典力场参数优化器 · 工程版

从分子图生成静态力场表，复用表格装配 LAMMPS 输入，也可以用自己的构象、能量和力微调键合模型。默认使用第 140 轮 `spice` 和 `internal`。偏重扭转扫描时可选第 144 轮 `joint`。两套权重均保持研究版数值。

## 先复核交付

在本目录运行。第一行仅用 Python 3.12 标准库。配套 MolPy 面向 Linux x86-64、glibc 2.35 及以上。建议在独立 Python 3.12 环境安装 CPU 依赖。已有兼容环境可以跳过安装。

```bash
python -ISB quickcheck.py
python -m pip install -r requirements.txt
python -IB quickcheck.py --build
python -IB quickcheck.py --full --lmp lmp
```

`--build` 在临时目录重建三张表，逐字节核对参考 CPU 的表摘要。不同处理器或数学库的浮点归约可能改变摘要。`--full` 还会核对六张经典势表、12 张静电表、20 份静电输入、接触力平衡、三维 SDF 补氢和断点续训。续训检查使用合成标签，仅比较连续 5 步与先 2 步再 3 步的结果。

`--lmp lmp` 需带 MOLECULE 的 LAMMPS。此选项运行乙醇、混合物和独立有效点电荷三个单点。参考势能依次为 10.8707045144、−49.4924113256、−0.1588309511 kcal/mol，容差 10⁻⁹ kcal/mol。未安装 LAMMPS 时可直接运行 `python -IB quickcheck.py --full`。检查结束后自动清除中间文件。

目录整体可用 `rsync -rltc` 同步。无需训练语料、研究代码或已安装的 MolNex。请保留配套 `molpy-runtime`，同版本号的公开安装包可能缺少所需接口。直接运行 `ff.py` 即会选用随附的源码、权重和 MolPy。输出请用新路径，避免在安装目录中积累模拟文件。

## 第一张表

```bash
kit="$PWD"
work="$HOME/general-ff-example"
mkdir -- "$work"
cd "$work"
python -IB "$kit/ff.py" build --smiles CCO --example --out ethanol
(cd ethanol/native && lmp -log none -in system.in)
```

普通 SMILES 由 MolPy 补氢并顺序编号。如果传入带映射号的 SMILES，所有原子含氢都要给出连续且唯一的 1 到 N 标签。也可以用 `--sdf molecule.sdf` 读取单个三维分子，保留原子行序及坐标，由 MolPy 补缺失氢。`--example` 生成可重复的初始构象，未经弛豫。只需系数时可省略坐标。

`table.json` 存放静态参数，`SHA256SUMS` 记录摘要。`native/` 中有 `system.in` 和 `system.data`。新坐标请从表重新渲染，非键截断由当前团簇尺寸决定。每个 MD 步骤调用网络 0 次。

## 一次推理，生成六套参数

以下各段接着使用上面的 `kit` 和工作目录。

```bash
ex="$kit/general-ff-classical/examples"
python -IB "$kit/ff.py" build --topology "$ex/topology.json" \
  --readout spice --readout joint --profile internal --profile gaff2 --profile opls-aa --out six
python -IB "$kit/ff.py" render --table six/spice-opls-aa --poses "$ex/poses.json" --out mixture
python -IB "$kit/ff.py" contacts --table six/spice-internal --poses "$ex/poses.json" --forces
```

模板格式为 `{"templates":{"alcohol":"CCO"}}`。坐标文件的 `instances` 列表可重复引用同一模板。每个实例给出 `template` 和 `atoms`，每行含映射号、原子序数、x、y、z，坐标用 Å。原子行可乱序，映射号必须与表匹配。`render` 和 `contacts` 不读权重，不需要 PyTorch 或 SciPy。原生短时检查可用 `render --steps 512`，NVE 步长为 0.1 fs。

- `internal` 使用 Morse 键、谐角、六阶扭转、面外项、静态有效点电荷和 LJ。`gaff2` 和 `opls-aa` 表示目标函数形式，转换有损，不能等同于这些力场的官方参数。
- 两种转换可加 `--calibration frames.json`。文件形如 `{"alcohol":[构象1,构象2]}`，覆盖每个模板，每个构象是按原子映射顺序排列的 N×3 数组，单位 Å。`--projection moments` 和 `--projection separated` 是实验选项，后者必须提供校准集。评估请用不同构象。
- `contacts` 只计算真空分子间相互作用。`--core inner` 使用实验短程修正，默认 `lj`。此开关不改变原生完整势。
- `--atom-limit 1024` 限制每批原子数，单个分子始终完整。显式的 `--batched` 重排线性层与归约，可能改变末位数值。要求复现参考表时保持默认。

## 在 Python 中复用已加载的模型

在新启动的解释器中先指定交付目录。下例也适用于本机另有可编辑安装的情况。每个工作进程创建自己的 `Parameterizer`，后续请求可重复使用。固定 BLAS 和 PyTorch 的线程数有助于复算基准，库本身不会改动这些全局设置。

```python
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/general-ff-engineering")
import ff

kit = ff.activate()

from molzoo.general_ff import Parameterizer, Target, render
from molzoo.general_ff.validation import read

p = Parameterizer(kit)
examples = kit / "general-ff-classical" / "examples"
request = read(examples / "topology.json")
targets = [Target(), Target("joint"), Target("spice", "opls-aa")]
tables = p.build_many(request, targets)
prepared = render.PreparedTable(tables[Target()])
files = prepared.render(read(examples / "poses.json"))
```

`files` 包含原生输入的文件名和文本。新的构象只需再次调用 `prepared.render`。独立环境也可以直接把 `src` 和 `molpy-runtime` 加到模块搜索路径。FP32 读出使用完整精度的 CPU 矩阵乘法，外层混合精度会在读出时局部关闭。若调用者主动降低了矩阵乘法精度，接口会报告错误。

## 微调和续训

`fit` 用固定学习率 AdamW 更新键合读出。默认以 `spice` 的私有副本开始，`--from-scratch` 可用固定种子重新初始化读出。图编码器、LJ 和电荷始终固定。网络默认 FP32，标签统计与二次型使用 FP64，减少残差很小时的舍入误差。适合能把预打包批次放进内存的小规模研究。建议先在独立验证集上选择学习率和步数，训练损失可能在单步更新后变大。

每个训练模板提供至少五帧有效构象。标签 JSON 顶层包含 `units` 和 `templates`，可用以下 Python 片段把自己的数组转换为单模板输入。映射号决定原子顺序，不能仅靠相同元素的原子序数核对。力为能量相对坐标的负梯度。

```python
import json
from pathlib import Path
import numpy as np


def write_labels(folder, name, mapped_smiles, z, x, e, f):
    folder = Path(folder)
    units = dict(positions="angstrom", energies="kcal/mol", forces="kcal/mol/angstrom")
    row = dict(
        atomic_numbers=np.asarray(z).tolist(),
        positions=np.asarray(x).tolist(),
        energies=np.asarray(e).tolist(),
        forces=np.asarray(f).tolist(),
    )
    for filename, body in [
        ("top.json", dict(templates={name: mapped_smiles})),
        ("labels.json", dict(units=units, templates={name: row})),
    ]:
        with (folder / filename).open("x") as stream:
            json.dump(body, stream, allow_nan=False)
```

`z` 是 N 个原子序数，`x` 和 `f` 的形状为 (帧数, N, 3)，`e` 的形状为 (帧数,)。相对能量按分子在保留构象上去均值。准备好这两个文件后执行以下命令。

```bash
python -IB "$kit/ff.py" fit --topology top.json --labels labels.json --steps 10 --out first.pt
python -IB "$kit/ff.py" fit --topology top.json --labels labels.json --resume first.pt --steps 5 --out next.pt
python -IB "$kit/ff.py" build --candidate next.pt --smiles CCO --example --out candidate
```

续训增加指定步数，沿用原超参数并验证样本统计量及顺序。请使用同一输入、原子预算和调度，且只读取可信的本地检查点。输出中的首末批指标均为相应更新前的训练量，两批可能来自不同分子。力和相对能量 RMSE 按分子等权平均，单位分别为 kcal/(mol·Å) 和 kcal/mol。候选表标记为 `experimental`，只支持 `internal`。请在独立测试集验证候选。

## 独立静电表

```bash
python -IB "$kit/ff.py" plan --topology "$ex/topology.json" --mode effective-0-off --mode physical-2-all
python -IB "$kit/ff.py" electrostatics --topology "$ex/topology.json" --out point
python -IB "$kit/ff.py" electrostatic-render --table point --poses "$ex/poses.json" --out point-native
```

静电分支要求显氢带映射的 SMILES，可重复 `--mode` 生成多表。有效点电荷和物理电荷是独立模型。0、1、2 阶依次到电荷、偶极、四极。局部或完整形变项需要对应权重以及 `electrostatic-render --motion on`。非零阶使用与研究版匹配的局部轴及 MNX129 引擎扩展。仅支持非周期分子间永久静电单点，要求 `steps=0`，至少两个实例，原子间距离大于 0.45 Å 且小于 22 Å，分子间原子距离大于 1.8 Å。每原子最多六个邻居，不接受 THREE 局部轴。形变项不描述诱导极化。勿把独立静电表叠加到完整经典势。

## 使用范围

经典势仅适用于固定拓扑的小分子研究。每个显氢模板有 2–80 个原子，闭壳层、连通、无同位素标记，各原子形式电荷均为零，每个原子至多四个邻居。元素限 H、B、C、N、O、F、Si、P、S、Cl、Br、I。B、Si 和部分氧化硫的 LJ 类型保留初值，详见回执中的 `uncalibrated_lj`。当前验收覆盖非周期单点和短轨迹。离子完整力场、反应体系、长时稳定性和凝聚相物性仍需另外研究。
