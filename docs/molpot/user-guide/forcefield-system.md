# 共享 Frame 和 ForceField 的体系级力场 API

一个已赋型的体系由 `frame` 和 `ff` 两个对象组成。MolPy 定义两者的协议和原生实现。MolNex 的单体系 `molix.Frame` 就是 `molpy.Frame`，`molpot.ForceField` 继承 MolPy 的力场类。AMBER 和 GROMACS 读取器返回的原生力场可以直接用。MolPy 编译势能、保存记录和写引擎文件时接收同一对对象。

## 用模型生成参数

```python
from pathlib import Path
import molpy as mp

# model 是已加载权重的 Rondo。frame 已包含该模型需要的化学特征。
typed_frame, ff = model.parameterize(frame)
mp.io.write_mrec(Path("learned.mrec"), frame=typed_frame, forcefield=ff)
```

模型读取一个拓扑，预测一次系数，返回新赋型的 `typed_frame` 和原生力场。输入帧保留原值。输出沿用原子身份、坐标和盒。输入需要满足该 checkpoint 的特征要求，例如原子序数、形式电荷、键级和环特征。若原有类型绑定或逐实例覆盖与模型声明不兼容，调用会指出相应的块或列。MACE 使用这一帧作为参考构象，支持全周期或全非周期邻居搜索。

已有的批处理入口 `model.parameterize(batch, graph=i)` 可选出批中的一个分子。训练时的 `TensorFrame` 以张量存储多个图、padding 和邻居边。保存单个体系时使用参数化结果中的 `typed_frame`。邻居边描述按距离搜索的计算对象，1–4 例外属于化学拓扑。

## 已有 GAFF2 或 OPLS-AA 参数

```python
from pathlib import Path
import molpy as mp

data = Path("../molpy/crates/molrs/src/io")
amber = data / "amber/testdata/prmtop"
ff, frame = mp.io.amber.AmberPrmtopForcefieldReader().read_system(amber / "gaff2.parm7")
frame.coords = mp.io.read_inpcrd(amber / "gaff2.rst7").coords

# OPLS-AA 的等价入口。用以下三行替换上面的 AMBER 读取步骤。
# gmx = data / "gromacs/testdata"
# ff, frame = mp.io.gromacs.GromacsTopForcefieldReader().read_system(gmx / "opls.top")
# frame.coords = mp.io.read_gro(gmx / "opls.gro").coords

# 这两份基准的运行条件是孤立分子，截断覆盖全部原子对。
frame.box = None
for pair in ff.get_styles("pair"):
    pair.set(cutoff=1000.0)

potential = mp.ff.PotentialCompiler(ff).compile(frame)
energy, forces = potential.evaluate(frame)

mp.io.write_mrec(Path("system.mrec"), frame=frame, forcefield=ff)
mp.io.write_lammps_inputs(
    Path("run"), frame=frame, forcefield=ff,
    units="real", body="timestep 0.2\nfix integ all nve\nrun 5",
)
```

运行 `(cd run && lmp -in system.in)` 即可开始 MD。示例中配套坐标文件和拓扑的原子顺序相同。使用其他构象时，调用方需先对齐原子身份，并沿用目标模拟的盒、边界和非键协议。

### 修改一个参数

```python
trial = ff.copy()
bond = trial.get_style("bond", "harmonic").get_types()[0]
bond.set(k=1.02 * bond.params["k"])

e_trial, f_trial = mp.ff.PotentialCompiler(trial).compile(frame).evaluate(frame)
mp.io.write_mrec(Path("trial.mrec"), frame=frame, forcefield=trial)
```

`ff.copy()` 复制力场的原生定义。这里两个力场共用同一份几何和类型绑定，只改试算力场的一行。要就地编辑原力场，直接在 `ff` 上取类型行并调用 `set`。每个引用该类型的实例都会读到新的类型系数。实例列中的有效覆盖值、显式交叉项和逐对例外继续按来源约定生效。改好系数后重新编译势能。仅更新坐标时可复用已编译的势能。若需要独立修改拓扑或盒，显式调用 `frame.copy()`。

## 协议契约

| 对象 | 数据和行为 | 在哪里使用 |
|---|---|---|
| `FrameLike` | 单体系的原子身份、坐标、盒、拓扑、类型标签、特殊对、实例列及其有效性掩码 | MolNex 读取分子数据，MolPy 编译势能、在构型上求值、写入 `.mrec` 与 LAMMPS 输入 |
| `ForceFieldLike` | 原生 category/style、类型和端点、标量或数组系数、单位、混合规则和缩放约定 | MolPot 从已支持的 style 构建 Torch 势，MolPy 编译原生势能、写入记录与引擎文件 |

两个协议均定义在 `molpy.protocols`。普通用户直接传对象。扩展库若已持有原生对象，可实现 `__molpy_frame__()` 或 `__molpy_forcefield__()` 返回该对象。协议读取当前对象，不重新赋型、不合并参数行，也不要求跨库复制。注册新势函数时还需要可执行的表达式、混合规则或原生求解器。支持共享它的数据和支持对它求值是两个分别验收的能力。

对于 GAFF2，保留同一 proper 上的全部 Fourier 项、SCEE/SCNB 缩放及例外。对于 GROMACS 来源的 OPLS-AA，保留来源的 RB 扭转形式及几何混合规则。类型绑定由 `frame` 的拓扑行给出，同端点类型允许绑定到不同的参数行。未修改体系的 `.mrec` 往返需要保留势能零点、每个力分量和实例绑定。

## 换势函数与跨家族投影

本地 MolPy 已提供 `ff.to_form(category, style)` 做可证明等价的换基，`ff.fit_form(category, style, q, ...)` 用指定采样点拟合并返回残差。例如，满足目标 RB 形式的 proper 扭转可以调用 `ff.to_form("dihedral", "rb")`。普通读写都保留原生形式。

**体系级 profile 投影是拟议接口。** 输入、输出直接使用同一对协议。只有这一步会按照目标 profile 重新处理类型共享规则、混合、排除或例外。

```python
# 拟议 API
projected_frame, projected_ff, report = project(
    frame, ff, profile=opls_aa, fit=fit_set, holdout=holdout_set,
)
mp.io.write_mrec(
    Path("opls-form.mrec"), frame=projected_frame, forcefield=projected_ff, meta=report.manifest,
)
```

目标 profile 应注明版本和函数形式。报告按项给出 `exact`、`tabulated`、`fitted` 或 `unsupported`，记录常数偏移、参考分布、留出误差与父记录来源。精确换基可先做键、角和可表达的周期扭转。强制多个不同系数共享一个类型通常需要拟合。AMOEBA 的局部轴、阻尼和极化组都需绑定到实例，每个构型还需旋转永久多极矩并求解诱导偶极。这些能力需要各自的求值与引擎验收。

## 验收与复现

```bash
python interface/tests/native_forcefield_md.py --molpy-root ../molpy --lammps lmp
```

测试从原生文件读取体系，并用独立 OpenMM 单点校验初始能量和逐原子力。接着把一个共享谐振键类型的 `k` 调高 3%，用 MolPot 的 Torch 势和自动微分预测所有受影响实例的能量与力增量，并与 MolPy 对完整体系的重算结果逐分量比较。原位恢复 `k` 后须精确复现初始能量与力，再直接把同一对对象交给 `molpy.io`。

模型入口另外用一份含化学特征的 14 原子丁烷帧做了集成验证。固定初始化权重的 Rondo 生成 `typed_frame, ff`，两者经 `.mrec` 重载后可直接生成 LAMMPS 输入并执行一步 NVE。这项检查验证参数化的交付接口，训练后的化学精度须用留出数据单独测量。

另一个 Python 进程仅加载本地 MolPy，从 `.mrec` 重载数据并生成 LAMMPS 输入。LAMMPS 执行单点和 5 步 NVE，步长 0.2 fs。逐帧用相同坐标对照原生势能与力。以下数值为 6 帧中的最大绝对误差。

| 源体系 | 验证改参的键类型／实例数 | 重载后的能量差／力差 | LAMMPS 势能差（kJ/mol） | LAMMPS 最大力分量差（kJ/(mol·nm)） |
|---|---|---|---:|---:|
| GAFF2 DMA，28 个原子 | c3-hc／9 | 0／0 | 9.51 × 10⁻¹³ | 1.43 × 10⁻¹¹ |
| OPLS-AA ACE–ALA–ALA–NME，32 个原子 | CT-HC／12 | 0／0 | 2.38 × 10⁻¹³ | 4.76 × 10⁻¹² |

这两份固定基准要求同版本 MolPy 重载后的能量和力逐分量精确相等。独立引擎的比较容差为 10⁻⁶ kJ/mol 和 10⁻⁵ kJ/(mol·nm)。实测环境为相邻工作树的 MolPy 0.20.1 及 LAMMPS 22 Jul 2025 Update 4，范围覆盖上述两个孤立分子。周期 PME、其他 GAFF 版本、长时间统计性质和极化模型需要独立基准。[本地安装说明](../../installation.md)
