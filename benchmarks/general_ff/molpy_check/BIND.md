# 将静态电荷表接入已有 MolPy 体系

此工具把 R1 离线导出的一份有效电荷或物理点电荷表加载到 MolPy Frame 的副本。导出后不需要神经网络、模型权重或 PyTorch。读表、拓扑核对和积分都由 MolPy 完成。

## 运行随附示例

使用[配套的 MolPy](../MOLPY.md) 和 NumPy。将压缩包解压到空目录，在根目录执行

```bash
sha256sum --check SHA256SUMS
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/example_frame.py . effective
RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/example_frame.py . point
```

两条命令分别读取 `tables/effective` 与 `tables/point`。初态是 7,800 个原子的周期体系，含 1,000 个分子和离子、6,800 个键。初始坐标和速度同 40 的双引擎对照，原有电荷取自 22 的 GAFF2 示例。示例先读表，再调用 `mp.ff.PotentialCompiler`，最后由 `mp.md.MD.run` 推进一步 0.25 fs。示例会与离线写入同一份表、再重读体系得到的结果比较。

## 在自己的程序中调用

先用 22 的 `export_system.py` 对你自己的显氢分子模板、实际原子 ID 和拷贝清单生成 `lammps-real-fixed-table-v1` 目录。`b8m` 对应有效点电荷，`b8m-physical` 对应物理点电荷。电荷以 e 为单位。将本包的 `src` 加入导入路径。下面假定已有 `frame`、匹配的 MolPy 力场 `ff` 与尚未求力的 MD 对象 `md`。

```python
from pathlib import Path
import json
import molpy as mp
from bind_frame import with_r1_charges

types = json.loads(Path("my-types.json").read_text())
charged = with_r1_charges(frame, Path("work/table"), type_elements=types)
terms = mp.ff.PotentialCompiler(ff).compile_typed(charged)
md.set_evaluator(terms)
md.run(charged, 64)
```

- `atoms.id` 必须与导表使用的唯一原子编号 1…N 相同。允许重排行。`atoms.mol_id` 是正整数，按模板拷贝一一对应。`bonds.atomi` 和 `bonds.atomj` 是 MolPy 的零起始行号。原子类型号和原子序数的关系由调用者给出，如 `{"1":6,"2":8}`。若有可信的 `atoms.atomic_number` 列可以省略 `type_elements`。两者都给出时必须一致。
- 适配器核对输入清单、模板图、电荷和、元素、拷贝和键连接。键级、手性、质子化、参数单位、排除和 1–4 缩放仍需要与宿主力场相符。只改电荷可能改变原始力场的物理配平。此入口拒绝穿透、多极和极化配置。
- 传入的 `frame` 保持原样。使用返回的副本编译带电势，重新求力。不要沿用上一次的势对象、力或断点续跑状态。`src/example_frame.py` 的具体 PME 网格、截断、LJ 平移、介电常数和速度属于随包案例，不应照搬到其他力场。

独立验证时，原生文本重读与直接绑定的原子身份、电荷和初态相同，积分一步后坐标、速度和力也逐项相同。有效电荷的第一步还与 40 的保存结果逐项相同。`reference/verification.json` 记录两种模式的输出摘要。此例只核对接入路径。
