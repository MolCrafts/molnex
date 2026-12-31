# 一次推理，导出原生静电参数

最新入口见 [B8-M R1 的电荷与物理开关](production/DEPLOY.md) 和 [非键参数表与原生引擎](ENGINE.md)。前者供已有体系替换静电。后者另提供已导出、可直接运行的测试体系，覆盖静态与互诱导两档。下文保留早期包的命令。

实验 18 的 [B8-M 导出指南](medium/README.md) 覆盖 `b8m`、`b8m-physical`、元素分片、物理开关和独立的 `charges.tsv` 与 `charges.in`。[实验 19 的使用说明](conditioned/README.md) 还提供了将电荷直接写入 LAMMPS 数据文件的命令，以及可选的参考几何校正。完整权重与前序模型分包。下文命令仍使用实验 08–17 的导出包。

`export_system.py` 整理了本轮已经过数值验证的导出分支。生产用力场仍需独立的物性、环境覆盖和短程联合验证。指定模型、输入类型和静电开关，程序离线生成参数。MD 只读取 `native/` 下的原生文件。网络在导出后退出。

## 先跑一个周期体系

下面的路径相对 `general-ff-export.zip` 解压根目录。导出环境使用 Python 3.12、CPU PyTorch 2.14、NumPy 2.5.5 和[本工作区配套的 MolPy](MOLPY.md)。MolPy 负责读写体系、核对拓扑和导出前的几何检查。历史压缩包的依赖以包内清单为准。仓库环境使用 `benchmarks/general_ff/export_system.py`，以 `--weights` 指向包内 `weights`。直接跑已导出的体系只需另一个 `general-ff-16-native.zip` 或 `general-ff-10-native.zip` 和 LAMMPS。

```bash
sha256sum --check --quiet SHA256SUMS
python src/export_system.py examples/box.json work/q --input examples/box --model b7s
cd work/q/native
lmp -in system.in
lmp -in ../../../examples/in.dynamics-point
```

`system.in` 对原体系做 `run 0` 单点，LAMMPS 会提示没有负责积分的 fix。示例 `in.dynamics-point` 才做周期 MD。它按原算例的盒长、单位、介电与长程设置，做 400 步预松弛、1 ps 恒温和 1 ps 微正则。只将这个脚本用于配套盒子。请在自己的体系中保留已审核的积分、约束、边界、温压控制和长程设置。所有命令从各自的可写 `native/` 目录执行。

## 选择相互作用

```json
{
  "interactions": ["electrostatics"],
  "electrostatics": {
    "permanent_rank": 0,
    "polarization": false,
    "penetration": false
  }
}
```

上面是周期请求的节选。`permanent_rank` 可以表示单极、偶极或四极所达到的最高阶。`polarization` 指原生引擎互诱导，`penetration` 指不同原子的价电子云在近处重叠产生的永久静电差值。各后端可执行的组合不同，无法表达时导出失败，绝不静默降阶。所有模型参数和力场参数都是固定的。激活极化时，随位置更新的诱导偶极由原生求解器计算。

| 任务 | 模型与请求 | 输出与适用范围 |
| --- | --- | --- |
| 只要有效点电荷 | `b7s` 或 `b7e`，`box.json` | 固定拓扑，原生电荷。共享版 B7-S 为单分子 ESP 候选，B7-E 用于真实的按元素裁剪 |
| 物理点电荷 | `b5all`，`box.json` | 同一 B5-all 物理母模型的直接电荷。关闭高阶读出 |
| 周期电荷穿透 | `b5all`，`box-cloud.json` | 适用于已核验格式的正交 GAFF2 盒子。维持 1–4 和 PPPM 或 Ewald，额外的交叉表随类型数平方增长。接触下限 0.55 Å |
| 永久偶极或四极 | `b5all`，`dipole.json` 或 `quadrupole.json` | 弯曲 H₂O、H₂S 小团簇。只验收静电分量 |
| 继承固定响应 | `b5all`，`water-fixed.json` | 水团簇的静态永久矩和外部指定的水原子极化率 |
| 学习响应开关 | `b5all`，`neutral.json` 或 `response.json` | 物理单极不变，开启时增加独立学习的各向同性极化率 |
| 非周期穿透开关 | `b5all`，`water-point.json` 或 `water-cloud.json` | 固定单极与原生 HIPPO 穿透分量的单点验证 |

后两种非周期请求限 H/C/N/O/S/Cl 中性显氢小分子，原生分项示例的分子图直径至多 3 条键。非周期分项文件省略通用成键、排斥、色散等项，不可直接用于自由动力学。AMOEBA/HIPPO 分项选择器固定在本次验证的 LAMMPS 22 Jul 2025 Update 4，其他版本需重新核对。B7 的有效单极不能直接与 B5 物理电子云和诱导项叠加。

```bash
python src/export_system.py examples/box.json work/e --input examples/box --model b7e
python src/export_system.py examples/box-cloud.json work/cloud --input examples/box --model b5all
python src/export_system.py examples/box-cloud.json work/compact --input examples/box --model b5all --compact
python src/export_system.py examples/response.json work/response --model b5all
python src/export_system.py examples/quadrupole.json work/quadrupole --model b5all
```

在 `work/cloud/native` 或 `work/compact/native` 内使用 `lmp -in ../../../examples/in.dynamics-cloud`。2,049 点内部样条网格已在混合盒的四个构型、两档步长上通过数值检验。默认使用 16,385 点。输入表文件相同。点电荷仍明显较快。缩小权重只影响准备阶段，MD 速度由所选原生势与求解器决定。

## 自己的输入和输出

- 参考 `examples/box` 和 `examples/box.json`。前者是 MolPy 输出的 real 单位 full 风格固定拓扑初始单点输入。后者包含类型到原子序数的字典、带显式氢和编号的 SMILES、一个参考实例的原子 ID。每个分子有单独的整数分子编号。准备阶段按类型顺序、连接关系和净电荷核对复制实例。仅元素计数无法区分异构体。改变化学态或拓扑时需重新导出。
- `native/` 只包含引擎文件。`records/` 给出模板映射、请求和参数记录。其 `manifest.json` 保留原导出器的文件名，其中的引擎文件实际位于同级 `native/`。`export.json` 提供最终分区、哈希、推理次数和 B7 分片清单。输出目录必须是新目录，失败不会覆盖原有体系。
- 对 H/C/N/O，B7-E 只需要 `manifest.json`、`manifest.sha256`、`shared.pt` 和 `z1.pt`、`z6.pt`、`z7.pt`、`z8.pt`。参数数目从 3,311,360 降至 1,726,208。B7-S 对应 1,134,592 降至 1,132,544。关闭响应时无须 `response.pt`。选用 B7 时不读 B5-all 检查点。单体建表一次，重复实例共享参数。
- `python check_examples.py work/checks` 从权重重建全部 12 组示例，核对本机生成文件和 `proof` 中的验收记录。原生回放驱动器在 `interface/tests/general_ff/native_export_system.py`，参数为 `work/checks`、引擎绝对路径和新的 JSON 文件，可加 `--library-path`。单点、短轨迹与原生输入等价性均已核验。单独的静电分项、实验盒的数值稳定和生产级物性属于不同的验收范围。
- 详细实验见 10、12、13、14、15、16、17 的规格和重现包。2,200 个匹配单点显示，继承的短程排斥可主导总误差。请保留原力场对照，未经联合物性验证不要作为默认生产配方。
