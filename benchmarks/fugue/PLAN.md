# Fugue 正式训练方案（2026-12-19）

对比对象：**ByteFF-26**（ByteDance-Seed/byteff2 v1.1.x，THEMol 上联合训练的固定电荷 Class-I，五成员集成）与 **ByteFF-Pol-25**（同仓库，可极化力场，非键项拟合 ALMO-EDA 二聚体数据）。用户要求：高级项（极化、电荷转移、exp-6 排斥 + 阻尼色散）**可逐项开关**；**同一个网络**也能给出只有点电荷库仑（coul-only）的参数。

所有误差以 meV（每分子相对能量）和 meV/Å（力分量）报告，换算经 `molix.units`。

## 1. 对比对象要求什么

| | ByteFF-26 | ByteFF-Pol-25 |
|---|---|---|
| 函数形式 | 谐振键、谐振角、周期扭转 n=1–4（相位 0/π）、improper `k[1+cos(2ψ−π)]`、LJ 12-6、点电荷库仑 | 键项沿用 ByteFF；非键：exp-6 排斥 + r⁻¹² 墙、阻尼 C6 色散（s_disp = 120）、点电荷、Thole 类诱导偶极极化、电荷转移 `ε/r⁴·exp[−(λr*/r)³]`；α、C6、r* 由 MBIS 有效体积按 Tkatchenko–Scheffler 缩放 |
| 网络预测 | 键项全部；q（BCC，守恒）；σ/ε 拟合 GAFF-2.2 | q、V_eff（→α、C6、r*）、ε_rep、λ_rep、ε_ct、λ_ct，逐原子，配对规则得到逐对参数 |
| 训练数据 | THEMol，B3LYP-D3(BJ)/DZVP：优化几何 + Hessian、torsion 扫描（约束弛豫） | ωB97M-V/def2-TZVPD ALMO-EDA：60,790 个二聚体 × 100 构象 ≈ 6M；MBIS 电荷与体积（PBE0/def2-TZVPD）用于预训练 |
| 训练流程 | 预训练（GAFF2/AM1-BCC 目标）→ 训练（partial Hessian MAPE + torsion Boltzmann MSE，三轮 optimize-and-train）→（论文版另有离平衡 E/F 微调） | 预训练（ByteFF 键项 + MBIS）→ 冻结主体、只训非键输出层，四个 EDA 分量分别加权 → 微调 torsion |
| 基准 | torsion RMSE / Boltzmann RMSE（截断与尺度 2 kcal/mol）；平衡几何 RMSD、TFD、ΔΔE；SPICE 离平衡 E/F（PubChem、DES 单体、二肽） | 纯液体密度与汽化焓（QUBEKit 96 个）、ThermoML 二元密度、CRC 密度；电解质密度、粘度、电导率 |
| 元素 | ChEMBL/ZINC 片段（含带电质子化态） | C H O N P S F Cl Li |

ByteFF 论文 SPICE 离平衡表（ByteFF-joint，非 26 版）：PubChem E 100 meV / F 291 meV/Å，DES 单体 56 / 234，二肽 100 / 230；GAFF-2.2 分别为 208 / 611、117 / 464、225 / 542。ByteFF-Pol 纯液体：密度 MAE 0.029 g/mL，汽化焓 MAE 0.95 kcal/mol（41 meV/分子）。ByteFF-26 与 ByteFF-Pol-25 的数要我们自己在同一测试集上重算（第 5 节）。

## 2. 网络：一个编码器，逐项可开关的能量

```
CovalentGraphEncoder（共享）
├── 键项头：bond / angle / proper / improper          （始终开）
├── 电荷头：q（键电荷转移，总电荷严格守恒）            （始终开）
├── 范德华：lj（σ, ε）  或  exp6 + disp（V_eff, ε_rep, λ_rep）   二选一
├── polarization（α ← V_eff，Thole 诱导偶极）           开关
└── charge_transfer（ε_ct, λ_ct）                      开关
```

- **开关在构造时决定**（`FugueSpec.terms`），关掉的项不建模块、不进热路径、不导出；没有运行期分支（AGENTS.md）。
- **同一网络给出 coul-only**：电荷头与范德华头额外读入"当前开着哪些项"的嵌入。训练第二轨时每个批次抽一种项组合（coul-only、+pol、+pol+ct …），各组合都对同一 QM 目标算损失。于是同一组权重在 coul-only 下输出的是**有效固定电荷与配套 LJ**（隐含平均极化），在 +pol 下输出的是永久电荷与极化率，而不是简单地把极化项置零。批内项组合是常量，每种组合一张静态编译图。
- 键项头不读开关：键项在各模式下共用。

## 3. 两条训练轨道

**第一轨（现在开训）：Fugue-26，coul-only，对标 ByteFF-26。**

- 数据 `dataset:molcrafts/fugue-themol@1`：THEMol torsion-scan 分片 040–045、047–049，单一理论水平 B3LYP-D3(BJ)/DZVP（与 ByteFF-26 同一数据源）；骨架不相交 90/5/5；分片 046 为身份不相交外部留出（5000 分子）；SPICE PubChem（2000）、DES 单体、二肽作为另一理论水平的离平衡测试（只评估，不训练），对应 ByteFF 论文的离平衡表。
- 不再用 `fugue-open@1` 训练：它把 SPICE（ωB97M）与 THEMol（B3LYP）两个理论水平的相对能量混在一个固定电荷模型里，目标不自洽，也和 ByteFF-26 不可比。
- 阶段（用户裁决"先一阶再 Hessian"）：
  1. **E/F 阶段（本次）**：每分子相对能量 + 力 + 低能构象加权力，LJ 先验；
  2. Hessian 精修：`dataset:themol/hessian@1` 平衡几何与 Hessian，partial Hessian 损失；
  3. 电荷：偶极监督（THEMol MBIS 分子偶极，用户已允许偶极监督电荷，不用逐原子电荷标签）。
- 门槛：新数据上重跑数值门槛（FP64 有限差分、FP32 对 FP64、compiled 对 eager），学习率筛选 3e-4 / 1e-3 / 2e-3，自动取 dev 最优，然后续训链。

**第二轨（第一轨跑的同时实现）：Fugue-Pol，对标 ByteFF-Pol-25。**

- 新增头：V_eff（TS 缩放出 α、C6、r*）、exp-6 排斥、阻尼色散、电荷转移；molpot 已有 `RepulsionExp6` / `DispersionC6` / `ChargeTransfer`（ByteFF-Pol 同形）与 `Polarization`，但后者的 CG 求解有数据相关的 `break` 与 `if`，编译不干净，要改成固定迭代或小分子直接求逆（ByteFF-Pol 训练里也是直接求逆）。
- 数据：THEMol `mbis@1`（31 GB，MBIS 电荷、体积，与 ByteFF-Pol 预训练标签同源）；ByteFF-Pol-25 公开的 cluster 训练/验证子集（先核对许可与大小）；SPICE DES370K 二聚体（ωB97M 总能，无 EDA）。
- 从第一轨权重热启动；按第 2 节抽项组合训练，同时约束 coul-only 模式不退化（第一轨指标作为回归门槛）。
- 液体性质需要能跑诱导偶极的引擎：LAMMPS 的 `amoeba` 或 Drude 映射，待定；ByteFF-Pol 用打过补丁的 OpenMM。我们的元素表没有 Li，电解质基准暂不在范围内。

## 4. 存储

项目配额剩约 320 GB（19.22T/19.53T 软配额）。全量 THEMol（torsion-scan 347 GB、hessian 241 GB、torsion-relax 4.8 TB）放不下：第一轨用 10 个 torsion-scan 分片（约 69 GB 原始 + 派生），Hessian 阶段按需取分片，用完的原始分片可删（MolHub 能按摘要重取）。

## 5. 与 ByteFF 的对比协议

在仓库外（任务书：git 不放第三方对比）用 byteff2 生成 ByteFF-26（五成员）与 ByteFF-Pol-25 对每个测试分子的参数，经 molpot 的同形能量项算能量和力（注意 ½k 约定换算），与 Fugue 在**同一批构象**上比：

| 指标 | 集合 | 公平性 |
|---|---|---|
| 离平衡相对能量与力 RMSE | SPICE PubChem / DES 单体 / 二肽 | 双方都没训练过 SPICE：公平 |
| torsion 能量 RMSE、Boltzmann RMSE（2 kcal/mol） | THEMol-046 | ByteFF-26 训练过全部 THEMol（含 046）：对它有利，如实标注 |
| 平衡几何 RMSD / TFD / ΔΔE、Hessian 频率 | THEMol hessian 留出 | 同上 |
| 二聚体 EDA 分量误差、液体密度与汽化焓 | ByteFF-Pol 验证集、QUBEKit 96 | 第二轨 |

ByteFF 的 torsion 指标用约束 MM 弛豫后的扫描；我们先报 QM 几何上的单点误差，约束弛豫评估作为第二步补上。每项都附 compiled 速度（参数化每分子耗时；MD 速度与 GAFF2 同形式）。

## 6. 本次开训的配置

`fugue-themol@1`；B = 192 分子 × K = 16 构象（标定：至 B192K16 步速不变，约 46 步/s）；AdamW，余弦退火，5% warm-up；学习率由预检筛选；300K 步；每 5000 步 dev 评估并保留最优；20 分钟一段的续训链，账户 naiss2026-4-715-gpu；结束后留出集评估一次、本地 MolHub 登记 `model:molcrafts/fugue@0.1.0`（不上传）。
