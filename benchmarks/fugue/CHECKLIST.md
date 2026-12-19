# Fugue 预试进度

任务书：[BRIEF.md](BRIEF.md)。每项写明证据（提交 SHA、作业号、指标、日志位置），验证后勾选并 push。

**完成 12/12** · 2026-12-19 11:20 前期 100K 步完成，候选 `model:molcrafts/fugue@0.0.1-pretrial` 已登记并验收 · 报告：[REPORT.md](REPORT.md) · 下一步待用户决定（过拟合，见报告第 6 节）

- [x] 01. 拉取 `feat/fugue`，建 GH200 环境并重编原生库，核验硬件和三仓库 SHA
  - 2026-12-19 三仓库已对齐：molnex 本地 dev 与 `feat/general-ff-base-v0.1.0` 合并为 `590baa7`（x86 CPU 单测 4130 passed，镜像门禁、ruff、pre-commit 通过）；molhub 基线 `aa6c79b`；molpy 基线 `5381bd5`。
  - x86 `.venv-x86_64`：torch 2.16.0+cpu，原生库 CPU 版已编译。GH200 `.venv-aarch64` 构建中（作业 6932974；6932636、6932953 分别因 `module` 不可用、rustup 默认 x86 工具链失败，已修进作业脚本）。
  - 2026-12-19 GH200 作业 6945777（n511，NVIDIA GH200 120GB，CUDA 13.0 工具链，gcc 14.3.0）：`.venv-aarch64` torch 2.16.0+cu132、molpy `5381bd5`（git pin）；`build/csrc-aarch64/{molix,equivariance}` 全部 69 个目标编译完成；GH200 默认档 4131 passed、`-m gpu` 69 passed。此前两次超时的根因是作业脚本每次 `rm -rf` 构建目录（已改为增量）。
- [x] 02. MolHub 新增 SPICE，resolve/fetch SPICE 与 THEMol 042
  - molhub `feat/fugue` `757fe45`：`dataset:molcrafts/spice@2.0.1` manifest（md5 + 字节数钉住 Zenodo 10975225）与离线测试；顺带修了 `uv.lock` 失步（`24868f8`）和 registry 布局检查在 git hook 里读错仓库的问题（`944bd28`）。
  - resolve 核对：SPICE main 37,479,271,148 B；THEMol shard-042 6,842,060,936 B、shard-046 6,890,588,464 B（合计 51.2 GB）；`MOLHUB_HOME=workspaces/molhub-home`，盘余 387 GB。2026-12-19 `Molhub.fetch` 完成并按 manifest 校验：THEMol shard-042 → `files/dataset/themol/torsion-scan@1/shard-042`；SPICE main → `files/dataset/molcrafts/spice@2.0.1/main`（1390 s）。SPICE SHA-256 独立复核 = `33a2cb88…c54c7`，与任务书一致。shard-046 按 4.1 推迟到隔离检查。
- [x] 03. MolPy 过滤、身份与骨架、划分登记，验证隔离
  - molhub `feat/fugue` `bbc063a`（molpy/molrec 改为 GitHub commit 钉住，修掉坏的 `.venv-x86_64`，全套 2501 passed）、`548727e`（`molhub.dataset.fugue_pretrial` + `build_fugue_pretrial`，派生 `dataset:molcrafts/fugue-pretrial@1`，规则 `fugue-pretrial-split/1`，种子 `20261218`）。
  - 配额全满足：train PubChem 380 / THEMol-042 373；dev 256 / 252；holdout PubChem 351、THEMol-046 236、二肽 206。隔离复核：train/dev/holdout-pubchem 两两骨架交集 0；train/dev 与外部留出身份交集 0；无重复身份。THEMol 力号检查 corr 0.788（8655 段），力 = −∇E。两次重建输出字节一致。
  - **2026-12-19 发现并修复派生缺陷**：同一身份的多条记录（两条 THEMol 扫描 / 多个 SPICE 组）只保留第一条的拓扑，后续记录却按自己的原子编号存坐标；拓扑检查对每条记录用它自己的图，所以没拦住。dev 分子 200 的 37 个构象里 13–36 键长 6.6 Å，初始 dev THEMol 能量 MAE 被拖到 1878 kcal/mol。修复：`MappedGraph.correspondence`（保元素与键型的图同构）把后续记录重排到第一条的原子顺序，再对最终拓扑做构象检查；networkx 升为直接依赖。molhub `c7ed2ee`。重建后分子表、排除表字节不变（划分与隔离不受影响），五个 npz 全变；全划分扫描无超共价极限的键（最长 C–I / Si–Cl / Si–Si）。修复后再次重建，七个输出的 SHA-256 与修复后第一次逐字节相同。
- [x] 04. 写 `fugue.md` spec，实现 Fugue（nn.Module、编译零 break）
  - molnex `feat/fugue`：`d080cab`（`Derivative` 只摘两层列的 detach 缺陷：嵌套的 `topology.atoms.charge` 在推理编译里造成 graph break，已修 + 回归测试）、`8e5ff4e`（`ConformerStore`、`ConformerObjective`）、`b82dbe5`（`molzoo.fugue`：CovalentGraphEncoder + 有界头 + molpot 六项，参数每分子一次、广播到 K 构象；1,303,195 参数）、`c0de9ba`（spec §4.1/§4.2 与代码一致，镜像到 docs）。
  - 单测：有限差分力、ghost 无力、刚体运动与原子置换不变、电荷守恒、同构象同能量、padded = 单独、每个参数有梯度、推理编译 1 图 0 break；x86 全套 4156 passed。
- [x] 05. 无缓存从零初始化，验证种子和可训练参数
  - 初始化只依赖 `torch.manual_seed(seed)` 与 `FugueSpec()`，不读任何权重；init 记录写入参数分组计数（1,303,195）与参数 SHA-256，GH200 上 8 次独立启动（标定 5 + 学习率 3）参数 SHA-256 全部为 `f7af80de…`。单测保证每个参数都有非零梯度（发现并删去 `charge_head.pre` 末层在反对称差中恒抵消的 bias）。
- [x] 06. CPU FP64 数值验证，GH200 FP32 复现
  - `benchmarks/fugue/check_numerics.py`（真实 dev 批 6 分子 × 4 构象，含分子 200，参数扰动 0.02）。GH200 作业 6947953 全部 16 项通过：FP64 有限差分力 6.4e-8、损失方向导数 4.1e-9、刚体运动能量 3.4e-13 / 损失 4.0e-16、padded vs 单独 0；GH200 FP32 对 FP64：相对能量 1.4e-5、力 1.8e-6、损失 1.5e-6、梯度 2.5e-6。报告 `runs/fugue/gate-6947953/numerics.json`。
- [x] 07. 小批过拟合、梯度、断点恢复
  - 过拟合（GH200 作业 6947889，每源 4 个共 8 分子，K=8，lr 1e-3，400 步）：loss 0.80 → 0.020，能量 RMSE 6.15 → 1.29 kcal/mol，力 RMSE 19.3 → 4.09 kcal/(mol·Å)，平台即 Class-I 函数形式的下限。
  - 断点恢复（作业 6948263，B=32 K=8，40 步直跑 vs 20 + 恢复 20）：参数相对差 2.5e-8，与两次直跑之间的 GPU 原子加非确定性 2.0e-8 同级；采样器与构象 RNG 状态逐字节相同。顺带修了恢复时 `map_location=cuda` 把 CPU RNG 状态搬上 GPU 的缺陷（CPU 上测不出来）。
- [x] 08. 训练前优化门：剖析、批量标定、compiled 一致性
  - 编译：训练体与推理各 1 图 0 break；compiled vs eager 损失 1.4e-6、梯度 2.3e-6、推理力 1.1e-6。发现 `train.py` 直接用 `torch.compile` 时 `autograd.grad` 断图（`trace_autograd_ops` 只有 molix `Compiler` 打开），已改用 `Compiler(fullgraph=True, dynamic=False)`。
  - 批量标定（作业 6947953，compiled，GH200）：B48K8 45.8 步/s 0.80 GB；B96K8 47.2 步/s 1.36 GB；B96K16 45.9 步/s 69K 构象/s 1.61 GB；B96K32 47.6 步/s 2.25 GB；B192K16 43.3 步/s 133K 构象/s 2.96 GB。步速与批量无关 = kernel 启动/Python 开销受限，批量几乎免费；选 B=96 K=16。dev 全量评估 ~18 s（含首次编译）。CUDA graphs 等提速放到最后。
- [x] 09. 学习率筛选与前期 100K 步联合训练（2026-12-19 /goal 取代任务书的 8 epoch：753 个训练分子 × 96/步 ≈ 12.7K epoch，必须靠 dev 选模 best.pt）
  - 学习率筛选（作业 6948274，B=96 K=16，每个 2000 步、余弦到 0，dev 每 1000 步）：dev 分数 3e-4 → 0.0869/0.0796；1e-3 → 0.0779/0.0879；3e-3 → 0.0860/0.0964。1e-3、3e-3 在 1000→2000 步训练误差继续降而 dev PubChem（骨架不相交）变差（1e-3：E 3.43→4.16），= 已开始过拟合。选 lr 3e-4（终点最好、仍在改进）；100K 步必然深度过拟合 753 个训练分子，选模靠 dev 的 best.pt，评估改为每 1000 步。
  - 100K 步正式运行 `runs/fugue/pretrial-100k-lr3e-4`（B=96 K=16，lr 3e-4，warm-up 5% + 余弦，AdamW wd 0，clip 1.0，种子 20261219，dev 每 1000 步）：20 分钟分段续训链 6948436→6948440（段 1 `fcb86f1` 到 38361 步，段 2 `9585ff1` 起无缝续上，段 3 `9585ff1` 于 11:13:40 到 100000 步；段 4、5 空转退出），收尾作业 6949514（评估 + 登记）依赖链尾。~45 步/s。
  - 中途观察：dev 分数在 5000 步（warm-up 结束、lr 峰值）最好 0.0755（dev 两源平均 E RMSE 2.49 kcal/mol / F RMSE 6.64 kcal/(mol·Å)），之后训练误差持续下降（38K 步：train E 1.21 / F 3.95）而 dev 升到 ~0.12 = 753 个分子上的过拟合；best.pt 取 5000 步。
- [x] 10. 开发集选模，独立留出评估
  - 候选 = dev 分数最低的第 5000 步（`best.pt`）。`evaluate.py`（作业 6949514，只跑一次）：holdout PubChem E/F RMSE 3.78 / 8.68，THEMol-046 1.35 / 4.77（未见骨架 235 个：1.35 / 4.78），二肽 5.71 / 7.95；dev 2.49 / 6.64；未训练参照模型对应 21.1/50.5、4.9/38.8、33.2/51.3。推理（GH200 compiled）：训练批 5.5 ms（27.5 万构象/s），单构象 5.0 ms。全部数字：`runs/fugue/pretrial-100k-lr3e-4/evaluation.json`、[REPORT.md](REPORT.md)。
- [x] 11. MolHub 本地版本登记与重新加载验收
  - molhub `9bacd79` 新增 `molhub.release.LocalRelease`（清单写入 registry overlay、字节进共享缓存、版本不可覆盖，离线测试）；molnex `Fugue.load`（`925c7a2`）。`release.py` 登记 `model:molcrafts/fugue@0.0.1-pretrial`（`$MOLHUB_HOME/registry`，weights sha256 `a68deec6…`，card 含提交/配置/数据摘要/种子/指标/速度），再只凭坐标 `Molhub.fetch` → `Fugue.load` → dev 指标复现到 5.2e-7（相对）。未上传。
- [x] 12. 交付命令、报告和资源预算，清理临时文件
  - [REPORT.md](REPORT.md)：交付、复现命令、结果与速度、训练曲线、修掉的问题、未决建议、资源（22 个 GH200 作业共 3.06 GPU·h）。临时检查点（标定、过拟合、学习率、主运行 last.pt）已删，`runs/fugue` 余 7.0 MB（候选 best.pt + 全部日志）。
