# Fugue 预试进度

任务书：[BRIEF.md](BRIEF.md)。每项写明证据（提交 SHA、作业号、指标、日志位置），验证后勾选并 push。

**完成 1/12** · 运行中：GH200 环境构建（作业 6932974） · 阻塞：无 · 剩余时间：待实测吞吐后估算

- [ ] 01. 拉取 `feat/fugue`，建 GH200 环境并重编原生库，核验硬件和三仓库 SHA
  - 2026-12-19 三仓库已对齐：molnex 本地 dev 与 `feat/general-ff-base-v0.1.0` 合并为 `590baa7`（x86 CPU 单测 4130 passed，镜像门禁、ruff、pre-commit 通过）；molhub 基线 `aa6c79b`；molpy 基线 `5381bd5`。
  - x86 `.venv-x86_64`：torch 2.16.0+cpu，原生库 CPU 版已编译。GH200 `.venv-aarch64` 构建中（作业 6932974；6932636、6932953 分别因 `module` 不可用、rustup 默认 x86 工具链失败，已修进作业脚本）。
- [x] 02. MolHub 新增 SPICE，resolve/fetch SPICE 与 THEMol 042
  - molhub `feat/fugue` `757fe45`：`dataset:molcrafts/spice@2.0.1` manifest（md5 + 字节数钉住 Zenodo 10975225）与离线测试；顺带修了 `uv.lock` 失步（`24868f8`）和 registry 布局检查在 git hook 里读错仓库的问题（`944bd28`）。
  - resolve 核对：SPICE main 37,479,271,148 B；THEMol shard-042 6,842,060,936 B、shard-046 6,890,588,464 B（合计 51.2 GB）；`MOLHUB_HOME=workspaces/molhub-home`，盘余 387 GB。2026-12-19 `Molhub.fetch` 完成并按 manifest 校验：THEMol shard-042 → `files/dataset/themol/torsion-scan@1/shard-042`；SPICE main → `files/dataset/molcrafts/spice@2.0.1/main`（1390 s）。SPICE SHA-256 独立复核 = `33a2cb88…c54c7`，与任务书一致。shard-046 按 4.1 推迟到隔离检查。
- [ ] 03. MolPy 过滤、身份与骨架、划分登记，验证隔离
- [ ] 04. 写 `fugue.md` spec，实现 Fugue（nn.Module、编译零 break）
- [ ] 05. 无缓存从零初始化，验证种子和可训练参数
- [ ] 06. CPU FP64 数值验证，GH200 FP32 复现
- [ ] 07. 小批过拟合、梯度、断点恢复
- [ ] 08. 训练前优化门：剖析、批量标定、compiled 一致性
- [ ] 09. 学习率筛选与 8 epoch 联合预试
- [ ] 10. 开发集选模，独立留出评估
- [ ] 11. MolHub 本地版本登记与重新加载验收
- [ ] 12. 交付命令、报告和资源预算，清理临时文件
