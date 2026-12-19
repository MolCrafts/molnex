# B8-M 与 B8-M-G 的留出集复核

本包用于复算同一份 MBIS 标注上的差异。包含 643,430 个留出分子的数值误差、分组索引和几何检查结果。无需模型、RDKit、训练缓存或 MD 引擎。

```bash
sha256sum --check --quiet SHA256SUMS
python audit_coverage.py
```

使用 Python 3.12 与 NumPy。先按 SHA-256 校验 8 对分片的行序、每个 UID 和 120,830 个骨架的分组，再从数值记录复算 53 个分组以及 8 项几何检查。统计时同时保留每个分子等权和每个骨架等权的口径。`excluding_panels` 去除同源监控、诊断和已用面板的整组骨架，只剩 222,108 个分子、99,296 个骨架。

- `coverage/0.npz` 至 `7.npz` 的 `results` 为结构化数组。`scores` 每行先列 B8-M，再列 B8-M-G。各列依次为 1.6 倍半径表面的 ESP RMSE 和分子偶极向量误差，单位 kcal/(mol·e) 和 D。`atomic_rmse` 是相对 MBIS 单极的原子电荷 RMSE。`drift`、`tie` 分别为电荷守恒和等价组约束偏差，`rms_correction`、`delta_max`、`q_max` 是电荷修正 RMS、最大修正量和最大绝对电荷。上述电荷单位均为 e。
- `geometry/` 中同名分片的 `records` 保存同一 UID、净电荷、最短键、最长键、最近原子间距以及最长键两端的原子序数。距离单位 Å。`grouping/index.npz` 包含匿名骨架序号、元素位图和排除标记，位图顺序见同目录 `manifest.json`。
- `grouping/rejected.json` 列出全部 80 个未通过导表器几何检查的样本。此处 80 个最长键均超过 4 Å。原始计算保留全部样本，这些条目宜回查原子对应、坐标和拓扑。通过距离检查并不能保证手性、几何质量或电荷可靠。

本包没有原始坐标、密度、SMILES 或训练记录。数据覆盖与独立量化验证分开，不能根据这 643,430 行直接判断第二构象上的可迁移性。模型、量化结果与决定规则见配套 `general-ff-19-evidence.zip`。
