# 给离线分片工具增加周期刚体高阶多极

此扩展配套 `general-ff-43-tables.zip`。将 43 的导表包解压到同级目录 `../tables43`，将本包解压到一个独立的新目录。在本包目录运行以下命令。两者共用 CPU 分片，无需训练环境或 GPU。已测试 Python 3.12、PyTorch 2.14、NumPy 2.5.5、SciPy 1.18.1、[配套的 MolPy](../MOLPY.md)。

```bash
sha256sum --check SHA256SUMS
(cd ../tables43 && sha256sum --check SHA256SUMS)
python box.py --base ../tables43 requests/mix-r2-P.json --plan
python box.py --base ../tables43 requests/mix-r2-P.json --slice selected
python box.py --base ../tables43 requests/mix-r2-P.json --weights selected --out system
cd system
OMP_NUM_THREADS=1 lmp -in system.in
```

`--base` 用于查找固定版本的代码和默认权重。`--weights` 覆盖权重目录，可指向已裁剪的分片。既有清单要保留，不能用别的模型替代。`--out` 的目录须为新目录，生成后可独立复制。MD 阶段不依赖任何上述 Python 文件。

### 体系输入

`requests` 有 20 个 JSON，`water` 和 `mix` 是动力学演示，`shifted` 和 `reordered` 是平移和重排的单点对照。每种分子只提供一个模板。`smiles` 包含显式氢、形式电荷和从 1 开始的映射号。`copies` 为按映射号排列的每份拷贝的完整坐标，单位 Å，不能将分子内部先折回周期盒。各份拷贝应能用正旋转和平移重合。拷贝翻转手性、改变内部几何、切断键或改变映射后，不能继续假设同一组位点矩有效。

- `permanent_rank` 可选 1 或 2。`polarization` 为布尔值。另支持 0 阶且打开极化。仅需点电荷加静态短程时，请用 36 的原生普通长程库仑入口。无短程项的静电单点请用 43。
- `short_range` 固定 `"27A"`，`penetration` 固定 `true`。永久高阶项为点多极。`box_A` 是 (24,32] Å 的中性立方盒。`steps` 为 0 到 4096 的整数，`save_every` 为正整数且整除步数。生产时长没有在此验收。
- 至少两份分子，每种分子至少三个非同位素原子。支持 H、C、N、O、F、P、S、Cl、Br、I。显式图直径至多三条键，跨边界也要满足最小间距大于 0.45 Å。每个不同映射图只调用一次 R1。
- 原生运行和分项定义见 [NATIVE.md](NATIVE.md)。两个测试盒通过了数值一致性检验，不能据此向更宽的化学域、柔性或热力学精度外推。
