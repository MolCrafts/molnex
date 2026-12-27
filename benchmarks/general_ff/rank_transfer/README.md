# 跨域静电与总能回顾

[主要数值和局限](RESULTS.md) · [设计](../../../.claude/specs/general-ff-68-rank-transfer.md) · [最初的对照组](../benchmarks_zh/TRANSFER.md)

## 输入

沿用内部合规下载的原始数据和带指纹的缓存。`R27` 含 27 的 `retrospective` 历史数组和结果。`R30`、`R31`、`R26`、`R25`、`R22`、`R23` 分别对应合力、静电、跨域、早期静态表、R1 和官方对照运行目录。`SPLINTER_CACHE` 为包含 SPLINTER 坐标的本地缓存，`WEIGHTS` 为 [61 的权重目录](../rank_delivery/README.md)。沿用各源数据限制，不重新发布原始坐标、标签或单体结构。输入有版本检查，不能用随机下载的新分片替代。

在本仓库的虚拟环境中，将 `ROOT` 设为仓库根目录，`OUT` 设为未用的新目录。下例串行执行。SPLINTER 可将四个分片放在不同 CPU 进程，待全部完成后再按分片序号合并。

```bash
set -euo pipefail
export PYTHONPATH="$ROOT/benchmarks/general_ff:$ROOT/src:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUT"/{evidence,shards,pilot,records}
cp "$ROOT/.claude/specs/general-ff-68-rank-transfer.md" "$OUT/evidence/spec.md"
src=("$R27" "$R30" "$R31" "$R26" "$R25" "$R22" "$R23" "$SPLINTER_CACHE" "$WEIGHTS" "$OUT")
for domain in des atlas splinter; do
    count=1
    if [[ $domain = splinter ]]; then count=4; fi
    python -m rank_transfer.replay "${src[@]}" "$domain" 0 --shards "$count" --pilot 10
    stamps=()
    for ((i=0; i<count; i++)); do
        python -m rank_transfer.replay "${src[@]}" "$domain" "$i" --shards "$count"
        file="$OUT/shards/$domain-$count-$i.json"
        stamps+=("$(sha256sum "$file" | cut -d' ' -f1)")
    done
    python -m rank_transfer.score "${src[@]}" "$domain" --shards "$count" "${stamps[@]}"
    stamp=$(sha256sum "$OUT/records/$domain-60A.json" | cut -d' ' -f1)
    if [[ $domain = atlas ]]; then
        python -m rank_transfer.coverage "${src[@]}" "$domain" "$stamp"
    fi
    python -m rank_transfer.extend "${src[@]}" "$domain" "$stamp" --control
done
```

重放新表时另用 `--run "$R65" --release "$RELEASE_ID"` 取代 `--control`，其他输入不动。`RELEASE_ID` 需匹配训练封存的清单，不能在同名目录覆盖既有结果。

## 60A 核验记录

|`records/` 下文件|本轮 SHA-256|
|---|---|
|`des-60A.json`|`f444d831bdcfc108ca4db57c442cb7d320dde86f7f10a40ee8ee9fa4a3917e0a`|
|`splinter-60A.json`|`3950eec54dbe9130dd816cbe5bd19a195976a75dbc7bfc7a86c64b27d78615bf`|
|`atlas-60A.json`|`8fdd7bfdb1e1614626460abd579be95e6dd30934abe385dea10652197edc95d1`|
|`coverage-60A.json`|`8877991fd36725b3c9a4e44f54cf6c9ce8ee7ee2eee381279bba03e55d342a55`|

每份结果引用本轮完成时间、分片数组与代码的指纹。重新运行时哈希可能变化。要对照有效行掩码、分子对和帧数、历史复算、诱导残差、各组误差和区间。分片先校验独占行号，再拼回原始位置。`control` 对照逐帧核对预测。不能仅按汇总均值判断成功。
