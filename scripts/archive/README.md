# Archived probes

这些脚本是历史差分/探针工具，**保留用于复核当时的实测结论，不是方法的一部分**，
也不再随代码演进维护：

| 文件 | 原用途 | 现在由什么覆盖 |
| --- | --- | --- |
| `lifecycle_coverage.py` | 单独跑一遍 DDL/索引/分区序列 | `vdbsmith --scene` + `--lifecycle-rate` |
| `lifecycle_diff.py` | flush/release/load/compact 前后对比答案 | 生命周期 op 的后置条件 oracle（不做差分） |
| `state_fuzz.py` | 写后读状态循环 | `--lifecycle-rate` 的 insert/drop/flush op |
| `state_lifecycle.py` | 分区生命周期 | `create_partition` / `drop_partition` op |
| `index_metric_diff.py` / `index_switch_diff.py` | FLAT vs AUTOINDEX 召回对比 | `create_index` / `list_indexes` op |
| `metric_diff.py` | COSINE/IP/L2 对比 | 由 schema 变体与 `state.metric` 决定 |
| `nq_block_diff.py` | nq>1 与逐个请求的块对比 | 查询族自身的 batch oracle |
| `diffcheck.py` | 上面这些脚本用的快照比较库 | 已随差分方向一起退役 |

注意：这些脚本 import `vdbsmith.diffcheck`，而该模块也移到了本目录，因此它们**不能直接运行**，
仅作参考实现保留。要复现当时的结论，请用 `output/FRAMEWORK.md` 里记录的实测事实与对应 issue 文件。
