# Qdrant 全量测试唯一失败分析：prefix on a zero-vector tie

日期：2026-11-28  
输入：[failures.json](qdrant-full/20261128T061943Z-random/failures.json)  
运行：10000 条，collection `vdbfuzz_qdrant_full`，seed 700

## 1. 结论

**框架侧 oracle 误报，不是 Qdrant 的 bug。**

Qdrant 的返回是合法的 top-k：所有候选分数都为 `0.0`，`limit=7` 和 `limit=8` 在边界上选择了
不同的并列点。框架的 `prefix` oracle 假设“limit=7 的 id 序列必须是 limit=8 的前 7 个”，但
Qdrant 只承诺按 score 排序，不承诺同一 score 内部的顺序。

## 2. 失败请求

```text
kind=vector
vector=[0.0 x 128]
limit=8
metric=COSINE
search_params={"exact": true}
search_chaos=true
```

返回的 8 个 point 全部 `score=0.0`。

## 3. 复现

直接请求同一 collection：

```text
limit 7 -> [40, 92, 39, 5, 22, 43, 57]
limit 8 -> [40, 92, 39, 5, 22, 43, 37, 57]
limit 9 -> [40, 92, 39, 5, 22, 43, 37, 50, 57]
```

三组结果都满足：

- 8/8、9/9 个点被返回；
- 所有 score 都是 `0.0`；
- 在并列集合内，位置 6/7 的 `57`、`37` 可以互换。

这是 tie ordering，不是漏召回、不是重复点、也不是错误 score。

## 4. 为什么是框架误报

`check_prefix` 之前只判断：

```text
small_ids == large_ids[:len(small_ids)]
```

没有考虑 page boundary 上的 score tie。

正确关系是：

```text
strict score ordering -> prefix 成立
equal score at boundary -> 允许不同成员
```

Qdrant 的 `exact=true` 只保证 exact scoring，不保证 tie 内部顺序；`search_chaos` 生成的零向量
把所有 point 变成同分，因此触发了这个假设。

## 5. 修复

`check_prefix` 新增边界 tie 判断：

- 如果 smaller 的最后一个 score 与 larger 的下一个 score 相等，则跳过 prefix 比较；
- 如果 score 序列本身不同，仍然报 violation；
- 真实召回/排序错误仍会被检测。

新增测试：

```text
test_a_tie_at_the_page_boundary_is_not_a_prefix_violation
```

验证：

```text
Ran 862 tests in 15.1s
OK
```

另用同一 full workload 重跑 1000 条：

```text
count=1000
failed=0
oracle_violations=0
violation_counts={}
```

## 6. 建议

1. 用修复后的代码重跑完整 10000 条，确认这条误报消失；
2. 后续如需检测 tie 内部顺序，应比较 score multiset / 并列集合，而不是 id prefix；
3. `offset_window` 对 tie 也可能有同类假设，建议后续一起审计。
