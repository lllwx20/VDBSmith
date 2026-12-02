# Qdrant facet：大数据 / 多 segment / exact=false / tie

日期：2026-11-28  
Qdrant：**1.20.2**

## 1. 测试数据

[qdrant_config.large.json](qdrant_config.large.json)：

```text
collection: vdbfuzz_qdrant_large
rows:       5000
vectors:    embedding 32, COSINE
scalars:    doc_id(int), category(string), active(bool)
batch:      50
segments:   8 (Qdrant collection info)
group:      doc_id / 100 groups
```

prepare：

```text
created=true
upserted=5000
ready=true
```

## 2. 300 条 exact=false 纯 facet

```powershell
python -m vdbsmith --run-config run_config.qdrant_facet_large.json
```

```text
count=300
failed=0
kind_counts={facet:300}
coverage_counts={facet:300, facet_filtered:156, filtered:156}
oracle_violations=0
violation_counts={}
check_counts={facet_repeatability:31, response:31}
http_status={200:300}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-facet-large-approx/20261128T080150Z-random/summary.json)

## 3. exact=false 实测

在 5000 行、8 segments 上直接比较：

```text
category: exact 13 buckets sum 5000
          approx 13 buckets sum 5000
          counts/values same

active:   exact 2 buckets sum 5000
          approx 2 buckets sum 5000
          counts/values same

doc_id:   exact 100 buckets sum 5000
          approx 100 buckets sum 5000
          counts/values same
```

结论：在这个 Qdrant build 上，带 payload index 的 keyword/integer/bool facet 即使
`exact=false` 也返回了精确计数；**不能把它当作跨版本保证**。因此框架对 `exact=false` 仍只做：

- shape / limit / ordering；
- repeatability；
- 不做 profile exact-count 比较。

## 4. tie 顺序实测

真实并列：

```text
category: group-0 = 119, group-5 = 119
doc_id:   20/22/23 = 42
          25/27 = 41
          ...
```

Qdrant 返回 counts 非递增，并列内部的 value 顺序没有语义保证。

框架当前行为：

- 接受 `5,5` 和另一个顺序的 `5,5`；
- 接受 truncation 时任意 tied 子集；
- 不比较同 count 的 value 顺序；
- 新增测试：
  - `test_tied_counts_are_acceptable_in_any_order`
  - `test_a_tied_subset_at_the_limit_is_accepted`
  - `test_exact_false_does_not_use_profile_counts`

## 5. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 873 tests in 15.4s
OK
```

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 6. 当前边界

- `exact=false` 不做精确 count，因为没有 Qdrant 跨版本保证；
- tie 内部顺序不检查；
- 多 segment 的真实 count 差异只有在上游实现改变时才会出现；
- group/aggregation 的 tie 仍按各自规则处理。

## 7. 下一步

P1 facet 剩余：

1. facet scheduler / coverage 权重；
2. 更复杂 nested object array / `nested` payload type。

之后进入 Qdrant FTS/BM25、JSON/array predicate、第三后端。
