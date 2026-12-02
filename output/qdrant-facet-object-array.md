# Qdrant facet：nested object array（`items[].kind`）

日期：2026-11-28  
Qdrant：**1.20.2**

## 1. 实现

### Dataset

新增：

```json
"object_array_fields": {
  "items": {
    "kind": "string",
    "n": "int"
  }
}
```

生成：

```json
"items": [
  {"kind": "a", "n": <row_id>},
  {"kind": "b", "n": <row_id + 1>}
]
```

### Qdrant data plane

Qdrant 的 object-array leaf path 是 `items[].kind`，不是 `items.kind`。
实测：

- 索引 `items[].kind` → facet 正常；
- 索引 `items.kind` → index 存在但 facet 空；
- `items` 本身没有可 facet 的标量 index。

`QdrantDataPreparer.prepare()` 现在为每个 property 建：

```text
items[].kind -> keyword
items[].n    -> integer
```

`QdrantProfiler.columns()`：

- 读取 object-array path；
- 把每个元素的属性值拍平成 element multiset；
- `sum(count)` 可以大于 point 数（当前 240 vs 120）。

### Generator / Oracle

- facet 候选字段增加 `object_array_paths`；
- object-array facet 不生成同字段 filter（与 array 一致）；
- 使用 array 语义：element multiset，`facet_total_count` 跳过，exact compare 仍逐元素做。

## 2. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_objarray
created=true
upserted=120
ready=true
```

### 100 条纯 facet

```text
count=100
failed=0
kind_counts={facet:57, filtered_vector:29, query:5, vector:9}
coverage_counts={facet:57, facet_exact:57, filtered:34, nq_gt1:6, offset:8}
oracle_checks=15
oracle_violations=0
violation_counts={}
response_checks=86
serialization_errors=0
transport_errors=0
```

facet 到 57 次后 scheduler 饱和并让位给其他 family；仍然 0 failure / 0 violation。

### 强制覆盖（no scheduling）

60 条 no-errors-only：

```text
facet keys:
  category:      20
  items[].kind:  16
  items[].n:     14
  doc_id:        10
```

### Profile / facet 对齐

```text
count=120

items[].kind : sampled=120 array=True distinct=2   sum=240  a=120 b=120
items[].n    : sampled=120 array=True distinct=121 sum=240

items[].kind facet : hits=2   sum=240  a=120 b=120
items[].n facet    : hits=121 sum=240
```

object-array 的 facet count 是元素计数，不是 point 计数；与 profiler 的 element multiset 一致。

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 879 tests in 15.5s
OK
```

新增测试：

- object-array config 解析；
- `items[].kind` payload index；
- profiler 的 object-array element multiset；
- generator 生成 object-array facet；
- exact facet count oracle。

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 4. 当前边界

- object-array filter 谓词还未生成（只支持存储 + facet）；
- same-field filtered object-array facet 不生成；
- 多 property 的 AND/OR 跨元素语义还没有进入 generator；
- `exact=false` 仍只做结构检查。

## 5. 下一步

P1 facet 已完成。接下来进入 P2 查询面：

1. Qdrant FTS/BM25；
2. JSON/array filter 谓词；
3. `nested` filter 条件与 object-array 查询；
4. 第三后端。
