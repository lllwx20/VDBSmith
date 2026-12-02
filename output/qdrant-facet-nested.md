# Qdrant facet 专项：nested JSON path / UUID

日期：2026-11-28  
Qdrant：**1.20.2**

## 1. 实现内容

### Dataset config

新增：

```json
"json_fields": ["meta"],
"json_paths": {
  "meta.color": "string",
  "meta.n": "int",
  "meta.nested.x": "int"
},
"uuid_fields": ["owner_uuid"]
```

- `json_paths` 是 JSON 列内部可 facet 的 leaf path；
- `uuid_fields` 生成确定性 UUID 字符串，Qdrant 以 `uuid` payload schema 建索引；
- `generate_entity` 生成 UUID 与已存在的 JSON 嵌套对象。

### Qdrant data plane

`QdrantDataPreparer.prepare()` 现在创建：

```text
json path -> keyword / integer
uuid field -> uuid
```

索引创建带 `?wait=true`；实测 nested/UUID 索引必须等 completed，否则 facet 仍报
`No appropriate index`。

`QdrantProfiler.columns()`：

- 读取 scalar / array / uuid / json_paths；
- scroll 返回的是嵌套对象，profiler 用 `_nested_value` 拍平成
  `meta.color`、`meta.nested.x` 这样的列名。

### Generator / capabilities

facet 候选字段增加：

- `uuid_fields`（按 string bucket）；
- `json_paths`（按声明的 int/string bucket）。

新增 `Vocabulary.supports_json_array_filter`：

- Qdrant 为 `False`；
- 即使配置 JSON/array 字段，`json_array_rate` 也不会生成 adapter 无法序列化的 `RawFilter`；
- JSON/array predicate 查询仍不在当前 Qdrant 查询面。

## 2. Live 验证

### prepare

```text
collection=vdbfuzz_qdrant_nested
created=true
upserted=120
ready=true
```

### 100 条纯 facet

```text
count=100
failed=0
kind_counts={facet:100}
coverage_counts={facet:100, facet_exact:100}
response_checks=100
oracle_checks=13
oracle_violations=0
violation_counts={}
serialization_errors=0
transport_errors=0
```

[summary](output/qdrant-facet-nested/20261128T064518Z-random/summary.json)

### 字段覆盖

40 条 no-errors-only：

```text
facets=40
key counts={
  owner_uuid: 9,
  category: 8,
  meta.n: 7,
  doc_id: 6,
  meta.nested.x: 5,
  meta.color: 5
}
```

### Profile / facet 对齐

```text
count=120

meta.color    : sampled=120 nulls=0 distinct=2   sum=120
meta.n        : sampled=120 nulls=0 distinct=120 sum=120
meta.nested.x : sampled=120 nulls=0 distinct=7   sum=120
owner_uuid    : sampled=120 nulls=0 distinct=120 sum=120

meta.color facet    : hits=2   sum=120  red=60 blue=60
meta.n facet        : hits=120 sum=120  each count=1
meta.nested.x facet : hits=7   sum=120
owner_uuid facet    : hits=120 sum=120  each count=1
```

UUID bucket value 是 UUID 字符串；Qdrant `uuid` index 正常工作。

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 888 tests in 16.0s
OK
```

新增测试：

- JSON path / UUID 配置解析；
- Qdrant nested path / UUID payload index；
- profiler 拍平 nested payload；
- generator 生成 nested/UUID facet 且不带同字段 filter；
- `supports_json_array_filter=False` 时不生成 RawFilter；
- nested path / UUID bucket 的 exact count oracle。

## 4. 当前边界

- same-field filtered nested/array facet 不生成；
- 任意 filtered facet 的逐 bucket `points/count` companion 还没做；
- nested object array / `nested` payload type 还没覆盖；
- `exact=false`、大数据/多 segment tie 还没测。

## 5. 下一步

1. filtered facet 的逐 bucket `points/count`；
2. nested object array / UUID 参与 filter；
3. Qdrant FTS/BM25；
4. JSON/array 查询谓词。
