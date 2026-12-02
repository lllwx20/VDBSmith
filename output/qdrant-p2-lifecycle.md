# Qdrant P2：LifecycleDrawer / lifecycle oracle + Qdrant 管理面子集

日期：2026-11-26  
Qdrant：**1.20.2** / `23065a0bf6857c3e5da45f6c8939cc746cc0580e`

## 1. 这一步做了什么

### LifecycleSpec 能力位

新增：

```text
supports_flush / supports_load / supports_index / supports_partitions
supports_compaction / supports_aliases / supports_databases / supports_release
```

Milvus 默认全部 true，原行为不变；Qdrant 全部 false。

### 响应契约

`LifecycleSpec` 新增：

```text
response_key
insert_count_key
has_key
compaction_id_key
load_state_key
describe_name_key
```

Milvus 保持 `data`/`insertCount`/`has`/`compactionID`/`loadState`/`collectionName`；Qdrant 使用
`result` + `exists`。

### Qdrant 管理面子集

Qdrant 现在声明并支持：

```text
create_collection
drop_collection
describe_collection
has_collection
insert
upsert
delete
list_collections
collection_statistics
```

不支持：flush / load / release / vector index / partition / compaction / alias / database /
rename / schema evolution。

Adapter 映射：

- create → `PUT /collections/{c}`，从 lifecycle schema 的 FloatVector 字段生成 named vectors；
- insert/upsert → `PUT /collections/{c}/points?wait=true`，row 的 list 字段成为 named vectors，
  其余字段成为 payload；
- delete → `POST /collections/{c}/points/delete?wait=true`，从 `id in [...]` 提取 point ids；
- has → `GET /collections/{c}/exists`（oracle 读 `result.exists`）；
- describe → `GET /collections/{c}`；
- list → `GET /collections`；
- statistics → `POST /collections/{c}/points/count`。

### Drawer / Engine

- 无 flush 的后端把每次 insert 计作一个完成 batch；
- 无 load/partition/compaction/alias 的步骤直接跳过；
- `_staged_query` 只返回 `LifecycleSpec.ops` 声明的操作；
- `QdrantAdapter._guard_common` 对未声明 op 直接拒绝。

## 2. Live 验证

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json `
  --phase random --count 30 --seed 7 --lifecycle-rate 1.0 --send `
  --output-dir output/qdrant-lifecycle 1> $null
```

结果：

```text
count=30
failed=0
http_status={200:30}
kind_counts={lifecycle:30}
lifecycle_op_counts={
  create_collection:6,
  insert:9,
  upsert:3,
  delete:4,
  has_collection:1,
  describe_collection:2,
  drop_collection:5
}
response_checks=30
oracle_violations=0
teardown={attempted:1, dropped:1, failed:{}}
```

[summary](output/qdrant-lifecycle/20261126T112918Z-random/summary.json)

结束后 Qdrant 只保留 `vdbfuzz_qdrant`。

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

结果：

```text
Ran 852 tests in 17.3s
OK
```

相关子集：

```powershell
python scripts/run_tests.py test_qdrant_lifecycle test_lifecycle test_lifecycle_order test_oracles test_backends
```

覆盖：

- Qdrant lifecycle ops 只包含声明子集；
- create 从 schema 生成 named vectors；
- insert 的 row → vector/payload 拆分；
- delete 的 id filter 解析；
- drawer 连续 draw 的每一步都能 serialize；
- `has` 的 `result.exists` boolean 由 oracle 检查；
- 无 flush/load/partition/compaction 的 capability 计划能推进到 drop。

## 4. 当前边界

- Qdrant 没有 `insertCount`，所以 insert count oracle 不适用；
- describe 没有 `collectionName`，oracle 跳过；
- 没有 vector index / payload index 的 lifecycle 操作；
- `compact` / `load` 仍不在 Qdrant 管理面。

## 5. 下一步

1. probe 脚本 runtime 化；
2. array/null/nested facet 专项；
3. 最后做 Qdrant lifecycle 的更复杂边界（并发管理、失败回滚、strict mode）。
