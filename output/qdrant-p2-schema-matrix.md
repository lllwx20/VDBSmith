# Qdrant P2：schema/data-distribution matrix

日期：2026-11-25  
Qdrant：**1.20.2** / `23065a0bf6857c3e5da45f6c8939cc746cc0580e`

## 1. 迁移内容

- `schema_matrix.py` 现在是 **backend-neutral** 的数据层：
  - `MatrixVariant` / `VARIANTS` / `build_rows` 保持不变；
  - 不再 import `milvus_setup` 或 `MilvusRestClient`。
- Milvus 实现移到 [milvus_schema_matrix.py](src/vdbsmith/milvus_schema_matrix.py)：
  - `MilvusSchemaMatrix`，现有 create/flush/load/query/search 行为不变。
- 新增 [qdrant_schema_matrix.py](src/vdbsmith/qdrant_schema_matrix.py)：
  - 无未命名 32 维 Cosine collection；
  - `doc_id` / `price` / `category` / `nullable_price` payload indexes；
  - `points/count` 精确 count；
  - `points/scroll` 收集 id；
  - `points/query` 检查 limit/offset/search；
  - `is_null` 检查 nullable 分布；
  - 批量 upsert，`?wait=true`；
  - 结束时删除 collection。
- `BackendRuntime` 新增 `schema_matrix` 工厂和 `matrix()`：
  - Milvus runtime 注册 `MilvusSchemaMatrix`；
  - Qdrant runtime 注册 `QdrantSchemaMatrix`。
- [scripts/schema_matrix.py](scripts/schema_matrix.py) 改为 dispatch：
  ```powershell
  python scripts\schema_matrix.py --vdb qdrant --config qdrant_config.example.json --variant all
  ```

## 2. Live 验证

```text
OK empty: rows=0 count=0 limit1=0 offset=0 filtered=0 null=0 search=0
OK one: rows=1 count=1 limit1=1 offset=0 filtered=1 null=0 search=1
OK ties: rows=1200 count=1200 limit1=1 offset=0 filtered=1200 null=0 search=3
OK nulls: rows=1200 count=1200 limit1=1 offset=0 filtered=1200 null=600 search=3
OK high_card: rows=1200 count=1200 limit1=1 offset=0 filtered=1200 null=0 search=3
OK multi_segment: rows=1200 count=1200 limit1=1 offset=0 filtered=1200 null=0 search=3
```

报告：[20261125T124839Z-matrix.json](output/schema-matrix/20261125T124839Z-matrix.json)

- `nulls` 的 `is_null` count = 600，与生成的奇数/偶数分布一致；
- `multi_segment` 通过分批 upsert 制造多 segment；
- 所有 variant 的 id set、limit、offset、filtered count、null count、search subset 全部通过；
- 结束后只保留 `vdbfuzz_qdrant`。

## 3. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

结果：

```text
Ran 842 tests in 15.7s
OK
```

相关子集：

```powershell
python scripts/run_tests.py test_schema_matrix test_backends test_qdrant_scene
```

```text
Ran 23 tests in 0.3s
OK
```

## 4. 当前边界

- Qdrant matrix 目前只使用 **unnamed single vector**，不覆盖 named vector / hybrid；
- 检查的是管理面/基础查询边界，不是 oracle 的完整 query 族；
- `multi_segment` 依赖 Qdrant 的分段策略，不保证每次 segment 数固定；结果只检查可查询语义。

## 5. 下一步

P2 继续：

1. `statefuzz.py` 迁到 backend-neutral；
2. `LifecycleDrawer` / lifecycle oracle；
3. probe 脚本迁到 backend contract；
4. 最后再回头做 array/null/nested facet 专项。
