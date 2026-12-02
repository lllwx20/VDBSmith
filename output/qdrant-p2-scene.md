# Qdrant P2：scene 支持

日期：2026-11-25  
Qdrant：**1.20.2** / `23065a0bf6857c3e5da45f6c8939cc746cc0580e`

## 1. 这一步做了什么

- `BackendRuntime.scene_runner` 现在真正被 Qdrant 使用：新增 `QdrantScene` runner，
  不再让 CLI 直接报 “Qdrant 不支持 --scene”。
- 新增 [qdrant_scene.py](src/vdbsmith/qdrant_scene.py)：
  - `build_dataset`：默认 dense 数据集 + config 覆盖 + variant 覆盖 + seed 命名；
  - `QdrantDataPreparer.prepare()`：创建 collection、payload indexes、批量 upsert；
  - `QdrantProfiler.profile()`：创建后从服务器读回 row_count/columns；
  - `wait_for_rows`：Qdrant 没有 flush，依赖 `?wait=true`，再轮询精确 count；
  - `sweep` / `drop_if_exists` / `teardown`：Qdrant collection 的清理；
  - `state_from`：把 profiler 结果变成 `StateProfile`；
  - 复用 CLI 的 `make_engine` / `archive`，所以 scene 的 query stream、oracle、summary 与普通 run 一致。
- Qdrant `schema_variants` 增加：
  `dense`, `high_card`, `skewed`, `ties`, `empty`, `one`。
- CLI 的默认 `dense_text` 在 Qdrant scene 中映射为 `dense`；text/JSON/array 仍不受 Qdrant adapter 支持。

## 2. 与 Milvus scene 的差异

| 项 | Milvus | Qdrant |
| --- | --- | --- |
| create | lifecycle request | `QdrantDataPreparer` / REST |
| rows visible | flush + count(*) 轮询 | `?wait=true` + `points/count` |
| index | `indexParams` / create index | payload index（`PUT .../index`） |
| load | `load` op | 无 |
| teardown | release + drop | delete collection |
| setup archive | 每个 op 一条记录 | 一条 `prepare` 记录 |

所以这一步先让 Qdrant **可用**，Milvus scene 的行为保持不变；真正的“共享 scene 状态机”还需要继续把
Milvus 的 `scene.py` 拆成 runtime hooks。当前 Qdrant runner 是第二个实现，已经验证了 runtime
接口可以承载两条不同的管理面。

## 3. Live 验证

### 30 条 scene（100 rows，混合 family）

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --scene `
    --schema-variant dense --scene-rows 100 --scene-batch 50 `
    --count 30 --seed 9 --send --output-dir output/qdrant-scene-clean 1> $null
```

结果：

```text
count=30
failed=0
http_status={200:26, 404:1, 422:3}   # 4 expected negative probes
kind_counts={facet:1, filtered_vector:16, hybrid:5, query:3, vector:5}
setup={attempted:1, ok:1, ops:{prepare:1}, created:true, upserted:100}
row_count=100
profiled_columns=3
oracle_violations=0
```

[summary](output/qdrant-scene-clean/20261125T121611Z-random/summary.json)

### 20 条 scene（触发已跟踪的 grouping bug）

同一路径、`seed=7` 的 run：

```text
count=20
failed=1
bug_class_counts={expected_negative:1, server_error:1}
http_status={200:18, 400:1, 500:1}
```

唯一 500 是 `/points/query/groups` 的已知 Qdrant panic，不是 scene 的问题：

```json
{"status":{"error":"... assertion `left == right` failed ..."}}
```

[summary](output/qdrant-scene/20261125T121507Z-random/summary.json)

## 4. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

结果：

```text
Ran 841 tests in 16.7s
OK
```

新增 Qdrant scene 单测：

```powershell
python scripts/run_tests.py test_qdrant_scene test_backends
```

覆盖：
- `dense_text` → `dense` 映射；
- Qdrant variant 覆盖；
- config 文件的 vector schema 保留；
- 不支持的 Qdrant variant 被拒绝；
- Qdrant runtime 现在有 scene_runner；
- `--scene` 仍然要求 `--send`。

## 5. 下一步

P2 继续：

1. 把 Milvus 的 `scene.py` 拆成 runtime hooks，和 Qdrant runner 共享 orchestration；
2. `schema_matrix.py` 迁到 runtime/schema variant；
3. `statefuzz.py`；
4. `LifecycleDrawer` / lifecycle oracle；
5. probe 脚本迁到 backend contract。

array/null/nested facet 仍保持为后续专项，不混入 P2。
