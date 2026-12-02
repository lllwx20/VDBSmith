# Qdrant P2：statefuzz backend-neutral 迁移

日期：2026-11-26  
Qdrant：**1.20.2** / `23065a0bf6857c3e5da45f6c8939cc746cc0580e`

## 1. 实现内容

### StateFuzzer 通用化

`statefuzz.py` 现在只依赖一个 `StateBackend` protocol：

```text
reset / ensure_loaded
all_rows / rows_by_ids / all_ids / count / stats_count / search
insert / delete / upsert
stored_vector
compact / reload
```

`StateFuzzer` 不再 import `milvus_setup`，也不再直接持有 Milvus client。

### 两个 backend

- [milvus_statefuzz.py](src/vdbsmith/milvus_statefuzz.py)：把原有 Milvus 的
  create/drop/load/flush/compact/query/search 操作封进 `MilvusStateBackend`。
- [qdrant_statefuzz.py](src/vdbsmith/qdrant_statefuzz.py)：Qdrant 版本：
  - `points/count`；
  - `points/scroll` 读 ledger/ids；
  - `points/query` + `has_id` 做 filtered search；
  - `points/delete` / `points` upsert；
  - flush/load/compact 无对应操作，显式 no-op；
  - **Cosine 向量在写入时被 Qdrant 归一化**，所以 ledger 也保存归一化后的向量。

### Runtime / 脚本

- `BackendRuntime` 新增 `state_backend` 和 `statefuzz_backend(config)`；
- Milvus / Qdrant runtime 分别注册；
- 新增通用 [scripts/statefuzz.py](scripts/statefuzz.py)；
- 旧 [scripts/archive/state_fuzz.py](scripts/archive/state_fuzz.py) 改为 runtime dispatch，并新增 `--vdb`。

## 2. Qdrant 的关键差异

Qdrant 的 Cosine 向量 upsert 后是**单位向量**，与写入时的原始向量不同：

```text
写入: (3.0, 4.0)
读取: (0.6, 0.8)
```

statefuzz 的 ledger 如果保存原始向量，第一次 field check 就会误报。现在
`QdrantStateBackend.stored_vector()` 对 Cosine 做同样的归一化，ledger 和服务器一致；
Milvus backend 则返回原向量。

## 3. Live 验证

### 20 条顺序写/读

```text
OK qdrant: operations=20 checks=21 alive=105 warnings=0
```

[report](output/statefuzz/20261126T034255Z-qdrant.json)

### 10 条 mixed readers（2 Strong readers）

```text
OK qdrant: operations=10 checks=3 alive=102 warnings=0
```

[report](output/statefuzz/20261126T034341Z-qdrant.json)

两次运行都覆盖了 insert/delete/upsert、count、distinct-id、字段/向量、filtered search；
结束后删除 `vdbfuzz_qdrant_state`，只保留主集合。

## 4. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

结果：

```text
Ran 844 tests in 14.9s
OK
```

相关子集：

```powershell
python scripts/run_tests.py test_statefuzz test_statefuzz_backends test_backends
```

```text
Ran 26 tests in 0.2s
OK
```

新增测试：

- fake in-memory backend 驱动通用 `StateFuzzer`；
- Qdrant `stored_vector` 对 `(3,4)` 返回 `(0.6,0.8)`；
- 两个 runtime 都注册了 `state_backend`。

## 5. 当前边界

- Qdrant 的 `compact` / `reload` 是显式 no-op：Qdrant 没有对应 REST 操作；
- `--consistency` 的 Session/Bounded/Eventually 仍然是客户端轮询语义；
- 并发冲突轮、partition 相关实验还没有在 Qdrant 上跑全矩阵；
- 这些属于 statefuzz 的后续深化，不是本轮迁移阻塞项。

## 6. 下一步

P2 继续：

1. `LifecycleDrawer` / lifecycle oracle 的 backend contract；
2. probe 脚本迁到 runtime/backend contract；
3. 然后收尾 array/null/nested facet 专项。
