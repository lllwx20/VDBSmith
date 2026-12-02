# Qdrant P2 收尾报告

日期：2026-11-26

## 1. 完成项

### 1.1 Probe runtime

- `BackendRuntime.probe_context(config)` 返回 `ProbeContext(base_url, headers)`；
- 新增 `scripts/probe_runtime.py`：输出 target、auth style、preparer/profiler/scene/matrix/state backend；
- `scripts/probe_qdrant_surface.py` 和 `scripts/probe_qdrant_facet.py` 支持 `--config`，
  从 runtime 读取 target/token，而不是硬编码；
- Milvus 历史 probe 脚本保留为证据脚本，不再批量改写（避免破坏历史输出复现）。

验证：

```powershell
python scripts\probe_runtime.py --config qdrant_config.example.json
python scripts\probe_qdrant_surface.py --config qdrant_config.example.json
python scripts\probe_qdrant_facet.py --config qdrant_config.example.json
```

### 1.2 Live smoke gate

新增 [scripts/smoke_qdrant.py](scripts/smoke_qdrant.py)：

| step | count | result |
| --- | --- | --- |
| base | 200 | failed=0, violations=0 |
| facet | 40 | failed=0, violations=0 |
| lifecycle | 15 | failed=0, violations=0 |
| scene | 10 | failed=0, violations=0 |

报告：[20261126T122113Z-gate.json](output/qdrant-smoke/20261126T122113Z-gate.json)

运行后 Qdrant 只剩 `vdbfuzz_qdrant`。

### 1.3 文档

- [FRAMEWORK.md](FRAMEWORK.md) 更新为双后端状态、852/853 测试计数、Qdrant 扩展章节和报告链接；
- [qdrant-extension-plan.md](qdrant-extension-plan.md) 更新完成/剩余状态；
- README Qdrant 段加入 probe/smoke 入口。

## 2. 测试

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
python scripts/run_tests.py
```

```text
Ran 888 tests in 16.0s
OK
```

守卫：

```text
verify_stream_stability: 90/90 + 90/90
verify_random_domains: all OK
```

## 3. 当前 P2 状态

P2 收尾完成：

- scene：Qdrant runner；
- schema matrix：backend-neutral + Qdrant 六 variant；
- statefuzz：`StateBackend` + Qdrant；
- lifecycle：Qdrant 管理面子集；
- probe：runtime context + Qdrant probe config；
- smoke：四步 live gate。

## 4. 后续

1. array/null/nested facet 专项；
2. Qdrant FTS/BM25、JSON/array filter；
3. Qdrant lifecycle 并发/回滚/strict-mode 深化；
4. 第三后端（Weaviate/pgvector）验证扩展点；
5. 长跑 data matrix / CI 化 smoke。
