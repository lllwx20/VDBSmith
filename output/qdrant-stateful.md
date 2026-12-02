# 主流程扩展：stateful write/read interleaving

日期：2026-12-01

## 1. 形式

主 CLI：

```text
--stateful-ops N
--stateful-queries Q
--state-config PATH
```

run config：

```json
"stateful_ops": 20,
"stateful_queries": 1,
"stateful_workers": 2,
"stateful_conflict_every": 5,
"state_config": "qdrant_config.state.json"
```

含义：

```text
每次 write 后，用正常 QueryGenerator 生成 Q 条读查询
```

不是先跑完 statefuzz、再跑 query；写和读在同一个循环里交替。

## 2. 实现

### Engine 侧

`StateFuzzer.run_interleaved(query_fn, queries_per_step)`：

```text
write（insert / delete / upsert / reload / read-only）
  → ledger check
  → Q 条 generated query
  → 下一条 write
```

### 查询侧

`_state_query_reader` 构造：

- `StateProfile`（state collection 的 schema）；
- 正常 `QueryGenerator`；
- `QdrantAdapter`；
- `HttpExecutor`。

每条 query：

1. 生成 `VECTOR` / `FILTERED_VECTOR` / `QUERY`；
2. 序列化并发送；
3. 取回 id；
4. 检查返回 id 必须属于 ledger 的 alive 集；
5. 对 `FILTERED_VECTOR` 再跑同 filter 的 query companion：
   - search 不能返回 filter 之外的 id；
   - exact 且 page 覆盖时不能漏 id。

ledger 的字段/count/vector 校验仍由 `StateFuzzer._check` 负责。

## 3. Live 验证

完整配置：

```powershell
python -m vdbsmith --run-config run_config.qdrant_full.json --count 1 --no-send
```

结果：

```text
feature probes: 70 cases passed
stateful stage: operations=20 checks=21 queries=20 alive=103
1 queries run, 0 failed
```

archive：

```text
summary.json
feature_probes.json
stateful.json
```

stateful 摘要：

```json
{
  "operations": 20,
  "workers": 2,
  "conflict_every": 5,
  "checks": 21,
  "queries": 20,
  "alive": 103,
  "stats_warnings": []
}
```

## 4. 覆盖与边界

已覆盖：

- write 后立即生成 query；
- generated query 返回 ledger 中不存在的 id；
- insert/delete/upsert 与 query 交替；
- Qdrant reload 跳过；
- state collection 独立，不影响主 fuzz collection。

尚未覆盖：

- 并发 writer 已接入（2 workers + 每 5 步同 id 冲突）；并发 reader 仍未接入；
- 每条 query 的完整 count companion 还没有；基本 filter subset/recall 已接入；
- 多 query per write 的并发；
- 写操作与 cross-endpoint count 的组合；
- exact/approximate 语义在 state collection 上的区别。

## 5. 测试

```text
892 tests OK
verify_stream_stability: 90/90 + 90/90
```

## 6. 下一步

- generated query 也跑 filter recall / cross-endpoint；
- `queries_per_step > 1` 的并发 reader；
- state collection 的 exact 搜索；
- write 后立刻 count/scroll 对照。
