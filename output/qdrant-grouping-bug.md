# Qdrant 1.20.2 grouping panic（候选上游 bug）

日期：2026-11-25  
实例：Qdrant **1.20.2**（commit `23065a0`）  
原始集合：`vdbfuzz_qdrant`，1200 points，30 个 `doc_id` 组，8 segments，`indexed_vectors_count=0`，payload indexes：`doc_id` integer / `category` keyword / `price` integer。

## 最小可复现集合

新建一个干净集合即可复现，不需要旧版本数据：

```http
PUT /collections/vdbfuzz_probe_groupzipf
{"vectors": {"embedding": {"size": 128, "distance": "Cosine"}}}
```

- 1200 个 point，`payload.doc_id` 按 **Zipf 权重** 取 0..29：
  `weights[g] = 1/(g+1)`（第一组约 335 行，后续迅速变小）；
- 每个 point 有 128 维随机 `embedding`、`payload.price`、`payload.category`；
- 一次 `PUT /points?wait=true` 灌入 1200 行；
- `PUT /collections/{name}/index?wait=true`
  `{"field_name":"doc_id","field_schema":"integer"}`。

实测该集合 `segments_count=8`（与原始集合一致）。

## 最小可复现请求

```http
POST /collections/vdbfuzz_probe_groupzipf/points/query/groups
{
  "query": [0.1, 0.1, ... 128 个 0.1 ...],
  "using": "embedding",
  "limit": 30,
  "group_by": "doc_id",
  "group_size": 2,
  "with_payload": ["doc_id"]
}
```

响应：

```json
HTTP/1.1 500
{
  "status": {
    "error": "Service internal error: 1 of 1 read operations failed:\n  Service internal error: task 118649 panicked with message \"assertion `left == right` failed\\n  left: 2\\n right: 0\""
  },
  "time": 0.12
}
```

同一 vector 的普通 query 200；`limit=3, group_size=2` 也 200。  
因此不是向量/JSON 的问题，也不是 group 参数越界。

## 触发条件

在 Zipf 集合上：

| group_size | 结果 |
| --- | --- |
| 2 | `limit=3` 200；`limit=25` 200；`limit=26` 500；`limit=30` 500 |
| 10 | `limit=8` 200；`limit=9` 200；`limit=10` 500 |
| 2 | `group_size=50, limit=34` 200（30 组） |

**关键变量是分组基数分布**：同样 1200 行 / 30 组，但 `doc_id = i % 30`（均匀分布）的临时集合
没有复现；把 `doc_id` 改成项目自己的 Zipf 分布后稳定复现。旧 collection 的 versions/重复 upsert
不是必要条件（一次 upsert 的全新集合也能复现）。

## 为什么判断是 Qdrant 侧

- 请求 body 是合法的 Query Groups body；`limit > 0`、`group_size > 0`；
- Qdrant 返回 **500 + task panic**，不是 400/422 校验错误；
- 同一集合、同一 vector 的普通 query 200；
- 相同 JSON 重复发送稳定 500；
- 干净集合、单次 upsert、仅 payload 分布不同即可复现，说明是服务端 group 聚合/候选计算的状态
  或边界 bug，不是 adapter 的序列化错误。

## 对框架的影响

- 默认 `group_rate=0`，基准运行不受影响；
- 打开 grouping 的 live 运行会看到这类 500，当前归为 `server_error`，不私自吞成 `known_issue`；
- 生成器已经按 `GroupBySpec` 发送合法的 `group_by/group_size/limit`；没有 strict/order_by/offset；
- 500 的集合会随 data distribution / segments 变化，这是服务端问题，不应通过缩小参数范围来“修”掉。

## 建议

1. 向 Qdrant 提 issue，附本文件的最小集合构造、请求、500 panic 文本、`segments_count=8`；
2. 在 tracker 建立前，grouping 保持 opt-in；基准 `group_rate=0`；
3. 修复版本发布后，用同一构造 + 同一 body 回归；
4. 不要把 `limit`/`group_size` 缩到“安全区”掩盖服务端 bug。
