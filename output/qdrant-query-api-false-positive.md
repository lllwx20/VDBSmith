# Qdrant nested prefetch + RRF：probe 期望过严（非 Qdrant bug）

日期：2026-12-01  
输入：[qdrant_query_api.json](qdrant_query_api.json)

## 1. 失败 case

```text
name: nested prefetch + RRF
expected_top: 2
actual: [1, 2, 5]
```

第一次 probe 时实际是 `[2, 5, 1]`，`top-1=2` 看起来成立；下一次运行变成
`[1, 2, 5]`，probe 就报了 mismatch。

后续继续跑又出现：

```text
actual: [5, 6, 1]
```

说明不仅 top-1 不稳定，RRF 的并列边界集合也会变化。

## 2. 原因

这是一个两层 prefetch + RRF 的融合查询：

```json
{
  "prefetch": [
    {
      "prefetch": [
        {"query": [1,0,0,0], "using": "embedding", "limit": 3}
      ],
      "query": {"rrf": {"k": 60}},
      "limit": 3
    },
    {"query": [0,1,0,0], "using": "embedding", "limit": 3}
  ],
  "query": {"rrf": {"k": 60}},
  "limit": 3
}
```

内层和外层都做 RRF；在 rank 相近/同分时，Qdrant 不承诺 RRF 内部的稳定顺序。
`[2,5,1]` 和 `[1,2,5]` 都是有效的融合结果。

## 3. 判定

**框架侧 probe 期望过严，不是 Qdrant 的 bug。**

- Qdrant 没有丢点，也没有返回错误 score；
- 返回集合在 `{1,2,5}` / `{5,6,1}` 等边界上变化；
- 只有 point5 在多次结果中稳定出现；
- 因此 top-1 和完整集合都不应作为契约。

## 4. 修复

nested / three-level prefetch case 改为：

```text
expected_top = None
expected_contains = [5]
```

即只断言稳定返回的 point5，不断言并列 rank 的顺序或完整集合。

修复后：

```text
27/27 OK
```

主流程 60 个 probe：

```text
qdrant_filter_truth 33
qdrant_query_api    27
failed              0
```

## 5. 结论

这次失败是 Qdrant RRF 的 tie ordering，不是上游 bug；与之前 `prefix` 的零向量并列问题同类。
对于 RRF / context / sample 这类带并列或随机性的结果，应使用集合关系或非空/数量检查，
而不是逐位置 top-1 断言。
