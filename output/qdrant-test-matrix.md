# Qdrant 测试扩展矩阵（2026-11-30）

当前只找到 grouping 500 panic，不代表 Qdrant 稳定；它说明现有测试主要覆盖了“我们已实现且
shape 正确”的路径，尚未覆盖 Qdrant 大量语义分支。

## 1. 当前覆盖

已覆盖：

- dense / filtered vector / scalar query / batch nq
- RRF hybrid（dense + dense，dense + BM25 text）
- facet：scalar、array、null、nested JSON、UUID、object array、filtered bucket
- FTS/BM25 基础查询
- JSON/array predicate、nested same-element filter
- lifecycle 子集 / scene / schema matrix / statefuzz

未覆盖或覆盖很浅：

- Qdrant filter 语义的大半
- Query API 的 recommend / discover / context / query-by-id / lookup_from
- score_threshold / ACORN / quantization / sparse / multivector
- strict mode、payload 操作、alias/snapshot、tenant/shard
- consistency / write ordering
- FTS 的 tokenizer / phrase / match_text 分支

## 2. 高价值特性（按 bug 发现潜力排序）

### P0-1 Filter 语义矩阵

Qdrant filter 是最值得测的面，因为类型、数组、嵌套、缺失/null 的组合很多。

值得覆盖：

```text
match.value
match.any
match.except
match.text
match.phrase
match.phrase + slop
range（int/float/date）
datetime / geo
is_null / is_empty
has_id / has_vector
values_count
nested（same-element）
must / should / must_not / min_should
```

测试方式：

- 同一 predicate 分别走 `search`、`query`、`scroll`、`count`；
- 结果 id 集必须一致；
- filter 语义在 null / missing / 空数组 / 多元素数组上做真值表；
- 对 `any` / `except` / `phrase` 做 hand-built expected set。

预期 bug 类型：

- null vs missing 混淆；
- 数组 any/except 语义错误；
- nested same-element 语义错误；
- count 与 search 的 filter 解释不一致。

### P0-2 Query API 变体

当前只用了 vector / text query。Qdrant Query API 还有很多 query 形态：

```text
query = point id
query = recommend
query = discover
query = context
query = order_by
query = fusion
lookup_from
prefetch（多层）
sample（random）
formula / score boosting
```

测试方式：

- 与 point-id lookup / scroll / 精确 rerank 对比；
- 构造已知邻居，验证 recommend/discover 的 inclusion/exclusion；
- prefetch 多层嵌套，验证 limit 覆盖与融合顺序；
- `using` 指向错误字段/不存在字段的负向。

预期 bug 类型：

- query 向量与 point id 混用；
- lookup_from 取错 collection；
- prefetch limit 边界；
- formula / boost 与 filter 组合错误。

### P0-3 Score / recall 边界

```text
score_threshold
exact=true/false
hnsw_ef
acorn
quantization（scalar/binary/product）
on_disk / mmap
full_scan_threshold
```

测试方式：

- exact 结果作为参考，比较 approximate 的 recall；
- score_threshold 边界（等于、刚好低于、刚好高于）；
- filtered + strict filter 的 recall（ACORN on/off）；
- 小 collection 强制 full scan，大 collection 走 HNSW。

预期 bug 类型：

- threshold 比较边界；
- filtered HNSW 漏召回；
- quantization 后 ordering/score 异常。

### P0-4 Negative / validation / strict mode

当前 negative 矩阵只覆盖少量 HTTP case。Qdrant 的拒绝面很大：

```text
未知 key / 错误类型
match 与 range 混用
float match
nested 结构错误
values_count 用在非数组
limit/offset 边界
unknown using / vector name
错误维度
空 prefetch / 非 RRF fusion
RRF k 边界
strict mode + unindexed filtering
```

测试方式：

- 每个 case 记录实际 HTTP status + error message；
- strict mode 打开后重复；
- 对比“应该拒绝”和“实际接受”。

预期 bug 类型：

- 静默接受无效 filter；
- 返回 200 但空结果；
- 错误信息泄漏/不一致。

### P1-1 FTS tokenizer / phrase

```text
word / whitespace / prefix tokenizer
lowercase / ascii_folding / stemmer / stopwords
match_text / match_phrase / slop
多 text field
score_threshold on text query
```

测试方式：

- 固定文档集 + 精确 token 预期；
- phrase 相邻位置 vs slop；
- 大小写/变音符号/停用词；
- BM25 排序与 exact text filter 集合对比。

### P1-2 Payload / index 管理

```text
set_payload / overwrite / delete_payload / clear_payload
payload index 类型与参数
create/drop index
alias create/rename/delete
snapshot create/list/delete
tenant index / is_tenant
shard key
```

测试方式：

- index 前后同一 filter 结果一致；
- alias 切换后同一 query 结果一致；
- snapshot 恢复后 count/id set 一致；
- tenant filter 不漏其他 tenant。

### P1-3 Sparse / multivector / quantization

```text
sparse vector + IDF modifier
multivector / ColBERT late interaction
named vector + using
float16 / uint8 / turbo
```

测试方式：

- 与 dense 精确结果做 recall/ordering；
- 多 vector 的 using 选择；
- sparse 的 IDF 统计与 BM25 的一致性。

### P1-4 Pagination / consistency

```text
offset / limit
consistency
write_ordering
wait=true
read-after-write
```

测试方式：

- 写入后立即 search/scroll/count；
- offset 窗口与 unpaginated 结果；
- consistency 参数下的重复读；
- 并发写/删与读。

### P1-5 Grouping / facet 边界

- grouping 继续作为独立回归（当前 500 panic）；
- group_size、limit、offset、order_by 组合；
- facet 数组重复元素（same value 出现两次）；
- nested object array facet；
- exact=false 大数据。

## 3. 建议的第一批 campaign

### Campaign A：Filter 语义真值表

新建一个 collection：

```text
color: keyword
tags: keyword[]
nums: integer[]
items: object[] {kind, n}
nullable: keyword (null/missing)
geo: geo
ts: datetime
```

对每个 predicate 生成：

- search 结果 id 集；
- query 结果 id 集；
- scroll 结果 id 集；
- count；
- hand-built expected set。

优先做 `match.any` / `match.except` / `is_empty` / `is_null` / `nested` / `values_count`。

### Campaign B：Query API 变体

先做：

```text
query = point id
recommend（positive/negative）
lookup_from
prefetch 两层 + RRF
```

用 exact rerank / scroll 作为参考。

### Campaign C：Strict mode + negative

打开 strict mode：

```text
unindexed_filtering_retrieve=false
```

把现有 negative cases 重跑，记录哪些从 200 变 400。

## 4. 判断标准

不要用“跑了几千条”衡量，改用：

- 新发现的独立 bug class 数；
- filter 真值表覆盖了多少组合；
- 每个新 family 是否有 cross-endpoint 或 hand-built expected；
- 有多少 negative case 从“未测”变成“已记录实际状态”。

## 5. 下一步

优先 Campaign A（filter 真值表），因为它覆盖面最大、最容易构造 expected set，也最可能找到
null/array/nested 语义 bug。之后再进 Query API 变体和 strict mode。

### 2026-11-30 第一版结果

已用 [probe_qdrant_filter_truth.py](scripts/probe_qdrant_filter_truth.py) 覆盖 33 个 case：

- `match.value / any / except / text / phrase`
- `is_null / is_empty`
- `values_count`
- `nested` same-element
- `has_id / has_vector`
- `should / min_should / must_not`
- whitespace / prefix / ascii_folding / stopwords tokenizer
- datetime range / 时区
- geo_radius / geo_bounding_box

33/33 通过，没有新 bug；但确认了几个重要语义：

- `is_null` 只匹配显式 null，missing 用 `is_empty`；
- `match.phrase` 需要 index 的 `phrase_matching=true`，否则 200 + 空结果；
- `geo_radius` 单位是米；
- `geo_bounding_box` 边界是排他的；
- `match.except` 是“存在一个不在集合中的值”；
- `should` 是 OR，`min_should` 要求至少 N 个条件。

详见 [qdrant-filter-truth.md](qdrant-filter-truth.md)。
