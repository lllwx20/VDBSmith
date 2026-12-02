# VDBFuzz QueryGen 未来扩展路线

> 2026-11-01 制定。本文只记录**未来计划**，不替代 `FRAMEWORK.md` 的已实现能力、实测事实和执行计划；
> 每个新扩展落地前仍要遵守 `FRAMEWORK.md` 的 probe 先行、流不变和 oracle 可判定原则。

## 当前基线

- 7 个查询族：`vector` / `filtered_vector` / `query` / `hybrid` / `search_agg` / `fts` / `analyzer`
- 45 条 oracle（单响应 30 + 跨响应 15）
- 19 个可调度维度
- 641 tests
- 全特性配置 `run_config.all_m4.json` 在 fresh `vdbfuzz_m4` 上 1500 条
- 当前只读、静态数据集、单一 schema；这是最大限制

**判断**：继续在同一个集合上增加合法查询/rate 的边际收益已经很低。新 bug 更可能来自
**状态、schema/数据分布、协议层、索引/版本差异**，而不是再多一个查询形状。

## P0：优先做，最可能打开新代码路径

### 1. 有状态 / 写后读 fuzzing

**状态（2026-11-02）**：状态闭环 + 并发/consistency + 字段/冲突/stats + read-during-write +
compact/partition 已完成——`statefuzz.py` + `scripts/state_fuzz.py` + `scripts/state_lifecycle.py`
+ `milvus_config_state.json`；顺序 insert/delete/upsert/flush+reload，字段逐项/vector 容差，
`--workers` barrier 并发写，`--conflict-every` 同 id 双 upsert，`--readers` insert/mixed 读竞争，
`--compact-every`，partition create/load/insert/query/drop；全部 0 mismatch。
`get_stats` 在该 fresh 集合返回 0，按 advisory 处理。
剩余：多 segment 会话、read-during-write 的 vector 字段、后台 compaction 完成态、stats 可用集合上的三方硬校验。

**目标**：从只读查询扩展到真实数据库状态与可见性。

- 受控写模式：`insert` / `delete` / `upsert` / `flush` / `compact` / `load` / `release`
- 写后立即 query/search（read-your-writes），再走 consistency level
- 多 segment / growing segment / 删除后未 compact
- 并发读、读写交错、重复相同请求
- partition 全量 vs 分片并集

**建议入口**：`--mutate-data`、专用 collection 每次重建、按 seed 生成操作序列。

**oracle**：
- insert 后 id 必可见、delete 后不可见；count / stats / query 三方一致
- 写后读与最终一致读的差异可解释；不允许静默丢行/重复行
- 同一请求重复结果稳定（近似搜索除外）
- load/release 前后可见性

**风险**：会改数据，必须使用一次性 collection，不碰共享的 `vdbfuzz_1026` / `vdbfuzz_m4`。

### 2. Schema / 数据分布矩阵

**状态（2026-11-04）**：config 驱动第一版已完成——`MilvusSetupConfig` 的
`dataset.distribution`（uniform/ties/nulls/all_null/skewed/high_card）、
`nullable_fields` / `flush_batches` / `json_fields` / `array_fields`；
`scripts/prepare_dataset.py`，9 个 matrix config；all_null 打空 NULL 聚合，
skewed 打 90% hot group；JSON/Array 10 谓词、single vs multi-segment 差分已接入
`scripts/data_matrix_full.py`。`summary.coverage_counts` 记录实际命中的 filter/group/expr/
range/nq 维度；新增 hybrid/analyzer/search_agg/query_agg 四个 family focus config。
表达式方面已加 `--expr-equiv-rate`：double-negation / swap / De Morgan / IN 展开 /
not-leaf 互补 / And-Or 展平；空结果也执行 companion；对应 `filter_equivalence` oracle。
P1 literal chaos：`--literal-chaos-rate` + 9 条 literal 拒绝矩阵；500 条 0 failed。
P2 search chaos：`--search-chaos-rate`（vector/nq/params）；500 条 0 failed。
P2 search-param 矩阵：18 个 case 18/18；`ef="64"` 1 个 suspicious。
剩余：StructArray、binary/sparse/fp16/int8、generator 生成 JSON/Array 表达式、更多 AGG 形态。

**目标**：同一查询在极端数据/schema 上行为不同，打开 group、null、segment、索引边界。

- 空集合、1 行、全 NULL、大量 tie、高基数、全部同值
- nullable 标量、JSON、Array、StructArray
- binary / sparse / fp16 / int8 向量
- 多 segment、删除/覆盖后未 compaction
- FLAT / HNSW / IVF / AUTOINDEX × L2 / IP / COSINE

**oracle**：画像重算、跨数据集弱不变量（集合/计数/排序）、索引间差分。

### 3. JSON / Array / StructArray / membership 语法

**目标**：扩展 filter/planner 的新语法面。

- `element_filter`、`MATCH_ANY` / `ALL` / `LEAST` / `MOST` / `EXACT`
- `tags[0].name`、`array_length()`、JSON path
- `membership_match` / `roaring_match` 与 `in` 的集合等价
- null / 空数组 / 类型不匹配的拒绝矩阵

**oracle**：客户端逐行重算 + 与 `in`/OR 的差分 + 空集/全集的边界。

### 4. 协议/请求体 fuzzing

**目标**：补当前只覆盖“语义非法”的空白。

- malformed JSON、重复 key、未知字段、类型混淆
- `NaN` / `Infinity` / 超大数 / 超长字符串 / 超大数组
- header 变体、缺 Content-Type、错误 auth（仅测试环境）
- 期望错误码矩阵：合法请求任何非 0 code 是 finding；非法请求只接受指定 1100/1801/1802/2028，500/2042/部分成功是 finding

**建议入口**：`--protocol-rate`，与现有 negative probe 分开，避免把“解析器崩溃”和“语义拒绝”混在一起。

## P1：高价值但成本中等

### 5. 跨端点 / 跨版本差分

- `advanced_search` ↔ `hybrid_search` 同 body
- `search` ids vs `query id in` vs `get`
- FTS ↔ `TEXT_MATCH`（已做）
- 3.0.3 vs 新构建/集群版：同 seed 跑，输出差异
- 同数据不同 index/metric 的召回/排序/range 边界

### 6. 分页与迭代器

- `offset+limit > 16384` 的拒绝矩阵
- search iterator / query iterator 的游标语义
- nq 大、混合 block、topks 求和、空 block
- `limit`/`offset`/`groupSize`/`groupingField` 的边界组合

### 7. M4/M5 剩余项

- `PHRASE_MATCH` slop > 0 的精确位置（当前只精确到 slop 0）
- TEXT_MATCH 的 NOT / OR 组合（当前只支持 scalar filter + text predicate 的 `&&`）
- FTS `fts_score_additive`、prefix 窗口、hybrid 文本子请求 `hybrid_score_exact`
- `search_agg` 的 `searchSize` 差分、嵌套 bucket、topHits 排序
- faceted / grouping + 极端 selectity 的组合

## P2：长期效率

### 8. 覆盖率引导

- 接服务端 Go coverage / 插桩，替代当前只靠特征签名的 novelty
- 用覆盖率选择 seed、调度维度，而不是固定 rate

### 9. 失败最小化 / 去重 / 回归门禁

- 自动删除 filter 叶子、降低 limit、缩小 nq，生成最小请求
- 按 `violation kind + error signature` 聚类
- 多 seed 批跑，CI 中用 `failed` / `oracle_violations` 作为 gate
- 失败自动输出 issue 草稿（复用 `output/issue_*.md` 模板）

### 10. 性能/资源异常

- 延迟分位数、超时、超大 payload、慢查询
- 资源异常作为独立 bug class，不混入结果 oracle
- 与 baseline 比较，而不是固定阈值

## 建议执行顺序

1. **状态写后读最小闭环**（insert/delete → query/search → 可见性/重复性）
2. **schema/数据矩阵**（空/1 行/全 NULL/ties/多 segment + nullable/JSON/Array）
3. **JSON/Array/StructArray/membership 语法**（新 planner/filter 路径）
4. **协议/请求体 fuzzing**（parser/校验层）
5. **跨端点/索引/版本差分**（advanced_search、index 矩阵）
6. **M5 组合与分页/迭代器**
7. **覆盖率、最小化、CI 门禁**

## 验收原则

- 每个扩展必须带来**新的可判定 oracle**，否则只是更多请求；
- 新语法/新集合先写 probe，不拿未测语义写检查；
- 新 rate 默认 0，独立 RNG 流，rate=0 零消耗，守卫 90/90 不破；
- 写测试用一次性 collection，不污染 `vdbfuzz_1026` / `vdbfuzz_m4`；
- 已知已修复 issue 继续用 `known_issue_counts` 隔离，升级构建后用 `--report-known-issues` 验证；
- 过滤型 bug（如 filtered-range）先区分“框架 oracle 过严”与“服务端真实行为”，不把边界/索引 artifact 直接算 Milvus bug。
