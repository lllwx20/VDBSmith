# Qdrant 主流程 fuzz 扩展路线（2026-12-01）

这里的“主流程”指：

```text
run_config → state/profile → QueryGenerator → FuzzEngine
  → planner/scheduler → executor → oracles → runlog
```

`--feature-probes` 的 filter/query/scoring 是固定真值表，不是主流程 fuzz。真正值得投入的是让
主流程自己生成、变异、调度和判定这些形状。

## 1. 当前主流程的实际覆盖

已进入 generator/engine 的：

```text
vector / filtered vector
scalar query
batch nq
dense / BM25 hybrid
grouping（opt-in）
facet
fts
negative
selectivity
expr equivalence
search/literal chaos
lifecycle（分开的 rate）
```

未进入主流程、目前只在 probe 里的：

```text
should / min_should / must_not
match.any / except / text / phrase
geo / datetime
ACORN / score_threshold
recommend / discover / context / lookup_from
formula / sample / order_by
strict mode
payload CRUD / alias / snapshot
quantization / on-disk
```

原因不是这些功能不能 fuzz，而是缺少对应的：`QuerySpec` 形状、adapter 序列化、generator
策略和 oracle。

## 2. 最值得做的扩展

### P0-1 Stateful fuzz：把写操作放回主流程

状态：**interleaving 第一版已整合（2026-12-01）**，见 [qdrant-stateful.md](qdrant-stateful.md)。
`--stateful-ops` + `--stateful-queries` 在同一个循环里交替 write 和正常生成的读查询；已支持 2
个并发 writer 和同 id 冲突轮，并发 reader 尚未接入。

当前主流程基本是“静态 collection 上读”，写操作在独立 statefuzz 脚本里。

建议：

- 新增 `--stateful-rate`；
- 在两次查询之间执行 upsert / delete / overwrite payload；
- 维护 row ledger；
- 下一次查询检查 read-after-write；
- 与 lifecycle 的 create/drop 不混用，先用现有 collection。

预期发现：

- delete/upsert 后 search 返回旧点；
- count 与 scroll 不一致；
- payload overwrite 后 filter 仍命中旧值；
- optimizer/segment 合并窗口内的可见性。

这是主流程里最缺的一类覆盖。

### P0-2 Filter recall oracle：不要只检查“返回的行满足 filter”

状态：**第一版已完成（2026-12-01）**，见 [qdrant-filter-recall.md](qdrant-filter-recall.md)。
exact filtered search + query id-set recall，live 200 条中执行 108 次，0 violation。

当前 `check_filter` 只检查返回的行是否满足 predicate，不能发现“本应返回但漏了”的行。

建议主流程新增：

```text
filtered search/query
  + same filter points/scroll
  + same filter points/count
→ 对比 id 集和 count
```

适用条件：

- limit 足够覆盖匹配 population；
- 或使用 count 只比较数量；
- 对 `match.any` / nested / object array 尤其重要。

预期发现：

- filtered HNSW 漏召回；
- count 与 search 的 filter 解释不一致；
- nested same-element 条件漏点；
- array any/except 语义偏差。

### P0-3 把 Query API 变成 generator family

目前 recommend/discover/context 只在 probe 里。建议：

- 在 `QuerySpec` 增加 `query_mode` 或独立 kind：
  - `by_id`
  - `recommend`
  - `discover`
  - `context`
- generator 从已有点 id / vector 中构造查询；
- adapter 序列化；
- oracle：
  - by-id：与 point lookup / exact search 对比；
  - recommend：positive 必须靠近、negative 必须远离；
  - discover：target 与 context 方向；
  - context：非空 + id 有效。
- scheduler 增加对应 dimension。

这样 Query API 的组合就能进入随机 fuzz，而不是固定 20 条。

### P0-4 Mutation 轴扩展

当前只有：

```text
MUTABLE_AXES = ("vector", "filter", "limit")
```

建议增加：

```text
filter structure（and/or/not、any/except、nested）
query mode（by-id → recommend → discover）
prefetch depth / limit
facet field / exact / filter
fts text / tokenizer
payload values
```

变异目标要结构感知，不是随机改 JSON。

### P1-1 主流程 oracle 扩展

优先加**metamorphic relations**，不依赖外部 expected：

```text
filter 超集 → 结果超集
filter 子集 → 结果子集
count(empty filter) == collection count
search limit=k ⊆ limit=k+1
exact=true 与 exact=false 的 top-k 关系
facet bucket count ≈ points/count
query by id ≈ exact search of that vector
recommend positive set 的邻居关系
```

这些关系天然适合随机组合。

### P1-2 Scheduler 从“特征 novelty”扩展到“bug yield”

当前 scheduler 按 feature novelty 衰减。建议增加：

- 每个 family 的实际 oracle violation rate；
- 最近 N 次 companion 的 yield；
- 新 bug class 的加权；
- 对长期 0 violation 的 family 降权，对新增检查的 family 临时加权。

### P1-3 数据形态进入主流程

目前 geo / datetime 只存在于固定 probe。建议在 dataset config 增加：

```text
geo_fields
datetime_fields
uuid_fields（已有）
object_array_fields（已有）
```

并让 generator 在这些字段上生成 filter 和 facet。

### P2 其他

- strict mode 开关：同一批 invalid body 在 strict on/off 下对比；
- payload CRUD / alias / snapshot 作为 lifecycle 扩展；
- quantization / on-disk / full_scan_threshold；
- 跨后端 differential（Milvus vs Qdrant 同一 canonical query）。

## 3. 建议的实际顺序

```text
1. filter recall oracle（count/scroll 对照）
2. stateful-rate（写后读）
3. Query API generator family
4. mutation 轴扩展
5. scheduler bug-yield 权重
6. geo/datetime 进入主流程
```

前两步最便宜、最可能直接找到 bug；第三步开始才需要新 QuerySpec 形状。

## 4. 判断标准

不要用“probe 数量”衡量主流程扩展，改用：

- 每次 run 实际生成的新 filter/query 组合数；
- 有 cross-endpoint 对照的 filtered 查询比例；
- 写后读检查次数；
- 新 bug class 数；
- 随机流是否仍保持 90/90 稳定。
