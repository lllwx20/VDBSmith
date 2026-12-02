# 论文主线故事：判据增殖
### —— 面向近似查询引擎的差分模糊测试（Oracle Compounding）

> **先看简化版：[`STORY.md`](STORY.md)** —— 一页纸、无术语，适合讲给人听、当引言骨架。
> 本文是**详细版/备查**：形式化、证据表、论文骨架、实验计划、reviewer Q&A。

> **本文的定位**：只负责论文的**叙事内核**（问题重定义 → 论点 → 概念模型 → 方法论 → 度量 → 证据 → 路线），
> 不维护能力清单、实测事实与执行计划——那三类以 [`FRAMEWORK.md`](FRAMEWORK.md) 为唯一来源，
> 未来计划以 [`ROADMAP.md`](ROADMAP.md) 为准。本文与二者**故意不同步**：它写的是"论文应该讲成什么"，
> 其中一部分内容是对现状的**重构与拔高**，另一部分是**尚未实现、但故事要求必须补上**的方向，
> 每一处都用 `[已有]` / `[部分]` / `[未做]` 标注，避免把愿景写成了事实。
>
> 生成于 2026-12-01，基于对 `src/vdbsmith` 全量源码、`README.md`、`output/FRAMEWORK.md`、
> `output/ROADMAP.md`、`output/coverage/`、`output/issue_*.md`、`output/qdrant-*.md`、
> 以及 `output/*/summary.json` 的逐项核对。

---

## 0. 先给结论：一句话、三句话、七个节拍

### 0.1 一句话

> **在近似查询引擎上，模糊测试的瓶颈不是"产生输入"，而是"获得判据"；
> 我们把判据当作可制造、可校准、可度量的一等资源。**

### 0.2 三句话

1. 向量数据库让"同一语义、同一数据、同一请求"的**唯一正确答案**不再存在：ANN 近似、多索引路径、
   多段/多次装载、refine 前后距离口径不同，都让"期望结果"失效——传统断言与朴素差分在语义层直接失效。
2. 但它同时提供了另一种稀缺资源：**同一语义有多条实现路径、多种表达形式、多个观察端点**，
   因此"应当成立的关系"可以被**从被测系统内部制造出来**，不需要外部参考实现。
3. 难点于是从"生成"转移到"许可"：一条关系在什么条件下才允许被断言？
   我们把这个问题形式化为**判据强度 ≤ 路径保证**的断言类型系统，把工具变成一台
   **语义实验装置**，并用**可判定覆盖率**而不是代码覆盖率来度量它的进展。

### 0.3 七个节拍（论文引言的骨架，也是"故事"本身）

| # | 节拍 | 冲突 | 产物 |
| --- | --- | --- | --- |
| 1 | **动机**：想验证"同一语义换一种写法，结果应一致" | 没有可靠的请求，等价关系无从谈起 | 蜕变测试退化为"先造请求" |
| 2 | **第一次转向**：造请求 | 同一条请求必须能被**内容寻址**重放，否则崩溃无法归因 | 内容派生 `query_id` + 每条维度独立 RNG 流 `[已有]` |
| 3 | **第二次转向**：从参数面到语义面 | `limit`/`offset`/`searchParams` 的组合很快见顶 | 7 个查询族 + 管理面 + 21 个可调度维度 `[已有]` |
| 4 | **第三次转向**：请求多了却"判不了" | 被拒绝的请求不执行搜索；合法回答没有唯一正解 | 探针 → 事实 → **约束 ⊕ 判据** 的双向编译 `[已有]` |
| 5 | **第四次转向**：判据会误报 | 断言越权：近似索引不保证前缀、多键排序是字典序 | **判据强度—路径保证**匹配；9 次撤回记为校准数据 `[已有]` |
| 6 | **第五次转向**：单条请求看不到路径依赖 | filtered-range 只在 flush+release/load 后的密封索引上复现 | 状态/路径成为自变量：scene + statefuzz `[已有]` |
| 7 | **落点与地平线**：工具即仪器 | 判据是手工写的、许可靠人肉推断 | 判据库 + 主动判据获取 + 可判定性调度 `[未做]` |

**故事的逻辑闭环**：起点是"想验证等价关系"，终点是"把等价关系的**许可条件**变成可测量的工程对象"。
中间每一次转向都不是妥协，而是被上一个阶段暴露出的**不可判定性**推着走。

---

## 1. 问题的重新定义：为什么向量数据库把"判定"变成瓶颈

现有 fuzzer 的隐含前提是：**只要触达得够深，错误就会以某种形式暴露**（崩溃、超时、不一致、与参考实现不同）。
这个前提在近似查询引擎上同时失效于四点。每一点都对应项目里的一条实证。

### 观察 1：近似性摧毁了"唯一正确答案"

- 对同一个查询、同一份数据，ANN 的 top-k 本来就允许与精确 top-k 不同；
- 距离口径还会随阶段变化：`radius` 作用在**索引阶段的近似距离**上，而 refine 之后返回的是**精确距离**；
- 项目里的 M1（filtered-range 泄漏）就是这个观察最尖锐的证据：
  `radius`-only + 选择性 filter，返回行的 `distance` 低于 `radius`；加一个 `range_filter` 即消失。
  上游维护者用独立集合复现（sealed HNSW_SQ / SQ4U + refine / FP16 上违规数 `[10,5,9,9,15,2,7,22]`，FLAT 干净）。
  [`output/issue_range_radius.md`](issue_range_radius.md)

> **推论 1**：不能用 `expected == actual` 作为主判据；必须换成"在给定近似程度下仍然必须成立的关系"。

### 观察 2：同一语义有多条实现路径，这是免费的参考实现

一个"N 维向量 + 标量过滤"的查询，在服务端至少可以经过：

```
HTTP handler → proxy task → 表达式解析/重写 → filter 下推或后置
            → brute force / ANN(HNSW/IVF/AUTOINDEX) → segment(growing/sealed)
            → refine / reduce / 排序 / 截断
```

并且存在**同一语义的多种表达**与**多个观察端点**：

| 语义 | 表达形式 A | 表达形式 B | 项目里已实现的关系 |
| --- | --- | --- | --- |
| 同样的过滤 | 字面量 `id in [1,2,3]` | 模板 `id in {p0}` + `exprParams` | `template_equivalence` `[已有]` |
| 同样的过滤 | `not (a or b)` | `not a and not b`（De Morgan） | `filter_equivalence` `[已有]` |
| 同样的选择 | filtered search | `/entities/query` 同谓词 | `search_query_subset`、`filter_recall` `[已有]` |
| 同样的分组 | `searchAggregation` 桶 | `query` 的 `groupByFields` 重算 | `search_agg_matches_query` `[已有]` |
| 同样的文本命中 | BM25（FTS） | `TEXT_MATCH` 谓词 | `fts_text_match_equivalence` `[已有]` |
| 同样的分组 | grouping search | 无分组结果 + 组内序 | `group_consistency`、`group_window` `[已有]` |
| 同样的分页 | `offset=k, limit=m` | 无分页结果切片 | `offset_window`、`query_offset_window` `[已有]` |
| 同样的 top-k | `limit=k` | `limit=k+1` 的前缀 | `prefix`（**仅精确索引**）`[已有]` |

> **推论 2**：不需要外部参考实现——**系统内部冗余就是判据的矿藏**。论文的正确表述不是"我们做了差分测试"，
> 而是"我们把**关系族**从一个系统的语义表面系统地枚举出来"。

### 观察 3：被拒绝的请求不执行搜索——无效流量买不到深度

- Milvus 对所有请求返回 HTTP 200，真实结果在 body 的 `code` 里；
- 生成端的随机值若落在非法域，只会打到校验器：`ef < k → 2042`、`refine_k=0.5` 非法、
  反向 range 对不执行搜索只是被拒；
- 项目的随机阶段因此**故意把极端值瞄准"被接受"的边界**（`limit ∈ [1,16384]`、`offset+limit ≤ 16384`、
  range 对按 metric 派生有序），并把"故意非法"抽成独立通道（负向探针 + 12 个 case + 实测期望码）。

> **推论 3**：**可及性（admissibility）是深度的前提**。"拒绝率"不是中性的，它是一项成本指标。
> 项目把 `expected_rejections` 单独计数、把 `serialization_errors` 与 `transport_errors` 分开，
> 本质就是在度量这个成本。

### 观察 4：规格滞后于实现，判据必须"挣"出来，而且必须校准

REST 层的语义大多没有稳定规格，只能实测获得，例如：

- `groupByFields` 存在时 `outputFields` 只能投影分组键 + 聚合表达式；
- faceted search 的 entry 预算不是 `size × topHits`，还要乘 `nq` 与子层 `sub.size`，总上限 10000；
- `exprParams` 的占位符只能出现在比较右值 / `in` 列表 / `like` 模式；
- `analyzer` 这个建表键被**静默忽略**，真正生效的是 `analyzer_params`；
- Qdrant 的 `ge`/`le` 拼错会被**静默当作 match-all**。

于是项目形成了"探针先行"的硬规则（`FRAMEWORK.md` §1 契约 3：**没有实测证据的语义不写进 oracle**），
以及它的代价：**判据会写错**。已知的越权断言至少有：

| 越权断言 | 真相 | 处置 |
| --- | --- | --- |
| ANN 下 `limit=k` 是 `k+1` 的前缀 | 近似 top-k 不保证前缀单调（本数据复现 17%，9/53） | `topk_prefix_stable=False`，静默 |
| 多键 `topHits.sort` 逐键全局单调 | 是**字典序** | 撤回 + 回归测试 |
| `sum == avg × count` 可跨字段 | 只有同一字段可比 | 撤回 + 回归测试 |
| tie 边界上前缀仍成立 | 全 0 分时顺序不承诺 | 边界 tie 免检 + 回归测试 |
| `get_stats` 可直接硬校验 | 新集合可返回 0；统计含未 compact 的死行 | 降级为 advisory，行数以 `count(*)` 校准 |
| 负向探针也要跑 oracle | 被拒请求没有可检查的结果 | 负向探针跳过响应检查 |
| 重叠并发读的 count 必须单调 | 合法并发顺序可违反 | 只对不重叠的读断言 |

> **推论 4**：误报不是"噪声"，而是**越权断言**（over-claiming）。项目记录的 **9 次不变量撤回**
> （`FRAMEWORK.md` §2.8）应当作为论文的**一等实验数据**，而不是藏在附录里的尴尬记录。

---

## 2. 核心论点：三个转变与"四可"原则

### 2.1 三个转变

| 从 | 到 | 论文里的表述 |
| --- | --- | --- |
| 生成请求 | **做实验** | fuzz 的单元不是一条请求，而是一次（意图, 场景, 路径, 关系）的实验 |
| 断言"结果等于期望" | **分层判据 + 许可** | 关系强度是分级的；只有被事实许可的强度才允许断言 |
| 用代码覆盖率衡量进度 | **用可判定覆盖率衡量进度** | 覆盖只证明"跑到了"，可判定性才证明"能判了" |

### 2.2 "四可"原则（方法论的骨架）

一个语义 fuzzer 的每一步都可以用四个可检查的性质来评价：

| 原则 | 定义 | 失败模式 | 项目落点 |
| --- | --- | --- | --- |
| **可及** (admissible) | 请求必须真的到达执行路径 | 打在校验器上，覆盖是假的 | `Vocabulary` 约束 + `bound_search_params` + 负向探针独立通道 `[已有]` |
| **可判** (decidable) | 每条被执行的成功请求带一个**已许可**的判据 | 跑了一万条，什么都没判 | 47 个检查标签 / 31 个 check 函数 / 10 个 companion 构造器 `[已有]` |
| **可溯** (attributable) | 每个违规能归因到一条路径或一个事实 | 报告一堆"不一致"，无法复现 | `bug_class` 10 类、`expected_rejection`、5 个 `known_issue` 标签、`check_skips` 3 种原因 `[已有]` |
| **可复现** (reproducible) | 同一请求可被内容寻址重放 | 崩溃无法复现，差分无法归因 | `query_id = sha256(identity)[:16]`、15 条独立 RNG 流、90/90 流守卫 `[已有]` |

> 这四条不是四个模块，而是四个**验收条件**。任何新族/新轴加入，都必须同时回答这四个问题；
> 否则它只是"更多请求"。项目里这条规则被写成"每个扩展必须带来新的可判定 oracle，否则只是更多请求"
> （`ROADMAP.md` 验收原则）。

---

## 3. 概念模型：语义立方体与许可判据演算

### 3.1 语义立方体（Semantic Cube）

把测试对象离散成一个三维格：

```
            Z：实现路径（谁回答）
                 ▲   endpoint / index type / segment(growing|sealed) /
                 │   refine / brute-force vs ANN / vendor / version
                 │
                 │        ● = 一个可观测单元（cell）
                 │      ╱
                 │    ╱
                 └──────────────────────────►  X：表达形式（怎么问）
                ╱        family × axis：vector / filtered / query / hybrid /
               ╱         search_agg / facet / fts / analyzer / lifecycle
              ╱          × limit / offset / nq / range / group / agg / template …
             ▼
            Y：场景（问什么）
               data distribution × schema variant × 索引 × 状态
               (empty / one / nulls / ties / skew / high_card / json_array;
                fresh / flushed / reloaded / compacted / partitioned)
```

- 一个单元 `cell = (x, y, z)`；
- 一次执行的观察 `O = ⟦x⟧_{y,z}`（行、payload、code、延迟）；
- **一个 bug 不是"某个单元错了"，而是"两个本应等价的单元在某个关系下不一致"**。
  这句话是整篇论文的世界观：**缺陷住在立方体的棱上，而不是格点上。**

### 3.2 关系格（Relation Lattice）与近似感知

判据的强度是可排序的，且必须与路径的保证匹配：

```
强  等值       =        （精确索引、同端点、同参数）
    ├ 多重集等值  =multiset
    ├ 集合等值    =set     （顺序不承诺）
    ├ 包含       ⊆        （filtered ANN ⊑ 精确过滤集）
    ├ 前缀       prefix   （仅精确 top-k；近似下免检 tie 边界）
    ├ 窗口       window   （分页 == 切片）
    ├ 计数/df     count = min(limit, df)
    ├ 单调       ordering （分数降序 / 组内序）
弱  形状/域     shape    （字段存在、类型、offset 合法、桶算术）
```

**核心规则（本文的技术主张）**：

> **判据强度 ≤ 路径保证**（relation strength ≤ path guarantee）。
> 一条关系的强度超过被比较两条路径所能保证的程度，就是越权断言，必然产生误报。

这条规则解释了项目里几乎全部误报的成因：

- `prefix` 用在 AUTOINDEX（近似）上 → 越权；把 `topk_prefix_stable` 声明为假后，检查自动沉默；
- `=multiset` 用在多键 `topHits.sort`（字典序）上 → 越权；
- `sum == avg × count` 跨字段 → 越权（两个聚合的域不同）；
- `ordering` 用在 BM25/Qdrant（越大越相关但不在 `similarity_metrics` 里）→ 越权（方向未知即沉默）。

在工程上，这个"保证"不是一个类型系统，而是一个**声明位 + 静默条件**的集合：
`Vocabulary` 里的 `topk_prefix_stable` / `offset_window_stable` / `similarity_metrics` /
`range_search.lower_below_upper`，`Observation` 里的 profile 完整度、块可切分性、窗口截断标志，
共同构成许可谓词。**`[部分]`：目前是手写 if，未抽象成可枚举的许可对象。**

### 3.3 事实的双向编译：事实 →（约束 ⊕ 判据）

这是"判据增殖"的发动机，也是项目最独特、但还没被显式命名的方法：

```
        探针 probe（只读 / 写探针）
             │  产出证据文件 output/*_probe*.txt
             ▼
        事实 f  ──┬──► 约束 C(f)：哪些 body 形状根本不会被接受
                  │            → 进入 Vocabulary / 生成端，剪掉无效输入
                  │            （例：grouping + range 互斥；entry 预算；模板占位位置）
                  └──► 判据 K(f)：被接受的回答必须满足什么
                               → 进入 oracles，把响应变成判决
                               （例：limit 计组；count(*) 可精确重算；df = |token→ids|）
```

同一条事实**同时**变成"不要发"和"发出去后必须怎样"。
这就是为什么项目的 `Vocabulary`（约束）与 `oracles.py`（判据）在结构上如此相似：
它们是同一份知识的两面。

> [已有] 21 个 Milvus 探针 + 5 个 Qdrant 探针 + 1 个 runtime 探针 + 3 个复现脚本，每个探针都对应一组约束与判据；
> `FRAMEWORK.md` §3 就是这份事实库的人类可读形态。
> [未做] 事实库还不是机器可读的（见 §9 P0-1）。

### 3.4 许可与三值判定：把"沉默"变成一等观测

判据的结论不是布尔值，而是三值：

```
verdict κ(O) ∈ { ✓ pass,  ✗ violate(kind),  ⊘ silent(reason) }
```

并且**沉默必须被记录**。项目已经这么做了：`Observation` 的 `checked` 列表区分"跑了但通过"与"根本没跑"，
`check_skips` 按三种原因计数（`negative_probe` / `unsuccessful_response` / `empty_response`），
`check_counts` 按标签汇总每个 companion 真正执行了多少次。`[已有]`

这个设计有一个被低估的论文价值：**它让"我们没判"变成可审计的**。
大多数 fuzzer 报告的是"0 violations"，读者无法区分"判过且都对"与"压根没判"。
本工具可以给出第三种回答：**这一格我们判不了，因为缺一条事实**——这正是下一节度量与调度要用的信号。

---

## 4. 方法论五段闭环

> 每一段给出：**原理 / 机制 / 项目落点 / 可检验命题**。
> "可检验命题"就是论文里要写成实验的那种句子，避免方法论变成形容词。

### 4.1 受控场景：状态是自变量，不是背景

**原理**：查询语义是 `f(数据, schema, 索引, 装载状态, 版本)` 的函数。若状态不可控，任何差异都不可归因。

**机制**：一次运行从空库开始，命名由 seed 派生，建表→灌数→建索引→load→等到全部可见→画像→fuzz→
teardown（`finally` 里，Ctrl-C 也清理），并支持按前缀清扫上次中断的残留。
数据矩阵 9 个变体（`dense / dense_text / nullable / json_array / high_card / skewed / ties / empty / one`），
schema matrix 6 个分布（`empty / one / ties / nulls / high_card / multi_segment`），
Qdrant 另有 6 个变体。管理面（37 个 `OpKind`）与查询面共用同一条 executor / oracle / runlog 通道。
`[已有]`

**为什么这条能进论文**：filtered-range 的定位过程是一个完整的"状态即原因"案例——
fresh 集合上 0 条；flush only 0 条；release+load 0 条；**flush + release/load 后 8 条低于 `radius=0`**，
加 `range_filter=3e38` 后 0 条。没有受控场景，这条缺陷会被误判成"环境 artifact"（项目在 10-25 确实这么判过一次，
后来被 11-01 的复现推翻）。**"误判—推翻"本身就是方法论有效性的证据**。

**可检验命题 P1**：关闭场景控制（在预先存在的集合上跑同一 seed）会使状态相关缺陷的可检出率显著下降，
且违规归因率（能定位到具体状态差的比例）下降。

### 4.2 可及生成：让每条请求都执行，让执行都可寻址

**原理**：语义缺陷只存在于执行路径上；被拒绝的请求只测试校验器。**可及性是深度的前提**。

**机制**（三件事，缺一不可）：

1. **能力声明**：`Vocabulary` 声明后端的 top-k 上限、offset 窗口、参数池与最小值（`ef ≥ limit+offset`）、
   过滤节点、跨字段规则（`range_filter` 与 `radius` 的方向）、entry 预算、各族的 body 键。
   生成端只画**它声明的域**；序列化前再拒绝一次（第二道防线），并把它记成 `serialization_errors`
   而不是服务端缺陷。`[已有]`
2. **值来自画像**：`--profile` 用 `count(*)` 校准真实行数（`get_stats` 会含未 compact 的死行：
   1200 行 upsert 一次报 2400），逐列采样取值/频次，文本字段用 `run_analyzer` 建 `token → ids` 索引。
   生成端 75% 的字面量取自真实值或其一阶邻居，选择性带按 `0 / 1 / 10% / 50% / 100%` 分档。`[已有]`
3. **独立 RNG 流**：每个族/轴一条 `random.Random(f"{seed}:<name>")`（15 条），
   **`rate=0` 时一次值都不消耗**。这让"开一个特性"不会平移其它族的抽样，
   也让不同 seed / 不同版本之间的差分有意义。`[已有]`

**论文里最值得强调的一点**：独立 RNG 流不只是工程洁癖，而是**实验设计的对照组**。
如果打开 hybrid 会改变所有其他请求的抽样，那么"打开 hybrid 后覆盖率上升"就无法归因。
项目用 `verify_stream_stability.py`（5 状态 × 6 seed × 3 phase，generation/mutation 各 90/90）把这条变成不可回退的契约。

**可检验命题 P2**：在相同预算下，开启能力约束相比"自由随机"能提高**执行密度**
（成功执行且被至少一条判据覆盖的请求 / 总请求），并降低 5xx 与校验器拒绝的比例；
同一 seed 在开启/关闭某族时，其余族的请求序列**逐字节相同**（流可复现性）。

### 4.3 判据阶梯：从自洽到跨实现

**原理**：判据不只有"强弱"，还有"获取成本"和"许可难度"。把它们排成阶梯，按成本从低到高逐级挂载，
是让判据数量随族数**线性增长**而不是平方增长的关键。

| 层 | 判据来源 | 典型关系 | 许可条件（沉默条件） | 项目落点 |
| --- | --- | --- | --- | --- |
| **L0** 自洽 | 单个响应内部 + 请求自身蕴含的关系 | 桶算术 `sum=avg×count`、`min≤avg≤max`、`ΣaggTopks=桶数`、行数≤limit、块结构、`distance ∈ [radius, range_filter]`、analyzer 字节偏移在文本长度内 | 几乎无条件；度量方向需已实测 | `search_agg_metric/shape`、`batch_grouping`、`range_bounds`、`analyzer_offsets` `[已有]` |
| **L1** 画像重算 | 客户端画像 = 真值 | 无分组聚合精确值、`count(*)`=基数、filter 逐行求值、df/集合相等、facet 计数 | 画像完整：`sampled == row_count` 且 `Σcounts+nulls == row_count` | `query_aggregate_value`、`filter_not_satisfied`、`fts_set_equality`、`facet_bucket_counts` `[已有]` |
| **L2** 投影/窗口 | 同一请求的两个窗口 | `limit=k` 前缀、`offset` 窗口、组窗口 | 精确索引，或后端声明稳定；tie 边界免检 | `prefix`、`offset_window`、`group_window`、`fts_offset_window` `[已有]` |
| **L3** 同义改写 | 同一意图的两种写法 | 模板≡字面量、De Morgan/双重否定/IN 展开、谓词可满足性 | 两种写法都被后端接受；空结果也执行 companion | `template_equivalence`、`filter_equivalence` `[已有]` |
| **L4** 跨端点 | 两个端点回答同一选择 | filtered search ⊆ 同谓词 query；BM25 集合 = `TEXT_MATCH` 集合；faceted 桶 = `groupByFields` 重算 | 两侧的语义都已实测；page 覆盖集合；无 offset | `search_query_subset`、`fts_text_match_equivalence`、`search_agg_matches_query` `[已有]` |
| **L5** 跨路径/状态/实现/版本 | 同语义不同路径 | 索引 A vs B、fresh vs flush+reload、compact 前后、Milvus vs Qdrant、3.0.3 vs 新构建 | 逐条实测（这类关系最容易越权） | 部分：statefuzz、`--report-known-issues`；跨后端差分 **`[未做]`** |

**这张表就是论文的"方法论图 3"**。它同时说明：

- 为什么判据能随族增长：新增一族，L0 立即可用，L1 需要画像，L3/L4 需要同义配对；
- 为什么沉默是必要的：每一层的许可条件都是"这一层能保证什么"；
- 为什么 filtered-range 类缺陷要"请求蕴含关系 + 受控状态"两件套：它既不是结构错，也不是端点差异，
  而是**同一路径在特定状态下违反了自己在请求里承诺的边界**（`distance ∈ [radius, range_filter]`）——
  判据来自请求本身，触发条件来自状态，二者缺一不可。

**可检验命题 P3**：判据的层数与缺陷类别存在对应关系——L0/L1 抓算术与过滤错误，L2 抓分页/截断错误，
L3 抓表达式重写错误，L4 抓跨端点语义漂移，L5 抓状态与索引相关错误；消融掉高层后，
对应类别的缺陷检出率归零。

### 4.4 归因与分诊：让每个违规都能被解释

**原理**：一个"不一致"只有在能被归类时才成为"发现"。归因不是报告的后处理，而是判据设计的一部分。

**机制**：项目实现了 10 个 `bug_class`（`serialization` / `transport` / `expected_negative` /
`unexpected_acceptance` / `unexpected_error` / `unexpected_rejection` / `server_error` /
`unparseable_response` / `wrong_result` / `expected_rejection`），
两个"已知行为"通道（`expected_rejection`：2 个已知行为标签 + `negative:<case>`；`known_issue`：5 个标签），
以及 `--report-known-issues` 严格模式（把已修复 issue 重新计为失败，用于验证新构建）。`[已有]`

这套分类的意义在于它**显式承认了三种"不是服务端缺陷"的东西**：

1. **框架自己的 bug**（Qdrant 的 `ge/le` 拼写、裸 filter 缺 `must`、batch 响应形状、BM25 排序方向）——
   5 个已修的框架 bug 是真实数据，说明"工具也会错"；
2. **预期拒绝**（负向探针 + 已知服务端行为）；
3. **环境/状态 artifact**（目标不可达、fresh 集合不复发）。

**可检验命题 P4**：人工审计 N 条违规，归因准确率（框架/预期/已知/环境/真缺陷）应接近 100%；
每一条误归因都应转化为一条新的约束或判据——即**归因错误是事实库的输入**。

### 4.5 反馈与增殖：让调度服务于"判据"，而不是"请求数"

**原理**：如果目标是判据，那么调度器的奖励应当是**新判据/新违规**，而不是"新请求"或"新路径"。

**现状**：项目的反馈信号是"特征签名新颖性"（kind/phase/metric/filter 形状/各轴/聚合/faceted/analyzer/FTS/
negative/selectivity + `vdb_code:<n>`），失败样本不进种子，稀有特征加权，21 个维度在连续 25 次无产出后
按 0.5 衰减到 0.05；`--coverage-file` 可注入外部边覆盖（但代码明确声明这不是数据库代码覆盖率）。`[已有]`

**故事要求的升级** `[未做]`：把奖励换成**可判定性增益**——
一次执行如果让某个此前 `silent` 的判据变为可断言，或产生一条新的事实，才算"有产出"。
这会自然地把调度推向"判据债"最高的区域（见 §9）。

**可检验命题 P5**：以"新增可断言判据数"为奖励的调度，在相同执行预算下，
其违规产出率（violations / 1k executions）高于以特征新颖性为奖励的调度。

---

## 5. 度量：从代码覆盖到可判定覆盖

### 5.1 五个指标（论文的度量章节）

| 指标 | 定义 | 现状值/出处 |
| --- | --- | --- |
| **可判定覆盖率** DC | 被采样且被执行、且至少一条判据**实际运行**（`checked` 非空）的 cell 占比 | 工具已记录 `response_checks` / `check_skips` / `check_counts`，但尚未按 cell 定义分母 `[部分]` |
| **判据产出率** OY | violations / 1k 已许可判据 | all-m4 2000 条：7 次违规（全为 `range_bounds`）；Qdrant 2000 条：1573 个响应进入判定路径，412 个被显式跳过（`empty_response` 336 + `negative_probe` 76），0 违规 |
| **无效流量比** IR | 预期拒绝 / 总执行 | all-m4 2000 条：169 次预期拒绝，全部来自 12 类负向探针 |
| **判据债** OD | 已触达但**没有**判据的语义问题数 | `FRAMEWORK.md` §3.8 的"未探明/待确认"清单就是它的手工形态 |
| **可复现率** RR | 同 seed 重放得到逐字节相同请求序列的比例 | 90/90 + 90/90（5 状态 × 6 seed × 3 phase） |

### 5.2 为什么不能只报代码覆盖率

- 代码覆盖率是**手段**：它衡量"跑到哪"，不衡量"判了没"；
- 一个只发非法请求的 fuzzer 也能把 handler 与校验器压到很高，但一行搜索逻辑都没测；
- 反过来，本项目在 `internal/parser`（37.0% vs 1.1%）、`internal/proxy/dql`（47.0% vs 8.2%）、
  `advancedSearch`（60.0% vs 0%）、`runAnalyzer`（100% vs 0%）上的差距，恰恰来自"合法请求 × 语义面"，
  而不是来自更多的随机字节。

**建议的论文表述**：代码覆盖率作为**诊断**（解释差距来自哪里），可判定覆盖率作为**目标**（优化什么）。

### 5.3 成本模型：测试预算的第三种开销

大多数 fuzzer 的成本模型只有两项：**生成**与**执行**。本工具引入第三项：**判定**（companion 请求）。

```
总预算 = 执行预算 + 判定预算 + 探测预算
         (count)   (companions, oracle_rate)   (probes)
```

项目里 companion **不计入 `--count`**，但会计入 HTTP 请求数——这是一条值得写进论文的显式选择：
**判定是有成本的，且成本可配置**（`--oracle-rate` 默认 0.1，scene 默认 1.0）。
它让"每美元能买到多少个已判定的实验"成为可比较的量，也让不同工具之间的对比不再只比"发了多少条"。

---

## 6. 证据映射：现在能讲什么、不能讲什么

> 原则：**能在代码/归档里复核的，才写进论文**；文档里互相矛盾的数字，先冻结再引用。

### 6.1 能讲（证据充分）

| 命题 | 证据 | 强度 |
| --- | --- | --- |
| 判据可由系统内部冗余制造 | 46 条关系（30 单响应 + 16 跨响应，README 表）；文本画像 `token→ids` 对两个 analyzer 的 TEXT_MATCH/FTS 集合 24/24 全等，因此 `fts_text_match_equivalence` 可精确断言；`search_agg_matches_query`；`hybrid_score_exact` 逐行复算 RRF/weighted；`template_equivalence` 62 次检查 0 违规 | 强 |
| 越权断言是误报主因 | 9 次不变量撤回（`FRAMEWORK.md` §2.8）+ Qdrant 线 5 个框架 bug + 前缀在 ANN 上 17% 复现率 | 强 |
| 状态是语义的一部分 | filtered-range：fresh 0 / flush-only 0 / reload 0 / **flush+release/load 8 条**；加 `range_filter` 归零；上游独立复现并 assign | 强（单案例） |
| 缺陷发现能力 | M1 filtered-range（上游复现+assign）、M2 空 hybrid 1805（上游修复）、M3 REST `limit=-1`（参数映射缺陷）、M4 反向 range 触发 segcore 断言（草稿，`2000` + 堆栈）、Qdrant grouping panic（500，候选上游缺陷） | 中强 |
| 覆盖面更高 | 同构建 30.6%（57,827/189,262） vs 16.9%（32,044/189,262），Jaccard 52.6%；分层：`search` 68.8% vs 5.8%、`query` 82.9% vs 14.6%、`advancedSearch` 60.0% vs 0%、`runAnalyzer` 100% vs 0% | 强（但需重冻结） |
| 可复现/可归因 | 内容寻址 `query_id`、15 条独立流、90/90+90/90 守卫、`summary.json` 全量记录、`request.body` 归档可直接重放（`bisect_hybrid_1805.py`） | 强 |

### 6.2 不能讲（缺口）

| 缺口 | 为什么致命 | 补法 |
| --- | --- | --- |
| **判据精度/召回没有系统评估** | 论文的核心主张是"判据可制造且可信"，却只有 anecdote | 对全部归档违规做人工审计（精度）；用历史带 bug 的构建做回归语料（召回），见 §8 实验 E4 |
| **可判定覆盖率尚未定义分母** | 无法回答"判了多少" | 定义 cell 离散化（族 × 轴档 × 数据变体 × 状态），从 `checked`/`check_skips` 计算 |
| **基线数字口径不统一** | 现文档出现 30.6/16.9、29.1/15.3、47.6%/52.6% 三套数，`paper-comparison.md` 不在仓库 | 用同一二进制、同一数据、同一轮重跑并冻结到 `output/coverage/frozen-*/` |
| **oracle 总数文档漂移** | 45 / 46 两种说法；代码里 59 个 `CHECK_*`、47 个在 `CHECK_NAMES`、31 个 check 函数 | 论文改按**关系族**计数（L0–L5 六层 + 子类），并把 59/47/31 作为实现细节 |
| **单后端出身的痕迹** | 引擎里硬编码了 Milvus 的 code/message（`1100` 的几种文案、`1805`、`1807`、`101`）与 payload 键（`count(*)`、`rowCount`、`compactID`） | 抽象成后端声明的 error/payload 描述符；否则"跨后端"主张会被质疑 |
| **无内置重放与最小化** | "可复现"在论文里必须可演示 | 加 `--replay <outcome>` 与最小化器（删 filter 叶子、降 limit、缩小 nq） |
| **无跨实现/跨版本差分** | L5 只有"状态"一支，没有"实现"一支 | 见 §9 P1-3 |

### 6.3 必须立刻修的事实硬伤（写作前）

1. **覆盖率基线**：`output/coverage/comparison.md` 是 30.6% vs 16.9%（Jaccard 52.6%）；
   讲稿是 29.1% vs 15.3%（47.6%）；6 页讲稿又写 30.6% vs 15.3%。四份文档三组数，必须统一重跑。
2. **oracle 计数**：README 46、`FRAMEWORK.md` §0 46、§2.4 45、`ROADMAP.md` 45——同一个仓库四种说法。
3. **M3 状态冲突**：`FRAMEWORK.md` §3.7-#11 写"未提交"，§4.6.14 写"已提 issue 且上游已修复"。
4. **缺失证据文件**：`issue_hybrid_1805.md`、`issue_avg_empty_division_by_zero.md`、
   `filtered_range_restart_repro.txt`、`scene_capture_selfcompiled.md`、`paper-comparison.md` 被多篇文档引用但已不在仓库。
5. **`CHECK_NAMES` 定义了却无人引用**（`oracles.py:94-142`），说明"按名字枚举判据"的抽象是半成品——
   论文若要主张"判据库"，这里必须先做实。
6. **可调度维度计数三处不一**：文档一处记 19（`FRAMEWORK.md` §2.5）、讲稿记 20、
   代码 `randomgen.DIMENSIONS` 是 21（多出 `facet` 与 `lifecycle`）。论文统一按代码计。

> 建议：论文开写前先做一次 **"数字冻结"**（一个小脚本，把覆盖率/运行/缺陷表统一从归档生成，
> 文档只引用冻结结果）。这不是工程洁癖，而是避免审稿人发现四个数字对不上。

---

## 7. 相关工作定位：我们到底新在哪

> 写法建议：**不要**把本文定位成"又一个 DB fuzzer"，而应定位成
> "**近似查询引擎的可判定性工程**"。

| 研究线 | 代表思路 | 优化的对象 | 与本工作的差别 |
| --- | --- | --- | --- |
| 覆盖引导 fuzz（AFL/libFuzzer 系） | 变异 + 边覆盖 | 代码覆盖/崩溃 | 我们把覆盖当诊断；目标是有判据的实验；拒绝率是成本 |
| REST/协议 fuzz（RESTler 一类） | 语法/状态机 + 5xx | 协议状态与崩溃 | 我们要求请求**可及**（合法且执行），判据是语义关系 |
| 差分测试（McKeeman 传统） | 两个实现同一输入 | 实现间差异 | 我们在**单实现内部**做（端点/写法/状态/索引），跨实现是 L5 的一层 |
| 蜕变测试（Chen 等；MET 系） | 手工蜕变关系 | 关系是否成立 | 我们系统枚举关系族，并把**关系的许可条件**作为一等问题 |
| DBMS 判据 fuzz（SQLancer：PQS/TLP/NoREC） | 用参考引擎或划分恒等式 | 逻辑缺陷 | 精确语义 + 有参考引擎；我们的语义是近似的、无参考实现，判据需从系统内部测量并许可 |
| ANN/向量检索正确性评估 | 召回率、距离误差、数据集基准 | 近似质量 | 在线黑盒、路径/状态维度、缺陷导向；召回率只是众多关系之一 |
| VDBFuzz（本项目基线） | 录制真实流量 + 变异 | 管理面/协议面覆盖 | 我们在 DQL 数据面更深（`parser` 37% vs 1.1%、`dql` 47% vs 8.2%），且判据是关系而非响应比对 |
| 属性测试（Hypothesis） | 生成器 + 不变量 | 库级正确性 | 我们把属性测试用在**测试器自身**（892 个测试 + 流守卫），这是方法论而非对手 |

**可主张的三点新颖性**：

1. **判据强度—路径保证匹配**：把"断言是否越权"形式化为可检查的许可谓词，并用 9 次撤回作为经验证据。
   （这是我们区别于所有差分/蜕变工作的核心：**关系不是想断言就断言，它需要一个许可证**。）
2. **事实的双向编译**：同一条实测事实同时生成"约束"（不发）与"判据"（发了必须怎样），
   使生成空间与判定空间同步收缩；这让"新族上线即有判据"成为可能。
3. **可判定覆盖率 + 判据债**：把测试进展从"跑了多少"改写为"能判多少、还欠多少"，
   并给出可优化的目标函数（见 §9）。

**需要补的文献**（当前仓库只有 `.research/milvus-*`，没有系统文献）：
metamorphic testing 综述、SQLancer/TLP/PQS、REST fuzzers、ANN 测试与近似正确性、
以及 2024–2026 年 vector DB 测试的近期工作。这一节不能靠自证，必须靠引用划界。

---

## 8. 论文骨架与最小实验包

### 8.1 章节骨架

```
1 Introduction
  钩子：被拒绝的请求不执行搜索；能执行的成功回答又没有唯一正解。
  主张：把"判据"当一等资源；三条贡献（许可演算 / 双向编译 / 可判定覆盖与判据债）。
2 Background & Motivating Study
  2.1 向量数据库查询面的语义表面（7 族 + 管理面）
  2.2 一个 motivating case：filtered-range（fresh vs flush+reload 的对照）
  2.3 现有工具为何抓不到（覆盖率口径与拒绝率）
3 The Semantic Cube and Licensed Oracles       ← 概念贡献
  3.1 cell / observation / relation lattice
  3.2 strength ≤ guarantee（含 9 次撤回的复盘表）
  3.3 fact → constraint ⊕ check 的双向编译
  3.4 三值判定与沉默的可审计性
4 Method: Four Properties, Five Stages          ← 方法贡献
  4.1 受控场景 4.2 可及生成 4.3 判据阶梯 L0–L5
  4.4 归因分诊 4.5 反馈与增殖
5 Implementation (VDBSmith)
  adapter/vocabulary/runtime 三层；内容寻址；独立流；归档；测试基线
6 Evaluation (RQ1–RQ6)
7 Limitations & Threats to Validity
8 Related Work
9 Conclusion
```

### 8.2 图表清单

| 编号 | 内容 | 素材来源 |
| --- | --- | --- |
| F1 | 语义立方体（X 形式 / Y 场景 / Z 路径），标出已知缺陷的位置 | §3.1，手工绘制 |
| F2 | 五段闭环 + 三个预算 | §4、§5.3 |
| F3 | 判据阶梯 L0–L5 与每层的许可条件 | §4.3 |
| F4 | 分层覆盖率对比（总/REST/DQL/parser/querynode） | `output/coverage/comparison.md` §4/§7 |
| F5 | filtered-range 的状态对照实验（fresh / flush / reload / flush+reload / +range_filter） | `FRAMEWORK.md` §3.7-#3 |
| F6 | 判据债账本（`§3.8` 的未探明项 → 阻塞了哪些检查） | 需从 §3.8 整理 |
| T1 | 关系族 × 许可条件 × 所属层 | §4.3 |
| T2 | 缺陷表（后端/机制/证据状态/归因） | §6.1 |
| T3 | 消融（无约束/无场景/无 L3-L5/无调度） | 见 8.3 |
| T4 | 成本（执行/companion/探针/墙钟/每次判定的成本） | `summary.json` |

### 8.3 最小实验包（能支撑一篇系统论文的最低配）

| # | 实验 | 设计 | 预期产出 |
| --- | --- | --- | --- |
| E1 | **案例研究** | 3–5 个缺陷的完整链路：发现→最小化→归因→上游复现 | T2 + 叙述 |
| E2 | **覆盖率对比** | 同一二进制、同一集合、同一轮；VDBSmith vs 基线；分层 + Jaccard | F4，冻结数字 |
| E3 | **消融** | ①关能力约束 ②固定在预置集合（无 scene） ③只留 L0/L1 ④关调度器 | 执行密度、DC、违规数、错误归因率 |
| E4 | **判据精度/召回** | 精度：审计全部归档违规（人工标注 5 类）；召回：在**旧构建**上跑已知已修 issue（1805、`limit=-1`）+ 注入语义缺陷的构建 | 精度/召回表，这是最容易被审稿人夸的点 |
| E5 | **成本** | 记录执行/companion/探针/墙钟；给出"每次已判定实验"与"每个缺陷"的成本 | 成本表 |
| E6 | **可复现性** | 同 seed 重放、跨 seed 覆盖差异、流守卫 | RR 指标 |

> E4 是关键：**没有任何一篇 fuzzing 论文能只靠"发现 3 个 bug"站住**；
> 但"我们能系统测量自己判据的精度与召回"是稀缺的，且这个项目的数据结构（`checked` / `check_skips` /
> `bug_class` / `known_issue`）恰好已经支持它。

---

## 9. 未来优化：让工具向故事靠拢（按"故事一致性收益"排序）

> 每一项都给出**为什么故事需要它**、**改哪里**、**验收指标**。P0 是论文成立的必要条件，P1/P2 是加分。

### P0-1 判据债账本（machine-readable oracle debt）

- **故事需要**：主张"判据是资源"，就必须能说清"欠了多少"。
- **做**：把 `FRAMEWORK.md` §3.8 的"未探明"清单变成结构化数据
  （`{surface, question, blocks:[check_kind...], evidence}`），让 `check_skips` 的沉默原因挂到具体条目上；
  调度器按"该条目阻塞了多少 cell"排序。
- **验收**：能输出"本轮 12 类检查因 5 条未决事实而沉默，涉及 37% 的语义 cell"；债条目随探针完成自动关闭。
- **落点**：新增 `oracle_debt.py` + `output/debt.json`；`runlog` 增加 `silent_by_debt`。

### P0-2 许可推断（guarantee inference）

- **故事需要**：现在许可条件是人肉写在 `if` 里的（`topk_prefix_stable`、`offset_window_stable`、
  `exact`、`_complete_profile`、块可切分性）。要主张"判据类型系统"，它必须可枚举、可复用。
- **做**：把每个判据声明成 `License(relation, scope_predicates, evidence_id)`；
  scope 谓词从 `Vocabulary` + `Observation` + 索引/segment 元数据求值；
  `describe_collection` / `describe_index` / `get_load_state` 的返回值作为保证来源之一。
- **验收**：新增一个后端只需声明 guarantees，不必重写判据；
  删除任何一条手写 `if` 后，回归测试仍全绿且误报不回升。

### P0-3 违规审计 + 最小化

- **故事需要**："可溯"的最后一公里；也是 E4 精度的前提。
- **做**：`--replay <outcome.json>`；最小化器（删 filter 叶子 → 降 limit → 缩 nq → 去 companion）；
  每条违规产出 `{kind, minimal_request, state_fingerprint, attributed_path, evidence}`。
- **验收**：50 条抽样的最小化请求平均长度下降 ≥60%，且重放 100% 复现。

### P1-1 主动判据获取（active oracle acquisition）

- **故事需要**：把"探针"从人工劳动变成搜索问题——这是"判据增殖"从隐喻变成算法的地方。
- **做**：候选探针 = 差分对（同一语义两种写法/两条路径）；选择准则 = 期望信息增益
  （该事实能解锁多少 cell、关闭多少债、可能影响多少族）；失败即"该关系不成立"，记入事实库。
- **度量**：facts per probe-hour；许可证覆盖的 cell 数。
- **风险**：探针会写数据（建临时集合），必须一次性、可清理（项目已有 `tmp_analyzer_*` 的先例）。

### P1-2 覆盖率反向映射（coverage → path pairs）

- **故事需要**：现在的"覆盖引导"只是特征新颖性，代码明确声明"不是数据库代码覆盖率"。
- **做**：用 `go build -cover` 的块级数据反查未覆盖块所属的函数/子系统 → 映射到候选语义面
  （例如 `hasExprParams` 0% → 说明模板路径没走到；`RangeSearchHelper` 的 L2 分支 → 说明 L2 距离方向没测）。
  目标不是"压更多块"，而是"找到未被判据覆盖的路径对"。
- **验收**：新覆盖块中有 ≥30% 同时带来一条新判据或新违规；给出"块 → 族/轴"的映射表。

### P1-3 跨实现差分（federation）

- **故事需要**：L5 目前只有"状态"，没有"实现"。跨厂商差分是**不需要参考实现**的最强判据来源。
- **做**：已有 `Adapter`/`Vocabulary`/`BackendRuntime` 三层，且已实现 Milvus + Qdrant；
  差一步的是**语义中立 IR**：把"过滤 + top-k + 分组 + 聚合"归一化成同一 IR，
  各后端适配器把近似程度声明为 guarantee；对同一 IR 的不同实现断言 L0–L4（而非 L5 的等值）。
- **验收**：同一 IR 在 Milvus/Qdrant 上跑 1000 条，能给出"语义一致/近似可解释/真分歧"三分类。
- **注意**：Qdrant 已暴露的语义差异（`is_null` vs `is_empty`、`score_threshold` 严格大于、Cosine 归一化）
  说明"跨实现"不能断言等值，只能断言**已许可的弱关系**——这恰好又回到 §3.2。

### P2-1 可判定性调度（bandit over cells）

- **故事需要**：把 §5 的指标变成优化目标。
- **做**：把 21 维衰减换成对 cell 的 bandit（奖励 = 新增已许可判据或违规；成本 = 执行 + companion）；
  保留 `--no-scheduling` 作为可复现基线。
- **度量**：violations / 1k executions、DC 增速、债下降速率。

### P2-2 版本矩阵与回归门禁

- **故事需要**：证明"发现→修复→验证"闭环。
- **做**：`--report-known-issues` 已支持严格模式；把它接进 nightly，对每个已知 issue 维护
  "在哪个构建上应失败/应通过"的断言；跨版本同 seed 跑并做差分。
- **验收**：1805 与 `limit=-1` 在新构建上从 `known_issue` 变为 `pass`，且旧构建上仍失败。

### P2-3 协议层与性能类，保持独立

- **故事需要**：避免"语义判据"被"解析器崩溃/超时"污染。
- **做**：`--protocol-rate`（malformed JSON、重复 key、NaN/Inf、超长、header 变体）与
  `--perf`（延迟分位、超时、超大 payload）作为**独立 bug class**，各有自己的期望码矩阵；
  不混入语义 oracle。
- **理由**：项目已吃过混类的亏（负向探针曾跑 oracle 导致 5 个假阳性）。

---

## 10. 反驳与防守（reviewer Q&A 预演）

**Q1：你们的判据来自被测系统自己的画像，这不是循环论证吗？**
A：是**受控的循环**，而且我们把它变成了可检查的：画像的每个值都必须通过"完整性门"
（`sampled == row_count` 且 `Σcounts + nulls == row_count`）；两个独立通道不一致时按信任序裁决
（`count(*)` 覆盖 `get_stats`；`token→ids` 用 `TEXT_MATCH`/FTS 双向验证 24/24）。
诚实的表述是"**在许可范围内自洽**"，而不是"绝对真值"——这也是 §3.2 的强度—保证匹配要解决的问题。

**Q2：只有 3–5 个被上游接收/复现的缺陷，说服力不够。**
A：论文的主张不是"缺陷多"，而是"判据可制造、可测量、可复现"。缺陷是**外部效度**的证据，
不是主要贡献。同时应补 E4（精度/召回）与更长的运行（10k 条、多 seed），并明确报告
"0 violations 中有多少是被判据覆盖的"（用 DC 而不是沉默）。

**Q3：为什么不直接用精确索引（FLAT）算真值？**
A：可以，而且项目做过（`exact=true` 时启用 prefix/offset window/recall）。
但 FLAT 下很多路径根本不存在（filtered ANN、refine、sealed HNSW），**近似路径才是缺陷所在**。
所以策略是"精确处用强关系，近似处用弱关系"，而不是回避近似。

**Q4：和 SQLancer 有什么区别？**
A：SQLancer 的判据建立在**精确语义 + 参考引擎**上（TLP 划分恒等、NoREC 双引擎）；
向量库没有参考引擎，语义是近似的，而且同一语义的实现路径更多。
我们的贡献是把"判据在什么条件下成立"变成一等问题，并给出度量与工程化路径。

**Q5：为什么强调状态而不是只做查询 fuzz？**
A：因为我们最重要的缺陷（filtered-range）在 fresh 集合上**不可复现**，只在 flush+release/load 后出现。
如果只做只读查询 fuzz，会把它判成"环境 artifact"。这是方法论层面的教训，不是单个 bug 的运气。

**Q6：单实例、1200 行，外部效度如何？**
A：承认。缓解：多 schema/分布矩阵、多 seed、两个后端、跨版本、以及"同逻辑行不同物理布局"的差分
（`cross_variant_probe.py`）。要补的是规模化（10k+ 行、多 segment、集群）。

**Q7：覆盖率对比是不是不公平？**
A：口径必须写死：同一二进制（块键集合与语句总数一致校验）、同一实例、同一集合、同一轮语句集合；
`pkg/` 是独立 module 未插桩。同时给出**互补性**（Jaccard + 两侧独有块），
避免"我们只是跑了更多管理面"的质疑——基线的独有块集中在 DDL/管理面，我们的独有块在 parser/DQL。

---

## 11. 一页图（可直接改画成论文 Figure 1）

```
  未知语义/未决事实
        │  ① probe（只读探针 | 写探针）
        ▼
  事实库 F ──► ② 编译 ──┬──► 约束 C ──► 生成端（剪掉不可及的输入）
        ▲                └──► 判据 K ──► 判定端（把响应变成判决）
        │                                    │
        │                                    ▼
        │                          ③ 三值判定：✓ pass / ✗ violate / ⊘ silent(reason)
        │                                    │
        │                    ┌───────────────┴────────────────┐
        │                    ▼                                ▼
        │              ④ 归因分诊（10 类）             ⑤ 判据债账本（未决事实）
        │                    │                                │
        └────────────────────┴────► 调度：可判定性增益 / 债 ◄──┘

  三维自变量：X 表达形式（族×轴）   Y 场景（数据×schema×状态）   Z 路径（端点×索引×segment×refine×实现×版本）
  三个预算：  执行(count)          判定(companion, oracle_rate)   探测(probe)
```

---

## 12. 落笔顺序建议（写作执行清单）

1. **先冻结数字**：写 `scripts/freeze_metrics.py`，从 `output/*/summary.json` + `output/coverage/` 生成
   `output/frozen/metrics.json`；此后所有文档只引用它。
2. **画 F1/F3**：立方体与判据阶梯是全文的两张"记忆锚"，先画出来，写作会顺很多。
3. **写 §3（概念）再写 §4（方法）**：先定义强度—保证匹配，方法才有骨架。
4. **补 E4**：审计全部归档违规 + 旧构建回归。这是最便宜、最能提升可信度的一步。
5. **补 E3 消融**：至少做"关约束"与"关场景"两组，直接支撑 P1/P2。
6. **统一术语**：全文只用一套词——
   `cell / intent / form / scene / path / observation / relation / license / verdict(silent) /
   decidability coverage / oracle debt`；中文对应"单元/意图/形式/场景/路径/观察/关系/许可/判定/可判定覆盖/判据债"。
   现有文档混用"不变量/invariant、检查/check、判据/oracle"，论文里必须收敛。
7. **最后写 Introduction**：引言的七个节拍已经在 §0.3，等 §6 的证据表冻结后再回头写，能避免过度承诺。

---

## 附：可直接改写的引言段（中/英各一版）

**中文（约 190 字）**

> 向量数据库的回答不再是唯一的：近似索引、过滤下推、多段装载与 refine 阶段，让同一个查询在同一份数据上
> 可以有多个都"说得过去"的结果。这使模糊测试的瓶颈从"产生输入"转移到"获得判据"——被拒绝的请求不执行搜索，
> 而被执行的请求又缺少可断言的期望。我们提出把判据当作可制造、可校准、可度量的一等资源：同一条实测事实
> 既编译成"不要发"的约束，也编译成"发了必须怎样"的判据；每条判据都携带一个由路径保证决定的许可范围，
> 只有判据强度不超过路径保证时才允许断言。在此之上，我们用可判定覆盖率与判据债，而不是代码覆盖率，
> 来度量测试的进展。在 Milvus 与 Qdrant 上的实验产生了 3 个被上游接收的缺陷，
> 并在同构建上取得 30.6% 对 16.9% 的语句覆盖（DQL 任务层 47.0% 对 8.2%）。

**English (~150 words)**

> Answers in vector databases are no longer unique: approximate indexes, filter push-down, multi-segment
> loading and refine stages let the same query legitimately return several different results. The bottleneck
> of fuzzing therefore shifts from producing inputs to obtaining verdicts: a rejected request never executes
> a search, and an accepted one has no expected answer to compare against. We treat verdicts as a
> first-class, manufacturable resource. Each measured fact is compiled twice — into a constraint that prunes
> inadmissible requests, and into a check that turns a response into a verdict. Every check carries a licence
> derived from what its execution paths can guarantee; a relation may only be asserted when its strength does
> not exceed that guarantee. Progress is measured by decidability coverage and oracle debt rather than by code
> coverage. On Milvus and Qdrant the approach produced three upstream-acknowledged defects and 30.6% versus
> 16.9% statement coverage on the same instrumented build (47.0% versus 8.2% in the DQL task layer).

---

## 附：核对声明（避免把转述当成本次核实）

**本次在代码里逐条核对过的**（可直接引用）：

- `QuerySpec` 字段与 `QueryKind`(9) / `OpKind`(37) / `Phase`(4)：`src/vdbsmith/models.py`
- `identity()` 语义与 `query_id = sha256(...)[:16]`：`models.py:536-551`、`generator.py:961-963`
- 15 条派生 RNG 流与 `rate=0` 零消耗：`generator.py:163-201` 及各族入口
- `DIMENSIONS` 21 项：`randomgen.py:194-216`
- `classify_bug` 的 10 个类别：`engine.py:250-285`
- `check_skips` 的 3 种原因与 `response_checks` 的计数点：`engine.py:893/896/916/931`
- `oracles.py` 的 59 个 `CHECK_*`（`:34-93`）、47 项 `CHECK_NAMES`（`:94-142`，全仓无其他引用）、
  31 个 `check_*` 函数、10 个 companion 构造器
- `runlog.summarize` 中 `oracle_checks`（有判据的归档 outcome 数）与 `response_checks` 的区别：
  `runlog.py:268-285`、`:368-370`
- README 判据表行数：单响应 30 + 跨响应 16 = 46
- 探针/复现脚本计数：21 个 Milvus 探针 + 5 个 Qdrant 探针 + 1 个 runtime 探针 + 3 个复现脚本
- 运行归档实例：`output/all-m4/20261104T033542Z-random/summary.json`（2000 条 / 7 failed / 7 violations /
  169 expected_rejections / 869 `oracle_checks`）；`output/qdrant-full/20261201T065132Z-random/summary.json`
  （2000 条 / 0 failed / 1573 `response_checks` / 336+76 skips）

**本次只从文档转述、未重新实跑核对的**（引用时必须带出处，或重跑后再写）：

- 覆盖率数字（`output/coverage/comparison.md` 由 `scripts/coverage_diff.py` 生成，本次未重跑 profile）；
- "892 个测试 OK"、流守卫 90/90+90/90（来自文档与归档日志，未在本机执行）；
- 上游对 M1–M4 的处理状态（复现/assign/修复/草稿）——来自 `FRAMEWORK.md` §3.7 与 `issue_*.md`；
- 运行延迟（mean 74.8 ms / 166.3 ms 等）——来自 `summary.json`，随实例负载波动；
- Qdrant 各条"实测事实"（`score_threshold` 严格大于、`is_null`≠`is_empty` 等）——来自 `qdrant-*.md`；
- P1/P2 各项目标值（≥60% 最小化、≥30% 新块带判据等）是**建议阈值**，不是实测。

