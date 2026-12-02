# Qdrant Campaign A：filter 语义真值表（第一版）

日期：2026-11-30  
Qdrant：**1.20.2**

## 1. 目标

不再只测“框架生成过的 filter”，而是用固定数据集和 hand-built expected set 测 Qdrant 的
filter 语义组合。

脚本：[probe_qdrant_filter_truth.py](scripts/probe_qdrant_filter_truth.py)

数据集（6 个 point）：

```text
color: keyword（red/blue/null/missing）
tags: keyword[]（[a,b]/[a]/[b]/[]/null）
nums: integer[]
items: object[] {kind, n}
title: text
ts: datetime
location: geo
```

索引：

```text
color keyword
tags keyword
nums integer
items[].kind keyword
items[].n integer
title text + scoring + phrase_matching
ts datetime
location geo
```

## 2. 覆盖的语义

| case | expected | 实际 |
| --- | --- | --- |
| color=red | {1,5} | ✅ |
| color is_null | {3} | ✅ |
| color is_empty | {3,4} | ✅ |
| tags any [a] | {1,2,6} | ✅ |
| tags any [a,b] | {1,2,5,6} | ✅ |
| tags except [b] | {1,2,6} | ✅ |
| tags values_count=2 | {1,6} | ✅ |
| tags is_empty | {3,4} | ✅ |
| items nested kind=a n>=3 | {2} | ✅ |
| has_id [1,3] | {1,3} | ✅ |
| has_vector embedding | {1..6} | ✅ |
| title match travel | {1,2,4,6} | ✅ |
| title phrase time travel | {1,2,4,6} | ✅ |
| ts 2024 range | {1,2,5} | ✅ |
| geo radius 2km | {1,2} | ✅ |

结果：

```text
33/33 OK
exit=0
```

v2 追加覆盖：

```text
should / min_should / must_not
whitespace tokenizer
prefix tokenizer
ASCII folding
stopwords
geo_bounding_box
datetime gte/gt/lte/时区
object-array is_empty
```

## 3. 发现的重要语义

### is_null ≠ is_empty

- `is_null` 只匹配显式 `null`，不匹配 missing；
- `is_empty` 匹配 null、missing 和空数组。

这是 Qdrant 的预期语义，不是 bug；但 generator/oracle 如果把二者混用，会得到错误 expected。

### phrase 需要 index 的 `phrase_matching`

第一次 probe 的 title index 只有：

```json
{"type": "text", "scoring": true}
```

`match.phrase` 返回 **200 + 空结果**，没有报错。加上：

```json
{"type": "text", "scoring": true, "phrase_matching": true}
```

后 phrase 正常返回。

这是一个容易静默失败的配置点，值得写进 Qdrant FTS oracle 的前置条件。

### match.text / match.phrase 的范围

- `match.text` 是 token 级匹配，包含 `travel` 的文档都会被匹配；
- `match.phrase` 需要连续 token，`history of time travel` 也包含 phrase `time travel`；
- phrase 不要求 phrase 在文档开头。

### match.except

`tags except [b]` 返回：

```text
{1,2,6}
```

即“存在至少一个 value 不在 except 集合”；只有 `["b"]`、`[]`、missing 不匹配。

### geo radius

`radius=2000` 米，坐标 `lon=0.02` / `0.03` 已超过 2km，因此只返回 `{1,2}`。
单位是米，不是度。

### geo_bounding_box 边界

bbox：

```text
top_left = (0.05, -0.01)
bottom_right = (-0.05, 0.01)
```

只返回 `{1}`；`lon=0.01` 的 point2 在边界上被排除。把 bottom_right 扩到 `0.011` 后返回
`{1,2}`。bounding box 边界是排他的，写 oracle 时不能按闭区间假设。

### should / min_should

- `should` 是 OR；
- `min_should` 用 `{conditions: [...], min_count: N}`，要求至少 N 个条件成立；
- `must_not red` 把 missing 的 point4 也算作“不是 red”。

### tokenizer

已验证：

```text
whitespace: "Alpha-Beta gamma" 的 token 是 alpha-beta / gamma
prefix: "pre" 命中 prelude/prefixable/prefixing/prefixed/prefix
ascii_folding: café / CAFÉ / cafe 都能被 cafe 命中
stopwords: "the" 被移除，quick 仍命中
```

`stemmer` 的 REST schema 在当前 build 上没通过，未纳入断言。

### datetime

- `gte` 包含等于边界；
- `gt` 排除等于；
- `lte` 包含 2024-12-31；
- `+08:00` 时区与 UTC 等价。

### object-array is_empty

`is_empty items` 和 `is_empty items[].kind` 都只返回空数组的 point4。

### nested

`items` 的两个属性必须放在 `nested` 内部，内部 key 用相对路径 `kind` / `n`；直接放在平铺
`must` 会独立匹配不同 element。

## 4. 结论

这一轮没有发现新的 Qdrant bug，但建立了：

- null / missing / empty 的真值表；
- array any/except/count 的真值表；
- nested same-element 的 ground truth；
- text/phrase/datetime/geo 的 ground truth；
- phrase index 静默失败的配置陷阱。

下一批应扩到：

1. `match.text` / `match.phrase` 的 tokenizer 组合；
2. `should` / `min_should`；
3. `geo_bounding_box` / datetime 边界；
4. `is_empty` 对 object array / nested 的行为；
5. hand-built Query API recommend/discover 参考集。
