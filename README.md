# VDBSmith

A small, standalone Python framework for generating structured vector-database query workloads. It separates query intent, database-specific serialization, workload execution, and coverage feedback.

> **Capabilities, measured facts and the extension roadmap live in one file:
> [`output/FRAMEWORK.md`](output/FRAMEWORK.md).** That document is the single source of truth for
> what the framework can do and what is planned; this README covers how to use it and why it is
> built this way. Update `FRAMEWORK.md` whenever a family, axis or measured fact changes.

## Design

```text
StateProfile -> QueryGenerator -> QuerySpec -> Adapter -> Request
     ^               |            |         |
     |               v            v         v
  backends/       Vocabulary   oracles.py  Executor
 (prepare/profile) (backend)    SeedCorpus       |
                                                 v
                                              runlog
```

- `models.py`: database-independent query and filter representation (comparison, `in`, `like`,
  `is null`, boolean trees) plus the request-level axes (`offset`, extra query vectors).
- `state.py`: known collection/schema state used to generate valid inputs, including the profiled
  column contents when a run reads them.
- `expressions.py`: evaluating a filter against a returned row, and its structural signature.
- `axes.py`: the value domains a query is drawn from (top-k, vector field, vector, filter, text).
- `randomgen.py`: the `random` phase's own drawing code, independent of the axes.
- `generator.py`: deterministic valid, boundary, and invalid query generation; orchestration only.
- `adapters/`: **the wire extension point** -- an `Adapter` subclass plus a `Vocabulary`, and a
  registry that resolves a backend by name or by import path.
- `backends/`: **the data-plane extension point** -- a `BackendRuntime` that owns the config
  parser, preparer, profiler, authentication and optional scene. A backend can ship an adapter
  without a runtime (flags-only runs) or both (`--config`, `--prepare`, `--profile`).
- `dataset.py`: backend-neutral dataset config and deterministic row generation, shared by every
  preparer so two backends are fed by exactly the same rows.
- `executor.py`: executes requests and captures status, latency, errors, and the response body.
- `feedback.py`: coverage signals, corpus scheduling and per-axis decay.
- `oracles.py`: the self-consistency checks that turn a confident answer into a verdict.
- `engine.py`: connects generation, execution, checking, feedback, and seed retention.

Value domains live in `axes.py`, one axis per domain, and the *backend's* domains -- its accepted
top-k, its offset bound, its search parameter names, which of its metrics sort by similarity, which
filter nodes it can express, and the row keys its responses use -- live in its `Vocabulary`. Nothing
outside `adapters/` and `backends/` names a backend: the generator, the random phase, the oracle,
the CLI and the scheduler read the vocabulary and the runtime they are handed. That is what makes a
backend replaceable, and a new one addable without touching six modules.

The order in which the generator draws its axes is a compatibility contract: `query_id` values
derive from query content, so changing the draw order changes every id and breaks coverage
attribution and crash reproduction. That order is therefore declared explicitly and guarded by
`scripts/verify_stream_stability.py`, which compares the live generator against a frozen copy of
the pre-refactor implementation.

The framework ships two backends: **Milvus** (REST v2 search API, expression language, hybrid,
grouping, faceted search, FTS, analyzer and lifecycle) and **Qdrant** (Query API: vector and
filtered search, scalar query, batch nq, RRF hybrid, direct facet, BM25 full-text search,
JSON/array payload predicates and a limited
management subset: create/drop, insert/upsert/delete, has/list/describe/count). Qdrant does not claim the families its
adapter cannot express -- SQL `LIKE`, two-sided score ranges, grouping payload aggregation, text
analysis, load/flush/compaction and partitions stay out of its vocabulary, so the dependent checks
stay silent.

Adapters and runtimes are separate on purpose. `adapters/qdrant.py` is pure serialization and
response parsing; `qdrant_setup.py`/`backends/qdrant.py` own the REST data plane. Adding a backend
therefore does not force a server into the generator's unit tests, and adding a data plane does not
change how a query is rendered. The generator selects only the query kinds a backend and schema can
serve; filtered requests need `--scalar-fields`.

### Adding a backend

`examples/acme_backend.py` is a complete worked example (not part of the package): run it with
`--vdb acme_backend:AcmeAdapter` and the generator draws that backend's limits, offsets, parameter
names and filter vocabulary instead of Milvus's.

1. Write `my_package/backend.py` with one `Adapter` subclass, declaring what its query surface looks
   like and how a query becomes a request:

   ```python
   from vdbsmith.adapters import Adapter, Vocabulary, register_adapter
   from vdbsmith.adapters.milvus import render_milvus   # or write your own renderer
   from vdbsmith.models import QuerySpec, Request

   MY_VOCABULARY = Vocabulary(
       name="acme",
       supported_kinds=(QueryKind.VECTOR,),
       supports_filter=True,
       supports_batch=False,
       topk_max=1000,                 # None when unbounded
       search_param_pool={"ef": (16, 64)},
       similarity_metrics=frozenset({"COSINE"}),
       score_field="score",
       id_field="key",
   )

   @register_adapter("acme")           # optional when loaded by import path
   class AcmeAdapter(Adapter):
       vocabulary = MY_VOCABULARY

       def serialize(self, query: QuerySpec) -> Request:
           ...

       def rows(self, result):          # enables the oracle checks that need rows
           ...
   ```

2. Run it without editing this package: `--vdb my_package.backend:AcmeAdapter` (any registered
   name also works, and `--vdb` with no value defaults to `milvus`).

Everything else follows from the vocabulary: which limits and offsets the random phase may draw,
which parameter names it attaches, which filter nodes it may use, whether it draws batch requests,
whether the oracle can check ordering (it needs `similarity_metrics`) and range bounds (it needs
`range_search`), and which row keys it reads. A field left at its default makes the dependent
behaviour *stop* rather than guess -- an unknown ceiling means no ceiling bucket, an unmeasured
metric direction means no ordering verdict.

Rendering is the backend's business, like the wire format: `render_milvus` is Milvus's expression
renderer, and a backend with its own expression language writes its own (see
`tests/test_adapters.py` for what those renderers are expected to satisfy).

#### Adding a data plane

An adapter alone is enough for a flags-only run (`--target`, `--collection`, ...). To support
`--config`, `--prepare` and `--profile`, register a `BackendRuntime` as well:

```python
# my_package/runtime.py
from vdbsmith.backends import BackendRuntime, register_backend
from my_package.backend import MyAdapter, MySetupConfig

register_backend(BackendRuntime(
    name="myvdb",
    adapter=MyAdapter,
    config_type=MySetupConfig,       # exposes from_dict, uri, token, timeout, dataset fields
    preparer=MyPreparer,             # .prepare() -> summary dict
    profiler=MyProfiler,             # .profile() -> (row_count, columns), .text_profiles()
    default_config="myvdb_config.example.json",
    auth_style="bearer",              # or "api-key"
))
```

Import it before the CLI resolves the backend (the shipped `vdbsmith.backends` package imports
`milvus` and `qdrant`; an out-of-tree package imports its own module), or expose the runtime as a
module-level `BACKEND`/`RUNTIME` object: `resolve_backend("my_package.backend:MyAdapter")` imports
that module and uses the runtime attached to the adapter class or module. A runtime with
`preparer=None` still gets a clear "unsupported" error instead of a traceback. Qdrant is the worked
example: `backends/qdrant.py`, `qdrant_setup.py`, `adapters/qdrant.py`.

## Quick start

Python 3.10+. The package itself has no third-party dependencies; the test suite uses
Hypothesis (`pip install -e ".[dev]"`). Install the standalone package once:

```powershell
cd querygen-framework
python -m pip install -e .
python -m vdbsmith --collection demo --dimension 8 --count 12 --seed 7 --scalar-fields '{"year":"int","category":"string"}'
```

This prints generated requests without sending them. Add `--send --target http://127.0.0.1:19530`
to execute them against Milvus. The target database must already contain the configured collection
and vector field. `--vdb` defaults to `milvus` and also accepts an import path for an out-of-tree
backend.

### Qdrant

Qdrant uses the Query API and its own config file. A local instance listens on `6333`:

```powershell
# dry run: no server needed; the archive is written even when nothing is sent
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json `
    --phase random --count 200 --seed 7 --hybrid-rate 0.25 `
    --output-dir output/qdrant-run --no-errors-only

# create + seed the collection, then profile it and fuzz it
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --profile `
    --phase random --count 1000 --seed 7 --hybrid-rate 0.25 --send `
    --output-dir output/qdrant-run
```

`qdrant_config.example.json` declares two named dense vectors so the hybrid family has two sources.
Qdrant has no load/release/flush step: `?wait=true` makes each upsert searchable before the call
returns, and payload indexes are created before the data so filtered search uses them.
`--scene` is supported through a Qdrant-specific scene runner: it creates a seed-named collection,
uses `QdrantDataPreparer` to create payload indexes and upsert the rows, profiles it, fuzzes it and
deletes it. Supported variants are `dense`, `high_card`, `skewed`, `ties`, `empty`, `one`; the
Milvus default `dense_text` maps to `dense` because Qdrant does not yet query text fields:

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --scene `
    --schema-variant dense --scene-rows 100 --count 50 --seed 7 --send `
    --output-dir output/qdrant-scene
```

For a deterministic pagination run, set `params.exact=true` (via `search_params` in a run config
or `--search-params`). Exact mode makes the prefix and offset-window oracles checkable; the
approximate default leaves those checks silent:

```powershell
python -m vdbsmith --run-config run_config.qdrant_exact.json
```

Qdrant-specific negative probes are enabled (`--negative-rate`): limit `0`/`-1`, negative offset,
wrong dimension, RRF `k=0` and a missing collection are checked against their measured HTTP
statuses (422/400/400/422/404), not against Milvus codes.

Direct facet counts use `--facet-rate` and the dedicated `/collections/{c}/facet` endpoint. The
generator draws indexed `int`/`string`/`bool` fields, can filter on the facet field (`--facet-filter-rate`)
or on another profiled scalar field, and can request exact or approximate counts
(`--facet-exact-rate`). Exact, complete profiles compare each `{value,count}` with the profiled
column cardinalities; cross-field filters are checked against an independent `points/count`; every
facet request is repeated at the oracle rate for a stability check.

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --profile `
    --phase random --count 300 --seed 7 --facet-rate 0.5 --facet-filter-rate 0.5 `
    --hybrid-rate 0.25 --send --output-dir output/qdrant-facet
```

Array and nullable facet keys are now generated and profiled: array bucket counts are element
multisets (`sum(count)` may exceed the point count), nulls are excluded from buckets and tracked
separately, and the exact-count oracle only requires scalar null-inclusive completeness where that
relation holds. `qdrant_config.array.json` is the small array/null facet fixture. Nested JSON paths
(`meta.color`, `meta.nested.x`) and UUID-valued keys are also generated; `qdrant_config.nested.json`
is their fixture. Filtered exact facets additionally compare every returned bucket with an
independent `points/count`; array buckets skip that check because element multiplicity and point
count are different quantities. `qdrant_config.large.json` is the 5000-row / 8-segment fixture for
`exact=false` and tie-order observation; 1.20.2 returned exact-looking counts even with
`exact=false`, but the oracle deliberately does not treat that as a cross-version guarantee.
Facet is also a schedulable dimension: `facet_field` / `facet_exact` / filtered shapes enter the
novelty corpus, and the facet weight decays once new shapes stop appearing, so a large
`--facet-rate` does not monopolise the run forever. Object arrays use the Qdrant
`items[].kind` nested path; `qdrant_config.object_array.json` is the fixture.

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.array.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.array.json --profile `
    --phase random --count 100 --seed 7 --facet-rate 1.0 --facet-filter-rate 0 `
    --hybrid-rate 0 --send --output-dir output/qdrant-facet-array

python -m vdbsmith --vdb qdrant --config qdrant_config.nested.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.nested.json --profile `
    --phase random --count 100 --seed 7 --facet-rate 1.0 --facet-filter-rate 0 `
    --hybrid-rate 0 --send --output-dir output/qdrant-facet-nested

python -m vdbsmith --vdb qdrant --config qdrant_config.object_array.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.object_array.json --profile `
    --phase random --count 60 --seed 7 --facet-rate 1.0 --facet-filter-rate 0 `
    --hybrid-rate 0 --send --output-dir output/qdrant-facet-object-array --no-scheduling
```

Probe and smoke entry points go through the runtime contract:

```powershell
python scripts\probe_runtime.py --config qdrant_config.example.json
python scripts\probe_qdrant_surface.py --config qdrant_config.example.json
python scripts\probe_qdrant_facet.py --config qdrant_config.example.json
python scripts\probe_qdrant_filter_truth.py
python scripts\smoke_qdrant.py
```

BM25 fixture:

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.fts.json --prepare
python -m vdbsmith --run-config run_config.qdrant_fts.json
```

BM25 text + dense RRF hybrid:

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.fts.json --profile `
    --phase random --count 100 --seed 7 --hybrid-rate 1.0 `
    --fts-rate 0 --facet-rate 0 --scalar-query-rate 0 --negative-rate 0 `
    --send --output-dir output/qdrant-hybrid-text
```

JSON/array predicate fixture:

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.filters.json --prepare
python -m vdbsmith --vdb qdrant --config qdrant_config.filters.json --profile `
    --phase random --count 200 --seed 7 --json-array-rate 0.5 `
    --hybrid-rate 0 --facet-rate 0 --scalar-query-rate 0 --negative-rate 0 `
    --send --output-dir output/qdrant-json-filters
```

Object-array predicates use Qdrant `nested` filters; the object-array fixture doubles as a filter
fixture:

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.object_array.json --profile `
    --phase random --count 100 --seed 11 --json-array-rate 1.0 `
    --hybrid-rate 0 --facet-rate 0 --scalar-query-rate 0 --negative-rate 0 `
    --send --output-dir output/qdrant-object-array-filters
```

### One-run Qdrant full matrix

`run_config.qdrant_full.json` folds the generated workload and the native Qdrant feature probes
(filter truth + Query API variants + scoring boundaries) into one invocation. The config already has
`feature_probes: true`; `summary.json` contains both `kind_counts`/`coverage_counts` and a
`feature_probes` report, and the archive gets a `feature_probes.json` artifact. The full config also
sets `stateful_ops: 20`, `stateful_queries: 1`, `stateful_workers: 2` and a same-id conflict
every 5 steps, so the same invocation alternates concurrent writes with normal generated queries
on a separate state collection and writes `stateful.json`.

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"

python -m vdbsmith --run-config run_config.qdrant_full.json
```

Use `--count 100` for a smoke-sized version. The full config sets `errors_only: true` and
`quiet: true`, so a clean run writes only `summary.json` / `feature_probes.json` and does not print
the full outcome list; `--no-errors-only` and `--no-quiet` override those for debugging.

The full config covers dense, filtered, scalar, hybrid, facet (scalar/array/null/nested/UUID/object
array), JSON/array filters, BM25, lifecycle and the fixed filter truth table + Query API + scoring
probes. Grouping stays opt-in because of the known upstream panic.

### Run configuration

A workload can be declared in one JSON file instead of a dozen flags. `run_config.example.json`
is the mixed Milvus workload used for the tests:

```json
{
  "config": "milvus_config_m1.json",
  "phase": "random",
  "count": 200,
  "seed": 2026,
  "profile": true,
  "send": true,
  "oracle_rate": 0.5,
  "scalar_query_rate": 0.3,
  "query_agg_rate": 0.5,
  "expr_param_rate": 0.5,
  "negative_rate": 0.0,
  "selectivity_rate": 0.0,
  "output_dir": "output/run"
}
```

```powershell
python -m vdbsmith --run-config run_config.example.json
```

`run_config.search_chaos_combo_m4.json` is the canonical full-mode profile: every family rate is
non-zero, both chaos axes are on, `oracle_rate` is `1.0`, and scheduling is off so the nominal
rates are kept.

```powershell
python -m vdbsmith --run-config run_config.search_chaos_combo_m4.json
```

`run_config.qdrant.json` is the Qdrant counterpart (Query API, hybrid on, scalar query on). It
sets `vdb` and `config` in the file, so no extra flags are needed:

```powershell
python -m vdbsmith --run-config run_config.qdrant.json
```

For depth after the breadth run, use the family-focused configs:
`run_config.analyzer_m4.json`, `run_config.search_agg_m4.json`,
`run_config.query_agg_m4.json`, `run_config.fts_m4.json`, and
`run_config.textmatch.json`. Each sets one family rate to `1.0` and the other families to `0.0`,
while keeping negative/selectivity edge probes.
`summary.json` now includes `coverage_counts` (`filtered`, `grouped`, `query_grouping`,
`query_aggregation`, `expr_params`, `offset`, `range`, `text_predicate`, `filter_equivalence`,
`literal_chaos`, etc.) and `check_counts` (how often each named oracle companion actually ran),
so the rates can be checked against what actually ran.

### Scene mode: one run, one full lifecycle

`--scene` folds preparation into the run. Instead of pointing the generator at a collection that
was seeded earlier, the run creates one whose name derives from `--seed`, seeds it, has the
preparer build the index and load it, flushes until every row is reachable, profiles what it just
created, fuzzes that collection, and drops it again -- in one process, through the same executor,
oracle and archive the queries use.

A scene run is declared in one file, like every other run:

```powershell
python -m vdbsmith --scene --run-config run_config.scene.json
```

`run_config.scene.json` carries the workload (phase, count, family rates, lifecycle settings) and a
`scene` block for what only a scene has -- schema variant, seeding shape, collection prefix. A flag
still wins for a one-off override, for example `--count 50` for a smoke run. The same thing spelled
out as flags:

```powershell
python -m vdbsmith --scene --schema-variant dense_text --count 2000 --seed 5001 `
  --send --target http://127.0.0.1:19530 --output-dir output/scene
```

Three properties follow from that shape:

- **the starting state is empty**, so a run cannot inherit a leftover collection (the same query
  stream measured differently before and after a manual cleanup, which is why this exists);
- **the management plane is exercised every run** -- create, index, load, flush, drop -- so a
  scene covers paths a query-only run never reaches;
- **the teardown runs even on Ctrl-C**, via `finally`, and `--scene-sweep` drops collections left
  behind by an earlier interrupted run.

The schema comes from a variant table rather than a file: `dense`, `dense_text`, `nullable`,
`json_array`, `high_card`, `skewed`, `ties`, `empty`, `one`, or `random` (drawn from the seed).
A variant only overrides what it changes, so `--config` still supplies the connection and any
schema keys the variant leaves alone. Without `--run-config` a scene applies the full-mode rates
and `--phase random`, because the CLI defaults describe the deterministic phases, which only ever
draw vector searches.

`--scene-rows`, `--scene-batch`, `--scene-flush-batches` and `--scene-prefix` are the flag spelling
of the config's `scene` block; either source works and an explicit flag wins:
`--scene-keep` keeps the collection for debugging. `--prepare` and `--profile` remain for probing
an existing collection, and a scene does not need them.

### Lifecycle stream: the management plane as a second request kind

--lifecycle-rate replaces a share of the random-phase queries with a management operation over a
collection the run owns: create, insert, build an index, load, flush, compact, create a partition,
release, drop. The operations come from a state machine, so the stream is ordered -- a collection is
only loaded after it is indexed, and only dropped once it is unloaded -- and the state is corrected
by the outcome, so a refused operation rolls its object back instead of leaving the next operation
pointing at something that does not exist.

`powershell
python -m vdbsmith --run-config run_config.vdbsmith_full.json --lifecycle-rate 0.1 
  --send --target http://127.0.0.1:19530
`

Each operation is checked against what it promised (insertCount equals the rows carried, has
answers a boolean, compact returns a job id), and every collection the stream created is dropped
at the end of the run -- including when the run is interrupted -- and the drop count, plus
any refusal, is recorded under 	eardown in summary.json. Without the flag the run stays query-only and the management path costs nothing. The stream is
also a schedulable dimension: when management operations stop yielding new signals its weight
decays like any query axis, and a throttled call (1807) doubles a bounded pause before the
next one instead of being retried immediately.

Qdrant declares a smaller lifecycle subset: create/drop, insert/upsert/delete, has/list/describe
and collection statistics. It has no load/flush/compaction/partition/alias operations, so those
steps are skipped by the capability-aware drawer:

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json `
  --phase random --count 30 --seed 7 --lifecycle-rate 1.0 --send `
  --output-dir output/qdrant-lifecycle
```

### Expression-equivalence filter check

`--expr-equiv-rate` attaches a semantics-preserving rewrite of a scalar filter (double negation,
`and`/`or` operand swap, De Morgan, `in`/`not in` expansion, `not(eq)`/`not(in)`/
`not(is null)` complement, and same-kind flattening). Both trees are sent to the scalar-query
endpoint and must return the same id set; empty result sets are compared too.

```powershell
python -m vdbsmith --run-config run_config.expr_equiv_m4.json
```

### Literal / value chaos

`--literal-chaos-rate` draws filter literals from an adversarial corpus: quotes, backslashes,
Unicode/emoji, control characters, wildcard markers, long-but-valid strings, and integer
boundaries. `scripts/literal_rejection_probe.py` checks the matching rejection matrix
(type mismatch, INT64 overflow, unterminated quotes, empty `in`, NUL escape, etc.).

```powershell
python -m vdbsmith --run-config run_config.literal_m4.json
python scripts\literal_rejection_probe.py --config milvus_config_m4.json
```

### Search-side chaos

`--search-chaos-rate` varies the search data itself: zero/constant/unit/extreme/sparse vectors,
larger `nq` batches with duplicate vectors, and unusual but valid combinations of index
parameters plus a legal range pair. `QuerySpec.search_chaos` and
`summary.coverage_counts.search_chaos` make it auditable.

```powershell
python -m vdbsmith --run-config run_config.search_chaos_m4.json
```

For a combined run, `run_config.search_chaos_combo_m4.json` enables every family plus
`search_chaos`, `literal_chaos` and `expr_equiv`; `summary.search_chaos_kind_counts` confirms that
chaos reached hybrid/search_agg/FTS/analyzer as well as vector.

`scripts/search_param_matrix.py` complements this with the boundary cases: too-small `ef`,
invalid `refine_k`, lone `range_filter`, reversed pairs, type coercion, unknown parameters, and
parameters irrelevant to AUTOINDEX/HNSW. It reports the current behavior matrix plus any
accepted-but-suspicious form (e.g. `ef: "64"`).

### Lifecycle and nq differentials

> **These scripts are retired.** They live in `scripts/archive/` as reference material.
> The operations they drove are now part of the run itself: `--scene` creates and seeds a
> collection, `--lifecycle-rate` mixes management operations into the fuzz stream, and each
> operation is judged by a post-condition instead of a before/after difference.

`scripts\archive\lifecycle_diff.py` captures vector/filtered/range/grouped/scalar-query/JSON-Array probes,
then re-runs them after `flush + release + load` and after `compact`; id sets and distances must
match. `scripts\archive\nq_block_diff.py` compares one `nq>1` request with the same vectors sent one at a
time, block by block; only order changes are recorded separately.

```powershell
python scripts\archive\lifecycle_diff.py --config milvus_config_m4.json --count 20
python scripts\archive\nq_block_diff.py --config milvus_config_m4.json --nq 4 --rounds 5 --limit 20
python scripts\archive\lifecycle_diff.py --config milvus_config_matrix_json_array_nulls.json --count 50
```

`scripts\archive\index_metric_diff.py` prepares the same rows twice under FLAT and AUTOINDEX, reports
top-k recall, and requires the two-sided range id sets to match exactly:

```powershell
python scripts\archive\index_metric_diff.py --base-config milvus_config_m4.json --prepare --rounds 10
```

`scripts\archive\metric_diff.py` builds COSINE/IP/L2 FLAT collections from the same unit vectors and checks
the metric identities (`IP == COSINE`, `L2 == 2 - 2*COSINE`) plus equivalent range id sets:

```powershell
python scripts\archive\metric_diff.py --config milvus_config_m4.json --rows 300 --rounds 10
```

`scripts\archive\index_switch_diff.py` switches the same collection from FLAT to AUTOINDEX and back:
FLAT-before vs FLAT-after must match exactly; FLAT vs AUTOINDEX is a recall/range comparison.

```powershell
python scripts\archive\index_switch_diff.py --config milvus_config_m4.json --rows 300
```

### Stateful write-after-read

`milvus_config_state.json` points at the dedicated `vdbfuzz_state` collection. The loop inserts,
deletes, upserts and flushes/reloads, then checks `count(*)`, distinct-id query, every stored field
(including the vector with a tolerance) and a filtered vector search against a client-side ledger.
With `--workers 1` it is sequential; with `--workers N` it sends N disjoint writes in parallel and
checks after the barrier. `--conflict-every N` adds a same-id double-upsert round; the final row
must match exactly one complete version. `--readers N` runs N Strong readers during insert-only
writes and checks that every id acknowledged before a read started is visible (and no phantom id
appears). `get_stats` is reported as an advisory value because a fresh collection can return 0.

```powershell
python scripts\archive\state_fuzz.py --config milvus_config_state.json --reset --operations 100 --seed 7
```

`--reset` drops and re-seeds `vdbfuzz_state`; without it the script continues from the current
collection. `--consistency` accepts `Strong`, `Session`, `Bounded` or `Eventually` (only `Strong`
is checked immediately; the others poll to convergence). Success reports are written under
`output/state-fuzz/` with `ok: true`; a mismatch writes `...-failed.json` with `ok: false`,
`error` and the operation `history`, and exits non-zero.

`--readers N` runs Strong readers during inserts. `--read-mode mixed` extends that to
insert/delete/upsert and checks the read against the legal prefix states. `--compact-every N`
drives compaction between rounds. A separate partition probe checks that a row inserted into a
loaded partition is visible through `partitionNames=[name]` and not through `_default`.

The loop itself is backend-neutral: `StateFuzzer` consumes a `StateBackend` from the runtime
registry. Qdrant uses its own backend, which normalizes Cosine vectors before they enter the ledger
(Qdrant stores cosine vectors normalized) and treats flush/reload as no-ops:

```powershell
python scripts\archive\state_fuzz.py --vdb qdrant `
  --config qdrant_config.state.json --reset --operations 50 --seed 7
```

```powershell
python scripts\archive\state_fuzz.py --config milvus_config_state.json --reset `
  --operations 100 --seed 7 --workers 4 --consistency Strong --conflict-every 5
python scripts\archive\state_fuzz.py --config milvus_config_state.json --reset `
  --operations 100 --seed 8 --readers 3 --read-mode mixed --consistency Strong
python scripts\archive\state_lifecycle.py --config milvus_config_state.json
```

### Schema/data-distribution matrix

The matrix is config-driven. A dataset config can set `distribution` (`uniform`, `ties`, `nulls`,
`all_null`, `skewed`, `high_card`), `nullable_fields`, and `flush_batches`; the preparer then
creates the matching schema/data. `all_null` makes every nullable scalar/JSON/Array NULL;
`skewed` puts 90% of rows in one hot group. The checked-in configs are
`milvus_config_matrix_{empty,one,ties,nulls,all_null,skewed,high_card,multi_segment,json_array}.json`.

```powershell
python scripts\prepare_dataset.py --config milvus_config_matrix_nulls.json --reset
python -m vdbsmith --run-config run_config.matrix_nulls.json
```

To run the same workload on another variant, change `config` in the run config (or pass
`--config` on the command line):

```powershell
python -m vdbsmith --run-config run_config.matrix_nulls.json `
  --config milvus_config_matrix_high_card.json --count 300
```

`run_config.matrix_{high_card,nulls}.json` disable `fts/analyzer/hybrid/text_match` because the
matrix schema has no text fields. `run_config.matrix_group.json` raises `group_rate` and
`query_agg_rate` to exercise grouped aggregation; it also runs on the same matrix configs.

```powershell
python -m vdbsmith --run-config run_config.matrix_group.json `
  --config milvus_config_matrix_nulls.json --count 100
```

`scripts/schema_matrix.py --variant all` is the quick, self-contained probe that builds and drops
all six collections; its report lands in `output/schema-matrix/`. The same script now dispatches
through the backend runtime, so Qdrant uses its own exact count/scroll/query checks:

```powershell
python scripts\schema_matrix.py --vdb qdrant --config qdrant_config.example.json --variant all
```

JSON and Array columns are config-driven too:

```powershell
python scripts\prepare_dataset.py --config milvus_config_matrix_json_array.json --reset
python scripts\json_array_probe.py --config milvus_config_matrix_json_array.json
```

The search-side companion sends the same predicates to `/entities/search` and requires the
search ids to be a subset of the query ids. It runs on both the high-cardinality collection and
`milvus_config_matrix_json_array_nulls.json` (half NULL JSON/arrays):

```powershell
python scripts\json_array_search_probe.py --config milvus_config_matrix_json_array.json
python scripts\json_array_search_probe.py --config milvus_config_matrix_json_array_nulls.json
```

The probe computes expected counts from the stored rows and checks `meta[...]`, `meta is null`,
`array_contains`, `array_length`, and indexed element predicates (`tags[0]`, `nums[0]`).

`--json-array-rate` turns the same predicates into random filters (kept as a `RawFilter` and
rendered verbatim); scalar evaluation of those rows is deliberately skipped and the
query/search subset oracle supplies the answer:

```powershell
python -m vdbsmith --run-config run_config.json_array_m4.json
```

The single-vs-multi-segment differential compares identical logical rows across two prepared
collections:

```powershell
python scripts\cross_variant_probe.py
```

It requires equal `count(*)`/id sets and group counts, and a bounded search overlap; the search
ids must stay inside the logical set.

Run the whole data-matrix workflow (prepare, seven generic workloads, five group workloads,
JSON/Array probe, cross-variant probe, release) with:

```powershell
python scripts\data_matrix_full.py --count 100
```

`--skip-prepare` reuses the currently prepared collections; `--keep` leaves them loaded.

Precedence is: an explicit flag, then the file, then the built-in default. A flag still overrides
the file for a one-off run, including the two booleans, which have a negative form:

```powershell
python -m vdbsmith --run-config run_config.example.json --count 20 --no-send --no-profile
```

The file is deliberately separate from the Milvus data config: `config` names that file (connection,
collection, schema, seeding), while the run file describes one workload against it. When `config`
is omitted, the backend and schema can be given here too (`vdb`, `collection`, `vector_field`,
`dimension`, `metric`, `scalar_fields`, `output_fields`, `search_params`). The full key set is the
dataclass in `src/vdbsmith/runconfig.py`; unknown keys and out-of-range values are rejected by
name, so a typo cannot silently leave a family at zero. The path travels with the archive as
`run_config` in `summary.json`.

## Milvus data preparation

Edit `milvus_config.example.json` to set the Milvus REST endpoint, token, database, collection, vector dimension, row count, batch size, seed, metric, and scalar field types (`int`, `string`, or `bool`). Then run:

```powershell
python -m vdbsmith --prepare --config milvus_config.example.json
```

The preparer creates the collection and an `AUTOINDEX` vector index if the collection does not exist. It inserts deterministic random rows in batches using upsert, then loads the collection. Running it again reuses the collection and upserts the same generated IDs; it does not drop the collection or remove rows outside the configured ID range. An existing collection must have a compatible schema. Use that same config to generate and send Milvus queries:

```powershell
python -m vdbsmith --vdb milvus --config milvus_config.example.json --count 12 --seed 7 --send
```

The preparer uses Milvus REST v2 and the Python standard library, so no Milvus SDK is required.
`connection.uri` must be the endpoint serving `/v2/vectordb/*`, which is not always the gRPC
port: the bundled `docker-compose.yml` publishes Milvus REST under `/v2/vectordb/...` on the
gRPC port `19530` and exposes `/metrics` on `9091`, while other deployments reverse-proxy REST
onto `9091`. Check both with a `POST` to `/v2/vectordb/collections/list` before editing the
config. Authentication is optional: `connection.token` is sent as `Authorization: Bearer ...`
and an instance with authentication disabled accepts any token.

### Reading Milvus results

Milvus answers **every** request with HTTP `200`, including rejected ones, and reports the real
outcome in the JSON body. An unparseable filter, a top-k of `0`, or a vector of the wrong
dimension all arrive as `200` with a non-zero `code`:

```json
{"code":1100,"message":"topk [0] is invalid, it should be in range [1, 16384], ..."}
```

The executor therefore keeps the body and lifts the backend's own status into the outcome, so
Milvus failures stay distinguishable from successes:

| Field | Meaning |
| --- | --- |
| `status` | HTTP status; always `200` for a Milvus response that was at least parsed |
| `body` | Raw response body, the only place a Milvus error is visible |
| `vdb_code` | Backend code from the body (`0` = accepted); `null` when the body carries none |
| `vdb_message` | Backend message from the body, for example the top-k range complaint |
| `succeeded` | True only when the status is `200`, no transport error occurred, and the code is `0` or absent |

`vdb_code` also feeds the corpus's novelty signal (`vdb_code:<n>`), so distinct rejection
reasons such as `1100` (bad query plan) and `1801` (bad field or dimension) each retain a seed.
Without that, every Milvus error would collapse into one `http:200` feature and the corpus
would learn nothing. Backends that use HTTP status codes for failures still work: the body is
optional and `status` is recorded either way.

### When a query fails

Failures are data, not exceptions. A run is never aborted because one query could not be
issued, and every failure lands in the archived outcomes:

| Failure | How it appears | Where it is counted |
| --- | --- | --- |
| The backend rejects the query but answers `200` (Milvus) | `result.vdb_code` is non-zero, `result.body` holds the reason | `vdb_code_counts` |
| The request never reached a backend (refused, timeout, DNS) | `result.status` is `null`, `result.error` holds the reason | `transport_errors`, `http_status_counts["None"]` |
| The backend or a proxy returned an HTTP error | `result.status` carries it (`502`, ...), `vdb_code` stays `null` when the body is not JSON | `http_status_counts` |
| The adapter could not build a request at all | `request` and `result` are `null`; `adapter_error` holds type, message, adapter and kind | `serialization_errors`, `adapter_error_counts` |
| The run was interrupted (Ctrl-C) | The outcomes produced before the interrupt are still archived; the interrupt is then re-raised | partial run directory |

The distinction between the last two matters: `serialization_errors` means *we could not ask*,
`transport_errors` means *we asked and nobody answered*. Neither is silently retried, and
neither is confused with a backend that answered with an error code.

A note on the phases: the `boundary` phase draws its limit from `(1, row_count, 10000)`, and
mutation can add the invalid values `(0, -1)`; the `invalid` phase draws from `(0, -1, 16385)`,
which is where the rejected top-k now lives. So a boundary or invalid run can contain
deliberately rejected queries as well as `limit = 10000` searches. Read `vdb_code` rather than
the phase name when classifying outcomes.

### Archiving runs

By default a run prints its outcomes to stdout and keeps nothing. Add `--output-dir` to write
each run to disk, and every invocation gets its own directory -- nothing is ever overwritten:

```powershell
python -m vdbsmith --vdb milvus --config milvus_config.json --count 30 --seed 7 --phase boundary --output-dir output\fuzz --send
```

**Only failures are archived by default.** A run keeps the queries that failed and the summary
of everything it did, so a clean run costs one small file and a long run stays reviewable:

```text
output/fuzz/
  20261009T075231Z-valid/          # nothing failed
    summary.json                   # 20 queries, 0 failed, vdb_code 0x20
  20261009T075232Z-boundary/       # 2 of 20 failed
    failures.json                  # just those two, with query, request and response
    summary.json                   # 20 queries, 2 failed, vdb_code 0x18, 1100x2
  20261009T075232Z-invalid/        # everything failed
    failures.json
    summary.json
  index.md                         # one row per run, linked to its failure file or summary
```

What counts as a failure: a non-zero backend code, a non-2xx/3xx HTTP status, a transport error,
an adapter that could not build a request, **an oracle violation** -- a response the backend
reported as successful that breaks an invariant the query itself implies (see
[what the oracle checks](#what-the-oracle-checks)) -- or an **unexpected acceptance** (an invalid
negative probe that returned `code 0`). A query the backend accepted is not a failure even when it
returns no rows. Refusals counted apart instead of as failures are: a scalar query with `limit = 0`
whose predicate is absent or constant (unbounded scan, `1100 empty expression should be used with
limit`), the empty-result-set `avg` division, and a negative probe that returned one of its
measured refusal codes. The engine tags them, `summary.json` reports
`expected_rejections` / `bug_class_counts` / `unexpected_acceptances`, and they never reach
`failures.json`. Two already-tracked and upstream-fixed issues are also counted apart:
`known_issue_counts` records hybrid empty-result `1805` and REST query `limit=-1` acceptance;
they are excluded from `failed` by default. Pass `--report-known-issues` to count them as
failures again when validating a newer build. The summary always describes the **whole** run --
`count`, `failed`, `vdb_code_counts`, `oracle_checks`, `oracle_violations`, `violation_counts`,
`expected_rejections`, latencies -- so filtering the archive never hides how much was tested.
Pass `--no-errors-only` to archive every outcome in `outcomes.json` instead.

The directory is named `<UTC timestamp>Z-<phase>`; two runs in the same second (or a re-run
after copying a directory) get a `-1`, `-2`, ... suffix, so a run's files are never mixed with
another's. `summary.json` is the quickest way to read a run's result, because `vdb_code_counts`
is what distinguishes accepted queries from rejected ones on a backend that answers HTTP 200
either way. stdout still carries the full JSON, so `--output-dir` composes with redirection;
the progress line ("20 queries run, 2 failed, 2 archived ...") goes to stderr to keep stdout
parseable.

Generation phases:

- `valid`: queries intended to reach normal search execution paths.
- `boundary`: valid query shapes with edge values and combinations.
- `invalid`: malformed or unsupported values to exercise validation/error paths.
- `random`: fully random queries with per-query random parameters (see below).

### The random phase

`--phase random` builds each query from scratch instead of drawing from the axes: a random limit
inside the range the backend accepts, a filter tree over the declared scalar fields, a random
vector scale, and per-query search parameters, plus the request-level axes the deterministic phases
never touch (a page `offset`, and more than one query vector per request). Omitting `--count`
randomises the run size too, from 1 to 50 queries.

**A fifth of the queries are not searches.** `--scalar-query-rate` (default `0.2`) makes that share of
the phase **scalar-only queries**: no vector, no index, just a predicate over the collection, sent to
Milvus's `POST /v2/vectordb/entities/query`. It is a different family with different rules, which is
why it is a query *kind* rather than a flag on a search:

| | search (`entities/search`) | scalar query (`entities/query`) |
| --- | --- | --- |
| carries | `data` (vectors), `annsField`, `searchParams.metric_type` | none of them |
| `limit = 0` | rejected with `1100` | removes the page limit, returning every *matching* row -- and it needs a predicate, so the random phase only draws it for a filtered query |
| window rule | `topk ∈ [1, 16384]` | `offset + limit ∈ [1, 16384]` |
| result rows | `id`, `distance`, output fields | `id`, output fields (no score) |
| what it exercises | the vector index, pre-filtering, batch reduce | predicate evaluation and paging without any index |

Everything else follows from the vocabulary: a backend that declares no `scalar_query` spec never
receives one, a schema with no scalar field cannot produce one (a query without a predicate is a full
scan), and `--scalar-query-rate 0` turns the family off. The deterministic `valid` / `boundary` /
`invalid` phases never draw it, because those value domains are the axes' and they only describe
search parameters.

```powershell
python -m vdbsmith --vdb milvus --config milvus_config.json --phase random --output-dir output\fuzz --send
python -m vdbsmith --vdb milvus --config milvus_config.json --phase random --count 200 --seed 7 --profile --output-dir output\fuzz --send
```

The values stay inside the observed schema (real vector fields, real dimensions, real filter
field names), so a random query is still one the collection can answer; only the *values* are
extreme. Randomness is reproducible: the same `--seed` reproduces the same workload, and the
phase shares the generator's RNG but never touches `QueryAxes`, so it cannot shift the draw
order the deterministic phases and their pinned `query_id`s depend on.

The phase aims its extremes at values the backend *accepts*, because a rejected query executes
no search at all: it tests the validator, not the search path, and it is not free. Four rules
follow from that, all measured on Milvus 3.0.1 rather than assumed:

* `limit` is always drawn inside `[1, 16384]`, weighted towards small values, the collection's
  real size (`--profile` reads it; `--row-count` sets it by hand) and the top of the accepted
  range (`16375`–`16384`). The deliberate `0` / `-1` / `16385` limits belong to `--phase invalid`,
  which draws them deterministically.
* `offset` respects the backend's combined bound (`offset + limit <= 16384`, measured), so a
  pagination query is searched rather than rejected.
* `range_filter` always ships with a `radius`, and a lone `radius` is paired with a derived
  `range_filter`, so the pair is in the order the metric requires (`range_filter > radius` for
  IP/COSINE, `< radius` for L2 and the other distance metrics). One-sided `radius` is no longer
  generated because it is the already-tracked filtered-range bug. A pair in the rejected order
  executes no search, so it is not drawn by default: `--reversed-range-rate` (default `0.0`)
  brings that ordering back when a run is aimed specifically at the validator.
* filter literals are escaped by the adapter, so an awkward value (`quote"inside`,
  `back\slash`, a raw newline or tab) reaches the parser as a legal literal instead of ending
  the expression early. The awkward values stay in the pool on purpose: they are what exercises
  the escape path.

**Values come from the data when the data is known.** `--profile` reads the collection's row count
and one bounded sample of every scalar column (the scalar query endpoint: ~3 ms for 1000 rows,
against ~33 ms for the same rows through a search). The row count is not taken from
`collections/get_stats` alone: that number keeps counting rows that were overwritten or deleted
until compaction rewrites the segments -- a 1200-row collection upserted once reports 2400 there
(measured on Milvus 3.0.3) while every query can still reach only 1200 -- so it is cross-checked
against a `count(*)`, and the live count wins. Both values travel with the archive
(`row_count_reported` beside `row_count`, with `row_count_source` naming the probe used), and a
run prints a warning when they disagree. Three quarters of the drawn filter literals are then
values the column actually holds, or values one step away from them -- one less, one more, a
prefix, a `%value%` pattern -- so a filter matches rows on purpose instead of by accident. The
static pools stay in the mix for the awkward cases the data does not hold.

**Filter shapes, not just filter values.** A filter is a tree, so the phase also draws `&&`, `||`,
`not`, `in` / `not in`, `like` (with `%`/`_`) and `is null`, up to four comparisons deep. Every
node is checked against what the backend can express before it is drawn: a backend whose
vocabulary excludes `LIKE` never receives one.

Some of what it attaches per query, confirmed against Milvus 3.0.1 (the version this checkout's
local instance reports on `/metrics`):

| Attached | Backend reaction |
| --- | --- |
| `limit` inside `[1, 16384]` | accepted; the top of the range returns the whole collection |
| `limit` of `0`, `-1`, or `16385` (`--phase invalid` only) | `1100` `topk [...] is invalid, it should be in range [1, 16384]` |
| a scalar query (`--scalar-query-rate`) with `limit = 0` **and** a predicate | accepted, and returns every *matching* row (measured: 1000, 81, 3, 0 rows for four predicates) |
| the same with an empty predicate, or with an `offset` | empty predicate is `1100`; the offset is ignored (both measured) |
| `offset` in `[1, 16384]` with `offset+limit <= 16384` | accepted; the page is a window of the unpaginated order |
| `offset` out of bounds or past the combined bound | `1100`, in ~2-17 ms |
| more than one query vector (`nq > 1`) | accepted; the response is one contiguous block per vector, in request order |
| `range_filter` without `radius` | prevented by construction; the backend answers `1100` if it is configured by hand |
| `radius`/`range_filter` in the wrong order for the metric | prevented by construction unless `--reversed-range-rate` asks for it; in that case the request fails instead of searching |
| unknown parameter names (`nonsense_param`) | ignored, search proceeds |
| random strings: empty, `%`, `_`, `*`, quotes, backslashes, newlines, tabs, CR, CJK | escaped by the serializer and accepted; see below |

String literals are escaped by the adapter rather than pasted between two quotes, because the
expression language has its own escape table: a literal ends at the first unescaped `"`, a
backslash starts an escape sequence, and a raw carriage return does not lex at all. Verified
against Milvus 3.0.1, the accepted forms are the short escapes (`\"`, `\\`, `\b`, `\f`, `\n`,
`\r`, `\t`) plus `\uXXXX` -- `\/`, `\0`, `\z` and a trailing lone backslash are all rejected, so
those are never emitted. The escapes are semantic, not cosmetic: `"bet\u0061"` and `"bet\x61"`
both match the row `beta`, while `"bet\a"` does not, because `\a` is a BEL rather than the
letter `a`. `scripts/probe_milvus_escapes.py` reproduces all of it, including 34/34 adapter-rendered
literals being accepted by a live instance.

`--phase invalid` remains the way to exercise validation paths.

### The grouping, hybrid, query-aggregation, faceted, analyzer and full-text families

Beyond scalar queries, the random phase can draw six more families, each measured against
Milvus 3.0.3 first (the single capabilities/facts/roadmap document is
[`output/FRAMEWORK.md`](output/FRAMEWORK.md); the probes are
`scripts/probe_milvus_grouping*.py`, `scripts/probe_milvus_hybrid*.py`,
`scripts/probe_milvus_query_agg.py`, `scripts/probe_milvus_search_agg.py`,
`scripts/probe_milvus_analyzer*.py`, `scripts/probe_milvus_fts.py`):

* **Grouping search** (`--group-rate`, default `0`): the same search endpoint with
  `groupingField`/`groupSize`/`strictGroupSize`/`orderByFields`. `limit` counts *groups*,
  `offset` skips groups, and strict mode's page shape is exactly predictable, so the generator
  favours strict mode and the oracle can assert per-group sizes and orders. A drawn range pair
  is dropped for a grouped query, because the backend rejects the combination (1100).
* **Hybrid search** (`--hybrid-rate`, default `0`): `POST /v2/vectordb/entities/hybrid_search`
  with 2-3 sub-requests (dense fields, plus raw text on a BM25 function field) and a reranker
  (`rrf` with `k ∈ [1, 16383]`, or `weighted` with per-sub weights in `[0, 1]`). The response
  distance *is* the rerank score, which lets the oracle recompute the exact ranking client-side.
* **Query aggregation** (`--query-agg-rate`, default `0`): the scalar-query endpoint's *own*
  grouping, sent as `groupByFields` plus aggregation expressions in `outputFields`
  (`count(*)`, `sum`/`avg`/`min`/`max` over a numeric field) and `orderByFields`. Three shapes are
  drawn: grouped aggregates, aggregate-only queries (one row over the whole predicate), and plain
  rows ordered by one scalar field. The measured rules are enforced before serialization -- `limit`
  counts *groups*, grouping projects only the keys plus the aggregations, `orderByFields` needs an
  explicit positive limit, and a `count(*)` combined with another aggregate cannot be paginated
  (`limit` must be `0`). The oracle recomputes `count(*)` per group and the ungrouped aggregates
  exactly from the column profile, and checks sound range bounds for grouped sums/averages.
* **Faceted search** (`--search-agg-rate`, default `0`): `searchAggregation` on the ordinary search
  endpoint -- buckets over one or two scalar keys, optional per-bucket metrics
  (`avg`/`sum`/`min`/`max`/`count`), a bucket order key (`_key` or a metric alias), per-bucket hits
  with a multi-key sort, and an optional nested level. The response carries no rows: it is one
  bucket block per query vector plus a top-level `aggTopks`. Measured rules are enforced before
  serialization -- `offset`, the grouping axes, `orderByFields` and `ids` are refused alongside an
  aggregation, `limit` must stay a positive top-k, and the endpoint's result-entry budget counts
  `nq` and the nested level's bucket count, not just `size * topHits`. The oracle checks the
  response's own arithmetic (`sum == avg * count`, `min <= avg <= max`, a `count` metric equal to
  the bucket count), that a bucket's count never exceeds the profiled cardinality of its key, that
  hits are `min(count, window)` rows belonging to the bucket and following the requested sort, and
  -- once the buckets are complete -- that the same grouping recomputed on `/entities/query` agrees
  entity for entity.
* **Text analysis** (`--analyzer-rate`, default `0`): `POST /v2/vectordb/common/run_analyzer` with
  one to three strings, a field selector (`fieldName`, using that field's configured analyzer) or an
  inline `analyzerParams` JSON **string** (exactly one of the two; sending both is refused), and the
  optional `withDetail`/`withHash` flags. The answer is token streams, not rows, so it travels the
  payload channel and has its own checks: one result per input, token objects, UTF-8 byte offsets
  within each text, detail/hash fields exactly when requested, identical token sequences when the
  flags are toggled, and an identical-request repeatability check.
* **BM25 full-text search** (`--fts-rate`, default `0`): the ordinary search endpoint with raw text
  in `data`, `annsField` naming the sparse field an analysed text field feeds, and
  `metric_type: BM25`. With `--profile`, the profiler tokenises every document through
  `run_analyzer` and keeps a token -> ids index; the generator then draws one to three real tokens
  and a limit around the exact document frequency. The checks are the strongest in the framework
  for text: every returned id must be in the token union, the count must be `min(limit, df)`, the
  set must equal the index at `limit >= df`, the order must be BM25-descending, and a paged query
  must equal the same window of the unpaginated one. A live 300- then 2000-query run against
  `vdbfuzz_1026` completed with 0 failures and 0 violations.

* **TEXT_MATCH / PHRASE_MATCH** (`--text-match-rate`, default `0`): an analysed text predicate
  joined to the scalar filter with `&&`, on fields that declare `enable_match`. The generator
  draws either one token (`TEXT_MATCH`) or an adjacent token pair from the profiled per-document
  sequences (`PHRASE_MATCH`, slop 0); the oracle checks the returned ids against the exact token
  union and, when no scalar filter/offset is present and the page covers `df`, against the whole
  set. Slop 0 phrases are exact against adjacent pairs; BM25 and `TEXT_MATCH` are also compared
  cross-endpoint (`fts_text_match_equivalence`). A 300-query run on the fresh `vdbfuzz_m4`
  collection covered vector/query/FTS carriers with 0 failures and 0 violations.

All six families need a schema that can serve them (a scalar field for grouping, query aggregation
and faceting; at least two vector sources for hybrid; an analysed text field for the analyzer and
the BM25 query -- see `milvus_config_m1.example.json` and `milvus_config_fts.json`). Their draws use
dedicated RNG streams, so enabling one never shifts the legacy random stream or another family's
draws, and each is a scheduler dimension the run can decay when it stops paying off. For a
single-family run, `--no-scheduling` pins every weight at 1.0 so the configured share is kept for
the whole run.

**Filter templates** (`--expr-param-rate`, default `0`) cut across the families rather than adding
one: one or two leaves of any filtered request are rendered as `{p0}` placeholders and bound as
typed `exprParams` values instead of inline literals (`id in {p0}` with `{"p0": [1, 2]}`, or
`price > {p1}` with `{"p1": 100}`). Measured on 3.0.3: a placeholder may stand where a literal may
(comparison right side, `in`/`not in` list, `like` pattern) and nowhere else; the value is bound as
a typed value, so a quoted or backslashed string is data rather than expression syntax, and an
`int64` beyond 2^53 is not rounded through `float64`. The filter tree stays canonical, so every
existing check still evaluates it client-side, and the companion request re-sends the same query
with inline literals: the two answers must be identical (`template_equivalence`).

### Negative probes

A generator that only emits valid requests cannot exercise the parser/planner validation paths.
`--negative-rate` (default `0`) takes a valid generated query and changes exactly one thing the
server should refuse, keeping the rest valid so the request still reaches the backend:

* `topk_zero` / `topk_over` / `topk_negative` / `offset_overflow`
* `group_size_zero` / `group_size_over` / `group_with_range`
* `filter_type_mismatch` / `unknown_filter_field`
* `range_reversed`
* `analyzer_bad_json` / `analyzer_unknown_field`

Each case carries the refusal codes measured for it; the engine attaches them to the query and
classifies the outcome:

| `bug_class` | meaning | counted as failure |
| --- | --- | --- |
| `expected_negative` | the backend refused with one of the case's measured codes | no |
| `unexpected_acceptance` | the invalid request was accepted (`code 0`) | yes |
| `unexpected_error` | a code outside the case's measured set | yes |
| `serialization` | the adapter refused to build the probe (a generator bug, not a finding) | yes |
| `server_error` / `unparseable_response` | 5xx or an unreadable body | yes |

`run_config.search_chaos_combo_m4.json` includes a negative-probe share; pass
`--negative-rate 1.0` for a focus run. `summary.json` reports `bug_class_counts` and
`unexpected_acceptances`, and `expected_rejections` counts the legitimate refusals separately.
A 300-query run produced 286 expected refusals and 14 acceptance candidates; see
`output/FRAMEWORK.md` §3.7 for the triage.

### Selectivity bands

A filter that matches the right values but the wrong number of rows exercises a different code
path: pushdown, range pruning, grouping and faceted aggregation all have boundaries at 0 rows,
1 row, a small slice, half the collection and every row. `--selectivity-rate` (default `0`)
replaces the generated filter with one predicate chosen from the profiled per-value counts:

| band | predicate |
| --- | --- |
| `zero` | empty `in []` (measured: code 0, zero rows) |
| `one` | a value whose observed count is one |
| `small` | ~10%: `in` list for low-cardinality fields, `<=` threshold for ordered high-cardinality fields |
| `half` | ~50%, same rule |
| `all` | full value `in` list when small, otherwise `is not null` |

`run_config.search_chaos_combo_m4.json` includes selectivity; pass `--selectivity-rate 1.0` for a
focus run. `summary.json` reports `selectivity_counts`; the 300-query live run produced two
`range_bounds` violations, both in the already-tracked filtered-range family (IP + `radius` +
filter), so the bands work as a regression signal rather than a new finding. The negative probes
remove a stale `filter_template` when they replace the
filter; selectivity probes do the same.

### What the oracle checks

A backend that answers `{"code": 0}` can still be wrong, and only an invariant can tell. Every
check compares the backend against *itself* -- one response against the query that produced it, or
two responses that differ in exactly one axis -- so no expected-result fixture is needed and the
checks work on any collection. A violated invariant turns the outcome into a failure, which puts
it in `failures.json` with the query, the request, the response and the violation.

Per response (`oracle_checks` counts the responses that were inspected):

| Invariant | What it means |
| --- | --- |
| `ordering` | results are sorted by score within each query block (similarity descending, distance ascending) |
| `row_count` | a page is never longer than `limit`; an unfiltered, unpaginated, un-ranged, un-ranged search over a profiled collection returns exactly `min(row_count, limit)` rows; a scalar query with `limit = 0` returns every row |
| `filter_not_satisfied` | every returned row satisfies the filter that was asked for (evaluated client-side) |
| `range_bounds` | a range search returns only scores inside `[radius, range_filter]` (similarity metrics only; the distance direction has not been measured here) |
| `batch_grouping` | a multi-vector response splits into `nq` equal, internally ordered blocks |
| `group_count` | a grouped response returns at most `limit` groups (limit counts groups, per query block) |
| `group_size_bound` | a group never exceeds `group_size` rows; strict mode over a profiled, unfiltered collection returns exactly `min(group_size, group cardinality)` |
| `group_ordering` | rows inside a group stay in metric order |
| `order_by_groups` | groups run in the order `orderByFields` asks for (strict mode, the mode it was measured in) |
| `hybrid_row_count` | a hybrid page is at most the post-rerank limit (or the deduplicated union when the limit was left out) |
| `hybrid_ordering` | hybrid distances (the rerank scores) come back descending |
| `query_group_unique` | a grouped query returns one row per distinct group key |
| `query_aggregate_value` | `count(*)` equals the profile's group cardinality (or the collection size without grouping); `sum`/`avg`/`min`/`max` are recomputed exactly when ungrouped and bounded by the column's range when grouped |
| `query_ordering` | rows (or groups) come back in the order `orderByFields` asked for |
| `search_agg_shape` | a faceted response carries `nq` non-negative `aggTopks` whose sum is the bucket count, one bucket block per query vector, well-formed bucket keys, and an empty `subGroups` when no nested level was asked for |
| `search_agg_bucket_bound` | a level returns at most `size` buckets |
| `search_agg_key_unique` | bucket keys are unique within a block and named in the requested order |
| `search_agg_count_bound` | a bucket's `count` never exceeds the profiled cardinality of its key (the smallest of the key fields' cardinalities when there are several) |
| `search_agg_metric` | every requested alias is present; a `count` metric equals the bucket count; `sum == avg * count`; `min <= avg <= max` |
| `search_agg_hits` | a bucket returns `min(count, topHits.size)` hits, unique by primary key, carrying the bucket's key values, ordered by the requested (lexicographic) sort or by score when none was asked for |
| `search_agg_order` | the bucket sequence follows `order` (`_key` or a metric alias), ascending or descending |
| `analyzer_shape` | one `results` entry per input text, a `tokens` list per entry, a string `token` per token, detail fields exactly when `withDetail` was asked for, a non-negative hash exactly when `withHash` was asked for, and no tokens for an empty input |
| `analyzer_offsets` | `0 <= startOffset <= endOffset <= len(text.encode("utf-8"))` and non-negative `position`/`positionLength`; offsets are UTF-8 byte offsets, and overlapping tokens are legal |
| `fts_containment` | every returned BM25 id is in the profiled token-union of the query's tokens |
| `fts_row_count` | with no filter/offset and nq=1, the page length equals `min(limit, df)` where `df` is the token-union size |
| `fts_set_equality` | once `limit >= df`, the returned id set equals the profiled token-union set |
| `text_match_containment` | every returned TEXT_MATCH id is in the profiled union of the analysed query tokens |
| `text_match_set_equality` | with no scalar filter/offset and a page covering `df`, the returned id set equals that union |
| `phrase_match_containment` | every PHRASE_MATCH id is in the adjacent-pair set for slop 0, and in the token union for larger slop |
| `phrase_match_set_equality` | slop 0, no scalar filter/offset and a page covering `df`: the returned id set equals the adjacent-pair set |

Cross response (`--oracle-rate`, default `0.1`, is the share of queries that also sends one
companion request; the companions are not charged to `--count`):

| Invariant | What it means |
| --- | --- |
| `prefix` | `limit=k` is a prefix of `limit=k+1`, block by block -- only for a backend that declares an exact top-k; Milvus's AUTOINDEX is approximate and declares the relation unstable, so the check stays silent |
| `offset_window` | `offset=k, limit=m` equals rows `k .. k+m` of `limit=k+m` with no offset, block by block |
| `fts_text_match_equivalence` | with the same filter, BM25 ids equal the ids of a `TEXT_MATCH` query over the same text; exact when the BM25 page covers the set and no offset is used |
| `filter_equivalence` | a filter and a semantics-preserving rewrite (double negation, operand swap, De Morgan, IN expansion) select the same ids |
| `search_query_subset` | every id a filtered vector search returns is selected by the same filter on the scalar-query endpoint; the companion asks for all matching ids with `limit=0` |
| `group_consistency` | each group's rows keep the ungrouped result's relative order |
| `group_offset_window` | a paged grouped query equals the same *group* window of the unpaginated grouped order |
| `hybrid_subset` | every hybrid id appears in some sub-request's result (subs replayed as plain searches) |
| `hybrid_score_exact` | every hybrid distance equals the rerank formula recomputed client-side: `sum(1/(k+rank))` per list for `rrf`, `sum(w_i * s_i)` for `weighted` -- both verified row by row on the live instance |
| `query_offset_window` | a paged grouped query equals the same *group* window of the wider request (only asserted when the query is ordered, since an unordered group order need not be stable) |
| `template_equivalence` | a filter sent as `exprParams` values returns exactly the same rows as its inline spelling (ids in order for a search, rows as a multiset for a query) |
| `search_agg_matches_query` | when every bucket holds its whole group (one key, no nested level, a profiled key column, a page at least as wide as the key space and a per-bucket window at least as large as the biggest group), the same grouping recomputed on `/entities/query` agrees with every bucket's `count` and with each replayed metric |
| `analyzer_detail_equivalence` | toggling `withDetail` leaves the token sequence unchanged (the flag only adds offset/position fields) |
| `analyzer_hash_equivalence` | toggling `withHash` leaves the token sequence unchanged |
| `analyzer_repeatability` | the identical request returns identical token objects (including detail fields/hashes when requested) |
| `fts_offset_window` | a paged BM25 query equals rows `k .. k+m` of the same query without an offset |

Two things this section is careful about, because both produced false alarms before they were
understood -- the details are in `scripts/probe_milvus_batch_grouping.py`:

* **A multi-vector response is blocks, not one list.** The flat response restarts at every block
  boundary, so ordering, prefix and window relations are checked per block. Comparing them flat
  reported 19 "violations" in a live run that were all artefacts of the wire format. The grouped
  family learned the same lesson on its first live run (`output/fuzz-m1/20261020T065311Z-random/NOTE.md`):
  its checks run per query block, and a non-strict batch stays silent because its block
  boundaries are not in the response.
* **A range search hides its block boundaries.** How many rows a query vector matches depends on
  the vector itself (measured 2/3/4 rows for three vectors over one range), so the flat length
  need not even divide by `nq`. The grouping and cross-response checks stay silent there rather
  than guessing a split.

The hybrid family's exact-score checks are only run when every sub-request is replayable. A BM25
text sub-request was believed unreplayable because a plain search with text data answered `1100`
-- that was a false negative (corrected 2026-10-21): the `1100` came from a non-BM25
`metric_type`, and the search endpoint does accept text data against a BM25 field. Until the text
path is wired into the oracle (P2), a hybrid query containing a text sub still gets the
per-response checks but not the replay-based ones -- silence rather than a partial accusation.

Set `--oracle-rate 0` to run without companion traffic; the per-response checks are free and still
run.

### Coverage-guided operation

Coverage-guided operation accepts newline-delimited JSON from an external coverage collector using `--coverage-file`. Each line can contain `{"query_id":"...","edges":["module:edge", ...]}`. IDs are stable for the same generated query. During a run, queries that discover new edges/features enter the seed corpus; later iterations sometimes mutate a corpus seed and sometimes generate a fresh query. Without server instrumentation, the built-in feedback is only a query-feature novelty signal; it must not be interpreted as database code coverage.

Three scheduling rules keep the mutation budget pointed at shapes that can still teach something:

* **Failed outcomes never become seeds.** A rejection is reported (and counted in
  `vdb_code_counts`), but mutating a shape the backend already turned down concentrates the run on
  the validator. Because the failed outcome does not mark its features as seen either, the same
  shape stays eligible to be retained later if it succeeds.
* **Rare features attract mutations.** Corpus choice is weighted by how rare each seed's features
  are and how often that seed has already been picked, so pressure stays on the corners of the
  input space instead of cycling through the same easy shape.
* **Optional axes decay when they stop paying off.** `DimensionScheduler` watches each axis
  (`offset`, `nq`, filter trees, `like`, `in`, `is null`, ceiling limits, random parameters). After
  a window of samples with no new signal its weight is halved down to a floor, and the generator
  consults those weights while drawing -- so a dead axis leaves the workload instead of merely
  being reordered.

## Tests

```powershell
python scripts\run_tests.py            # unit, golden and property tests
python scripts\verify_stream_stability.py   # fail if the RNG draw order drifted
python scripts\verify_random_domains.py     # random-phase domains: accepted limits, ordered pairs
```

`tests/test_generator.py` and friends pin concrete shapes; `tests/test_properties.py` states
invariants over whole value domains and lets Hypothesis search for counterexamples, so a
failure arrives with a minimised reproducing input. The property suite is derandomised by
default and explores freely with `vdbsmith_DERANDOMIZE=0`.

Facts that came from a live instance rather than from reasoning are reproducible, each script
naming what it measures and whether it is read-only:

| Script | What it establishes |
| --- | --- |
| `probe_milvus_escapes.py` | the accepted escape table, its semantics, and that adapter-rendered literals are accepted |
| `probe_milvus_surface.py` | which body fields and filter grammar are legal, and which are silently ignored |
| `probe_milvus_offset.py` | `offset`/`limit` behaviour and the combined bound |
| `probe_milvus_invariants.py` | the per-response invariants the oracle relies on |
| `probe_milvus_batch_grouping.py` | multi-vector responses are blocks in request order, and range searches hide block boundaries |
| `probe_milvus_profile.py` | which endpoint profiles a collection cheaply (the scalar query endpoint, ~3 ms for 1000 rows) |
| `probe_milvus_grouping{,2,3}.py` | the grouping wire facts on Milvus 3.0.3: `groupingField` is the only live spelling, limit counts groups, offset skips groups, `groupSize` is capped at the server's configured max, strict mode's page shape, orderBy semantics (facts in `output/FRAMEWORK.md` §3.2) |
| `probe_milvus_hybrid{,2}.py` | the hybrid wire facts on Milvus 3.0.3: sub-request shape and shared-nq rule, reranker domains, the exact rrf/weighted score formulas, deduplicated union, optional top-level limit (facts in `output/FRAMEWORK.md` §3.3) |
| `probe_milvus_query_agg.py` | the query endpoint's aggregation surface on Milvus 3.0.3: the accepted function set, group-vs-row paging, the `orderByFields` rules and the projection restrictions (evidence in `output/m2_query_agg_probe.txt`, facts in `output/FRAMEWORK.md` §3.4) |
| `probe_milvus_search_agg.py` | the `searchAggregation` surface on Milvus 3.0.3: response shape, the per-bucket aggregation window, the metric/order domain, nested buckets, the combination rejections and the result-entry budget (evidence in `output/m2_search_agg_probe.txt`, facts in `output/FRAMEWORK.md` §3.6) |
| `probe_milvus_expr_params.py` | the `exprParams` template surface on Milvus 3.0.3: placeholder syntax, the accepted value types, the positions a placeholder may take, the malformed-value error codes and the literal/template equivalence (evidence in `output/m2_expr_params_probe.txt`) |
| `probe_milvus_analyzer.py` | the `run_analyzer` surface on Milvus 3.0.3: request/response shape, `fieldName` vs `analyzerParams`, byte offsets, hash width, `analyzerNames` being ignored, and the malformed-input error codes (evidence in `output/m2_analyzer_probe.txt`, facts in `output/FRAMEWORK.md` §3.10) |
| `probe_milvus_analyzer_schema.py` | **write probe** (creates and drops `tmp_analyzer_*` collections): which create-schema key actually applies an analyzer -- `analyzer` is silently ignored, `analyzer_params` is the effective one (evidence in `output/m2_analyzer_schema_probe.txt`) |
| `probe_milvus_fts.py` | the BM25 full-text-search surface on Milvus 3.0.3: accepted `data`/`annsField`/metric forms, union and additive-score behaviour, nq block shape, limit/offset, range bounds, LIKE-set equality, and the standard-vs-english analyzer split (evidence in `output/m2_fts_probe.txt`, facts in `output/FRAMEWORK.md` §3.9) |
| `probe_milvus_text_match.py` | `TEXT_MATCH`/`PHRASE_MATCH` on an `enable_match` collection: prerequisites, case/token/OR semantics, stop words and stemming per analyzer, phrase slop (including the float-slop quirk), negation, scalar/FTS composition and the rejection matrix (evidence in `output/m2_text_match_probe.txt`, facts in `output/FRAMEWORK.md` §3.9-B) |
| `probe_milvus_text_profile.py` | the closure the text oracles need: `run_analyzer` token -> ids predicts `TEXT_MATCH` and FTS sets exactly on both analyzers (evidence in `output/m2_text_profile_probe.txt`, facts in `output/FRAMEWORK.md` §3.11) |
| `prepare_fts_collection.py` | creates/seeds `vdbfuzz_p2_fts`: two analysed text fields (`text` standard, `text_en` english), both `enable_match` + BM25, 1200 documents with stop words, stems, punctuation and Chinese segments |
| `repro_milvus_range_radius.py` | the server-side filtered range boundary: a `radius`-only range search with a scalar filter returns candidate rows below the radius, while an explicit `range_filter` (or no filter) is clean; replays the archived cases with `--from-run` |
| `export_collection_rest.py` | exports a collection to JSONL through `/entities/query` (`outputFields: ["*"]`, offset paging); works around Attu's export failing on non-retrievable function-output fields such as `text_sparse` |
| `prepare_m1_collections.py` | creates the skewed grouping and multi-vector/BM25 probe collections the two probes need |

## Limits

Adapters are initial REST serializers, not version-negotiating SDKs. Query-family support differs by backend; unsupported combinations fail during serialization instead of silently becoming another query type. The Milvus preparation config supports a token and HTTP(S) endpoint; more advanced authentication and database-specific coverage collectors remain extension points.

The oracle's own limits, stated so its silence is not mistaken for a clean bill of health: it
checks relations the query implies, not stored expectations, so a wrong answer that is internally
consistent passes. Only successfully answered requests are inspected, only the adapters that expose
a response shape (rows, or a payload for a family whose answer is not rows -- Milvus today) can be
checked, and each check skips the cases it cannot reason about -- an unexposed filter field, an
unmeasured metric direction, a range search whose blocks cannot be split, a bucket window that
truncated its group. Where a bound has not been measured on this instance, the check is left out
rather than asserted.

```
go tool covdata textfmt -i=/mnt/data/milvus-build/gocover -o /tmp/coverage.txt
go tool cover -html=/tmp/coverage.txt -o /mnt/data/milvus-build/go_coverage_1110.html
```