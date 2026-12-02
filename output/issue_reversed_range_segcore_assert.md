# [Bug]: A reversed or equal `radius`/`range_filter` pair reaches segcore and trips an assertion, returning `2000` instead of a parameter error

> Found by VDBSmith's negative-probe family `range_reversed` (2026-11-17) on a local standalone
> deployment. The probe is designed to trip the parameter validator; the answer it got was a
> segcore assertion wrapped in an internal-error code.

### Is there an existing issue for this?

- [x] I have searched the existing issues

### Environment

```markdown
- Milvus version: v3.0.3 (standalone), git_commit=328df0cd2f, built Tue Oct 13 14:03:47 UTC 2026
- Deployment mode: standalone
- MQ type: default (rocksmq)
- SDK: REST v2 (`/v2/vectordb/entities/search`), no SDK
- OS: Windows 11, Milvus in the project's docker-compose
- Others: collection created by the script below; 200 rows; `embedding` FloatVector(32), COSINE
```

### Current Behavior

A search whose range parameters are out of order returns **HTTP 200 with `code: 2000`** and a raw
C++ assertion plus stack trace, instead of a parameter error:

```json
{
  "code": 2000,
  "message": "failed to search: failed to search/query delegator 9 for channel
  by-dev-rootcoord-dml_1_470521446441570941v0: fail to search on QueryNode 9:
  worker(9) query failed: Operator::GetOutput failed for [Operator:PhyVectorSearchNode,
  plan node id: 2646] : Assert \"range_filter > radius\"  => metric type (COSINE),
  range_filter(1) must be greater than radius(10) at
  ../internal/core/src/common/RangeSearchHelper.cpp:130
  Stack trace: : segcore error[segcoreCode=2001]"
}
```

The same happens for an **equal** pair (`radius == range_filter`), and it does not depend on
`ignore_growing` or on whether a scalar filter is present.

### Expected Behavior

A refused range pair should be reported the way the other invalid range form already is:

```text
POST /v2/vectordb/entities/search  {"searchParams":{"params":{"range_filter":0.9}}}
→ code 1100, "range_filter requires radius to be set; range_filter alone is not a valid
  range search parameter"
```

i.e. a `1100`-class parameter error, raised before the request reaches the execution engine, and
without an internal file path / stack trace in the message.

### Steps to reproduce

Self-contained script (creates its own collection, runs the matrix, drops it again):

```bash
python scripts/repro_reversed_range_ignore_growing.py --target http://127.0.0.1:19530
```

The essential three requests are: create a COSINE collection, load it, then

```json
{"collectionName":"<c>","data":[[0.1,...]],"annsField":"embedding","limit":8,
 "searchParams":{"metric_type":"COSINE","params":{"radius":10.0,"range_filter":1.0}}}
```

### Observed matrix

| range pair | `ignore_growing` | filter | result |
| --- | --- | --- | --- |
| `radius=0.1, range_filter=0.9` | either | either | `code 0`, 8 rows |
| **`radius=10, range_filter=1`** | either | either | **`code 2000` + segcore assert** |
| **`radius=1, range_filter=1`** | either | either | **`code 2000` + segcore assert** |
| `radius=0.5` only | either | either | `code 0` (accepted) |
| `range_filter=0.9` only | either | either | `code 1100`, clean parameter message |

Raw rows: `output/reversed_range_probe.json`.

### Why this looks like a defect rather than intended behaviour

1. **Validation is inconsistent.** One malformed range form (`range_filter` alone) is rejected
   cleanly at the API layer; two others (reversed, equal) are forwarded to segcore and abort
   there. They are the same class of client error.
2. **The error class is wrong for input.** `2000` means "internal error"; a client-supplied
   parameter cannot produce an internal error, and a client retrying on `2000` will retry forever.
3. **The response leaks internals.** The message includes `RangeSearchHelper.cpp:130` and a
   `Stack trace:` marker.
4. **The behaviour differs between paths and builds of the same release line.** On another 3.0.3
   build the same pair returned `2042` with a non-empty scalar filter and `code 0` when the filter
   selected no rows (recorded in this repository's `FRAMEWORK.md` §3.7 and
   `negatives.py::_range_reversed`). Here it is `2000` with the assertion, filtered or not.
5. The assertion is caught and converted, so the process survives — this is a validation gap and
   an error-contract bug, not a crash.

### Suggested fix location

The check `range_filter > radius` (mirrored for distance metrics) exists in
`internal/core/src/common/RangeSearchHelper.cpp` as a bare assertion. Either

- promote it to a typed parameter error (`1100`-class) that the proxy maps to the REST error
  contract, and keep the assertion as an internal invariant; or
- validate the pair where the plan is built (proxy/planner), next to the existing
  `range_filter requires radius` check, so no request with an impossible pair ever reaches
  segcore.

### Additional context

- The probe that found it: `negative: range_reversed`, `expected_codes: [1100, 2042]`; the outcome
  was classified `unexpected_error`. The archived query is
  `q-71b37e768507bafa` in `output/scene-repro/20261117T064147Z-random/failures.json`.
- An equal pair (`radius == range_filter`) is equally affected, so the guard should be `>=` on the
  rejecting side, not `>` only.
- `radius`-only is still accepted and returns rows below the radius; that one-sided form is a
  separate, already-tracked behaviour (`output/issue_range_radius.md`) and is **not** part of this
  report.
