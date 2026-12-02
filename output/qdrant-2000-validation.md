# Qdrant 2000-query validation run

Command shape requested (stdout redirected because the CLI prints every outcome as JSON):

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --profile `
    --phase random --count 2000 --seed 700 --hybrid-rate 0.25 --send `
    --output-dir output/qdrant-run 1> $null
```

Run directory: `output/qdrant-run/20261125T071233Z-random`  
Summary: `output/qdrant-run/20261125T071233Z-random/summary.json`

## Result

```text
count=2000
failed=0
http_status_counts={200:2000}
oracle_checks=165
oracle_violations=0
response_checks=1621
check_skips={empty_response:379}
kind_counts={filtered_vector:1127, query:410, vector:363, hybrid:100}
serialization_errors=0
transport_errors=0
request_counts={http:2171, generated:2000}
```

All 2,000 generated requests succeeded; 1,621 successful non-empty responses reached the
per-response oracle, and 379 were empty (skipped). No oracle violation, no adapter error, no
transport error.

This run uses the default `group_rate=0`, so it validates the core families (vector,
filtered vector, scalar query, hybrid) but **does not exercise grouping**. The grouping bug is
only reachable with `--group-rate` and is documented in
`output/qdrant-grouping-issue.md` / `output/qdrant-grouping-bug.md`.

## Grouping validation command

```powershell
python -m vdbsmith --vdb qdrant --config qdrant_config.example.json --profile `
    --phase random --count 300 --seed 7 --group-rate 0.6 `
    --hybrid-rate 0 --send --output-dir output/qdrant-group
```

Current result on Qdrant 1.20.2:

```text
count=300
failed=20        # 20 server_error (Qdrant 500 panic)
http_status={200:280, 500:20}
oracle_violations=0
response_checks=218
```

The 20 failures are the Qdrant grouping panic, not a framework/oracle failure. The issue draft
contains the minimal clean-collection reproducer.
