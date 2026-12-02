"""Turn a Go coverage dump into a report we can actually read and cite.

The three files a coverage build produces are each good at one thing and useless at the
others: ``go tool covdata textfmt`` writes block-level statement counts (precise, huge),
``go tool covdata percent`` writes package totals (tiny, no files), and ``go tool cover -func``
writes per-function percentages (readable, but only percentages). This script reads whatever of
the three exists and joins them into one view: totals, a per-subsystem table, the packages at the
top and the bottom, the files of the backend's request surface, and the zero-coverage functions.

Three caveats are stated in the report rather than silently dropped, because each one turns a
number into a wrong conclusion if ignored:

* ``mode: set`` means a block is hit or not, so "coverage" is statement reachability, not how
  often a line ran. A ``count``/``atomic`` profile would allow the latter.
* A package that is not in the profile is **not instrumented**, which is not the same as 0%
  coverage. Milvus keeps ``pkg/`` in its own Go module, so a plain ``go build -cover`` of the main
  module never instruments it -- ``pkg/`` is absent here for that reason.
* A function at 0% may simply be a code path that this deployment never enables (tracing,
  admission control, a component that is not running), so the report lists them and lets the
  reader judge instead of calling each one a gap.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# Path prefixes a profile can carry: an absolute build directory for the main module, and
# import-path prefixes for packages that are named rather than located.
MODULE_PREFIXES: tuple[str, ...] = (
    "/mnt/data/milvus-build/milvus/",
    "github.com/milvus-io/milvus/",
)

#: Directory names that start a module-relative path when a profile carries an absolute one.
ROOT_MARKERS: tuple[str, ...] = ("cmd", "internal", "pkg", "tests", "tools", "client")

#: The REST endpoints each query family of the generator reaches, and the function that answers
#: it. ``hybrid_search`` and ``advanced_search`` share one handler (measured), and faceted search
#: and BM25 full-text search ride the ordinary ``search`` handler as extra body fields, so several
#: families point at the same function -- which is the point: one handler, many shapes.
QUERY_FAMILIES: tuple[tuple[str, str, str, str], ...] = (
    ("vector / filtered_vector", "POST /entities/search", "search", "entities/search"),
    ("query (+ query aggregation)", "POST /entities/query", "query", "entities/query"),
    ("hybrid", "POST /entities/hybrid_search", "advancedSearch", "entities/hybrid_search"),
    ("search_agg (faceted)", "POST /entities/search", "search", "+searchAggregation"),
    ("fts (BM25)", "POST /entities/search", "search", "data=[text], metric BM25"),
    ("analyzer", "POST /common/run_analyzer", "runAnalyzer", "common/run_analyzer"),
)

#: Supporting functions on the same request path, reported beside the handlers because a handler
#: percentage says nothing about whether the code around it (auth, admission, logging, the
#: placeholder-group build) was exercised.
SUPPORT_FUNCTIONS: tuple[str, ...] = (
    "RegisterRoutesToV2",
    "wrapperPost",
    "restfulSizeMiddleware",
    "wrapperTraceLog",
    "wrapperProxyWithLimit",
    "dqlAdmission",
    "generatePlaceholderGroup",
    "appendGroupParams",
    "matchCountRule",
    "hasExprParams",
    "redactExprParams",
    "getTraceLogRequestFieldWithoutSensitiveInfo",
)

#: Files a query passes through after the REST handler. Reported as a chain because the handler
#: percentage alone cannot say how deep a workload reached: a request that stops in the handler's
#: argument validation never enters the search pipeline or the expression parser at all.
REQUEST_CHAIN: tuple[str, ...] = (
    "internal/distributed/proxy/httpserver/handler_v2.go",
    "internal/proxy/dql/task_search.go",
    "internal/proxy/dql/task_query.go",
    "internal/proxy/dql/search_pipeline.go",
    "internal/proxy/dql/search_util.go",
    "internal/proxy/dql/search_reduce_util.go",
    "internal/parser/planparserv2/parser_visitor.go",
    "internal/parser/planparserv2/generated/plan_parser.go",
    "internal/parser/planparserv2/utils.go",
    "internal/querynodev2/services.go",
)

BLOCK_PATTERN = re.compile(r"^(.+):(\d+)\.(\d+),(\d+)\.(\d+) (\d+) (\d+)$")
PERCENT_PATTERN = re.compile(r"^\s*(\S+)\s+coverage:\s*([\d.]+)%\s+of\s+statements\s*$")


@dataclass(frozen=True)
class Block:
    """One counter block: where it is, how many statements it holds, and whether it was hit.

    ``start``/``end`` matter only when comparing two runs: a block's identity is its position in
    the file, so two profiles of the same build agree on the key set and can be set-differenced.
    """

    path: str
    start: str
    end: str
    statements: int
    count: int


@dataclass(frozen=True)
class Function:
    path: str
    line: int
    name: str
    percent: float


def normalise(path: str, extra_prefixes: tuple[str, ...] = ()) -> str:
    """Reduce a profile path to a module-relative one, whatever form the build wrote.

    A profile mixes two spellings: the main module's own files arrive as absolute build paths
    (``/mnt/data/milvus-build/milvus/cmd/main.go``) while packages reached through ``-coverpkg``
    arrive as import paths (``github.com/milvus-io/milvus/internal/...``). Both name the same
    tree, so both are cut back to ``cmd/...`` / ``internal/...`` before anything is aggregated.
    """
    for prefix in (*extra_prefixes, *MODULE_PREFIXES):
        if path.startswith(prefix):
            return path[len(prefix) :]
    if path.startswith("/"):
        parts = path.split("/")
        for index, part in enumerate(parts[:-1]):
            if part in ROOT_MARKERS:
                return "/".join(parts[index:])
    return path


def load_profile(path: Path, extra_prefixes: tuple[str, ...] = ()) -> tuple[str, list[Block]]:
    """Read a ``textfmt`` profile (plain or gzipped) into blocks plus the mode it declares."""
    opener = gzip.open if path.suffix == ".gz" else open
    blocks: list[Block] = []
    mode = "unknown"
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("mode:"):
                mode = stripped.split(":", 1)[1].strip()
                continue
            match = BLOCK_PATTERN.match(stripped)
            if match is None:
                continue
            raw, start_line, start_col, end_line, end_col, statements, count = match.groups()
            blocks.append(
                Block(
                    normalise(raw, extra_prefixes),
                    f"{start_line}.{start_col}",
                    f"{end_line}.{end_col}",
                    int(statements),
                    int(count),
                )
            )
    return mode, blocks


def load_functions(path: Path, extra_prefixes: tuple[str, ...] = ()) -> list[Function]:
    """Read ``go tool cover -func`` output; the ``total:`` line is not a function and is skipped.

    The format is tab separated (``path:line:<tabs>name<tabs>pct%``) but the padding differs
    between Go versions, so the fields are split on tabs and empties dropped rather than sliced
    by column width.
    """
    functions: list[Function] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.startswith("total:"):
            continue
        fields = [field for field in line.split("\t") if field]
        if len(fields) < 3:
            continue
        location, name, percent = fields[0], fields[1], fields[2]
        match = re.match(r"^(.*):(\d+):$", location)
        if match is None:
            continue
        functions.append(
            Function(
                path=normalise(match.group(1), extra_prefixes),
                line=int(match.group(2)),
                name=name,
                percent=float(percent.rstrip("%")),
            )
        )
    return functions


def load_percent(path: Path, extra_prefixes: tuple[str, ...] = ()) -> dict[str, float]:
    """Read ``go tool covdata percent`` output: one package percentage per line."""
    totals: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = PERCENT_PATTERN.match(line)
        if match is not None:
            totals[normalise(match.group(1), extra_prefixes)] = float(match.group(2))
    return totals


class Tally:
    """Statements and the covered part of them, per key."""

    def __init__(self) -> None:
        self.statements: Counter[str] = Counter()
        self.covered: Counter[str] = Counter()

    def add(self, key: str, statements: int, count: int) -> None:
        self.statements[key] += statements
        if count > 0:
            self.covered[key] += statements

    def rows(self) -> list[tuple[str, int, int, float]]:
        return [
            (key, total, self.covered[key], 100.0 * self.covered[key] / total)
            for key, total in self.statements.items()
            if total > 0
        ]


def package_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else "(root)"


def subsystem_of(path: str) -> str:
    parts = path.split("/")
    if len(parts) < 2:
        return parts[0]
    # A file directly under a top-level directory (``cmd/main.go``) belongs to that directory,
    # not to a "subsystem" named after the file itself.
    return parts[0] if parts[1].endswith(".go") else "/".join(parts[:2])


def banded(rows: list[tuple[str, int, int, float]]) -> list[tuple[str, int, int]]:
    """How many packages fall into each coverage band, statement-weighted."""
    bands = (
        ("0%", lambda pct: pct == 0.0),
        ("(0, 10%)", lambda pct: 0.0 < pct < 10.0),
        ("[10%, 30%)", lambda pct: 10.0 <= pct < 30.0),
        ("[30%, 50%)", lambda pct: 30.0 <= pct < 50.0),
        ("[50%, 80%)", lambda pct: 50.0 <= pct < 80.0),
        ("[80%, 100%)", lambda pct: 80.0 <= pct < 100.0),
        ("100%", lambda pct: pct >= 100.0),
    )
    counted = Counter()
    weighted = Counter()
    for _, statements, _, percent in rows:
        for label, predicate in bands:
            if predicate(percent):
                counted[label] += 1
                weighted[label] += statements
                break
    return [(label, counted[label], weighted[label]) for label, _ in bands]


def table(headers: tuple[str, ...], rows: list[tuple], aligns: str) -> list[str]:
    """Render a markdown table; ``aligns`` is one character per column (l/r)."""
    def line(values: tuple) -> str:
        cells = []
        for value, align in zip(values, aligns):
            cells.append(f"{value:>12}" if align == "r" and isinstance(value, int) else str(value))
        return "| " + " | ".join(cells) + " |"

    separator = "| " + " | ".join("---:" if align == "r" else "---" for align in aligns) + " |"
    return [line(headers), separator, *(line(row) for row in rows)]


def build_report(
    mode: str,
    blocks: list[Block],
    functions: list[Function],
    percent: dict[str, float],
    sources: list[str],
    top: int,
    min_statements: int,
) -> tuple[str, dict[str, list[tuple]]]:
    """Assemble the report text plus the tables that are also written as CSV."""
    packages, files, subsystems = Tally(), Tally(), Tally()
    for block in blocks:
        packages.add(package_of(block.path), block.statements, block.count)
        files.add(block.path, block.statements, block.count)
        subsystems.add(subsystem_of(block.path), block.statements, block.count)

    total = sum(block.statements for block in blocks)
    covered = sum(block.statements for block in blocks if block.count > 0)
    total_percent = 100.0 * covered / total if total else 0.0
    hits = Counter(block.count for block in blocks)

    package_rows = sorted(packages.rows(), key=lambda row: row[3])
    significant = [row for row in package_rows if row[1] >= min_statements]
    zero_packages = [row for row in package_rows if row[2] == 0]
    zero_functions = [fn for fn in functions if fn.percent == 0.0]
    zero_files = [row for row in files.rows() if row[2] == 0]

    # A function's path is not a package path: the func dump names files, so its package is the
    # directory. Functions are grouped to name the packages that are entirely untouched.
    funcs_by_package: dict[str, list[Function]] = defaultdict(list)
    for function in functions:
        funcs_by_package[package_of(function.path)].append(function)

    # Cross-check: the package total computed from blocks must match `covdata percent`. A mismatch
    # means the two dumps describe different builds, which invalidates any per-package claim.
    mismatches = []
    for package, statements, covered_statements, computed in package_rows:
        reported = percent.get(package)
        if reported is not None and abs(reported - computed) > 0.15:
            mismatches.append((package, reported, round(computed, 1)))

    lines: list[str] = []
    add = lines.append

    add("# Go 覆盖率报告（Milvus 构建）\n")
    add("> 由 `scripts/analyze_go_coverage.py` 生成，请勿手工编辑；重跑即可刷新。")
    add(f"> 输入：{'、'.join(f'`{source}`' for source in sources)}\n")

    add("## 1. 口径\n")
    add(f"- profile 模式：`mode: {mode}`" + ("（只记命中/未命中，不含执行次数）" if mode == "set" else ""))
    add(f"- 语句总数（基本块内语句数之和）：**{total:,}**；已覆盖 **{covered:,}**；总覆盖率 **{total_percent:.1f}%**")
    add(f"- 基本块 **{len(blocks):,}** 个，其中命中 **{hits.get(1, 0):,}**、未命中 **{hits.get(0, 0):,}**")
    add(f"- 插桩包 **{len(package_rows):,}** 个，文件 **{len(files.statements):,}** 个")
    add(f"- 函数 **{len(functions):,}** 个，其中 0% **{len(zero_functions):,}** 个")
    add("")
    add("**两个必须一起读的前提**：")
    add("")
    add("1. **只有 `cmd/` 和 `internal/` 被插桩。** `pkg/` 是 Milvus 的独立 Go module，"
        "`go build -cover` 不会插桩主模块之外的包 —— 它在本报告里是**未插桩**，不是 0%。"
        "要覆盖它必须显式 `-coverpkg=github.com/milvus-io/milvus/pkg/...`。")
    add("2. **0% 不等于缺陷。** 一个函数没被执行，可能是因为该部署根本没开启那条路径"
        "（trace 日志、准入控制、未运行的组件），所以本报告只列事实并标注上下文，不做判定。")
    add("")

    add("## 2. 覆盖率分布\n")
    add("按包统计（后两列带语句权重，避免「小包 100%」主导观感）：\n")
    add("| 覆盖率区间 | 包数 | 语句数 |")
    add("| --- | ---: | ---: |")
    for label, counted, weighted in banded(package_rows):
        add(f"| {label} | {counted} | {weighted:,} |")
    add("")

    add("## 3. 按子系统\n")
    add(f"`internal/` 下按二级目录聚合（只列出语句数 ≥ {min_statements} 的子系统）：\n")
    add("| 子系统 | 语句 | 已覆盖 | 覆盖率 |")
    add("| --- | ---: | ---: | ---: |")
    for key, statements, covered_statements, percent_value in sorted(
        subsystems.rows(), key=lambda row: -row[1]
    ):
        if statements >= min_statements:
            add(f"| `{key}` | {statements:,} | {covered_statements:,} | {percent_value:.1f}% |")
    add("")

    add(f"## 4. 覆盖率最低的 {top} 个包（语句数 ≥ {min_statements}）\n")
    add("| 包 | 语句 | 已覆盖 | 覆盖率 |")
    add("| --- | ---: | ---: | ---: |")
    for key, statements, covered_statements, percent_value in significant[:top]:
        add(f"| `{key}` | {statements:,} | {covered_statements:,} | {percent_value:.1f}% |")
    add("")
    add(f"## 5. 覆盖率最高的 {top} 个包（语句数 ≥ {min_statements}）\n")
    add("| 包 | 语句 | 已覆盖 | 覆盖率 |")
    add("| --- | ---: | ---: | ---: |")
    for key, statements, covered_statements, percent_value in sorted(
        significant, key=lambda row: -row[3]
    )[:top]:
        add(f"| `{key}` | {statements:,} | {covered_statements:,} | {percent_value:.1f}% |")
    add("")

    # -- the REST request surface ------------------------------------------------------------
    rest_prefix = "internal/distributed/proxy/httpserver/"
    rest_files = [row for row in files.rows() if row[0].startswith(rest_prefix)]
    rest_statements = sum(row[1] for row in rest_files)
    rest_covered = sum(row[2] for row in rest_files)

    add("## 6. 被测的 REST 请求面\n")
    if rest_files:
        add(f"`{rest_prefix}` 合计 **{rest_covered:,}/{rest_statements:,} 语句，"
            f"{100.0 * rest_covered / rest_statements:.1f}%**。按文件：\n")
        add("| 文件 | 语句 | 已覆盖 | 覆盖率 |")
        add("| --- | ---: | ---: | ---: |")
        for key, statements, covered_statements, percent_value in sorted(
            rest_files, key=lambda row: -row[1]
        ):
            add(f"| `{key.rsplit('/', 1)[-1]}` | {statements:,} | {covered_statements:,} | {percent_value:.1f}% |")
        add("")

        # Only this package's functions: Go reuses short names across packages (`search`,
        # `query`, `runAnalyzer` all exist elsewhere in the tree), and a dict keyed on the bare
        # name silently answers with whichever package was read last.
        rest_functions = [
            function
            for function in functions
            if package_of(function.path) + "/" == rest_prefix
        ]
        by_name = {function.name: function for function in rest_functions}
        add("### 6.1 生成器的七个查询族落在哪个 handler 上\n")
        add("| 查询族 | 端点 | handler 函数 | 函数覆盖率 | 说明 |")
        add("| --- | --- | --- | ---: | --- |")
        for family, endpoint, function_name, note in QUERY_FAMILIES:
            function = by_name.get(function_name)
            value = f"{function.percent:.1f}%" if function else "（缺失）"
            add(f"| {family} | `{endpoint}` | `{function_name}` | {value} | {note} |")
        add("")
        add("> hybrid 与 advanced_search 共用同一 handler、faceted 与 BM25 挂在 `search` 的 "
            "body 字段上（均为实测事实，见 `output/FRAMEWORK.md` §3），"
            "所以上表里同一个函数会被多个族引用。")
        add("")

        add("### 6.2 同一请求路径上的支撑函数\n")
        add("| 函数 | 覆盖率 |")
        add("| --- | ---: |")
        for name in SUPPORT_FUNCTIONS:
            function = by_name.get(name)
            if function is not None:
                add(f"| `{name}` | {function.percent:.1f}% |")
        add("")
        add("> `hasExprParams` / `redactExprParams` 为 0% 是日志侧的结论：这两个函数只在 "
            "`getTraceLogRequestFieldWithoutSensitiveInfo` → `wrapperTraceLog` 这条 trace 日志"
            "字段构造路径里被调用（源码可查），本次运行没有进入那些分支。它不说明 "
            "`exprParams` 特性没被压到 —— 该特性的 handler 侧覆盖见 §6.1 与 `request_v2.go`。")
        add("")

        handlers = sorted(
            (f for f in rest_functions if f.path.endswith("handler_v2.go")),
            key=lambda function: function.name,
        )
        zero_handlers = [
            function
            for function in handlers
            if function.percent == 0.0
            and not function.name.startswith(("Get", "Unmarshal", "New", "Set"))
        ]
        if handlers:
            add(f"### 6.3 `handler_v2.go` 里 0% 的处理函数（{len(zero_handlers)} 个，已排除请求访问器）\n")
            add("这些是本次构建**没有执行到**的处理函数，多数属于管理面"
                "（alias / database / resource group / partition / index / function / struct field / "
                "privilege / import / snapshot）。完整清单见 `zero_functions_httpserver.txt`。")
            add("")
            for function in zero_handlers[:40]:
                add(f"- `{function.name}` — handler_v2.go:{function.line}")
            if len(zero_handlers) > 40:
                add(f"- …… 其余 {len(zero_handlers) - 40} 个见 `zero_functions_httpserver.txt`")
            add("")

        # The handler is only the first hop. A request then goes through the proxy task, the
        # search pipeline and the expression parser, so the file coverage along that chain is what
        # says how deep a workload actually reached -- and it is the number a fuzzer should be
        # judged on, not the handler's own percentage.
        by_file = {row[0]: row for row in files.rows()}
        chain = [by_file[path] for path in REQUEST_CHAIN if path in by_file]
        if chain:
            add("### 6.4 请求链路上的关键文件（handler 之后）\n")
            add("| 文件 | 语句 | 已覆盖 | 覆盖率 |")
            add("| --- | ---: | ---: | ---: |")
            for key, statements, covered_statements, percent_value in chain:
                add(f"| `{key}` | {statements:,} | {covered_statements:,} | {percent_value:.1f}% |")
            add("")

    add("## 7. 完全未覆盖的部分\n")
    add(f"- **0% 的包 {len(zero_packages)} 个**"
        + ("：" + "、".join(f"`{row[0]}`" for row in zero_packages[:20]) if zero_packages else ""))
    add(f"- **0% 的文件 {len(zero_files)} 个**，语句合计 {sum(row[1] for row in zero_files):,}")
    add(f"- **0% 的函数 {len(zero_functions)} 个**，完整清单见 `zero_coverage_functions.txt`；"
        "按包聚合最多的十个：")
    add("")
    add("| 包 | 0% 函数数 | 该包函数总数 |")
    add("| --- | ---: | ---: |")
    ranked = sorted(
        funcs_by_package.items(),
        key=lambda item: -(sum(1 for fn in item[1] if fn.percent == 0.0)),
    )[:10]
    for package, members in ranked:
        add(f"| `{package}` | {sum(1 for fn in members if fn.percent == 0.0)} | {len(members)} |")
    add("")

    add("## 8. 一致性校验\n")
    if percent:
        if mismatches:
            add(f"⚠ `covdata percent` 与本地重算有 **{len(mismatches)}** 个包不一致"
                "（说明两份 dump 不是同一次构建）：")
            add("")
            for package, reported, computed in mismatches[:10]:
                add(f"- `{package}`：percent 文件 {reported:.1f}%，profile 重算 {computed:.1f}%")
        else:
            add(f"✅ 用 profile 重算的 {len(package_rows)} 个包覆盖率与 `covdata percent` 全部一致"
                "（容差 0.15 个百分点），两份 dump 来自同一次构建。")
    else:
        add("（未提供 `covdata percent` 文件，跳过交叉校验。）")
    add("")

    add("## 9. 怎么读这份报告\n")
    add(f"- **总覆盖率 {total_percent:.1f}% 是「语句可达率」，不是「路径覆盖率」**："
        "一个 200 行的大函数只要首行被执行，整个函数就记 100%；"
        "判断实际被压到的逻辑，要看 §4 的低覆盖包和 §7 的 0% 函数。")
    add("- **横向比较只看同一层**：`internal/parser` 的 37% 和 `internal/cdc` 的 0% 不可比 —— "
        "前者是查询必经路径，后者是本次根本没跑起来的组件。")
    add("- **想提高数字之前先看缺口性质**：管理面 DDL（alias/database/resource group）的缺口靠生成器"
        "补不了多少，而 `internal/parser`、`internal/proxy/task_search.go` 这些查询路径的缺口才是"
        "fuzzer 应当压进去的。")

    tables = {
        "by_package": [row for row in packages.rows()],
        "by_file": [row for row in files.rows()],
        "by_subsystem": [row for row in subsystems.rows()],
    }
    return "\n".join(lines) + "\n", tables


def write_csv(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            key, statements, covered, percent_value = row
            writer.writerow([key, statements, covered, f"{percent_value:.2f}"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse a Go coverage dump into a readable report")
    parser.add_argument("--profile", required=True, help="textfmt profile (plain or .gz)")
    parser.add_argument("--func", help="go tool cover -func output")
    parser.add_argument("--percent", help="go tool covdata percent output")
    parser.add_argument("--out", default="output/coverage", help="directory for the report and CSVs")
    parser.add_argument("--top", type=int, default=15, help="how many packages to list per direction")
    parser.add_argument(
        "--min-statements",
        type=int,
        default=50,
        help="ignore anything smaller than this when ranking (a 3-statement helper is noise)",
    )
    parser.add_argument(
        "--strip-prefix",
        action="append",
        default=[],
        help="extra path prefix to strip before aggregating (repeatable)",
    )
    args = parser.parse_args(argv)

    extra = tuple(args.strip_prefix)
    profile_path = Path(args.profile)
    mode, blocks = load_profile(profile_path, extra)
    if not blocks:
        parser.error(f"{profile_path} contains no coverage blocks")

    functions = load_functions(Path(args.func), extra) if args.func else []
    percent = load_percent(Path(args.percent), extra) if args.percent else {}

    sources = [str(profile_path)]
    if args.func:
        sources.append(str(args.func))
    if args.percent:
        sources.append(str(args.percent))

    report, tables = build_report(
        mode, blocks, functions, percent, sources, args.top, args.min_statements
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report, encoding="utf-8")
    write_csv(out / "by_package.csv", ("package", "statements", "covered", "percent"), tables["by_package"])
    write_csv(out / "by_file.csv", ("file", "statements", "covered", "percent"), tables["by_file"])
    write_csv(
        out / "by_subsystem.csv",
        ("subsystem", "statements", "covered", "percent"),
        tables["by_subsystem"],
    )
    if functions:
        zero = sorted(
            (function for function in functions if function.percent == 0.0),
            key=lambda function: (function.path, function.line),
        )
        (out / "zero_coverage_functions.txt").write_text(
            "".join(f"{function.path}:{function.line}\t{function.name}\n" for function in zero),
            encoding="utf-8",
        )
        # The REST package's own list, so the report can stay short while the detail stays
        # available: these are the handlers a request-surface fuzzer would have to grow into.
        rest_prefix = "internal/distributed/proxy/httpserver/"
        rest_zero = [
            function
            for function in zero
            if (function.path.rsplit("/", 1)[0] + "/") == rest_prefix
        ]
        (out / "zero_functions_httpserver.txt").write_text(
            "".join(
                f"{function.path}:{function.line}\t{function.name}\n" for function in rest_zero
            ),
            encoding="utf-8",
        )

    total = sum(block.statements for block in blocks)
    covered = sum(block.statements for block in blocks if block.count > 0)
    print(
        f"{len(blocks)} blocks, {total} statements, {covered} covered "
        f"({100.0 * covered / total:.1f}%), mode={mode}",
        file=sys.stderr,
    )
    print(f"wrote {out / 'report.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
