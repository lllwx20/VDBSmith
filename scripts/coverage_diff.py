"""Compare two coverage campaigns of the same build, block by block.

Two headline percentages can differ for reasons that have nothing to do with the workloads: a
large package neither tool touches sits in the denominator of both, so a 30% vs 12% gap says
"more statements" but not "which statements". When both profiles come from the same binary the
block key sets are identical, which turns the comparison into a four-way split -- reached by
both, by A only, by B only, by neither -- and that split is the honest answer to "does this tool
reach parts of the server the other does not".

The preconditions are checked rather than assumed: the script reports whether the two dumps
agree on the block set and the statement total, and refuses to claim per-block facts when they
do not (a rebuilt binary moves line numbers, so blocks stop being comparable even though the
package totals still are).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze_go_coverage import (  # noqa: E402
    QUERY_FAMILIES,
    REQUEST_CHAIN,
    SUPPORT_FUNCTIONS,
    Block,
    Function,
    Tally,
    load_functions,
    load_profile,
    package_of,
    subsystem_of,
)

#: Below this many statements a package is not worth ranking: a 4-statement helper moving from 0%
#: to 100% is noise, and listing it pushes the packages that actually moved off the page.
MIN_STATEMENTS = 100


def index_blocks(blocks: list[Block]) -> dict[tuple[str, str, str], Block]:
    """Key every block by (file, start, end) so two runs can be set-differenced."""
    return {(block.path, block.start, block.end): block for block in blocks}


def split_blocks(
    index_a: dict[tuple[str, str, str], Block],
    index_b: dict[tuple[str, str, str], Block],
) -> tuple[list[Block], list[Block], list[Block]]:
    """The (both, only A, only B) split of the blocks either campaign hit.

    A key present on one side only is possible when the two dumps came from different builds; it
    is still reported, because such a block is by definition reached by one campaign and not the
    other.
    """
    both: list[Block] = []
    only_a: list[Block] = []
    only_b: list[Block] = []
    for key in set(index_a) & set(index_b):
        left, right = index_a[key], index_b[key]
        if left.count > 0 and right.count > 0:
            both.append(left)
        elif left.count > 0:
            only_a.append(left)
        elif right.count > 0:
            only_b.append(right)
    for key in set(index_a) - set(index_b):
        if index_a[key].count > 0:
            only_a.append(index_a[key])
    for key in set(index_b) - set(index_a):
        if index_b[key].count > 0:
            only_b.append(index_b[key])
    return both, only_a, only_b


def statements(blocks) -> int:
    return sum(block.statements for block in blocks)


def covered(blocks) -> int:
    return sum(block.statements for block in blocks if block.count > 0)


def tally(blocks: list[Block]) -> tuple[Tally, Tally, Tally]:
    packages, files, subsystems = Tally(), Tally(), Tally()
    for block in blocks:
        packages.add(package_of(block.path), block.statements, block.count)
        files.add(block.path, block.statements, block.count)
        subsystems.add(subsystem_of(block.path), block.statements, block.count)
    return packages, files, subsystems


def merge_tallies(left: Tally, right: Tally) -> dict[str, tuple[int, int, int, int]]:
    """Per-key (statements, covered) from both campaigns, for the keys either side knows."""
    merged: dict[str, tuple[int, int, int, int]] = {}
    for key in set(left.statements) | set(right.statements):
        merged[key] = (
            left.statements.get(key, 0),
            left.covered.get(key, 0),
            right.statements.get(key, 0),
            right.covered.get(key, 0),
        )
    return merged


def percent(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


def delta_rows(
    merged: dict[str, tuple[int, int, int, int]],
    a_label: str,
    b_label: str,
    min_statements: int = 0,
) -> list[tuple]:
    """Rows sorted by how many statements the first campaign reached that the second did not."""
    rows = []
    for key, (a_stmts, a_cov, b_stmts, b_cov) in merged.items():
        if a_stmts < min_statements and b_stmts < min_statements:
            continue
        a_pct, b_pct = percent(a_cov, a_stmts), percent(b_cov, b_stmts)
        rows.append(
            (
                key,
                a_stmts,
                a_cov,
                round(a_pct, 1),
                b_stmts,
                b_cov,
                round(b_pct, 1),
                round(a_pct - b_pct, 1),
                a_cov - b_cov,
            )
        )
    return sorted(rows, key=lambda row: -row[8])


def delta_table(rows: list[tuple], a_label: str, b_label: str, limit: int, positive: bool) -> list[str]:
    selected = [row for row in rows if (row[8] > 0 if positive else row[8] < 0)][:limit]
    if not selected:
        return ["（无）", ""]
    lines = [
        f"| 对象 | 语句 | {a_label} 覆盖 | {a_label} | {b_label} 覆盖 | {b_label} | Δpt | Δ语句 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, a_stmts, a_cov, a_pct, b_stmts, b_cov, b_pct, delta_pct, delta_stmts in selected:
        lines.append(
            f"| `{key}` | {a_stmts:,} | {a_cov:,} | {a_pct:.1f}% | {b_cov:,} | {b_pct:.1f}% "
            f"| {delta_pct:+.1f} | {delta_stmts:+,} |"
        )
    lines.append("")
    return lines


def function_map(functions: list[Function]) -> dict[tuple[str, str], Function]:
    """Functions keyed by (package, name): Go reuses short names across packages."""
    return {(package_of(function.path), function.name): function for function in functions}


def diagnose(
    funcs_a: list[Function],
    funcs_b: list[Function],
    only_b_statements: int,
    a_label: str,
    b_label: str,
) -> list[str]:
    """Signals that a low percentage may mean "no workload", not "shallow workload".

    A campaign that touched nothing but the server's own startup paths still produces a
    non-zero total: boot, load and the background coordinators cover a quarter of the tree on
    their own. Comparing that number against a query workload's number is not a comparison of
    two tools, so the suspicious shapes are stated up front rather than left in the tables for
    the reader to notice.
    """
    notes: list[str] = []
    dql = "internal/proxy/dql"
    rest_package = "internal/distributed/proxy/httpserver"

    dql_a = sum(1 for function in funcs_a if package_of(function.path).startswith(dql) and function.percent > 0)
    dql_b = sum(1 for function in funcs_b if package_of(function.path).startswith(dql) and function.percent > 0)
    if dql_a and not dql_b:
        notes.append(
            f"**{b_label} 没有进入 DQL 层**：`{dql}` 下有 {dql_a} 个函数在 {a_label} 中命中，"
            f"在 {b_label} 中为 **0** —— 整个搜索/查询任务链一次都没执行。"
        )

    map_b = function_map(funcs_b)
    hit_handlers = [
        name
        for _, _, name, _ in QUERY_FAMILIES
        if (rest_package, name) in map_b and map_b[(rest_package, name)].percent > 0
    ]
    if not hit_handlers:
        notes.append(
            f"**{b_label} 的七个查询族 handler 全部 0%**：`search` / `query` / `advancedSearch` / "
            "`runAnalyzer` 一个都没有执行，说明这次测量里没有请求到达 REST v2 查询端点。"
        )

    if only_b_statements == 0:
        notes.append(
            f"**{b_label} 的覆盖是 {a_label} 的真子集**（独有命中 0 条语句）。"
            "两种解释：要么两次测量共用同一段启动过程而 B 只多跑了负载之外的零请求，"
            "要么 B 的数据是在没有负载的时间窗里采的。先排除后者，再谈覆盖率差距。"
        )

    if notes:
        notes.append(
            "一条 1 分钟可做的判定：在跑被测工具时，服务端应能在同一时间窗内看到请求。"
            f"用 `ls -l $GOCOVERDIR_B` 看 `covcounters.*` 的写入时间是否落在工具运行期间，"
            "并确认工具连的 `host:port` 就是这套 `-cover` 构建（REST 端口不一定是 gRPC 的 19530）。"
        )
    return notes


def build(
    mode_a: str,
    blocks_a: list[Block],
    mode_b: str,
    blocks_b: list[Block],
    funcs_a: list[Function],
    funcs_b: list[Function],
    a_label: str,
    b_label: str,
    top: int,
) -> tuple[str, dict[str, list[tuple]]]:
    index_a, index_b = index_blocks(blocks_a), index_blocks(blocks_b)
    keys_a, keys_b = set(index_a), set(index_b)
    same_build = keys_a == keys_b and statements(blocks_a) == statements(blocks_b)

    total = statements(blocks_a)
    a_cov, b_cov = covered(blocks_a), covered(blocks_b)
    both, only_a, only_b = split_blocks(index_a, index_b)
    neither = [
        index_a[key]
        for key in keys_a
        if index_a[key].count == 0 and index_b.get(key, index_a[key]).count == 0
    ]

    both_stmts, only_a_stmts, only_b_stmts = statements(both), statements(only_a), statements(only_b)
    union_stmts = both_stmts + only_a_stmts + only_b_stmts

    packages_a, files_a, subsystems_a = tally(blocks_a)
    packages_b, files_b, subsystems_b = tally(blocks_b)
    package_rows = delta_rows(merge_tallies(packages_a, packages_b), a_label, b_label, MIN_STATEMENTS)
    file_rows = delta_rows(merge_tallies(files_a, files_b), a_label, b_label, MIN_STATEMENTS)
    subsystem_rows = delta_rows(merge_tallies(subsystems_a, subsystems_b), a_label, b_label, 0)

    lines: list[str] = []
    add = lines.append
    add(f"# 覆盖率对比：{a_label} vs {b_label}\n")
    add("> 由 `scripts/coverage_diff.py` 生成；块级差集要求两次 profile 来自**同一个二进制**。\n")

    notes = diagnose(funcs_a, funcs_b, only_b_stmts, a_label, b_label)
    if notes:
        add("## ⚠ 可信度诊断（先读）\n")
        for note in notes:
            add(f"- {note}")
        add("")
        add("> 下面所有数字在没有排除上述情况前，只能读作「本次测量窗口内有多少代码被执行」，"
            "不能读作「工具 A 与工具 B 的能力差距」。")
        add("")

    add("## 0. 结论\n")
    add(f"- {a_label}：**{percent(a_cov, total):.1f}%**（{a_cov:,}/{total:,} 语句）")
    add(f"- {b_label}：**{percent(b_cov, total):.1f}%**（{b_cov:,}/{total:,} 语句）")
    add(f"- 差距 **{percent(a_cov, total) - percent(b_cov, total):+.1f} 个百分点**，"
        f"绝对差 **{a_cov - b_cov:+,} 条语句**")
    if same_build:
        add(f"- 两者**都命中**的语句 {both_stmts:,}；"
            f"**只有 {a_label}** 命中 {only_a_stmts:,}；**只有 {b_label}** 命中 {only_b_stmts:,}")
        add(f"- 覆盖率集合的 Jaccard 相似度 **{percent(both_stmts, union_stmts):.1f}%**"
            "（越低说明两个工具打的是不同的代码区域，而不是同一个区域里深浅不同）")
    else:
        add("- ⚠ 两份 profile 的块集合不一致（见 §1），**不能**按块做差集，下面只有包级对比有效。")
    add("")

    add("## 1. 前提校验\n")
    add(f"- profile 模式：{a_label} `mode: {mode_a}`，{b_label} `mode: {mode_b}`")
    add(f"- 块数：{len(blocks_a):,} vs {len(blocks_b):,}；语句总数：{total:,} vs {statements(blocks_b):,}")
    if same_build:
        add("- ✅ 块键集合与语句总数完全一致 → 同一个二进制，块级差集有效")
    else:
        add(f"- ❌ 块键只在 {a_label} 出现 {len(keys_a - keys_b):,} 个、只在 {b_label} 出现 "
            f"{len(keys_b - keys_a):,} 个 → 不是同一构建（改过源码或重编），"
            "行号可能已移动，块级结论不可用")
    add("")

    add("## 2. 总览\n")
    add("| 指标 | " + a_label + " | " + b_label + " |")
    add("| --- | ---: | ---: |")
    add(f"| 覆盖语句 | {a_cov:,} | {b_cov:,} |")
    add(f"| 总覆盖率 | {percent(a_cov, total):.1f}% | {percent(b_cov, total):.1f}% |")
    add(f"| 未覆盖语句 | {total - a_cov:,} | {total - b_cov:,} |")
    if funcs_a and funcs_b:
        zero_a = sum(1 for function in funcs_a if function.percent == 0.0)
        zero_b = sum(1 for function in funcs_b if function.percent == 0.0)
        add(f"| 函数数 | {len(funcs_a):,} | {len(funcs_b):,} |")
        add(f"| 0% 函数 | {zero_a:,} | {zero_b:,} |")
    add("")

    if same_build:
        add("## 3. 块级四象限\n")
        add("| 分类 | 语句数 | 占全部语句 |")
        add("| --- | ---: | ---: |")
        add(f"| 两者都命中 | {both_stmts:,} | {percent(both_stmts, total):.1f}% |")
        add(f"| 只有 {a_label} 命中 | {only_a_stmts:,} | {percent(only_a_stmts, total):.1f}% |")
        add(f"| 只有 {b_label} 命中 | {only_b_stmts:,} | {percent(only_b_stmts, total):.1f}% |")
        add(f"| 两者都未命中 | {statements(neither):,} | {percent(statements(neither), total):.1f}% |")
        add("")

    add("## 4. 按子系统\n")
    add(f"| 子系统 | 语句 | {a_label} | {b_label} | Δpt |")
    add("| --- | ---: | ---: | ---: | ---: |")
    for key, a_stmts, a_cov_row, a_pct, b_stmts, b_cov_row, b_pct, delta_pct, _ in sorted(
        subsystem_rows, key=lambda row: -row[1]
    ):
        add(f"| `{key}` | {a_stmts:,} | {a_pct:.1f}% | {b_pct:.1f}% | {delta_pct:+.1f} |")
    add("")

    add(f"## 5. {a_label} 多覆盖的包（前 {top}）\n")
    lines.extend(delta_table(package_rows, a_label, b_label, top, positive=True))
    add(f"## 6. {b_label} 多覆盖的包（前 {top}）\n")
    lines.extend(delta_table(package_rows, a_label, b_label, top, positive=False))

    rest_prefix = "internal/distributed/proxy/httpserver/"
    rest_a = [row for row in files_a.rows() if row[0].startswith(rest_prefix)]
    rest_b = [row for row in files_b.rows() if row[0].startswith(rest_prefix)]
    rest_a_stmts, rest_a_cov = sum(row[1] for row in rest_a), sum(row[2] for row in rest_a)
    rest_b_stmts, rest_b_cov = sum(row[1] for row in rest_b), sum(row[2] for row in rest_b)

    add("## 7. REST 请求面\n")
    add(f"`{rest_prefix}` 合计：{a_label} **{percent(rest_a_cov, rest_a_stmts):.1f}%**"
        f"（{rest_a_cov:,}/{rest_a_stmts:,}） vs {b_label} **{percent(rest_b_cov, rest_b_stmts):.1f}%**"
        f"（{rest_b_cov:,}/{rest_b_stmts:,}）\n")

    if funcs_a and funcs_b:
        map_a, map_b = function_map(funcs_a), function_map(funcs_b)
        rest_package = rest_prefix.rstrip("/")

        def rest_function(name: str) -> tuple[float | None, float | None]:
            left = map_a.get((rest_package, name))
            right = map_b.get((rest_package, name))
            return (
                None if left is None else left.percent,
                None if right is None else right.percent,
            )

        add("### 7.1 七个查询族的 handler\n")
        add(f"| 查询族 | handler | {a_label} | {b_label} | Δpt |")
        add("| --- | --- | ---: | ---: | ---: |")
        for family, _, function_name, _ in QUERY_FAMILIES:
            left, right = rest_function(function_name)
            if left is None and right is None:
                continue
            delta = "—" if left is None or right is None else f"{left - right:+.1f}"
            add(
                f"| {family} | `{function_name}` | "
                f"{'—' if left is None else f'{left:.1f}%'} | "
                f"{'—' if right is None else f'{right:.1f}%'} | {delta} |"
            )
        add("")
        add("### 7.2 请求路径上的支撑函数\n")
        add(f"| 函数 | {a_label} | {b_label} | Δpt |")
        add("| --- | ---: | ---: | ---: |")
        for name in SUPPORT_FUNCTIONS:
            left, right = rest_function(name)
            if left is None and right is None:
                continue
            delta = "—" if left is None or right is None else f"{left - right:+.1f}"
            add(
                f"| `{name}` | {'—' if left is None else f'{left:.1f}%'} "
                f"| {'—' if right is None else f'{right:.1f}%'} | {delta} |"
            )
        add("")

    by_file_a = {row[0]: row for row in files_a.rows()}
    by_file_b = {row[0]: row for row in files_b.rows()}
    chain = [path for path in REQUEST_CHAIN if path in by_file_a or path in by_file_b]
    if chain:
        add("### 7.3 请求链路（handler 之后）\n")
        add(f"| 文件 | 语句 | {a_label} | {b_label} | Δpt |")
        add("| --- | ---: | ---: | ---: | ---: |")
        for path in chain:
            left = by_file_a.get(path)
            right = by_file_b.get(path)
            a_pct = percent(left[2], left[1]) if left else 0.0
            b_pct = percent(right[2], right[1]) if right else 0.0
            add(
                f"| `{path}` | {left[1] if left else right[1]:,} | {a_pct:.1f}% "
                f"| {b_pct:.1f}% | {a_pct - b_pct:+.1f} |"
            )
        add("")

    if same_build:
        only_a_files = Counter()
        for block in only_a:
            only_a_files[block.path] += block.statements
        only_b_files = Counter()
        for block in only_b:
            only_b_files[block.path] += block.statements
        add("## 8. 独有覆盖分布\n")
        add(f"- {a_label} 独有命中的**文件** {len(only_a_files):,} 个，"
            f"{b_label} 独有命中的**文件** {len(only_b_files):,} 个")
        if only_b_files:
            add(f"- {b_label} 命中了 {a_label} 完全没有触达的文件 "
                f"{sum(1 for path in only_b_files if path not in only_a_files):,} 个")
        add("")
        add("完整清单见 `only_a_blocks.txt` / `only_b_blocks.txt`（块级）。")
        add("")

    add("## 9. 怎么读\n")
    add("- **百分比差距先看分母**：两个工具跑的是同一个二进制、同一套数据，分母相同，"
        "所以 30.6% vs 12.5% 是可比差距；但若两次的数据准备不同，准备阶段本身的覆盖也会进分母。")
    add("- **Jaccard 比绝对差更有信息**：相似度低说明两个工具压的是**不同区域**；"
        "相似度高而覆盖率差很多，说明一个工具在同一区域里压得更深。")
    add("- **只看 Δ 大的包**：一个 26k 语句的子系统涨 1 个点就是 260 条语句，"
        "比一百个小包各自涨几个点更能说明问题。")

    tables = {
        "package": package_rows,
        "file": file_rows,
        "subsystem": subsystem_rows,
    }
    return "\n".join(lines) + "\n", tables


def write_rows(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_blocks(path: Path, blocks: list[Block]) -> None:
    ordered = sorted(blocks, key=lambda block: (block.path, block.start))
    path.write_text(
        "".join(f"{block.path}:{block.start},{block.end}\t{block.statements}\n" for block in ordered),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two coverage campaigns of one build")
    parser.add_argument("--a", required=True, help="profile of campaign A (plain or .gz)")
    parser.add_argument("--b", required=True, help="profile of campaign B (plain or .gz)")
    parser.add_argument("--a-func", help="go tool cover -func dump of campaign A")
    parser.add_argument("--b-func", help="go tool cover -func dump of campaign B")
    parser.add_argument("--a-label", default="A")
    parser.add_argument("--b-label", default="B")
    parser.add_argument("--out", default="output/coverage")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args(argv)

    mode_a, blocks_a = load_profile(Path(args.a))
    mode_b, blocks_b = load_profile(Path(args.b))
    funcs_a = load_functions(Path(args.a_func)) if args.a_func else []
    funcs_b = load_functions(Path(args.b_func)) if args.b_func else []

    report, tables = build(
        mode_a, blocks_a, mode_b, blocks_b, funcs_a, funcs_b, args.a_label, args.b_label, args.top
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.md").write_text(report, encoding="utf-8")
    header = (
        "key",
        f"{args.a_label}_statements",
        f"{args.a_label}_covered",
        f"{args.a_label}_percent",
        f"{args.b_label}_statements",
        f"{args.b_label}_covered",
        f"{args.b_label}_percent",
        "delta_percent_points",
        "delta_statements",
    )
    write_rows(out / "delta_by_package.csv", header, tables["package"])
    write_rows(out / "delta_by_file.csv", header, tables["file"])
    write_rows(out / "delta_by_subsystem.csv", header, tables["subsystem"])

    index_a, index_b = index_blocks(blocks_a), index_blocks(blocks_b)
    _, only_a, only_b = split_blocks(index_a, index_b)
    write_blocks(out / "only_a_blocks.txt", only_a)
    write_blocks(out / "only_b_blocks.txt", only_b)

    print(
        f"{args.a_label}: {covered(blocks_a)} stmts | {args.b_label}: {covered(blocks_b)} stmts "
        f"| total {statements(blocks_a)}",
        file=sys.stderr,
    )
    print(f"wrote {out / 'comparison.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
