"""Triage a VDBFuzz `test_report_*.json`: are the failures crashes, or templates?

VDBFuzz reports one result per *template*, and a template's status is only the exit code of its
subprocess. That makes "Failure: 44" easy to misread in both directions: a template that gives up
on a rejection counts as a failure even when the server behaved correctly, and a template that
never reaches the server counts as a success. The triage here is built around the four questions
that separate a finding from an artefact:

* **Is the count the workload?** ``fuzzing_iterations`` is a per-template mutation count, so the
  number of tests is the number of template files, not the value of ``-n``.
* **Does the failure follow the template or the run?** A group whose every recording fails is a
  template/environment mismatch; a failure that appears in one recording out of four is what a
  mutation-driven finding looks like.
* **Did the server stay up?** If tests keep succeeding after a failure, nothing crashed; a real
  crash shows up as the remaining templates failing to connect.
* **What did the template say?** The log tail is the only place the actual response code lives.

``--logs-dir`` is optional: without it the report alone still answers the first three.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

#: A template file name ends with ``_<unix timestamp>_json_test.py``; everything before it names
#: the recorded test (including its parameterisation), which is the unit a systematic failure
#: follows.
RECORDING_SUFFIX = re.compile(r"_\d{10}_json_test\.py$")

#: Lines worth showing from a template log. The fuzzer's own messages carry the response code,
#: and a Python failure carries the exception type.
INTERESTING = re.compile(r"code|error|exception|traceback|failed|panic|refused|timeout", re.IGNORECASE)


def base_name(path: str) -> str:
    name = path.split("/")[-1]
    return RECORDING_SUFFIX.sub("", name)


def load(report: Path) -> dict:
    return json.loads(report.read_text(encoding="utf-8"))


def timing(results: list[dict]) -> dict[str, float]:
    seconds = sorted(result.get("execution_time", 0.0) for result in results)
    if not seconds:
        return {}
    return {
        "min": seconds[0],
        "p50": statistics.median(seconds),
        "p90": seconds[int(len(seconds) * 0.9)],
        "max": seconds[-1],
        "sum": sum(seconds),
    }


def log_tail(path: Path, limit: int = 4) -> list[str]:
    """The last few lines that say something, from one template's log."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    interesting = [line for line in lines if INTERESTING.search(line)]
    chosen = interesting[-limit:] if interesting else lines[-limit:]
    return [line[:200] for line in chosen]


def build(report: dict, logs_dir: Path | None) -> str:
    results = report.get("detailed_results") or []
    summary = report.get("summary") or {}
    failures = [result for result in results if result.get("status") != "success"]

    lines: list[str] = []
    add = lines.append
    add("# VDBFuzz 报告分诊\n")
    add(f"> 由 `scripts/triage_vdbfuzz_report.py` 生成；输入 {len(results)} 条测试结果。\n")

    add("## 1. 这次跑的到底是什么\n")
    add("| 项 | 值 |")
    add("| --- | --- |")
    for key, label in (
        ("fuzzing_iterations", "`-n`（每模板变异轮数）"),
        ("target_url", "目标地址"),
        ("vdb_type", "VDB 类型"),
        ("execution_mode", "执行模式"),
        ("time_limit_minutes", "时间上限（分钟）"),
        ("timestamp", "报告时间"),
    ):
        add(f"| {label} | `{report.get(key)}` |")
    add(f"| 模板数（= Total tests） | {summary.get('total_tests')} |")
    add(f"| 成功 / 失败 / 错误 / 跳过 | {summary.get('success')} / {summary.get('failure')} / "
        f"{summary.get('error')} / {summary.get('skipped')} |")
    add(f"| 总耗时 | {summary.get('total_time', 0):.1f} s |")
    add("")

    add("## 2. 每模板耗时说明工作量的真实量级\n")
    stats = timing(results)
    if stats:
        add(f"- 所有模板耗时合计 **{stats['sum']:.1f} s**；中位数 **{stats['p50']:.3f} s**，"
            f"最长 {stats['max']:.3f} s")
        iterations = report.get("fuzzing_iterations") or 0
        if iterations and stats["p50"] > 0:
            add(f"- 若每个模板真的跑满 {iterations} 轮，则每轮约 "
                f"**{stats['p50'] / iterations * 1e6:.0f} µs** —— "
                "低于本机回环一次 HTTP 往返的常见量级时，说明模板并没有跑满轮数")
        add("- 判定方法：在服务器上 `wc -l <某个模板的 log>` 数实际请求条数，"
            "与本报告里的 `execution_time` 对照")
    add("")

    add("## 3. 失败是「跟着模板走」还是「偶发」\n")
    groups: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        groups[base_name(result.get("file", ""))].append(result)
    failing = {
        name: members
        for name, members in groups.items()
        if any(member.get("status") != "success" for member in members)
    }
    add(f"- 失败模板 **{len(failures)}** 个，落在 **{len(failing)}** 个测试组里")
    systematic = sum(1 for members in failing.values()
                     if all(m.get("status") != "success" for m in members))
    add(f"- 其中 **{systematic}** 个组是「组内全部录制都失败」→ 系统性不兼容，"
        "不是变异撞出来的偶发问题")
    partial = len(failing) - systematic
    add(f"- **{partial}** 个组是部分失败 → 才可能是变异驱动的发现")
    add("")
    add("| 失败/总数 | 组（录制测试名） |")
    add("| ---: | --- |")
    for name, members in sorted(failing.items(), key=lambda item: -len(item[1])):
        failed = sum(1 for member in members if member.get("status") != "success")
        add(f"| {failed}/{len(members)} | {name} |")
    add("")

    add("## 4. 服务端有没有崩\n")
    # A crash shows up as a run of connection failures after the first one; the surviving tests
    # afterwards are the counter-evidence.
    indices = [index for index, result in enumerate(results) if result.get("status") != "success"]
    if indices:
        last_failure = max(indices)
        survivors = [
            result
            for result in results[last_failure + 1 :]
            if result.get("status") == "success"
        ]
        add(f"- 最后一次失败在序号 **{last_failure}**；其之后仍有 **{len(survivors)}** 个模板成功")
        if survivors:
            add("- → 服务端在失败之后继续受理请求，**不是崩溃**（崩溃会让后续模板全部连接失败）")
        else:
            add("- ⚠ 失败之后再没有成功记录：需要检查 Milvus 是否在运行（`ps`/日志尾部）")
        connect_failures = [
            result
            for result in failures
            if any("connect" in str(result.get(key, "")).lower() for key in ("error", "reason"))
        ]
        add(f"- 报告里带连接错误的失败：{len(connect_failures)} 个")
    add("")

    if logs_dir is not None:
        add("## 5. 失败模板的日志尾部\n")
        add("| 测试组 | 日志尾部（节选） |")
        add("| --- | --- |")
        for name, members in sorted(failing.items()):
            for member in members:
                log_name = Path(member.get("log_file", "")).name
                tail = log_tail(logs_dir / log_name) if log_name else []
                joined = " / ".join(line.replace("|", "\\|") for line in tail) or "（日志缺失）"
                add(f"| {name[:48]} | {joined} |")
        add("")
    else:
        add("## 5. 失败模板的日志尾部\n")
        add("未提供 `--logs-dir`，跳过。在服务器上补这一步：")
        add("")
        add("```bash")
        add("python scripts/triage_vdbfuzz_report.py --report <报告>.json --logs-dir output/milvus/logs")
        add("```")
        add("")

    add("## 6. 怎么判断「是不是新 bug」\n")
    add("| 现象 | 属于 | 判据 |")
    add("| --- | --- | --- |")
    add("| 组内全部录制失败、服务端继续正常服务、模板 0.0x s 退出 | 模板/版本不兼容 | 预期拒绝被模板当成失败 |")
    add("| 组内部分录制失败 | 变异驱动的发现，需要复现 | 同一模板换个时间戳就成功 |")
    add("| 失败后所有模板都连不上，Milvus 日志有 panic/stack trace | **崩溃类缺陷** | 服务端进程退出或重启 |")
    add("| 单个模板耗时远超中位数并最终超时 | 挂死类缺陷 | 请求卡死而非被拒 |")
    add("")
    add("崩溃类缺陷只能从 **Milvus 侧**确认，模板侧 rc=1 说明不了：")
    add("")
    add("```bash")
    add("# 在服务器上，按报告的时间窗查服务端日志")
    add("grep -nE 'panic|fatal error|SIGSEGV|stack trace|runtime error' <milvus.log> | head")
    add("journalctl -u milvus --since '2026-11-11 14:28' --until '2026-11-11 14:35' | grep -iE 'panic|fatal' ")
    add("```")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Triage a VDBFuzz test report")
    parser.add_argument("--report", required=True, help="test_report_*.json")
    parser.add_argument("--logs-dir", help="directory holding the per-template *.log files")
    parser.add_argument("--out", help="write the report here instead of stdout")
    args = parser.parse_args(argv)

    report = load(Path(args.report))
    logs_dir = Path(args.logs_dir) if args.logs_dir else None
    text = build(report, logs_dir)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
