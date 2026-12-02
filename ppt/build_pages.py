"""Build the 9-page VDBSmith one-on-one deck and script.

Story: wanted metamorphic testing -> needed reliable query generation -> made
generation solid -> parameter space was small, so covered more search types ->
it became a fuzz tool. Flow is split over three pages; coverage has a measured
table (29.1% profile) and a comparison table. There is no closing slide.

The PPTD converter drops paragraph line spacing and horizontal alignment, so
each visual line is placed as its own text element.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "vdbsmith-brief"
PAGES = PROJECT / "pages"
SCRIPT_PATH = ROOT.parent / "VDBSmith-一对一讲稿-20261119.md"

INK = "#17233A"
BODY = "#344054"
SOFT = "#475467"
MUTED = "#667085"
MUTED2 = "#8A94A6"
FAINT = "#98A2B3"
LINE = "#E4E9F0"
WASH = "#F5F7FA"
BLUE = "#2F6FE4"
BLUE_D = "#1E4FB8"
BLUE_WASH = "#ECF2FD"
TEAL = "#0F766E"
ORANGE = "#C2410C"
GREEN_WASH = "#E6F4F1"
ORANGE_WASH = "#FDF0E7"
FONT = "{latin: Arial, ea: Microsoft YaHei, mac: PingFang SC, win: Microsoft YaHei}"

TOTAL = 9


def q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("\\/", "/")


class Page:
    def __init__(self, kind: str = "content", bg: str = "#FFFFFF", notes: str = "") -> None:
        self.kind = kind
        self.bg = bg
        self.notes = notes
        self.items: list[str] = []

    def rect(self, eid, x, y, w, h, fill, border=None):
        border = border or fill
        border_w = 1 if border != fill else 0
        self.items.append(
            "\n".join(
                [
                    f"  - elementId: {eid}",
                    "    elementType: shape",
                    f"    bounds: [{x}, {y}, {w}, {h}]",
                    "    shapeName: rect",
                    f"    fill: {{type: solid, color: {q(fill)}}}",
                    f"    border: {{width: {border_w}, color: {q(border)}}}",
                ]
            )
        )

    def text(self, eid, x, y, w, h, s, size=10.5, color=BODY, bold=False):
        style = [f"      fontFamily: {FONT}", f"      fontSize: {size}"]
        if bold:
            style.append("      bold: true")
        style.append(f"      color: {q(color)}")
        if "\n" in s:
            text_block = "      text: |-\n" + "\n".join(f"        {line}" for line in s.split("\n"))
            self.items.append(
                "\n".join([f"  - elementId: {eid}", "    elementType: text", f"    bounds: [{x}, {y}, {w}, {h}]", "    content:", text_block] + style)
            )
        else:
            self.items.append(
                "\n".join(
                    [f"  - elementId: {eid}", "    elementType: text", f"    bounds: [{x}, {y}, {w}, {h}]", "    content:", f"      text: {q(s)}"] + style
                )
            )

    def render(self) -> str:
        head = [f"pageType: {self.kind}", f"background: {{type: solid, color: {q(self.bg)}}}"]
        if self.notes:
            if "\n" in self.notes:
                head.append("notes: |-")
                head.extend(f"  {line}" if line else "" for line in self.notes.split("\n"))
            else:
                head.append(f"notes: {q(self.notes)}")
        head.append("elements:")
        return "\n".join(head + self.items) + "\n"


def header(p: Page, kicker: str, title: str, number: int) -> None:
    p.text("kicker", 64, 38, 620, 14, kicker, 10.5, BLUE, bold=True)
    p.text("title", 64, 56, 832, 38, title, 26, INK, bold=True)
    p.rect("rule", 64, 102, 832, 1, LINE)
    p.rect("footerRule", 64, 498, 832, 1, LINE)
    p.text("footerLeft", 64, 506, 400, 14, "VDBSmith · querygen-framework", 9.5, MUTED2)
    p.text("footerRight", 856, 506, 40, 14, f"{number:02d} / {TOTAL:02d}", 9.5, MUTED2)


# ---------------------------------------------------------------------------------------
# 01 · cover
# ---------------------------------------------------------------------------------------
def build_cover(script: str) -> Page:
    p = Page(kind="cover", bg="#101A2B", notes=script)
    p.rect("topBand", 0, 0, 960, 4, BLUE)
    p.text("kicker", 64, 96, 620, 16, "项目沟通 · 2026-11-19", 11, "#8FA7CC", bold=True)
    p.text("titleEn", 64, 120, 640, 56, "VDBSmith", 44, "#FFFFFF", bold=True)
    p.text("titleZh", 64, 180, 820, 42, "向量数据库查询面的 fuzz 工具", 25, "#DCE6F5")
    p.text(
        "subtitle",
        64,
        252,
        780,
        52,
        "从“做一次蜕变测试”出发，\n最后长成一个可复现的查询面 fuzz 工具。",
        14,
        "#A9BBD8",
    )
    p.rect("accentRule", 64, 342, 96, 3, BLUE)
    p.text("meta", 64, 364, 800, 24, "Milvus REST v2 · 查询生成 + 自一致性判定 · 七个查询族", 11.5, "#7F93B3")
    p.text("footerLeft", 64, 496, 500, 14, "querygen-framework · VDBSmith", 10, "#5E7298")
    p.text("footerRight", 796, 496, 100, 14, "沟通稿 · 9 页", 10, "#5E7298")
    return p


# ---------------------------------------------------------------------------------------
# 02 · evolution
# ---------------------------------------------------------------------------------------
def build_evolution(script: str) -> Page:
    p = Page(notes=script)
    header(p, "01 · 演进", "起点是蜕变测试，落点是一个 fuzz 工具", 2)
    stages = [
        ("01", "想做蜕变测试", "同义查询，结果应当一致"),
        ("02", "先做查询生成", "没有可靠输入，就无从等价"),
        ("03", "把生成做完善", "边界、随机、可复现"),
        ("04", "覆盖更多搜索", "参数空间有限，就扩类型"),
        ("05", "成为 fuzz 工具", "生成、执行、判定、反馈"),
    ]
    for i, (num, label, sub) in enumerate(stages):
        x = 64 + i * 170
        final = i == 4
        p.rect(f"stage{i + 1}Bg", x, 150, 150, 130, BLUE_WASH if final else WASH)
        p.text(f"stage{i + 1}Num", x + 16, 164, 60, 24, num, 18, BLUE_D if final else BLUE, bold=True)
        p.text(f"stage{i + 1}Label", x + 16, 196, 122, 24, label, 13.5, INK, bold=True)
        p.text(f"stage{i + 1}Sub", x + 16, 226, 122, 44, sub, 9.5, MUTED)
        if i < 4:
            p.text(f"stage{i + 1}Arrow", x + 151, 204, 18, 20, "→", 12, "#98A6BE")
    p.text(
        "narrative1",
        64,
        312,
        832,
        24,
        "每一步都不是重做，而是补上上一阶段缺的能力：想验证等价 → 先有可靠查询 → 再把生成做扎实。",
        11.5,
        SOFT,
    )
    p.text(
        "narrative2",
        64,
        336,
        832,
        24,
        "参数空间有限，就转向更多搜索类型；闭环跑通之后，它自然成了一个 fuzz 工具。",
        11.5,
        SOFT,
    )
    p.rect("nowBg", 64, 388, 832, 54, BLUE_WASH)
    p.rect("nowBar", 64, 388, 4, 54, BLUE)
    p.text("nowText", 86, 404, 790, 22, "现在的形态：可复现、可判定、可回归的查询面 fuzz 工具。", 12, "#2F5FA8", bold=True)
    return p


# ---------------------------------------------------------------------------------------
# 03 · flow 1: run lifecycle
# ---------------------------------------------------------------------------------------
def build_flow_run(script: str) -> Page:
    p = Page(notes=script)
    header(p, "02 · 运行流程（一）", "一次运行：准备、画像、fuzz、清理", 3)
    cards = [
        ("①", "准备", ["建集合：seed 派生", "schema 变体可选", "灌数、建索引、load", "集合名可复现"], WASH),
        ("②", "画像", ["count(*) 校准行数", "逐列取值与频次", "文本 token → ids", "给判定提供基线"], WASH),
        ("③", "fuzz", ["按 rate 抽族与轴", "逐条执行与判定", "失败样本归档", "按配置控制占比"], BLUE_WASH),
        ("④", "清理", ["finally 删除集合", "Ctrl-C 也会清理", "--scene-sweep 收残留", "现场可恢复"], WASH),
    ]
    for i, (num, label, lines, fill) in enumerate(cards):
        x = 64 + i * 212
        p.rect(f"card{i + 1}Bg", x, 130, 196, 200, fill)
        p.text(f"card{i + 1}Num", x + 18, 146, 20, 24, num, 18, BLUE_D if i == 2 else BLUE, bold=True)
        p.text(f"card{i + 1}Label", x + 18, 176, 160, 28, label, 15, INK, bold=True)
        for j, line in enumerate(lines):
            p.text(f"card{i + 1}Line{j + 1}", x + 18, 210 + j * 28, 160, 26, line, 9.5, SOFT)
    p.rect("bandBg", 64, 356, 832, 50, WASH)
    p.text("bandLeft", 84, 370, 420, 18, "查询面 + 管理面共用一条通道", 10.5, INK, bold=True)
    p.rect("bandDivider", 536, 368, 1, 26, LINE)
    p.text("bandRight", 556, 370, 320, 18, "10,000 条实跑：0 失败 / 0 违规", 10.5, TEAL, bold=True)
    p.text("outNote", 64, 424, 832, 18, "每次运行归档 summary / failures / outcomes；失败样本带完整请求，可直接复现。", 10, MUTED)
    return p


# ---------------------------------------------------------------------------------------
# 04 · flow 2: generation and adaptation
# ---------------------------------------------------------------------------------------
def build_flow_generate(script: str) -> Page:
    p = Page(notes=script)
    header(p, "02 · 运行流程（二）", "一个请求：先生成，再适配和执行", 4)

    p.rect("genBg", 64, 130, 396, 270, WASH)
    p.text("genHead", 84, 148, 350, 20, "生成：抽族、抽轴、抽参数", 12.5, INK, bold=True)
    gen = [
        "20 个可调度维度：族、filter、offset、nq、参数、聚合、文本",
        "4 个 phase：valid / boundary / invalid / random",
        "query_id 由内容派生；同 seed 同查询",
        "rate=0 的族不消耗随机流",
        "mutation 记录 parent_id，保留演化链",
    ]
    for i, line in enumerate(gen):
        p.text(f"gen{i + 1}", 84, 184 + i * 42, 356, 40, line, 11, SOFT)

    p.rect("adaptBg", 492, 130, 404, 270, WASH)
    p.text("adaptHead", 512, 148, 370, 20, "适配与执行：先约束，再渲染", 12.5, INK, bold=True)
    adapt = [
        "Vocabulary 声明后端接受范围：top-k、offset、参数名、过滤节点",
        "非法组合在序列化前拒绝，不浪费一次请求",
        "执行记录 HTTP 状态、延迟、原始 body",
        "Milvus 拒绝也返回 200，错误码在 body 里",
        "适配器可替换，生成器不出现后端名字",
    ]
    for i, line in enumerate(adapt):
        p.text(f"adapt{i + 1}", 512, 184 + i * 42, 368, 40, line, 11, SOFT)

    p.rect("bandBg", 64, 424, 832, 46, BLUE_WASH)
    p.rect("bandBar", 64, 424, 4, 46, BLUE)
    p.text("bandText", 86, 437, 790, 20, "生成器不出现后端名字；适配器只做后端自己的事。", 11, "#2F5FA8", bold=True)
    return p


# ---------------------------------------------------------------------------------------
# 05 · flow 3: judgement and feedback
# ---------------------------------------------------------------------------------------
def build_flow_judge(script: str) -> Page:
    p = Page(notes=script)
    header(p, "02 · 运行流程（三）", "一个请求：怎么判定，怎么反馈", 5)

    p.rect("judgeBg", 64, 130, 500, 270, WASH)
    p.text("judgeHead", 84, 148, 460, 20, "判定：这一条自洽吗，两条一致吗", 12.5, INK, bold=True)
    judge = [
        "单响应：排序、行数、过滤逐行、range 边界、分组计数",
        "文本：FTS 的 token 集合、analyzer 的字节偏移",
        "跨响应：limit=k ⊆ k+1、分页窗口、RRF 复算、BM25 == TEXT_MATCH",
        "管理面：insert 行数、has 布尔、compact jobID",
        "companion 不计入 count，但计入检查数",
    ]
    for i, line in enumerate(judge):
        p.text(f"judge{i + 1}", 84, 184 + i * 42, 460, 40, line, 10.5, SOFT)

    p.rect("feedBg", 596, 130, 300, 270, WASH)
    p.text("feedHead", 612, 148, 270, 20, "反馈与归因", 12.5, INK, bold=True)
    feed = [
        "新特征、新错误码 → 种子语料",
        "长期无产出的维度降权",
        "失败三分类：真问题 / 预期拒绝 / 已知问题",
        "没有实测证据的语义不写进判定",
        "限流 1807 单独归因，不当作缺陷",
    ]
    for i, line in enumerate(feed):
        p.text(f"feed{i + 1}", 612, 184 + i * 42, 268, 40, line, 10.5, SOFT)

    p.rect("bandBg", 64, 424, 832, 46, BLUE_WASH)
    p.rect("bandBar", 64, 424, 4, 46, BLUE)
    p.text("bandText", 86, 437, 790, 20, "判定通过才算闭环；失败按类型归因，不混进真问题。", 11, "#2F5FA8", bold=True)
    return p


# ---------------------------------------------------------------------------------------
# 06 · covered search surfaces
# ---------------------------------------------------------------------------------------
def build_surfaces(script: str) -> Page:
    p = Page(notes=script)
    header(p, "03 · 覆盖范围", "七个查询族 + 管理面", 6)
    tiles = [
        ("向量检索", "vector · search", WASH),
        ("过滤检索", "filtered_vector", WASH),
        ("标量查询与聚合", "query", WASH),
        ("混合检索", "hybrid", WASH),
        ("分面检索", "search_agg", WASH),
        ("全文 BM25", "fts", WASH),
        ("文本分析", "analyzer", WASH),
        ("管理面", "lifecycle", BLUE_WASH),
    ]
    for i, (label, tag, fill) in enumerate(tiles):
        col, row = i % 4, i // 4
        x = 64 + col * 212
        y = 128 + row * 98
        p.rect(f"tile{i + 1}Bg", x, y, 196, 82, fill)
        p.text(f"tile{i + 1}Label", x + 18, y + 16, 160, 24, label, 13.5, INK, bold=True)
        p.text(f"tile{i + 1}Tag", x + 18, y + 46, 160, 18, tag, 9.5, MUTED)

    p.rect("moreBg", 64, 336, 832, 92, WASH)
    p.rect("moreBar", 64, 336, 4, 92, BLUE)
    p.text("moreHead", 86, 350, 790, 20, "覆盖的不只是端点", 11, BLUE, bold=True)
    detail = [
        "检索轴：grouping、聚合、exprParams、range、offset、nq、参数、文本谓词",
        "数据分布：空集合、1 行、全 NULL、偏斜、高基数、JSON、Array",
        "状态与对抗：写后读、flush/reload、compact、partition、负向 / 选择性 / chaos",
    ]
    for i, line in enumerate(detail):
        p.text(f"more{i + 1}", 86, 372 + i * 19, 790, 16, line, 9.5, SOFT)
    return p


# ---------------------------------------------------------------------------------------
# 07 · current effects (accepted issues)
# ---------------------------------------------------------------------------------------
def build_effects(script: str) -> Page:
    p = Page(notes=script)
    header(p, "04 · 当前效果", "3 个问题被上游接收", 7)
    cards = [
        ("01", "filtered range 越界", "重启后稳定复现；加 range_filter 即消失", "已接收", ORANGE, ORANGE_WASH),
        ("02", "空 hybrid 结果 → 1805", "定位到 rerank 空结果分支；上游已修复", "已接收 · 已修复", TEAL, GREEN_WASH),
        ("03", "REST query 接受 limit = -1", "参数映射缺陷；负值被当成未提供", "已接收", ORANGE, ORANGE_WASH),
    ]
    for i, (num, title, evidence, status, color, chip) in enumerate(cards):
        y = 132 + i * 104
        p.rect(f"card{i + 1}Bg", 64, y, 832, 92, "#FFFFFF", LINE)
        p.rect(f"card{i + 1}Bar", 64, y, 3, 92, color)
        p.text(f"card{i + 1}Num", 88, y + 16, 30, 14, num, 9.5, color, bold=True)
        p.text(f"card{i + 1}Title", 88, y + 36, 520, 24, title, 15, INK, bold=True)
        p.text(f"card{i + 1}Evidence", 88, y + 66, 560, 18, evidence, 10.5, SOFT)
        p.rect(f"card{i + 1}Chip", 688, y + 30, 180, 30, chip)
        p.text(f"card{i + 1}Status", 702, y + 37, 160, 18, status, 10, color, bold=True)
    p.rect("takeBg", 64, 452, 832, 42, BLUE_WASH)
    p.rect("takeBar", 64, 452, 4, 42, BLUE)
    p.text("takeText", 86, 463, 790, 20, "三个问题里，filtered-range 是结果错误，最值得继续跟。", 11, "#2F5FA8", bold=True)
    return p


# ---------------------------------------------------------------------------------------
# 08 · measured coverage
# ---------------------------------------------------------------------------------------
def build_coverage_measured(script: str) -> Page:
    p = Page(notes=script)
    header(p, "05 · 覆盖率（一）", "本次实测：语句覆盖 29.1%", 8)

    p.text("big", 64, 140, 240, 64, "29.1%", 48, BLUE, bold=True)
    p.text("bigLabel", 64, 210, 260, 18, "语句覆盖（本次实测）", 11, INK, bold=True)
    p.text("bigSub", 64, 236, 260, 18, "55,049 / 189,262 条语句", 11, SOFT)
    p.rect("divider", 64, 268, 240, 1, LINE)
    p.text("method1", 64, 282, 260, 16, "283 个包 · mode=set", 9.5, MUTED)
    p.text("method2", 64, 302, 260, 16, "同一实例、同一集合", 9.5, MUTED)
    p.text("method3", 64, 322, 260, 16, "pkg/ 未插桩", 9.5, MUTED)

    cols = [(360, 170), (540, 70), (620, 70), (700, 90)]
    for i, head in enumerate(["层", "语句", "已覆盖", "覆盖率"]):
        p.text(f"head{i + 1}", cols[i][0], 130, cols[i][1], 16, head, 9.5, "#7A8699", bold=True)
    p.rect("headRule", 360, 148, 520, 1, LINE)

    rows = [
        ("全库", "189,262", "55,049", "29.1%"),
        ("REST 入口层", "6,497", "1,924", "29.6%"),
        ("handler_v2.go", "2,397", "971", "40.5%"),
        ("DQL 任务层", "5,552", "2,464", "44.4%"),
        ("task_search.go", "889", "481", "54.1%"),
        ("表达式解析层", "7,880", "2,357", "29.9%"),
        ("querynodev2", "14,038", "5,201", "37.0%"),
    ]
    for r, row in enumerate(rows):
        y = 160 + r * 32
        for c, value in enumerate(row):
            color = INK if c == 3 else BODY
            bold = c == 3 or (c == 0 and r == 0)
            p.text(f"r{r + 1}c{c + 1}", cols[c][0], y, cols[c][1], 18, value, 10.5, color, bold=bold)

    p.text(
        "foot",
        64,
        420,
        832,
        30,
        "口径：go build -cover（mode=set）；语句数按 profile 的 numStmt 求和；同一构建、同一实例、同一集合。",
        9.5,
        MUTED,
    )
    p.rect("takeBg", 64, 452, 832, 42, BLUE_WASH)
    p.rect("takeBar", 64, 452, 4, 42, BLUE)
    p.text("takeText", 86, 463, 790, 20, "覆盖从 REST 入口延伸到 DQL、表达式和 querynode；管理面也在同一构建里。", 11, "#2F5FA8", bold=True)
    return p


# ---------------------------------------------------------------------------------------
# 09 · coverage comparison
# ---------------------------------------------------------------------------------------
def build_coverage_compare(script: str) -> Page:
    p = Page(notes=script)
    header(p, "05 · 覆盖率（二）", "对比 VDBFuzz：29.1% vs 15.3%", 9)

    cols = [(64, 180), (260, 90), (360, 100), (470, 80)]
    for i, head in enumerate(["层", "当前", "VDBFuzz", "差值"]):
        p.text(f"head{i + 1}", cols[i][0], 128, cols[i][1], 16, head, 9.5, "#7A8699", bold=True)
    p.rect("headRule", 64, 146, 486, 1, LINE)

    rows = [
        ("全库", "29.1%", "15.3%", "+13.8"),
        ("REST 入口层", "29.6%", "2.3%", "+27.3"),
        ("handler_v2.go", "40.5%", "5.4%", "+35.1"),
        ("DQL 任务层", "44.4%", "0.0%", "+44.4"),
        ("task_search.go", "54.1%", "0.0%", "+54.1"),
        ("表达式解析层", "29.9%", "0.0%", "+29.9"),
        ("querynodev2", "37.0%", "17.4%", "+19.6"),
    ]
    for r, row in enumerate(rows):
        y = 160 + r * 32
        for c, value in enumerate(row):
            color = BLUE if c == 1 else (TEAL if c == 3 else BODY)
            bold = c in (1, 3) or (c == 0 and r == 0)
            p.text(f"r{r + 1}c{c + 1}", cols[c][0], y, cols[c][1], 18, value, 10.5, color, bold=bold)

    p.rect("cmpBg", 580, 128, 316, 240, WASH)
    p.text("cmpBig", 596, 148, 200, 56, "1.9×", 40, BLUE, bold=True)
    p.text("cmpBigLabel", 596, 202, 280, 16, "约为基线 VDBFuzz", 9.5, MUTED)
    p.rect("cmpRule", 596, 224, 284, 1, LINE)
    cmp = [
        "· 覆盖集合 47.6% 重合，互补而非包含。",
        "· 基线独有 945 条语句全在 DDL / 管理面。",
        "· 请求链路越深，差距越明显。",
    ]
    for i, line in enumerate(cmp):
        p.text(f"cmp{i + 1}", 596, 240 + i * 36, 284, 32, line, 10.5, SOFT)

    p.rect("takeBg", 64, 396, 832, 50, BLUE_WASH)
    p.rect("takeBar", 64, 396, 4, 50, BLUE)
    p.text(
        "takeText",
        86,
        410,
        790,
        22,
        "测到的不只是服务没崩，而是请求真的走进了 REST → DQL → 表达式 → 执行引擎。",
        11,
        "#2F5FA8",
        bold=True,
    )
    p.text(
        "foot",
        64,
        460,
        832,
        30,
        "当前列按本次 29.1% profile 重算；基线列沿用同构建上一轮对比口径。",
        8.5,
        FAINT,
    )
    return p


# ---------------------------------------------------------------------------------------
# scripts
# ---------------------------------------------------------------------------------------
SCRIPTS = [
    {
        "title": "封面：先说明来意",
        "core": "VDBSmith：从一次蜕变测试的想法，长成一个查询面 fuzz 工具。",
        "spoken": [
            "老师，我想用十几分钟把这个项目从头到尾跟您说一下，您随时打断。",
            "一句话，它现在是一个面向向量数据库查询面的 fuzz 工具。但最开始我不是想做 fuzz，我是想做蜕变测试，后来一步步被问题推到了现在这个形态。",
            "我按九页讲：先讲演进，再把运行流程分三页讲细，然后是覆盖范围、当前效果和覆盖率。",
        ],
        "details": [
            "被测对象是 Milvus 3.0.3 的 REST v2；Vocabulary 和 Adapter 是可插拔的。",
            "九页顺序：演进 → 运行流程（三页）→ 覆盖范围 → 当前效果 → 覆盖率（两页）。",
            "主线：起点是蜕变测试，落点是 fuzz 工具，每一次转向都是被上一阶段的问题推出来的。",
        ],
    },
    {
        "title": "演进：从蜕变测试到 fuzz 工具",
        "core": "想做蜕变测试 → 先做查询生成 → 完善生成 → 扩搜索类型 → 成为 fuzz 工具。",
        "spoken": [
            "最开始我想做的是蜕变测试：同一个查询换一种等价写法，结果应该一样。但马上遇到一个问题——如果查询生成不可靠，等价关系根本无从谈起。所以我先退一步做查询生成。",
            "生成做到一定程度后发现，光有合法请求不够，边界、随机、可复现都要补上，于是把生成完善。",
            "再往下走，我发现向量数据库搜索和查询的可变参数其实不算多，只盯着参数覆盖，收益很快见顶。所以转向覆盖更多搜索类型：混合检索、分面、全文、文本分析，最后连管理面也纳进来。",
            "当生成、执行、判定、反馈闭环跑通以后，它自然就变成了一个 fuzz 工具。所以现在是 fuzz 工具，但起点是蜕变测试，中间每一步都是被上一个问题推着走的。",
        ],
        "details": [
            "蜕变测试的候选关系：双重否定、and/or 交换、De Morgan、in/not in 展开、模板与字面量等价；要求同一语义的不同写法返回同一结果集。",
            "先做查询生成的原因：生成不可靠时，连“同一条请求”都无法复现，更无法判断等价关系是否成立。",
            "完善生成包括：valid / boundary / invalid / random 四个 phase、mutation、query_id 由内容派生、流稳定性守卫。",
            "转向更多搜索类型的原因：REST 搜索参数主要是 limit、offset、range、searchParams 等，组合有限；查询类型和文本检索的空间更宽，也更容易打开新的服务端路径。",
        ],
    },
    {
        "title": "运行流程（一）：一次运行的生命周期",
        "core": "准备 → 画像 → fuzz → 清理；查询与管理面共用通道。",
        "spoken": [
            "一次运行我分成四段。第一段准备：建集合，名字由 seed 派生，schema 可以从 dense、nullable、JSON、Array、偏斜、空集合这些变体里挑；然后灌数，数据是确定性的，必要时分批 flush；再建索引并 load 到就绪。",
            "第二段画像：用 count(*) 校准真实行数，逐列采样取值和频次，文本字段建 token 到 id 的索引。后面的精确判定都靠这份画像。",
            "第三段 fuzz：按 run-config 的比例抽族和轴，逐条执行、判定，失败样本归档。第四段清理：teardown 放在 finally 里，Ctrl-C 也会删集合；上次中断留下的用 --scene-sweep 收掉。最近一次一万条实跑 0 失败、0 违规。",
        ],
        "details": [
            "建集合的 schema 变体：dense、dense_text、nullable、json_array、high_card、skewed、empty、one、random。",
            "画像：get_stats 可能因删除/覆盖偏高，所以用 count(*) 校准；列取值与频次用于精确组大小和 filter 取值；文本字段用 run_analyzer 建 token→ids。",
            "fuzz：按 run-config 的 rate 抽族与轴；失败样本保留完整请求；归档 summary / failures / outcomes。",
            "清理：teardown 在 finally 中执行；--scene-sweep 清理上次中断残留；--scene-keep 可保留现场调试。",
            "查询面与管理面共用 executor、oracle 与 runlog，所以管理操作也有后置条件检查。",
        ],
    },
    {
        "title": "运行流程（二）：生成、适配与执行",
        "core": "生成抽族与轴；适配由 Vocabulary 约束，越界在序列化前拒绝。",
        "spoken": [
            "单个请求第一步是生成。从 20 个可调度维度里抽查询族和检索轴；四个 phase 分别负责合法、边界、非法和全随机；query_id 由请求内容派生，所以同一个 seed 能复现同一条请求。",
            "第二步适配。后端的 Vocabulary 先声明它能接受什么，比如 top-k 上限、offset 窗口、参数名、能用哪些过滤节点；越界的组合在序列化之前就被拒绝，不浪费一次请求。",
            "第三步执行只做记录：HTTP 状态、延迟、原始 body。Milvus 拒绝也返回 200，所以真正的错误码在 body 里。",
        ],
        "details": [
            "20 个可调度维度：filter_tree、filter_like、filter_in、filter_null、offset、nq、limit_ceiling、params、query、group_by、hybrid、query_agg、expr_params、search_agg、analyzer、fts、negative、selectivity、text_match、lifecycle。",
            "4 个 phase：valid、boundary、invalid 是确定性取值域；random 自画并支持 mutation（记 parent_id）。",
            "query_id 由内容派生，去掉 provenance 与未设置的可选字段；流守卫固定住生成顺序。",
            "Vocabulary 声明：top-k 上限、offset 窗口、searchParams 池、可用过滤节点、响应行键。",
            "序列化前拒绝的例子：空 in、非法模板槽、grouping + range、faceted 的 entry 预算超限。",
        ],
    },
    {
        "title": "运行流程（三）：判定与反馈",
        "core": "单响应 + 跨响应 + 管理面后置条件；反馈驱动语料与调度。",
        "spoken": [
            "第四步判定，分两层。单响应看这一条自不自洽：排序、行数、过滤逐行求值、range 边界、分组计数、FTS 的 token 集合、analyzer 的字节偏移。",
            "跨响应会补发 companion 请求，看两条回答一致不一致：limit=k 必须包含在 k+1 里、分页窗口等于无分页的切片、hybrid 的 RRF 分数逐行复算、BM25 的 id 集合等于 TEXT_MATCH 的集合。管理面则看后置条件：insert 行数、has 布尔、compact jobID。",
            "第五步反馈：新特征、新错误码进种子语料，长期没产出的维度降权。失败按真问题、预期拒绝、已知问题三分类；没有实测证据的语义不写进判定。",
        ],
        "details": [
            "单响应例子：ordering、row_count、filter_not_satisfied、range_bounds、batch_grouping、group_*、query_aggregate_value、search_agg_*、fts_*、analyzer_*。",
            "跨响应例子：prefix、offset_window、group_consistency、hybrid_score_exact、search_agg_matches_query、fts_text_match_equivalence、template_equivalence。",
            "companion 请求不计入 --count，但计入检查数；字段未投影、画像不完整、近似索引不保证时沉默。",
            "管理面检查：insertCount 等于请求行数、has 返回布尔、compact 给出 jobID、describe 目标一致。",
            "归因：failed（真问题）、expected_rejections（预期拒绝）、known_issues（已知已修复）；限流 1807 单独归因。",
        ],
    },
    {
        "title": "覆盖范围：七个查询族 + 管理面",
        "core": "七个查询族 + 管理面；检索轴、数据、状态都在同一框架。",
        "spoken": [
            "覆盖上分八块：七个查询族加一个管理面。查询族是向量检索、过滤检索、标量查询和聚合、混合检索、分面检索、全文 BM25、文本分析；管理面是建表、插入、索引、load、compact、分区、删除。",
            "族上还会叠加检索轴：grouping、聚合、exprParams、range、offset、nq、参数、文本谓词、负向和选择性。数据上覆盖空集合、1 行、全 NULL、偏斜、高基数、JSON、Array；状态上覆盖写后读、flush/reload、compact、partition。",
            "所以不是只测 search 一个端点，而是把查询面和管理面都纳进同一个框架。",
        ],
        "details": [
            "查询族与端点：vector / filtered_vector 走 search；query 走 entities/query；hybrid 走 hybrid_search；search_agg 是 search 上的 searchAggregation；fts 是 search 上的 BM25；analyzer 走 run_analyzer；lifecycle 走管理面端点。",
            "检索轴：grouping、query 聚合、exprParams 模板、range 方向对、offset、nq>1、limit 天花板、searchParams、analyzer detail/hash、文本谓词、负向探针、选择性带、表达式等价。",
            "数据矩阵：空集合、1 行、全 NULL、偏斜、高基数、JSON、Array、多 segment。",
            "状态与对抗：写后读、flush/reload、compact、partition；负向、选择性、字面量、搜索侧 chaos。",
        ],
    },
    {
        "title": "当前效果：三个被上游接收的问题",
        "core": "3 个问题被上游接收；filtered-range 最值得跟。",
        "spoken": [
            "三个已经被上游接收的问题：filtered range 越界，上游复现并 assign；空 hybrid 结果 1805，定位到 rerank 空结果分支，已经修复；REST query 接受 limit=-1，参数映射缺陷，已被接收。",
            "这三个里 filtered-range 最值得跟，因为它是结果错误，不是提示信息的问题。",
        ],
        "details": [
            "filtered-range：radius-only 加选择性 filter，在 flush + release/load 后稳定复现；加 range_filter 即消失；返回的行 distance 低于 radius；上游维护者独立复现并 assign。",
            "hybrid 1805：空 hybrid 结果的序列化失败，定位到 rerank 的空结果分支；客户端会解析失败；上游已修复。",
            "limit=-1：REST handler 只在 Limit>0 时转发参数，负值被当作“未提供”，offset 同时被忽略；属于参数映射缺陷，已被接收。",
        ],
    },
    {
        "title": "覆盖率（一）：本次实测 29.1%",
        "core": "本次实测语句覆盖 29.1%（55,049 / 189,262）。",
        "spoken": [
            "这次实测的全库语句覆盖是 29.1%，55,049 条语句。分层看，REST 入口 29.6%，handler_v2 40.5%，DQL 任务层 44.4%，task_search 54.1%，表达式解析 29.9%，querynodev2 37.0%。",
            "口径是 go build -cover，mode=set，同一实例、同一集合；pkg/ 是独立 module，没有插桩。",
        ],
        "details": [
            "数字来自 output/coverage/coverage_test.txt.gz：189,262 条语句、55,049 已覆盖、29.1%。",
            "REST 入口 6,497 条语句、1,924 覆盖（29.6%）；handler_v2 2,397 / 971（40.5%）。",
            "DQL 任务层 5,552 / 2,464（44.4%）；task_search 889 / 481（54.1%）。",
            "表达式解析 7,880 / 2,357（29.9%）；querynodev2 14,038 / 5,201（37.0%）。",
            "统计方法：按 profile 每个基本块的 numStmt 求和；块命中即整块计入覆盖。",
        ],
    },
    {
        "title": "覆盖率（二）：与 VDBFuzz 对比",
        "core": "29.1% vs 15.3%，约 1.9 倍；覆盖集合 47.6% 重合，互补。",
        "spoken": [
            "和 VDBFuzz 比，全库 29.1% 对 15.3%，约 1.9 倍；REST 入口 29.6% 对 2.3%，DQL 44.4% 对 0%，表达式解析 29.9% 对 0%，querynode 37.0% 对 17.4%。",
            "两组覆盖只重合 47.6%，基线独有的 945 条集中在 DDL 和管理面，所以是互补。",
            "到这里项目的主线就讲完了。下一步是组合深化、数据模型面和协议层 / CI；这里想听您的意见：论文主线放 oracle 加覆盖率，还是缺陷发现；要不要把 filtered-range 放进 nightly 回归。",
        ],
        "details": [
            "差值：全库 +13.8pt；REST 入口 +27.3；handler_v2 +35.1；DQL +44.4；task_search +54.1；表达式解析 +29.9；querynodev2 +19.6。",
            "基线列沿用同构建上一轮对比口径（VDBFuzz 15.3%；论文对比表 output/coverage/paper-comparison.md）。",
            "47.6% 是覆盖集合的 Jaccard；基线独有 945 条语句全部在 DDL / 管理面。",
            "下一步：M5 组合深化、M6 数据模型面、协议层 fuzzing / 覆盖率引导 / CI 门禁。",
        ],
    },
]


BUILDERS = [
    ("01-cover.page", build_cover),
    ("02-evolution.page", build_evolution),
    ("03-flow-run.page", build_flow_run),
    ("04-flow-generate.page", build_flow_generate),
    ("05-flow-judge.page", build_flow_judge),
    ("06-surfaces.page", build_surfaces),
    ("07-effects.page", build_effects),
    ("08-coverage-measured.page", build_coverage_measured),
    ("09-coverage-compare.page", build_coverage_compare),
]


def write_script() -> None:
    lines = [
        "# VDBSmith 一对一沟通讲稿（9 页）",
        "",
        "> 幻灯片只放核心内容和核心数据；这里保留展开讲法和细节备查，方便你先理解、再决定讲到多细。",
        "> 每页的“可以这样讲”同时写进了 PPT 演讲者备注。",
        "> 没有单独的结论页：最后停在覆盖率对比，下一步和两个问题放在最后一页的口述里。",
        "",
        "## 先记住这条线",
        "",
        "想做蜕变测试 → 需要先做查询生成 → 把查询生成做完善 → 参数空间有限，转向覆盖更多搜索类型 → 形成一个 fuzz 工具。",
        "",
    ]
    for i, item in enumerate(SCRIPTS, start=1):
        lines.append(f"## 第 {i} 页 · {item['title']}")
        lines.append("")
        lines.append(f"**页面核心信息**：{item['core']}")
        lines.append("")
        lines.append("**可以这样讲**：")
        lines.append("")
        for para in item["spoken"]:
            lines.append(para)
            lines.append("")
        lines.append("**细节备查**：")
        lines.append("")
        for detail in item["details"]:
            lines.append(f"- {detail}")
        lines.append("")
    lines += [
        "---",
        "",
        "## 一对一沟通的小贴士",
        "",
        "- 先说来意和时长（“占用您十几分钟”），并明确“您随时打断我”，把节奏交给对方。",
        "- 流程有三页：如果对方只关心结果，可以在第 3 页停一下，问一句“细节要不要展开”，再决定后两页讲多深。",
        "- 覆盖率两页是重点：先讲 29.1%，再讲对比表；数字只讲有解释的那几个。",
        "- 没有结论页，最后一页讲完对比后，用口述收下一步和两个问题。",
        "",
        "## 老师可能会问的问题",
        "",
        "**Q：为什么最后做成了 fuzz 工具，而不是继续做蜕变测试？**",
        "A：蜕变测试需要可靠的查询与可判定的等价关系；把生成、执行、判定、反馈闭环做出来之后，它自然具备 fuzz 的能力，而且能同时覆盖更多搜索类型。",
        "",
        "**Q：和 VDBFuzz 是什么关系？**",
        "A：互补。它在 DDL / 管理面覆盖更多，我们在 DQL 数据面更深；同一构建上语句覆盖 29.1% 对 15.3%，覆盖集合只重合 47.6%。",
        "",
        "**Q：为什么强调 oracle？**",
        "A：被拒绝的请求不执行搜索，随机流量只能证明服务没崩；合法请求的执行结果需要可复算的判据，这就是 oracle 的作用。",
        "",
        "**Q：这些缺陷影响大吗？**",
        "A：filtered-range 会返回不满足 radius 的结果，属于结果错误，已被上游复现；1805 会让客户端解析失败，已修复；limit=-1 是参数映射缺陷，已被接收。",
        "",
        "**Q：覆盖率是怎么算的？**",
        "A：go build -cover，mode=set；按 profile 的基本块语句数求和；同一实例、同一集合；pkg/ 是独立 module，没有插桩。",
        "",
        "**Q：29.1% 和之前的 30.6% 是什么关系？**",
        "A：29.1% 是本次重新测得的 profile，作为当前基准；30.6% 是上一轮的结果。对比表里的基线列沿用上一轮同构建对比口径。",
    ]
    SCRIPT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PAGES.mkdir(parents=True, exist_ok=True)
    keep = {name for name, _ in BUILDERS}
    for stale in PAGES.glob("*.page"):
        if stale.name not in keep:
            stale.unlink()
    for (name, builder), item in zip(BUILDERS, SCRIPTS):
        notes = "\n\n".join(item["spoken"])
        (PAGES / name).write_text(builder(notes).render(), encoding="utf-8")
    (PAGES.parent / "deck.pptd").write_text(
        "version: v2\ntitle: VDBSmith 项目沟通 详版\nsize: [960, 540]\npages:\n"
        + "".join(f"  - pages/{name}\n" for name, _ in BUILDERS),
        encoding="utf-8",
    )
    write_script()
    print(f"wrote {len(BUILDERS)} pages and {SCRIPT_PATH.name}")


if __name__ == "__main__":
    main()
