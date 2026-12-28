"""Recompute every number in README.md from data/*.csv and redraw chart.svg.

    python analyze.py

Python 3.9+, standard library only.
"""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = {"case_id", "group", "version", "arm", "action"}
GROUPS = ("FinQA", "TAT-DQA", "spreadsheet", "wikitablequestions")


def load(name):
    with open(HERE / "data" / name, encoding="utf-8", newline="") as stream:
        return [{k: v if k in TEXT or v == "" else int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def mcnemar(wins, losses):
    """Two-sided exact p-value on the questions where the two searches disagree."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n) if n else 1.0


def compare(label, pairs, test):
    before, after = [bool(test(o)) for o, _ in pairs], [bool(test(n)) for _, n in pairs]
    wins, losses = sum(a > b for b, a in zip(before, after)), sum(a < b for b, a in zip(before, after))
    print(f"{label:<44}{sum(before):>5} -> {sum(after):<5} gained {wins:>3}, lost {losses:>3}, p = {mcnemar(wins, losses):.2g}")
    return sum(before), sum(after)


def by_source(pairs, test):
    """Two-sided sign-flip p-value that moves all questions of one source file together. Every flip is counted."""
    net = defaultdict(int)
    for old, new in pairs:
        net[old["source"]] += bool(test(new)) - bool(test(old))
    ways = Counter({0: 1})
    for value in filter(None, net.values()):
        ways = sum((Counter({total + sign * value: count for total, count in ways.items()}) for sign in (1, -1)), Counter())
    observed = abs(sum(net.values()))
    return sum(count for total, count in ways.items() if abs(total) >= observed) / sum(ways.values())


def outcome(row):
    return "correct" if row["correct"] else "wrong" if row["action"] == "answer" else "gave up"


def draw(stages, total, path):
    """Two bars per stage. Same colours as note 1, checked for colour-blind separation."""
    ink, muted, grid, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
    colours, names = ("#257de0", "#f47230"), ("Old search", "New search")
    left, width, top, bar, band, limit = 250, 410, 108, 18, 66, 100
    bottom = top + band * len(stages)
    title = "The metric went up while the evidence went missing"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 {bottom + 44}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-labelledby="t d">',
           f'<title id="t">{title}</title>',
           '<desc id="d">' + " ".join(f"{s}: {a} with the old search, {b} with the new one." for s, a, b in stages) + "</desc>",
           f'<rect width="740" height="{bottom + 44}" fill="{surface}"/>',
           f'<text x="24" y="34" font-size="18" font-weight="600" fill="{ink}">{title}</text>',
           f'<text x="24" y="56" font-size="13" fill="{muted}">{total} spreadsheet questions that need two or three files, five files listed per search</text>']
    for i, name in enumerate(names):
        x = 24 + i * 120
        out += [f'<rect x="{x}" y="73" width="12" height="12" rx="3" fill="{colours[i]}"/>',
                f'<text x="{x + 18}" y="84" font-size="13" fill="{ink}">{name}</text>']
    for tick in range(0, limit + 1, 25):
        x = left + width * tick / limit
        out += [f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="{grid}"/>',
                f'<text x="{x}" y="{bottom + 20}" font-size="12" text-anchor="middle" fill="{muted}">{tick}</text>']
    for row, (stage, *values) in enumerate(stages):
        y = top + row * band + (band - 2 * bar - 2) / 2
        out.append(f'<text x="{left - 14}" y="{y + bar + 6}" font-size="14" text-anchor="end" fill="{ink}">{stage}</text>')
        for i, value in enumerate(values):
            y0, length = y + i * (bar + 2), width * value / limit
            r = min(4, length / 2)
            out += [f'<path d="M{left} {y0}h{length - r:.1f}a{r} {r} 0 0 1 {r} {r}v{bar - 2 * r}a{r} {r} 0 0 1 -{r} {r}H{left}Z" fill="{colours[i]}"/>',
                    f'<text x="{left + length + 8:.1f}" y="{y0 + 14}" font-size="13" fill="{ink}">{value}</text>']
    path.write_text("\n".join(out + ["</svg>"]) + "\n", encoding="utf-8")


def main():
    arms = defaultdict(dict)
    for row in load("agent.csv"):
        arms[row["version"], row["case_id"]][row["arm"]] = row
    pairs = {v: [(p["old"], p["new"]) for (version, _), p in arms.items() if version == v] for v in ("open", "hidden")}
    is_open = pairs["open"]

    def correct(r): return r["correct"]
    def wrong(r): return outcome(r) == "wrong"
    def first(r): return r["best_rank"] == 1
    def any_listed(r): return r["needed_listed"] > 0
    def all_listed(r): return r["needed_listed"] == r["files_needed"]
    def any_opened(r): return r["needed_opened"] > 0
    def all_opened(r): return r["needed_opened"] == r["files_needed"]

    print(f"SOURCE AVAILABLE ({len(is_open)} questions)")
    compare("correct answer", is_open, correct)
    print(f"  same test, questions grouped by source file: p = {by_source(is_open, correct):.2g}")
    compare("correct answer, right file cited", is_open, lambda r: r["correct_and_cited"])
    compare("wrong answer", is_open, wrong)
    compare("gave up", is_open, lambda r: outcome(r) == "gave up")
    compare("opened at least one needed file", is_open, any_opened)
    for group in GROUPS:
        part = [p for p in is_open if p[0]["group"] == group]
        print(f"\n{group} ({len(part)})")
        compare("  correct answer", part, correct)
        compare("  wrong answer", part, wrong)
    unseen = [p for p in is_open if p[0]["unseen_when_choosing"]]
    print()
    compare(f"questions not used to choose the search ({len(unseen)})", unseen, correct)
    print(f"\nSOURCE HIDDEN ({len(pairs['hidden'])} questions)")
    compare("wrong answer instead of giving up", pairs["hidden"], wrong)
    moves = Counter((outcome(o), outcome(n), any_opened(o), any_opened(n)) for o, n in is_open if o["group"] == "FinQA")
    print(f"\nFinQA, gave up without the right file -> opened it and was wrong: {moves['gave up', 'wrong', False, True]}")

    sheets = [p for p in is_open if p[0]["group"] == "spreadsheet"]
    several = [p for p in sheets if p[0]["files_needed"] > 1]
    single = [p for p in sheets if p[0]["files_needed"] == 1]
    print(f"\nSPREADSHEET QUESTIONS THAT NEED SEVERAL FILES ({len(several)})")
    top = compare("a needed file is listed first", several, first)
    compare("at least one needed file is listed", several, any_listed)
    every = compare("every needed file is listed", several, all_listed)
    compare("opened at least one needed file", several, any_opened)
    read = compare("opened every needed file", several, all_opened)
    print("searches per question:", {r["searches"] for p in several for r in p},
          " files opened, old:", dict(Counter(o["files_opened"] for o, _ in several)), " new:", dict(Counter(n["files_opened"] for _, n in several)))
    print(f"\nTHAT NEED ONE FILE ({len(single)})")
    compare("the file is listed first", single, first)
    compare("the file is listed", single, all_listed)
    compare("opened it", single, all_opened)
    print("\nALL SPREADSHEET QUESTIONS")
    compare("opened at least one needed file", sheets, any_opened)
    print("\nWHAT FILLS THE LISTS (all spreadsheet questions)")
    for i, arm in enumerate(("old", "new")):
        rows = [p[i] for p in sheets]
        print(f"{arm}: {sum(r['listed'] for r in rows)} places, {sum(r['listed_xlsx'] for r in rows)} workbooks, {sum(r['listed_pdf'] for r in rows)} PDFs; "
              f"needed files not listed: {sum(r['files_needed'] - r['needed_listed'] for r in rows)}, of which workbooks {sum(r['missing_xlsx'] for r in rows)}")
    print("\nWHY NONE IS CORRECT")
    print("values asked:", {"one": sum(o["values_asked"] == 1 for o, _ in sheets), "several": sum(o["values_asked"] > 1 for o, _ in sheets),
                            "values and prose": sum(o["values_asked"] == 0 for o, _ in sheets)})
    for i, arm in enumerate(("old", "new")):
        rows = [p[i] for p in sheets]
        reads, empty = sum(r["sheet_reads"] for r in rows), sum(r["empty_sheet_reads"] for r in rows)
        print(f"{arm}: answered {sum(r['action'] == 'answer' for r in rows)}, correct {sum(map(correct, rows))}, "
              f"every value right if labels are ignored {sum(r['values_right'] for r in rows)}; "
              f"empty sheet reads {empty} of {reads} ({empty / reads:.0%}); stopped at the step limit {sum(r['step_limit'] for r in rows)}")
    print("files needed by the questions the agent was trained on:", {r["files_needed"]: r["questions"] for r in load("training.csv")})

    draw([("A needed file is listed first", *top), ("Every needed file is listed", *every), ("Agent opened every one", *read)],
         len(several), HERE / "chart.svg")


if __name__ == "__main__":
    main()
