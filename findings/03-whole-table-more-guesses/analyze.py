"""Recompute every number in README.md from data/agent.csv and redraw chart.svg.

    python analyze.py

Python 3.9+, standard library only.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TEXT = {"case_id", "version", "arm", "action", "wanted"}


def load():
    with open(HERE / "data" / "agent.csv", encoding="utf-8", newline="") as stream:
        return [{k: v if k in TEXT or v == "" else int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def mcnemar(wins, losses):
    """Two-sided exact p-value on the questions where the two runs disagree."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n) if n else 1.0


def outcome(row):
    return "gave up" if row["action"] != "answer" else "correct" if row["correct"] else "wrong"


def compare(label, pairs, result):
    before, after = [outcome(a) == result for a, _ in pairs], [outcome(b) == result for _, b in pairs]
    gained, lost = sum(b > a for a, b in zip(before, after)), sum(b < a for a, b in zip(before, after))
    print(f"  {label:<34}{sum(before):>4} -> {sum(after):<4} gained {gained:>3}, lost {lost:>3}, p = {mcnemar(gained, lost):.2g}")
    return sum(before), sum(after)


def where(row):
    return "source hidden" if row["version"] == "hidden" else "right table" if row["right_table"] else "wrong table"


def draw(stages, total, path):
    """Two bars per stage. Same colours as notes 1 and 2, checked for colour-blind separation."""
    ink, muted, grid, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
    colours, names = ("#257de0", "#f47230"), ("Agent alone", "Whole table shown")
    left, width, top, bar, band, limit = 150, 510, 108, 18, 66, 300
    bottom = top + band * len(stages)
    title = "More correct answers, and many more wrong ones"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 {bottom + 44}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-labelledby="t d">',
           f'<title id="t">{title}</title>',
           '<desc id="d">' + " ".join(f"{s}: {a} for the agent alone, {b} when the whole table is shown." for s, a, b in stages) + "</desc>",
           f'<rect width="740" height="{bottom + 44}" fill="{surface}"/>',
           f'<text x="24" y="34" font-size="18" font-weight="600" fill="{ink}">{title}</text>',
           f'<text x="24" y="56" font-size="13" fill="{muted}">{total} questions about CSV tables, source file available</text>']
    for i, name in enumerate(names):
        x = 24 + i * 120
        out += [f'<rect x="{x}" y="73" width="12" height="12" rx="3" fill="{colours[i]}"/>',
                f'<text x="{x + 18}" y="84" font-size="13" fill="{ink}">{name}</text>']
    for tick in range(0, limit + 1, 100):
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
    table = defaultdict(dict)
    for row in load():
        table[row["version"], row["case_id"]][row["arm"]] = row
    open_, hidden = ([arms for (v, _), arms in sorted(table.items()) if v == version] for version in ("open", "hidden"))
    alone = [arms["agent"] for arms in open_]
    seen = [r for r in alone if r["rows_read"]]
    print(f"{len(open_)} questions. Rows read before deciding: median {median(r['rows_read'] for r in seen):g}, "
          f"rows in the table: median {median(r['table_rows'] for r in seen if r['table_rows']):g}")

    for arm, name in (("cells", "USUAL VIEW, one ID per cell"), ("compact", "COMPACT VIEW, one ID per row")):
        print(f"\n{name}\n source available")
        pairs = [(arms["agent"], arms[arm]) for arms in open_]
        bars = [(r.capitalize(), *compare(r, pairs, r)) for r in ("correct", "wrong", "gave up")]
        blind = [(arms["agent"], arms[arm]) for arms in hidden]
        refused = [new for old, new in blind if old["action"] == "abstain" and not old["step_limit"]]
        lost = sum(new["action"] != "abstain" for new in refused)
        print(f" source hidden\n  correct refusals lost: {lost} of {len(refused)} ({lost / len(refused):.1%})")
        acted = [(old, new) for old, new in pairs + blind if new["guard_acted"]]
        print(f" the whole table was shown in {sum(new['version'] == 'open' for _, new in acted)} questions with the source available")
        for place in ("right table", "wrong table", "source hidden"):
            part = [(old, new) for old, new in acted if where(new) == place]
            count = {r: [sum(outcome(p[i]) == r for p in part) for i in (0, 1)] for r in ("correct", "wrong", "gave up")}
            quit_ = [new for _, new in part if new["wanted"] == "abstain"]
            answered = sum(new["action"] == "answer" for new in quit_)
            print(f"  {place:<14}{len(part):>4} questions, before -> after:",
                  ", ".join(f"{r} {a} -> {b}" for r, (a, b) in count.items()))
            print(f"{'':<16} was about to give up in {len(quit_)}; answered after all in {answered} ({answered / len(quit_):.0%}), "
                  f"correctly in {sum(outcome(new) == 'correct' for new in quit_)}")
        print(f" rows had left the prompt again by the final decision: {sum(new['rows_missing'] not in ('', 0) for _, new in acted)} "
              f"of {sum(new['rows_missing'] != '' for _, new in acted)} episodes checked")
    draw(bars, len(open_), HERE / "chart.svg")

    print("\nCOMPACT AGAINST USUAL VIEW")
    compare("correct", [(arms["cells"], arms["compact"]) for arms in open_], "correct")


if __name__ == "__main__":
    main()
