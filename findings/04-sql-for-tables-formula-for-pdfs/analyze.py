"""Recompute every number in README.md from data/*.csv and redraw chart.svg.

    python analyze.py

Python 3.9+, standard library only.
"""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TEXT = {"case_id", "group", "version", "agent_action", "new_action", "sql_step"}
THRESHOLDS = (0.5, 0.6, 0.7, 0.8)
PLACES = (("listed first", lambda r: r == 1), ("listed 2nd to 5th", lambda r: r > 1), ("not listed", lambda r: r == 0))


def load(name):
    def value(key, text):
        return text if key in TEXT or text == "" else float(text) if key == "overlap" else int(text)

    with open(HERE / "data" / name, encoding="utf-8", newline="") as stream:
        return [{k: value(k, v) for k, v in row.items()} for row in csv.DictReader(stream)]


def mcnemar(wins, losses):
    """Two-sided exact p-value on the questions where the two runs disagree."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n) if n else 1.0


def by_source(sources, before, after):
    """Two-sided sign-flip p-value that moves all questions about one source file together. Every flip is counted."""
    net = defaultdict(int)
    for source, a, b in zip(sources, before, after):
        net[source] += bool(b) - bool(a)
    ways = Counter({0: 1})
    for value in filter(None, net.values()):
        ways = sum((Counter({total + sign * value: n for total, n in ways.items()}) for sign in (1, -1)), Counter())
    observed = abs(sum(net.values()))
    return sum(n for total, n in ways.items() if abs(total) >= observed) / sum(ways.values())


def compare(label, before, after, sources=None):
    gained, lost = sum(b > a for a, b in zip(before, after)), sum(b < a for a, b in zip(before, after))
    extra = f", by source file p = {by_source(sources, before, after):.2g}" if sources else ""
    print(f"  {label:<42}{sum(before):>4} -> {sum(after):<4} gained {gained:>3}, lost {lost:>3}, p = {mcnemar(gained, lost):.2g}{extra}")
    return sum(before), sum(after)


def share(part, whole):
    return f"{part} of {whole} ({part / whole:.1%})"


def draw(stages, path):
    """Two bars per stage, as a share of the questions. Same colours as notes 1 to 3."""
    ink, muted, grid, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
    colours, names = ("#257de0", "#f47230"), ("Agent alone", "Model writes, code computes")
    left, width, top, bar, band, limit = 230, 420, 108, 18, 66, 50
    bottom = top + band * len(stages)
    title = "Letting code compute helped on tables, not on PDFs"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 {bottom + 44}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-labelledby="t d">',
           f'<title id="t">{title}</title>',
           '<desc id="d">' + " ".join(f"{s}, {n} questions: {a} correct for the agent alone, {b} with the new step." for s, n, a, b in stages) + "</desc>",
           f'<rect width="740" height="{bottom + 44}" fill="{surface}"/>',
           f'<text x="24" y="34" font-size="18" font-weight="600" fill="{ink}">{title}</text>',
           f'<text x="24" y="56" font-size="13" fill="{muted}">Correct answers, % of questions. The two sets differ, so compare bars within a pair only</text>']
    for i, name in enumerate(names):
        x = 24 + i * 120
        out += [f'<rect x="{x}" y="73" width="12" height="12" rx="3" fill="{colours[i]}"/>',
                f'<text x="{x + 18}" y="84" font-size="13" fill="{ink}">{name}</text>']
    for tick in range(0, limit + 1, 10):
        x = left + width * tick / limit
        out += [f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="{grid}"/>',
                f'<text x="{x}" y="{bottom + 20}" font-size="12" text-anchor="middle" fill="{muted}">{tick}%</text>']
    for row, (stage, total, *values) in enumerate(stages):
        y = top + row * band + (band - 2 * bar - 2) / 2
        out.append(f'<text x="{left - 14}" y="{y + bar + 6}" font-size="14" text-anchor="end" fill="{ink}">{stage}</text>')
        for i, value in enumerate(values):
            y0, length = y + i * (bar + 2), width * 100 * value / total / limit
            out += [f'<path d="M{left} {y0}h{length - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}a4 4 0 0 1 -4 4H{left}Z" fill="{colours[i]}"/>',
                    f'<text x="{left + length + 8:.1f}" y="{y0 + 14}" font-size="13" fill="{ink}">{value} of {total}</text>']
    path.write_text("\n".join(out + ["</svg>"]) + "\n", encoding="utf-8")


def tables():
    rows = load("tables.csv")
    open_, hidden = ([r for r in rows if r["version"] == v] for v in ("open", "hidden"))
    print(f"SQL ON TABLES, final run: {len(open_)} questions about {len({r['table'] for r in open_})} tables")
    result = compare("correct", [r["agent_correct"] for r in open_], [r["new_correct"] for r in open_], [r["table"] for r in open_])

    def wrong(r, who):
        return r[f"{who}_action"] == "answer" and not r[f"{who}_correct"]

    compare("wrong", [wrong(r, "agent") for r in open_], [wrong(r, "new") for r in open_])
    refused = [r for r in hidden if r["agent_action"] == "abstain" and not r["agent_step_limit"]]
    print("  source hidden, correct refusals lost:", share(sum(r["new_action"] == "answer" for r in refused), len(refused)))
    # The step only ever replaces an outcome, so using it on refusals alone keeps every answer the agent gave.
    patient = [r["agent_correct"] if r["agent_action"] == "answer" else r["new_correct"] for r in open_]
    compare("correct, SQL only when giving up", [r["agent_correct"] for r in open_], patient)
    stepped = [r for r in open_ if r["sql_step"] == "answered"]
    for name, right in (("right", 1), ("wrong", 0)):
        part = [r for r in stepped if r["right_table"] == right]
        compare(f"correct, SQL used on the {name} table ({len(part)})", [r["agent_correct"] for r in part], [r["new_correct"] for r in part])
    print("  what the step did, source available:", dict(Counter(r["sql_step"] for r in open_)))
    right = [r for r in open_ if r["right_table"] == 1]
    print(f"  ended on the right table: {len(right)}, correct {sum(r['new_correct'] for r in right)}, "
          f"kept out by the check {sum(r['sql_step'] == 'kept_out' for r in right)}, "
          f"wrong SQL answer {sum(r['sql_step'] == 'answered' and not r['new_correct'] for r in right)}")
    for name, test in PLACES:
        part = [r for r in open_ if test(r["place_in_search"])]
        print(f"  right table {name:<18}{len(part):>4} questions, correct {sum(r['agent_correct'] for r in part)} -> {sum(r['new_correct'] for r in part)}")
    return len(open_), *result


def threshold():
    rows = load("threshold.csv")
    open_, hidden = ([r for r in rows if r["version"] == v] for v in ("open", "hidden"))
    refused = [r for r in hidden if r["agent_abstained"]]
    print(f"\nCHOOSING THE THRESHOLD: {len(open_)} other questions, agent alone {sum(r['agent_correct'] for r in open_)} correct, "
          f"{sum(r['agent_answered'] and not r['agent_correct'] for r in open_)} wrong")

    def used(r, way, limit):
        return r[f"{way}_answered"] and (r["agent_answered"] or r["overlap"] >= limit)

    for way in ("sql", "steps"):
        for limit in THRESHOLDS:
            new = [r[f"{way}_correct"] if used(r, way, limit) else r["agent_correct"] for r in open_]
            wrong = sum((used(r, way, limit) or r["agent_answered"]) and not ok for r, ok in zip(open_, new))
            print(f"  {way:<6} threshold {limit}: correct {sum(new)}, wrong {wrong}, refusals lost", share(sum(used(r, way, limit) for r in refused), len(refused)))
    print("  which table is meant? (correct with SQL at 0.8)")
    for name, test in PLACES:
        part = [r for r in open_ if test(r["place_in_search"])]
        good = sum(r["sql_correct"] if used(r, "sql", 0.8) else r["agent_correct"] for r in part)
        crowd = sum(r["other_files_matching_as_well"] >= 10 for r in part)
        print(f"  {name:<18}{len(part):>4} questions, correct {share(good, len(part))}; other files matching as well: "
              f"median {median(r['other_files_matching_as_well'] for r in part):g}, ten or more for {crowd / len(part):.0%}")


def pdfs():
    rows = load("pdfs.csv")
    print(f"\nFORMULA ON PDFS: {len(rows)} questions, {Counter(r['group'] for r in rows)}")
    result = None
    for score in ("lenient", "strict"):
        for arm, name in (("formula_seen", "formula, text the agent read"), ("steps_seen", "step by step, same text"), ("formula_page", "formula, whole page")):
            pair = compare(f"{name} ({score})", [r[f"agent_{score}"] for r in rows], [r[f"{arm}_{score}"] for r in rows], [r["file"] for r in rows])
            result = result or pair
    broken = [r for r in rows if r["right_pdf"] and r["agent_lenient"] and not r["formula_seen_lenient"]]
    had = [r for r in broken if r["formula_has_needed_numbers"] == 1]
    print(f"  right PDF, agent correct, formula wrong: {len(broken)}; not checkable {sum(r['formula_has_needed_numbers'] == '' for r in broken)}; "
          f"every needed number was in the formula in {len(had)}: {sum(r['formula_off_by_format'] for r in had)} right apart from "
          f"sign, factor 100 or unit, {sum(not r['formula_off_by_format'] for r in had)} the wrong calculation")
    compare("formula, sign, factor 100 and unit forgiven", [r["agent_lenient"] or r["agent_off_by_format"] for r in rows],
            [r["formula_seen_lenient"] or r["formula_off_by_format"] for r in rows], [r["file"] for r in rows])
    return len(rows), *result


def labels():
    rows = load("spreadsheet_labels.csv")
    print(f"\nTHE STORED ANSWER, REWORDED: {len(rows)} spreadsheet questions, count per check")
    for key in ("as_stored", "one_word_added_to_a_label", "values_only_in_order", "question_has_every_label_word"):
        print(f"  {key.replace('_', ' '):<32}{sum(r[key] for r in rows)}")


if __name__ == "__main__":
    first = tables()
    threshold()
    draw([("CSV tables, SQL", *first), ("PDFs, formula", *pdfs())], HERE / "chart.svg")
    labels()
