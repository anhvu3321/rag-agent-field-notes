"""Recompute every number in README.md from data/*.csv and redraw chart.svg.

    python analyze.py

Python 3.9+, standard library only.
"""
import csv
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = {"case_id", "group", "arm", "action"}
POSITIONS = {"ranked first": lambda r: r == 1, "listed 2nd to 5th": lambda r: r > 1, "not listed": lambda r: r == 0}


def load(name):
    with open(HERE / "data" / name, encoding="utf-8", newline="") as stream:
        return [{k: v if k in TEXT else int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def mcnemar(wins, losses):
    """Two-sided exact p-value on the questions where the two arms disagree."""
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n) if n else 1.0


def compare(label, before, after):
    wins, losses = sum(a > b for b, a in zip(before, after)), sum(a < b for b, a in zip(before, after))
    print(f"{label:<34}{sum(before):>6} -> {sum(after):<6} gained {wins:>2}, lost {losses:>2}, p = {mcnemar(wins, losses):.2g}")


def bootstrap_interval(differences, rounds=10_000, seed=0):
    """95% interval for the mean paired difference, resampling questions."""
    rng, n = random.Random(seed), len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def draw(stages, total, path):
    """Two bars per stage. Colours: slots 1 and 2 of a palette checked for colour-blind separation."""
    ink, muted, grid, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
    colours, names = ("#257de0", "#f47230"), ("Original retriever", "Fine-tuned retriever")
    left, width, top, bar, band = 210, 450, 108, 18, 66
    height = top + band * len(stages) + 44
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 {height}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-labelledby="t d">',
           '<title id="t">Better ranking did not become more correct answers</title>',
           '<desc id="d">' + " ".join(f"{s}: {a} with the original retriever, {b} with the fine-tuned one." for s, a, b in stages) + "</desc>",
           f'<rect width="740" height="{height}" fill="{surface}"/>',
           f'<text x="24" y="34" font-size="18" font-weight="600" fill="{ink}">Better ranking did not become more correct answers</text>',
           f'<text x="24" y="56" font-size="13" fill="{muted}">Questions out of {total} answerable, same agent, only the retriever changed</text>']
    for i, name in enumerate(names):
        x = 24 + i * 160
        out += [f'<rect x="{x}" y="73" width="12" height="12" rx="3" fill="{colours[i]}"/>',
                f'<text x="{x + 18}" y="84" font-size="13" fill="{ink}">{name}</text>']
    bottom = top + band * len(stages)
    for tick in (0, 50, 100, 150, 200):
        x = left + width * tick / 200
        out += [f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bottom}" stroke="{grid}"/>',
                f'<text x="{x}" y="{bottom + 20}" font-size="12" text-anchor="middle" fill="{muted}">{tick}</text>']
    for row, (stage, *values) in enumerate(stages):
        y = top + row * band + (band - 2 * bar - 2) / 2
        out.append(f'<text x="{left - 14}" y="{y + bar + 6}" font-size="14" text-anchor="end" fill="{ink}">{stage}</text>')
        for i, value in enumerate(values):
            y0, end = y + i * (bar + 2), left + width * value / 200
            out += [f'<path d="M{left} {y0}H{end - 4}a4 4 0 0 1 4 4V{y0 + bar - 4}a4 4 0 0 1 -4 4H{left}Z" fill="{colours[i]}"/>',
                    f'<text x="{end + 8}" y="{y0 + 14}" font-size="13" fill="{ink}">{value}</text>']
    path.write_text("\n".join(out + ["</svg>"]) + "\n", encoding="utf-8")


def main():
    retrieval, agent = load("retrieval.csv"), load("agent.csv")
    arms = {}
    for row in agent:
        arms.setdefault(row["arm"], {})[row["case_id"]] = row
    base, tuned = arms["base"], arms["finetuned"]
    assert base.keys() == tuned.keys() == arms["base_rerun"].keys()
    ids = [k for k in base if base[k]["answerable"]]
    hidden = [k for k in base if not base[k]["answerable"]]

    print(f"RETRIEVAL ALONE ({len(retrieval)} questions)")
    for label, hit in (("right file ranked first", lambda r: r == 1), ("right file in the top five", lambda r: 0 < r <= 5)):
        compare(label, [hit(r["rank_base"]) for r in retrieval], [hit(r["rank_finetuned"]) for r in retrieval])

    print(f"\nINSIDE THE AGENT ({len(ids)} answerable questions)")
    first = [[arm[k]["gold_rank"] == 1 for k in ids] for arm in (base, tuned)]
    listed = [[arm[k]["gold_rank"] > 0 for k in ids] for arm in (base, tuned)]
    opened = [[arm[k]["gold_opened"] for k in ids] for arm in (base, tuned)]
    correct = [[arm[k]["success"] for k in ids] for arm in (base, tuned)]
    for label, pair in (("right file ranked first", first), ("right file in the top five", listed),
                        ("right file opened", opened), ("correct answer, right citation", correct)):
        compare(label, *pair)
    low, high = bootstrap_interval([a - b for b, a in zip(*correct)])
    print(f"change in correct answers: {(sum(correct[1]) - sum(correct[0])) / len(ids):+.1%} (95% interval {low:+.1%} to {high:+.1%})")
    compare(f"correct refusals ({len(hidden)} hidden)", [base[k]["success"] for k in hidden], [tuned[k]["success"] for k in hidden])
    compare(f"all {len(base)} questions", [base[k]["success"] for k in base], [tuned[k]["success"] for k in base])

    print("\nHOW THE AGENT USES THE LIST (original retriever)")
    rate = {}
    for label, test in POSITIONS.items():
        rows = [base[k] for k in ids if test(base[k]["gold_rank"])]
        rate[label] = sum(r["success"] for r in rows) / len(rows)
        print(f"right file {label:<20}{len(rows):>4} questions, opened {sum(r['gold_opened'] for r in rows):>3}, correct {sum(r['success'] for r in rows):>2} ({rate[label]:.0%})")
    print("searches per question:", {r["searches"] for a in (base, tuned) for r in a.values() if r["answerable"]},
          " files opened per question:", {r["files_opened"] for a in (base, tuned) for r in a.values() if r["answerable"]})
    print("first file opened was ranked first:", sum(base[k]["first_opened_rank"] == 1 for k in ids), "of", len(ids))
    after = [base[k] for k in ids if base[k]["gold_opened"]]
    print(f"right file opened {len(after)}: correct {sum(r['success'] for r in after)}, "
          f"wrong answer {sum(r['action'] == 'answer' and not r['success'] for r in after)}, "
          f"gave up {sum(r['action'] != 'answer' for r in after)}; never opened {len(ids) - len(after)}")

    print("\nWHAT THE BETTER RANKING COULD BE WORTH")
    expected = sum(rate[label] * sum(test(tuned[k]["gold_rank"]) for k in ids) for label, test in POSITIONS.items())
    print(f"at the original success rates, the new rankings predict {expected:.1f} correct against {sum(correct[0])}: {expected - sum(correct[0]):+.1f}")
    ceiling = rate["ranked first"] * len(ids)
    print(f"if every right file were ranked first: about {ceiling:.0f}: {ceiling - sum(correct[0]):+.0f} (optimistic)")
    moved = [k for k in ids if base[k]["gold_rank"] != 1 and tuned[k]["gold_rank"] == 1]
    dropped = [k for k in ids if base[k]["gold_rank"] == 1 and tuned[k]["gold_rank"] != 1]
    for label, keys in (("moved to first place", moved), ("dropped from first place", dropped)):
        print(f"{label}: {len(keys)} questions, opened {sum(base[k]['gold_opened'] for k in keys)} -> {sum(tuned[k]['gold_opened'] for k in keys)}, "
              f"correct {sum(base[k]['success'] for k in keys)} -> {sum(tuned[k]['success'] for k in keys)}")

    print("\nCONTROL")
    same = sum({**base[k], "arm": 0} == {**arms["base_rerun"][k], "arm": 0} for k in base)
    print(f"second run of the original setup gives identical rows for {same} of {len(base)} questions")

    draw([("Right file ranked first", *map(sum, first)), ("Agent opened it", *map(sum, opened)),
          ("Answered correctly", *map(sum, correct))], len(ids), HERE / "chart.svg")


if __name__ == "__main__":
    main()
