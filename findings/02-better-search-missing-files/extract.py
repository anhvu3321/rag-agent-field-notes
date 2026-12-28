"""Turn the raw agent traces into the small per-question tables in data/.

This is here to show how the tables were made. It needs the private source project (raw traces, gold
labels, scorer), so it will not run from this repository alone. Everything downstream (analyze.py) will.

    cd <source project> && python -B <this file>
"""
import csv
import sys
from collections import Counter
from pathlib import Path

SOURCE = Path.cwd()
sys.path.insert(0, str(SOURCE))

from experiments.kaggle_agent_r8_onpolicy.reward import _fields  # noqa: E402
from scripts.build_kaggle_sft_tabular_10k import split_data  # noqa: E402
from scripts.build_search_compare import r10_questions, words  # noqa: E402
from scripts.diagnose_spreadsheet_failures import values_right  # noqa: E402
from scripts.mask_tabular_dataset import read_rows  # noqa: E402
from scripts.score_search_compare import FOLDER, finished, opened  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def first_list(result):
    """Files of the first document search, best first."""
    for step in result["trace"]:
        seen = step.get("observation")
        if step["action"] == "search_docs" and isinstance(seen, dict) and "matches" in seen:
            return [m["file"] for m in seen["matches"]]
    return []


def write(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


train = split_data("train")[2]
cases = {c["case_id"]: c for c in train}
labels = {(r["case_id"], r["version"]): r for r in read_rows(FOLDER / "labels.jsonl")}
runs = {row["case_id"]: row["runs"] for path in finished(FOLDER, "rollouts-*.jsonl") for row in read_rows(path)}
source_number = {f: i for i, f in enumerate(sorted({r["file"] for r in labels.values()}))}
rows = []
for (case_id, version), label in sorted(labels.items()):
    gold = cases[case_id]["gold"]
    needed = set(gold["files"])
    for arm in ("old", "new"):
        result, marks = runs[case_id][f"{version}-{arm}"]["result"], label[arm]
        listed, read = first_list(result), opened(result)
        sheets = [s["observation"]["cells"] for s in result["trace"] if s["action"] == "read_xlsx"
                  and isinstance(s.get("observation"), dict) and "cells" in s["observation"]]
        kinds = Counter(f.rsplit(".", 1)[-1] for f in listed)
        lost = Counter(f.rsplit(".", 1)[-1] for f in needed - set(listed))
        answered = result["action"] == "answer"
        labelled = label["group"] == "spreadsheet" and version == "open"
        rows.append({
            "case_id": case_id, "group": label["group"], "source": source_number[label["file"]], "version": version, "arm": arm,
            "unseen_when_choosing": int(label["set"] == "confirm"), "files_needed": len(needed),
            "needed_listed": len(needed & set(listed)), "needed_opened": len(needed & read), "files_opened": len(read),
            "searches": sum(s["action"] == "search_docs" for s in result["trace"]),
            "best_rank": next((i for i, f in enumerate(listed, 1) if f in needed), 0),
            "listed": len(listed), "listed_xlsx": kinds["xlsx"], "listed_pdf": kinds["pdf"], "missing_xlsx": lost["xlsx"],
            "sheet_reads": len(sheets), "empty_sheet_reads": sum(not cells for cells in sheets),
            "action": result["action"], "step_limit": int(bool(result["forced"])),
            "correct": int(marks["correct"]), "correct_and_cited": int(marks["success"]),
            # Spreadsheet answers hold several labelled values; 0 values means the reference also contains prose.
            "values_asked": len(_fields(gold["answers"][0])) if labelled else "",
            "values_right": int(bool(answered and values_right(result["answer"], gold["answers"][0]))) if labelled else ""})
write("agent.csv", rows)
learned = r10_questions()
count = Counter(len(c["gold"]["files"]) for c in train if words(c["question"]) in learned)
write("training.csv", [{"files_needed": k, "questions": count[k]} for k in sorted(count)])
