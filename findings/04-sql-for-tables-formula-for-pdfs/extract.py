"""Turn the raw agent traces into the small per-question tables in data/.

This is here to show how the tables were made. It needs the private source project (raw traces, gold
labels, scorer), so it will not run from this repository alone. Everything downstream (analyze.py) will.

    cd <source project> && python -B <this file>
"""
import csv
import json
import re
import sys
from pathlib import Path

SOURCE = Path.cwd()
sys.path.insert(0, str(SOURCE))

from scripts import diagnose_spreadsheet_ceiling as sheets  # noqa: E402
from scripts.build_kaggle_q7b_page_formula import recorded  # noqa: E402
from scripts.build_kaggle_sft_tabular_10k import split_data  # noqa: E402
from scripts.build_search_compare import group_of  # noqa: E402
from scripts.diagnose_opened_file_failures import RAW, finqa_needed, numbers, rounded, tatqa_index, tatqa_needed  # noqa: E402
from scripts.diagnose_wrong_table import Coverage, episodes  # noqa: E402
from scripts.mask_tabular_dataset import read_rows  # noqa: E402
from scripts.rescore_same_value import score  # noqa: E402
from scripts.score_q7b_gated_sql import FOLDER as FINAL  # noqa: E402
from scripts.score_q7b_page_formula import ARMS, FOLDER as PDF, with_step  # noqa: E402
from scripts.score_q7b_read_table import judged  # noqa: E402
from scripts.score_q7b_sql_replay import FOLDER as REPLAY  # noqa: E402
from scripts.score_q7b_table_gate import FOLDER as CHOOSING  # noqa: E402
from scripts.simulate_gated_sql import states  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def logs(folder):
    return [row for path in sorted(folder.glob("shard-*/rollouts-*.jsonl")) for row in read_rows(path)]


def numbered(files):
    return {file: i for i, file in enumerate(sorted(set(files)))}


def write(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


def place(file, listed):
    """Position of the needed file in the first search, 0 when it is not among the five."""
    return listed.index(file) + 1 if file in listed else 0


def off_by_format(answer, stored):
    """The stored number apart from its sign, a factor of 100 or a unit word such as million. Reads the stored answer."""
    given, goal = ([abs(float(n)) for n in numbers(str(text))] for text in (answer, stored))
    return len(given) == len(goal) == 1 and any(abs(given[0] * scale - goal[0]) <= 0.005 * goal[0] for scale in (1, 100, 0.01))


def final_run():
    cases = {c["case_id"]: c["gold"] for c in split_data("eval")[2]}
    runs = {row["case_id"]: row for row in logs(FINAL)}
    listed = {i: seen["open"][0] for i, _, _, seen in episodes(FINAL, "eval")}
    table = numbered(cases[i]["files"][0] for i in runs)
    for case_id in sorted(runs):
        gold = cases[case_id]
        marks = judged(runs[case_id], gold)
        for version in ("open", "hidden"):
            item = runs[case_id]["versions"][version]
            alone = item["natural"]["result"]
            new = (item["guarded"] or item["natural"])["result"]
            event = item["events"][0] if item["events"] else {}
            yield {"case_id": case_id, "table": table[gold["files"][0]], "version": version,
                   "agent_action": alone["action"], "agent_step_limit": int(bool(alone["forced"])),
                   "agent_correct": int(marks[version]["arms"]["natural"]["correct"]),
                   "sql_step": {"read_on": "answered"}.get(event.get("outcome"), event.get("outcome", "")),
                   "new_action": new["action"], "new_correct": int(marks[version]["arms"]["guarded"]["correct"]),
                   # The last table read when the agent first wanted to finish.
                   "right_table": int(event["file"] in gold["files"]) if event.get("file") else "",
                   "place_in_search": place(gold["files"][0], listed[case_id]) if version == "open" else ""}


def choosing_the_threshold():
    data, coverage = states(CHOOSING, REPLAY, ("base_sql", "base_steps")), Coverage()
    questions = {i: (question, file, seen["open"][0]) for i, question, file, seen in episodes(CHOOSING, "train")}
    table = numbered(file for _, file, _ in questions.values())
    for case_id in sorted(questions):
        question, file, listed = questions[case_id]
        scores = coverage(question)
        for version in ("open", "hidden"):
            state = data[version][case_id]
            row = {"case_id": case_id, "table": table[file], "version": version,
                   "agent_answered": int(state["alone"]["answered"]), "agent_abstained": int(state["abstained"]),
                   "agent_correct": int(state["alone"]["correct"]), "overlap": f"{state['overlap']:.9f}"}
            for arm, name in (("base_sql", "sql"), ("base_steps", "steps")):
                row[f"{name}_answered"] = int(arm in state["arms"])
                row[f"{name}_correct"] = int(state["arms"].get(arm, {}).get("correct", False))
            row["place_in_search"] = place(file, listed) if version == "open" else ""
            row["other_files_matching_as_well"] = int((scores >= scores[coverage.at[file]]).sum()) - 1 if version == "open" else ""
            yield row


def pdf_questions():
    done = {row["case_id"]: row["texts"] for row in logs(PDF)}
    finqa = json.loads((RAW / "finqa-programs-train.json").read_bytes())
    tatqa = tatqa_index(json.loads((RAW / "tatqa-programs-train.json").read_bytes()))
    states_ = [(case, result, found) for case, version, result, found in recorded() if version == "open"]
    file = numbered(case["gold"]["files"][0] for case, _, _ in states_)
    for case, result, found in sorted(states_, key=lambda s: s[0]["case_id"]):
        arms, gold = done[case["case_id"]][found["id"]] if found else None, case["gold"]
        row = {"case_id": case["case_id"], "group": group_of(case), "file": file[gold["files"][0]],
               "right_pdf": int(bool(found) and found["file"] in gold["files"])}
        for name, one in (("agent", result), *((arm, with_step(result, found, arms, arm)) for arm in ARMS)):
            marks = score(one, gold)
            row[f"{name}_strict"], row[f"{name}_lenient"] = int(marks["correct"]), int(marks["correct_2"])
        for name, one in (("agent", result), ("formula", with_step(result, found, arms, "formula_seen"))):
            missed = one["action"] == "answer" and not row["agent_lenient" if name == "agent" else "formula_seen_lenient"]
            row[f"{name}_off_by_format"] = int(missed and off_by_format(one["answer"], gold["answers"][0]))
        # Did the formula use every number of the annotated calculation? Empty when no calculation is annotated.
        needed = finqa_needed(case, finqa) if row["group"] == "FinQA" else tatqa_needed(case, tatqa)
        written = arms["formula_seen"]["calls"][-1]["text"] if arms and arms["formula_seen"].get("calls") else ""
        formula = re.search(r"formula:(.*)", written)
        row["formula_has_needed_numbers"] = int(bool(formula) and needed <= rounded(numbers(formula[1]))) if needed else ""
        yield row


def spreadsheet_labels():
    ids = {r["case_id"] for r in read_rows(sheets.FOLDER / "labels.jsonl") if r["version"] == "open" and r["group"] == "spreadsheet"}
    for case in split_data("train")[2]:
        if case["case_id"] in ids and sheets._fields(case["gold"]["answers"][0]):
            marks, asked = sheets.relabelled(case), set(re.findall(r"[a-z]+", case["question"].lower()))
            named = all(set(re.findall(r"[a-z]+", target["label"].lower())) <= asked for target in case["gold"]["targets"])
            yield {"case_id": case["case_id"], **{k: int(marks[k]) for k in ("as_stored", "one_word_added_to_a_label", "values_only_in_order")},
                   "question_has_every_label_word": int(named)}


write("tables.csv", list(final_run()))
write("threshold.csv", list(choosing_the_threshold()))
write("pdfs.csv", list(pdf_questions()))
write("spreadsheet_labels.csv", list(spreadsheet_labels()))
