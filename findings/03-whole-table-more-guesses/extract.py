"""Turn the raw agent traces into the small per-question table in data/.

This is here to show how the table was made. It needs the private source project (raw traces, gold
labels, scorer), so it will not run from this repository alone. Everything downstream (analyze.py) will.

    cd <source project> && python -B <this file>
"""
import csv
import json
import sys
from pathlib import Path

SOURCE = Path.cwd()
sys.path.insert(0, str(SOURCE))

from scripts.build_kaggle_sft_tabular_10k import split_data  # noqa: E402
from scripts.diagnose_table_rows_lost import after_reading  # noqa: E402
from scripts.mask_tabular_dataset import read_rows  # noqa: E402
from scripts.rescore_same_value import score  # noqa: E402
from scripts.score_q7b_compact_table import FOLDER as COMPACT  # noqa: E402
from scripts.score_q7b_read_table import FOLDER as CELLS  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"


def load(folder):
    return {row["case_id"]: row["versions"] for path in sorted(folder.glob("shard-*/rollouts-*.jsonl")) for row in read_rows(path)}


gold = {c["case_id"]: c["gold"] for c in split_data("train")[2]}
runs = {"cells": load(CELLS), "compact": load(COMPACT)}
assert runs["cells"].keys() == runs["compact"].keys()
rows = []
for case_id in sorted(runs["cells"]):
    for version in ("open", "hidden"):
        for arm in ("agent", "cells", "compact"):
            item = runs["cells" if arm == "agent" else arm][case_id][version]
            result = (item["natural"] if arm == "agent" else item["guarded"] or item["natural"])["result"]
            event = item["events"][0] if item["events"] else {}
            read_on = next((e for e in item["events"] if e["outcome"] == "read_on"), None)
            late = after_reading(item["events"])
            rows.append({
                "case_id": case_id, "version": version, "arm": arm, "action": result["action"],
                "step_limit": int(bool(result["forced"])), "correct": int(score(result, gold[case_id])["correct"]),
                # The last table the agent had read when it first wanted to finish, before any guard acted.
                "right_table": int(event["file"] in gold[case_id]["files"]) if event else "",
                "rows_read": event.get("rows_read", ""), "table_rows": event.get("rows", ""),
                "guard_acted": int(bool(read_on)) if arm != "agent" else "",
                "wanted": json.loads(read_on["wanted"])["action"] if read_on and arm != "agent" else "",
                "rows_missing": max(late[1], 0) if late and arm != "agent" else ""})
with open(OUT / "agent.csv", "w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows))
