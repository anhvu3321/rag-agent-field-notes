"""Turn the raw agent traces into the small per-question tables in data/.

This is here to show how the tables were made. It needs the private source project (raw traces, gold
labels, scorer), so it will not run from this repository alone. Everything downstream (analyze.py) will.

    cd <source project> && python -B <this file>
"""
import csv
import json
import sys
from pathlib import Path

SOURCE = Path.cwd()
sys.path.insert(0, str(SOURCE))

from experiments.kaggle_agent_r8_onpolicy.reward import outcome  # noqa: E402
from scripts.build_kaggle_sft_tabular_10k import split_data  # noqa: E402
from scripts.mask_tabular_dataset import read_rows  # noqa: E402
from scripts.score_q7b_blind import reference  # noqa: E402
from scripts.slice_rollouts import parse_call  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
RESULTS = SOURCE / "results"
ARMS = {
    "base": "agent-rag-q7b-r12-v1/agent-rag-q7b-r12-v1/q7b_sft-val-rollouts.jsonl",
    "base_rerun": "agent-rag-q7b-r14-val-v1/agent-rag-q7b-r14-val-v1/r10_rerun-val-rollouts.jsonl",
    "finetuned": "agent-rag-q7b-ftret-val-v1/agent-rag-q7b-ftret-val-v1/r10_ftret-val-rollouts.jsonl",
}
RANKS = "agent-rag-retriever-ft-v1/eval-score/{}/ranks.jsonl"


def trace_facts(result, gold_files):
    """What the agent searched for and opened, read from the saved trace."""
    handles, gold = result["document_handles"], set(gold_files)
    first_list, searches, opened = None, 0, []
    for step in result["trace"]:
        seen = step.get("observation")
        action, args = parse_call(step.get("raw"))
        action = step.get("action") or action or ""
        if not isinstance(seen, dict) or "error" in seen:
            continue
        if action == "search_docs":
            searches += 1
            if first_list is None:
                first_list = [handles.get(m.get("doc_id")) for m in seen.get("matches") or []]
        elif action.startswith("read_"):
            file = handles.get(args.get("doc_id"))
            if file and file not in opened:
                opened.append(file)
    listed = first_list or []
    gold_rank = next((i for i, f in enumerate(listed, 1) if f in gold), 0)
    first_opened_rank = listed.index(opened[0]) + 1 if opened and opened[0] in listed else 0
    return dict(searches=searches, gold_rank=gold_rank, files_opened=len(opened),
                first_opened_rank=first_opened_rank, gold_opened=int(any(f in gold for f in opened)))


def write(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


refs = {r["case_id"]: r for r in split_data("eval")[2]}
agent = []
for arm, path in ARMS.items():
    for row in read_rows(RESULTS / path):
        local = refs[row["case_id"]]
        ref, result = reference(local["gold"]), row["result"]
        agent.append(dict(case_id=row["case_id"], group=local["group"], answerable=int(ref["answerable"]), arm=arm,
                          **trace_facts(result, local["gold"]["files"] if ref["answerable"] else []),
                          action=result["action"], forced=int(result["forced"]),
                          success=int(outcome(result, ref)["success"])))
write("agent.csv", agent)

ranks = {}
for encoder in ("base", "finetuned"):
    for row in read_rows(RESULTS / RANKS.format(encoder)):
        if row["mode"] == "rrf":
            key = ranks.setdefault(row["case_id"], dict(case_id=row["case_id"], group=row["group"]))
            key[f"rank_{encoder}"] = row["rank"] or 0
write("retrieval.csv", list(ranks.values()))
