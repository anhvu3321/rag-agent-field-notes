# A better retriever, the same agent

I fine-tuned the retriever of a RAG agent. On its own it got clearly better: the right file ranked first for 888 of 1,280 questions, up from 836. Inside the agent, correct answers went from 68 to 67 out of 235.

![Right file ranked first: 156 with the original retriever, 164 with the fine-tuned one. Agent opened it: 172 and 175. Answered correctly: 68 and 67.](chart.svg)

This does not show that retrieval is unimportant. It shows how little of a ranking gain reached the answer in this agent, and that I could have estimated this before spending the GPU time.

## What I changed

Search fuses two rankings, BM25 and the embedding model `multilingual-e5-small`. I fine-tuned only the embedding model, on 4,109 training questions. The agent, its prompts, BM25 and the fusion stayed the same.

I then ran the agent on the same 300 questions with each retriever. In 235 of them the source file is available. In the other 65 it is hidden, and the correct behaviour is to abstain.

An answer counts as correct only if the value is right and the right file is cited.

## Results

| | Original | Fine-tuned | Gained / lost | p |
|---|---:|---:|---:|---:|
| **Retrieval alone, 1,280 questions** | | | | |
| Right file ranked first | 836 | 888 | 76 / 24 | 0.0000002 |
| Right file in the top five | 1,078 | 1,098 | 29 / 9 | 0.002 |
| **Inside the agent, 235 questions** | | | | |
| Right file ranked first | 156 | 164 | 13 / 5 | 0.10 |
| Right file opened | 172 | 175 | 8 / 5 | 0.58 |
| Correct answer | 68 | 67 | 3 / 4 | 1.00 |
| **Hidden source, 65 questions** | | | | |
| Correctly abstained | 51 | 52 | 3 / 2 | 1.00 |

p-values are from the exact McNemar test, which compares the two runs question by question.

The change in correct answers is −0.4 percentage points, with a 95% interval of −2.6 to +1.7. A small gain or a small loss would both fit this data.

## Where the gain went

**The agent opens one file and stops.** In all 235 questions, with either retriever, it searched once and opened one file. That was the first file in the list 214 times out of 235 with the original retriever. So its chance of success depends heavily on the first position:

| Where the right file was (original retriever) | Questions | Opened | Correct |
|---|---:|---:|---:|
| First | 156 | 154 | 61 (39%) |
| Second to fifth | 50 | 18 | 7 (14%) |
| Not listed | 29 | 0 | 0 |

**Opening the right file is not enough.** The agent opened it 172 times and was correct 68 times. In 75 cases it gave a wrong answer and in 29 it gave up. That is 104 questions lost after retrieval had done its job, against 63 where the right file was never opened.

**The questions that moved up did not become correct.** The new retriever moved the right file to first place for 13 questions. The agent then opened it in 12 of them, up from 6, but the number correct stayed at 2.

## What I should have calculated first

The table above gives a quick estimate. Multiply the number of questions at each position by the success rate at that position:

- With the fine-tuned retriever's rankings, about 70 correct answers, against 68. **A gain of about 2 questions**, too small to detect with 235.
- With every right file ranked first, about 92. This is optimistic, because the questions a retriever gets wrong may also be harder to answer.

I had noted before the run that a significant gain was unlikely, since only 13 questions moved to first place and 5 moved away. This estimate would have put a number on it.

**If you are about to improve a retriever inside an agent**, first measure how often the agent succeeds when the right file is ranked first. That rate is a rough ceiling on what better ranking can give you. Here it was 39%, so reading and answering is the larger problem.

## Limits

- One agent, one embedding model, and 478 documents in the evaluation set.
- The estimate uses success rates from the same run it is compared with, so it is a rough guide and not a test.
- The 300 questions had been used in earlier experiments on this agent. They were not used to train the retriever or to choose its checkpoint.
- The retriever's training questions share no source file with the 1,280 evaluation questions. One evaluation question has the same wording as a training question, but about a different table.
- The choice of rank fusion over BM25 alone was made earlier on the evaluation split. Both retrievers here use it.
- The agent always picks its most likely output. Repeating the original run gave the same searches, files and outcomes for all 300 questions, so the differences are not run-to-run noise.

## Reproduce

```
python analyze.py
```

Python 3.9 or later, no packages. It prints every number above and redraws the chart.

- `data/retrieval.csv`: rank of the right file for each question, before and after fine-tuning. 0 means it was not ranked.
- `data/agent.csv`: one row per question and run, with the rank of the right file, what the agent opened and whether it succeeded. `base_rerun` is the repeated original run.
- `extract.py`: how the tables were made from the raw traces. It needs the agent's own repository, which is not public.
