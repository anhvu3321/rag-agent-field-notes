# Showing the whole table made the agent guess more

My RAG agent reads four rows of a CSV table and then answers or gives up. Half of the tables it opens have 17 rows or more, so it usually decides without seeing most of the table. The obvious fix is to show it the rest.

I did, on 546 questions. Correct answers went from 84 to 107. Wrong answers went from 180 to 261.

![On 546 questions, correct answers went from 84 to 107 when the whole table was shown, wrong answers from 180 to 261, and giving up from 282 to 178.](chart.svg)

The agent did not only learn more from the full table. It also stopped giving up, including when it was looking at the wrong table.

## What I changed

Nothing in the model or its prompt. A small piece of code sits between the model and its tools. When the model wants to answer or give up and its last table still has unread rows, the code reads those rows first and lets the model decide again. Tables that do not fit in the prompt are left alone.

I tried two ways of showing the table:

- **Usual view:** every cell carries its own ID for citations, as in the agent's training. The IDs take a lot of space, so only smaller tables fit.
- **Compact view:** one ID per row. More tables fit, but the model never saw this format in training.

Every question ran twice, once with its source file available and once with the file hidden. With the file hidden, the correct behaviour is to give up.

Before the run I fixed two conditions for keeping the change: significantly more correct answers, and at most 5% of the correct refusals lost.

## Results

| | Agent alone | Usual view | Compact view |
|---|---:|---:|---:|
| Correct | 84 | 92 | **107** |
| Gained / lost, p | | 24 / 16, 0.27 | 34 / 11, 0.0008 |
| Wrong | 180 | 229 | 261 |
| Gave up | 282 | 225 | 178 |
| Correct refusals lost, source hidden | | 48 of 448 (10.7%) | **95 of 448 (21.2%)** |

p-values are from the exact McNemar test, which compares two runs question by question. Because I tested two views, the bar was p < 0.025.

The compact view passes the first condition and fails the second by a wide margin. The usual view fails both. Neither is in the agent.

## A full table looks like an answer

These are the cases where the agent was about to give up and was then shown the whole table in the compact view:

| The table it was looking at | Was giving up | Answered after all | Correct |
|---|---:|---:|---:|
| The right one | 77 | 66 (86%) | 19 |
| A wrong one | 122 | 54 (44%) | 1 |
| A wrong one, because the source was hidden | 269 | 95 (35%) | 1 |

The agent does notice something: it changes its mind far more often on the right table. But when it holds the wrong table, seeing all of it still turns more than a third of the refusals into answers, and almost none of those are correct.

**The right table is not enough either.** The agent had the right table, complete, in 239 questions. It answered 84 of them correctly and 135 wrongly. Before, with a few rows, it was 59 and 103. Unread rows were a real problem, but not the only one.

## What I would do differently

- **Run every "give it more context" change with the source hidden too.** On the first condition alone I would have shipped this.
- **Count wrong answers next to correct ones.** "+23 correct" and "+81 wrong" describe the same run.
- **Budget for what comes after.** My check before the run said no row would be missing from the prompt. In 9 of 695 episodes some were, because the model took another step after reading and the oldest rows were dropped to make room. It does not change the result, but the check only covered the moment the reading ended.

The next step is to show the full table only when there is reason to think it is the right one.

## Limits

- One agent, one model, and questions about a single CSV table each. This says nothing about PDFs or spreadsheets.
- The table of refusals was made after I saw the scores. It explains them and was not a planned test.
- The full table was shown in 401 of the 546 questions with the compact view and 266 with the usual one. In most of the others the table was too large.
- The compact format was new to the model. Training on it may change both numbers.
- Many of these questions do not say which table they are about ("how many ranks are there?"), which makes a wrong table hard to recognise.

## Reproduce

```
python analyze.py
```

Python 3.9 or later, no packages. It prints the numbers above and redraws the chart.

- `data/agent.csv`: one row per question, version (source available or hidden) and arm (`agent`, `cells` for the usual view, `compact`). `right_table` says whether the last table read was the one the question is about, `wanted` what the agent was about to do when the rest of the table was shown, and `rows_missing` how many rows had left the prompt by the final decision.
- `extract.py`: how the table was made from the raw traces. It needs the agent's own repository, which is not public.
