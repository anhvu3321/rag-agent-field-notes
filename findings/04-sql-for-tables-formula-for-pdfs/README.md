# Letting the model write SQL helped. Letting it write a formula did not.

My RAG agent answers questions about CSV tables badly. It reads a few rows and then does the counting and comparing in its head. So I let a model write the computation and let code run it.

On tables the model wrote a SQL query, and correct answers went from 60 to 95 out of 476. On PDFs it wrote a formula, and they went from 189 to 157 out of 504.

![On 476 questions about CSV tables, correct answers went from 60 to 95 with SQL. On 504 questions about PDFs they went from 189 to 157 with a formula.](chart.svg)

Code never makes an arithmetic mistake. It also cannot tell that the model chose the wrong arithmetic.

## What I changed

Nothing was trained. The new step runs once, when the agent first wants to answer or give up. The writer is the original Qwen2.5-7B-Instruct, not the version I fine-tuned for the agent.

- **Tables:** the writer sees the question and the whole table, and replies with one SQLite query or says the table does not hold the answer. The result of the query becomes the answer. Tables too large for the prompt are left alone.
- **PDFs:** the writer sees the question and the text the agent has read, and replies with a formula over numbers from that text. The result replaces the agent's answer.

In [note 3](../03-whole-table-more-guesses/), showing the whole table made the agent guess on wrong tables. So when the agent wants to give up, SQL may answer only if the question and the table share enough words, with rare words counting more. When the agent already wants to answer, SQL always gets its turn, because no correct refusal can be lost there.

I chose the threshold for that check on 1,155 other questions, then ran the finished agent once on 476 questions it had never been run on. The rules were fixed before each run: significantly more correct answers, and at most 5% of the correct refusals lost.

## SQL on tables

| 476 questions | Agent alone | With SQL | Gained / lost, p |
|---|---:|---:|---:|
| Correct | 60 | **95** | 51 / 16, < 0.001 |
| Wrong | 140 | 124 | 26 / 42, 0.07 |
| Correct refusals lost, source hidden | | 6 of 405 (1.5%) | |

p-values are from the exact McNemar test, which compares two runs question by question. Both conditions are met, so the step is now part of the agent.

**Most of the gain comes from replacing answers, not from giving up less.** Using SQL only when the agent wants to give up gives 69 correct answers instead of 95.

**SQL is only part of the reason.** On the 1,155 questions I also let the same writer reason step by step over the whole table, without SQL:

| 1,155 questions, threshold 0.8 | Correct | Wrong | Correct refusals lost |
|---|---:|---:|---:|
| Agent alone | 170 | 377 | |
| Step by step | 207 | 384 | 2.3% |
| **SQL** | **229** | 360 | 2.1% |

Step by step already recovers more than half of the gain. Seeing the whole table and using the original model seem to matter as much as running code.

## A formula on PDFs

| 504 questions | Correct | Gained / lost, p |
|---|---:|---:|
| Agent alone | **189** | |
| Formula, text the agent read | 157 | 26 / 58, < 0.001 |
| Formula, whole page | 151 | 24 / 62, < 0.001 |
| Step by step, text the agent read | 183 | 33 / 39, 0.56 |

I dropped it. To see why, I looked at the 57 questions where the agent had the right PDF and the right answer, and the formula got it wrong. In 36 of them every number needed was in the formula:

- **22 are the wrong calculation.** Asked for the change in an amount, the model often wrote the percentage change: `(1785 - 1189) / 1189` instead of `1785 - 1189`.
- **14 are the right calculation in the wrong form**, such as `0.1885%` for 18.85%, a wrong sign, or an added "million".

**Fixing the form would not save it.** If I forgive the sign, a factor of 100 and the unit for both, it is 204 for the agent and 187 for the formula (p = 0.06). The harm is smaller, but there is still no gain.

Step by step reasoning did not beat the agent here either, while on tables it did. I can only guess why: the agent already reads most of what it needs from a PDF, but only a few rows of a table.

## What is left is mostly not about computing

With SQL the agent still answers only 95 of 476 questions, 20%. On the 1,155 questions I checked where the right table was in the search results:

| The right table is | Questions | Correct with SQL | Ten or more other files match the question as well |
|---|---:|---:|---:|
| Listed first | 526 | 209 (40%) | 24% |
| Listed 2nd to 5th | 211 | 18 (9%) | 60% |
| Not listed | 418 | 2 (0.5%) | **94%** |

Many of these questions never say which table they mean: "what country had the most medals?", "who won the last championship recorded on this table?". They were written by someone looking at the table. My agent has to find it among 1,783 files.

So the 20% mixes two things: answering from a table, and guessing which table is meant. I will stop tuning the table search on this set. A real assistant should ask which table the user means.

**Spreadsheets have a different measuring problem.** In [note 2](../02-better-search-missing-files/) none of the 173 answers was correct. The grader compares labels as well as values, and only 41 of 148 questions contain the words of the labels it expects. When I added one word to a label of the stored answers themselves, the grader rejected all 148. Strict labels are not why the score is zero, since ignoring them rescues one answer, but they would hide much of any progress.

## What I would do differently

- **Compare with plain reasoning as well.** Without that row I would have credited SQL with the whole gain.
- **Do not carry a result over to another file type.** The same idea and the same model gave opposite results.
- **Ask whether the question can be answered** before improving the part that fails to answer it. A score split by where the right file was found shows this quickly.

## Limits

- One agent and one 7B writer. A stronger model may choose the right calculation more often.
- The PDF test replaced answers in recorded runs, and its questions had been used before to study errors. The SQL result comes from a full run on questions no agent had met.
- The document search had been chosen partly on questions from the same split as the 476, so 60 and 95 may be slightly high. Both runs use the same search, so the comparison is not affected.
- PDF answers are scored leniently: `34.07%` counts when 34.07 is stored. With the strict grader the formula also loses, 144 to 121 (p = 0.008).
- The breakdowns of the 57 formula errors, the search results and the labels were made after I saw the scores. They explain the results and were not planned tests.
- "Match the question as well" compares words, not meaning.

## Reproduce

```
python analyze.py
```

Python 3.9 or later, no packages. It prints the numbers above and redraws the chart.

- `data/tables.csv`: the 476 questions, with the source available and hidden. `sql_step` says what the step did, `right_table` whether the last table read was the one the question is about, and `place_in_search` is 0 when the right table was not listed.
- `data/threshold.csv`: the 1,155 questions used to choose the threshold, with the word overlap and what each way of answering would give.
- `data/pdfs.csv`: the 504 PDF questions, each arm scored strictly and leniently.
- `data/spreadsheet_labels.csv`: what the grader says to 148 stored answers, unchanged and reworded.
- `extract.py`: how the tables were made from the raw traces. It needs the agent's own repository, which is not public.
