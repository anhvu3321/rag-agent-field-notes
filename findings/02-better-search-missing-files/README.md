# A better search that lost the second file

I replaced the document search of a RAG agent. Correct answers went from 160 to 180 out of 977, and the new search passed the rule I had written before the run.

Then I looked at the questions that need two or three files. My ranking metric had gone up on them too. But the complete set of files was now in the list for 40 of those 97 questions, down from 62.

![On 97 spreadsheet questions that need several files, a needed file is listed first for 72 with the old search and 84 with the new one. Every needed file is listed for 62 and 40. The agent opened every one for 2 and 2.](chart.svg)

The metric looked only at the best-ranked needed file. When a question needs two files, that number can improve while the second file disappears.

## What I changed

Both searches combine BM25 with the embedding model `multilingual-e5-small` and list five files.

- **Old:** each passage is cut at 640 characters, and the rest is never indexed.
- **New:** the complete text is indexed, along with page-sized sections and the file path.

The model, its prompts and its tools stayed the same. I ran both searches on the same 977 questions, and ran 327 of them again with the source file hidden, where the correct behaviour is to give up.

## The overall result is positive, but uneven

| Correct answers | Questions | Old | New | Gained / lost | p |
|---|---:|---:|---:|---:|---:|
| **All** | 977 | 160 | **180** | 48 / 28 | 0.029 |
| TAT-DQA | 400 | 95 | 118 | 38 / 15 | 0.002 |
| FinQA | 104 | 24 | 26 | 3 / 1 | 0.62 |
| WikiTableQuestions | 300 | 41 | 36 | 7 / 12 | 0.36 |
| Spreadsheets | 173 | 0 | 0 | 0 / 0 | 1.00 |

p-values are from the exact McNemar test, which compares the two runs question by question. Treating all questions about one source file as a unit gives p = 0.047 for the first row, so the gain is only just significant.

- **Almost all of the gain is TAT-DQA.**
- **FinQA got more wrong answers**, 55 to 66 (p = 0.003). In 10 questions the agent used to give up without opening the right file. Now it opens the file and answers incorrectly.
- **With the source hidden**, wrong answers went from 99 to 86 (p = 0.053), so the new search did not make the agent guess more.

## What the metric missed

All 173 spreadsheet questions failed with both searches, so I checked how many files each one needs. For 97 of them it is two or three, usually a workbook and a PDF.

| 97 questions that need several files | Old | New | Gained / lost | p |
|---|---:|---:|---:|---:|
| A needed file is listed first | 72 | 84 | 18 / 6 | 0.02 |
| At least one needed file is listed | 90 | 96 | 6 / 0 | 0.03 |
| **Every needed file is listed** | **62** | **40** | 5 / 27 | 0.0001 |
| The agent opened every one | 2 | 2 | 2 / 2 | 1.00 |

The first two rows are what I had been measuring. Only the third shows the problem.

**PDFs pushed the workbooks out.** Across the 173 lists, workbooks fell from 580 of 865 places to 240, and PDFs rose from 281 to 580. Of the 72 needed files the new search does not list, 71 are workbooks. My guess is that indexing the complete text helps long PDFs most, but I have not tested that.

The other 76 spreadsheet questions need one file, and there the new search is also worse: it lists the file for 63, down from 72 (p = 0.01).

None of this cost a correct answer yet, because the agent had none to lose.

## Why no spreadsheet answer is correct

**The agent opens one file and stops.** It searched once for each of the 97 questions and opened a single file in 92 or 93 of them. None of the 415 questions it was trained on needs more than one file.

**One file is not enough of an explanation.** In the single-file group the agent opened the right workbook or document 62 times with the old search and 58 times with the new one, and still got none correct. Nearly every spreadsheet question asks for several values, and one wrong value fails the whole answer.

**It reads sheets blindly.** It reads a few rows at a time and keeps moving down. With the old search 23% of its sheet reads returned no cells, and with the new one 28%.

**Strict scoring is not the cause.** Ignoring the labels and comparing only the values rescues one question, the same one with both searches.

## What I would do differently

- **Measure whether every needed file is retrieved**, next to the usual "right file ranked first". If all questions need one file, the two are the same. If not, only the first tells you whether the question can be answered.
- **Look at what fills the list.** Counting file types before and after takes a minute and would have shown the shift.
- **Do the same for "the agent opened the right file".** That number went from 139 to 147 on spreadsheets and looked like progress, but it counts opening one of two needed files.

I still use the new search. It gives more correct answers today, and the missing workbooks matter only once the agent learns to read a second file. That has to be fixed before I train it to do so.

## Limits

- One agent, one embedding model, one list length. A longer list may bring the workbooks back; I have not tried it.
- The section on spreadsheets was written after I saw the scores. It explains them and was not a planned test.
- The 173 spreadsheet questions share a small number of workbooks, so they are not independent, and their p-values are optimistic.
- Most of these questions had been used to choose the new search by its ranking, though not by the agent's answers. On the 142 that had not, correct answers went from 25 to 30 (p = 0.23).
- PDFs and spreadsheets are over-represented on purpose, so 180 of 977 is not the agent's general success rate.
- An answer counts as correct here when its values are right. Also requiring a citation of the right file gives 153 and 171 (p = 0.04).

## Reproduce

```
python analyze.py
```

Python 3.9 or later, no packages. It prints every number above and redraws the chart.

- `data/agent.csv`: one row per question, search and version (source available or hidden), with the files needed, listed and opened, and whether the answer was correct. `best_rank` 0 means no needed file was listed.
- `data/training.csv`: how many files the agent's training questions need. 0 means the source was hidden.
- `extract.py`: how the tables were made from the raw traces. It needs the agent's own repository, which is not public.
