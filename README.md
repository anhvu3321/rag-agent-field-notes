# RAG agent field notes

Problems I ran into while building a RAG agent that answers questions from CSV files, spreadsheets and PDFs, with the measurements behind each one. Negative results are included.

Each note has a short write-up, the per-question data and a script that recomputes every number.

| # | Note | In one line |
|---|---|---|
| 1 | [A better retriever, the same agent](findings/01-better-retriever-same-agent/) | Fine-tuning the retriever clearly improved ranking. The agent answered no more questions correctly. |
| 2 | [A better search that lost the second file](findings/02-better-search-missing-files/) | The ranking metric went up on questions that need several files. The complete set of files was found less often. |
| 3 | [Showing the whole table made the agent guess more](findings/03-whole-table-more-guesses/) | Reading every row gave 23 more correct answers and 81 more wrong ones. |
| 4 | [SQL helped on tables, a formula did not on PDFs](findings/04-sql-for-tables-formula-for-pdfs/) | Letting the model write the computation and code run it gave 35 more correct answers on tables and 32 fewer on PDFs. |

## The agent

At each step the model writes one JSON tool call: search for documents, read a file, calculate, answer with citations, or abstain. The model is Qwen2.5-7B-Instruct (4-bit) fine-tuned with QLoRA. Search combines BM25 and multilingual-e5-small with reciprocal rank fusion (RRF).

Questions and files come from [WikiTableQuestions](https://github.com/ppasupat/WikiTableQuestions), [T²-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench) (FinQA and TAT-DQA) and a modified [SpreadsheetBench 2](https://huggingface.co/datasets/KAKA22/SpreadsheetBench-v2). This repository holds question IDs and measurements only, not the questions or documents.
