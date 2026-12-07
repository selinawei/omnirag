---
title: "OmniRAG: Local Agentic RAG for Verifiable Answers over Team Files in Any Format"
date: 2026-12-07
authors: ["Lixuan Wei"]
summary: "OmniRAG stores each file by its structure, answers with SQL and search on one local GPU, and recomputes every number before it answers. On OOLONG it scores 0.97 against 0.52 for cloud models that read every file, at about one fifth of Claude Haiku's cost per question."
tags: ["rag", "agents", "evaluation", "cost"]
draft: false
toc: true
---

## Background

Suppose you join a team and inherit all of its files. There are hundreds of them, in every kind of format: CSV, PNG, plain text, slides. Now you want to ask, "How much did the Language team spend on data storage in Q3?" The answer is not written in any one file. To compute it, you have to read through many documents.

![A folder of hundreds of files in eleven formats, including XLSX, DOCX, PPTX, email, images, databases, PDF, CSV and ZIP archives. A person asks how much the Language team spent on storage in Q3, and the files must stay on premise.](fig01-problem.webp)

There are two ways to answer such a question today. The first is **full read**: hand every file to a cloud model with a long context window. The second is **chunked RAG**: run locally and give the model only the few text chunks a retriever picks. However, I found that both fail once there are many files.

To solve this, I built OmniRAG. It runs the open model Qwen3.6-35B-A3B on one local GPU and treats any question that requires counting records as a database query. On OOLONG, a public long-context aggregation benchmark, OmniRAG scores 0.97, while Claude Haiku 5.5 and GPT-6 Luna, which read the entire corpus, both score only 0.52. At the same time, each OOLONG question costs about one fifth of what it costs with Haiku.

## Why the two existing routes fail

I first confirmed the problems of both routes with four preliminary experiments (Figure 1). The cloud model sees every file, but it has to count "in its head." On OOLONG, as the corpus grows from 32K to 512K tokens, Claude Haiku's accuracy falls from 0.88 to 0.20. Local RAG has the opposite problem: it cannot see everything. RAGFlow retrieves only 6 chunks per question, so the larger the table, the smaller the share of needed records that reach the model, down to 1.3% on the largest table. Switching to an oracle retriever or letting the model search for more rounds helps only slightly. Chunking also cuts tables away from their headers: on DataBench, about half of the questions received table chunks with no header.

![Four small panels. Accuracy of cloud full read falls as the files grow. The share of needed records that RAGFlow retrieves falls as the files grow. More search rounds for local RAG add only 0.04. Chunking leaves 99 of 195 questions with table chunks that have no header.](fig02-preliminaries.webp)
*Figure 1. Four preliminary experiments: the accuracy of cloud full read, the evidence coverage of RAGFlow, the effect of more search rounds, and how often chunking drops table headers.*

So we need a method whose accuracy does not drop as the files grow, that retrieves all the information a question needs, and that traces every number back to its source.

## How OmniRAG works

The idea of OmniRAG is to store files by their structure, compute on that structure, and make every number traceable and checkable.

The pipeline has three steps.

The first step is ingest. It runs once per new folder: it stores the files as SQL tables and text passages and gives every piece of evidence an evidence ID.

The second step is the agent loop. The agent reads tables, runs SQL and searches text, then writes a draft in which every sentence cites evidence IDs.

The third step is verification. The system recomputes the draft's numbers independently and marks each claim as verified, corrected or unverifiable.

![OmniRAG's pipeline. Files of every format are ingested into an index with evidence IDs. The agent loop queries the index and drafts an answer. The verifier re-queries the index independently and marks each claim as verified, corrected or unverifiable.](fig03-pipeline.webp)
*Figure 2. OmniRAG's pipeline. Every tool result carries an evidence ID.*

### Ingest: store every file by its structure

For common formats, OmniRAG has built-in readers. Tables, spreadsheets and databases are stored as SQL tables with their headers. PDF and Word files are split into text passages with page numbers, and the tables inside them also become SQL tables. A vision model reads each chart once and turns it into a data table, so every value stays attached to its data series. For formats without a built-in reader, such as email and slides, the model reads a sample, writes its own `parse()` function, runs it on the whole file in a sandbox, and checks the output against the original. Only parsers that pass this check are saved, and later files of the same kind reuse them directly. Finally, the system computes a *source card* for each data source from the data itself, recording its row count, value ranges and date coverage. The agent therefore knows what is available before it searches.

### Retrieval: an agent queries each source

Ordinary RAG uses a method such as BM25 to fetch a fixed number of similar chunks. OmniRAG instead lets the agent decide, from the source cards, where to look and how. The agent has five tools: `run_sql`, `search`, `read_source`, `read_source_card` and `calculate`. For database-like sources, the source card tells the agent which table to query and how to write the SQL. Counting and summing happen inside SQL, so the size of a table no longer matters to the model. For text sources, the main agent reads the source cards and then either goes straight to the right file or writes a more precise search query for a sub-agent, which searches with hybrid BM25 and vector retrieval. For a complex question, a planner splits it into at most 5 subtasks and hands each one to a sub-agent. When the input is small, the system skips the tools and reads all of it directly.

### Verification: recompute every number

Verification has two layers. The first layer is tracing. Every number in the answer cites an evidence ID, so a reader can follow it from the answer to the SQL result, and from there to the rows in the database or the text in the PDF. The second layer is recomputation. The verifier replaces every number in the draft with a placeholder and gives the question to a fresh agent. This agent cannot see the original numbers or SQL, so it must recompute them from the same store. A number is marked verified when the two results agree within 0.5%. A number that disagrees is corrected or marked unverifiable. "Verified" therefore means that two independent computations reached the same result.

### An example

Figure 3 shows a real question that spans four formats: what was the total GPU cost of the Osprey project's completed runs from July to September? OmniRAG answers it in four steps: **it searches for the project code, finds every run with SQL, looks up the prices for two different periods, and computes the total run by run**. It then rechecks every number in its answer. On the same question, **Haiku answered correctly but gave no sources, and both local RAG systems answered wrong**.

![A question that spans Markdown, a database, Excel and PDF. OmniRAG answers it in four steps and finally rechecks all 16 numbers.](fig04-example.webp)
*Figure 3. A question that spans four formats. OmniRAG splits it into four subtasks and finally rechecks all 16 numbers.*

## How I evaluated it

**Baselines.** There are five local baselines: BM25 RAG, RAGFlow, LlamaIndex vector retrieval, LlamaIndex text-to-SQL and LightRAG. They use the same local model and the same GPU as OmniRAG, so any difference comes from system design alone. The cloud baselines are Claude Haiku 5.5 and GPT-6 Luna, each reading the whole corpus. As a reference, I also answered 10 questions by hand. Each took me 15 to 30 minutes, while OmniRAG needs 30 to 60 seconds.

**Test sets.** Six test sets are scored separately: OOLONG (75 questions), DataBench (91), the mixed-format core set (100), the large synthetic corpus (60), and two single-document sets, FinLongDocQA (100) and OfficeQA (54).

**Protocol.** I tuned the system on a separate development set, froze it, and then ran each test set once. Scoring first applies a numeric check, and GPT-6.1 Terra then grades the answer. All local systems run on one NVIDIA RTX PRO 4500 Blackwell (32 GB).

## Results

### 1. On par with the cloud on mixed-format questions

On the mixed-format core set, counting only the questions that every system could run, OmniRAG ties Claude Haiku in accuracy, beats GPT-6 Luna, and far exceeds chunked RAG (Figure 4). The more formats a question needs, the larger OmniRAG's lead. This is because the agent queries each source separately and then combines the results, whereas full read has to line up facts from different files on its own inside a very long context.

![Accuracy on mixed-format questions, grouped by evidence format and by the number of formats a question needs.](fig05-mixed-formats.webp)
*Figure 4. Accuracy on mixed-format questions, grouped by evidence format and by the number of formats a question needs.*

### 2. OmniRAG stays stable as the files grow

On OOLONG, the longer the corpus, the more accuracy cloud full read loses. OmniRAG, in contrast, stays near a perfect score, because each count takes a single SQL query (Figure 5). It also clearly beats the strongest local baseline, LlamaIndex text-to-SQL. On DataBench, OmniRAG again scores highest, but its lead there is not statistically significant.

![OOLONG accuracy at each length. OmniRAG stays near a perfect score, while cloud full read keeps falling.](fig06-length.webp)
*Figure 5. OOLONG accuracy at each corpus length.*

### 3. Verified numbers can be trusted

Almost every claim OmniRAG makes carries an evidence ID, and most of them also pass independent recomputation. RAGFlow cites sources for only some of its claims, and the cloud models cite none (Figure 6). I also deliberately injected errors into correct answers. The verifier either fixed each error or flagged it as wrong or unverifiable, and none of them passed as verified. The cost is a small number of false alarms.

![Left: the share of each system's claims that carry an evidence ID. Right: how the verifier handled the injected errors; none passed as verified.](fig07-verification.webp)
*Figure 6. Left: the share of claims that carry an evidence ID and the share that pass independent recomputation. Right: how the verifier handled the injected errors.*

### 4. It reads formats it has never seen

On formats that never appeared during development, such as email, slides and Parquet, OmniRAG ingests more formats and answers more questions correctly than Haiku and RAGFlow (Figure 7). Letting the model write its own parsers therefore covers more formats.

![Whether each system can ingest formats that never appeared during development.](fig08-unseen-formats.webp)
*Figure 7. Whether each system can ingest formats that never appeared during development.*

### 5. Cheaper in batch use

Priced at RunPod's rental rate and the throughput measured in batch, OmniRAG is the cheapest system on both OOLONG and DataBench (Figure 8). Running locally therefore keeps the data on your own machine and also costs less.

![Dollars per 1,000 questions in batch use on OOLONG, DataBench and the mixed-format questions.](fig09-cost.webp)
*Figure 8. Cost per 1,000 questions in batch use. GPU cost is the rental price divided by measured throughput, and cloud cost is computed from billed tokens.*

## Ablations and extensions

### 6. Ingest and the agent are both necessary

Removing either structured ingest or agentic retrieval causes a large drop in accuracy (Figure 9). With tables but no agent, the system cannot combine evidence across files. With an agent but no tables, it is back to counting "in its head." Removing the verifier barely changes OmniRAG itself, because most of its drafts are already correct. Adding the verifier to RAGFlow, however, roughly doubles RAGFlow's accuracy.

![Top: ablations. Bottom: RAGFlow's accuracy before and after OmniRAG's verifier.](fig10-ablation.webp)
*Figure 9. Top: ablations. Bottom: RAGFlow's accuracy before and after its answers pass through OmniRAG's verifier.*

### 7. Small models of 8B and up beat the cloud

I swapped in open models from several vendors on the same index (Figure 10). On OOLONG, every model of 8B or larger beats cloud full read, because the database does the computing and the model only has to translate the question into a query. At 4B, the models start to refuse too often. Granite-8B can even run the whole pipeline on an M1 Pro laptop.

![Heatmap of accuracy for different open models on OOLONG and DataBench. Red means ahead of the cloud models and blue means behind.](fig11-models.webp)
*Figure 10. Accuracy of different open models on the same index. Color shows whether each is ahead of, tied with or behind the cloud models.*

### 8. It also handles very large sources

The BIRD database and the FinanceBench reports both exceed the cloud models' context windows. OmniRAG still ingests them as usual and answers almost every question correctly (Figure 11).

![Accuracy on BIRD and FinanceBench, where both cloud models exceed their context windows.](fig12-large-sources.webp)
*Figure 11. Accuracy on two sources that exceed the cloud models' context windows.*

## Limitations

OmniRAG trails the cloud models on two test sets, FinLongDocQA and OfficeQA. Both ask about numbers in a single report, and a cloud model can simply read the whole report, which works better when the material is short. Even so, OmniRAG still beats every local baseline on these two sets. In addition, on chart images the agent computes only on the extracted data table and loses the chart's title and units, so it also trails cloud models that look at the image directly.

The evaluation has its own limits. Each system ran only once, and the grader's scores were not checked against human labels. I also saw the errors on the mixed-format core set while fixing early bugs, so the main conclusions rest on OOLONG and DataBench.

## Goals met, and changes from the proposal

I reached the 100% goal: a complete system with planning, reflection and verification, plus the core evaluation and the ablations. I reached the 125% goal only in part: parser generation works on held-out new formats, but the memory feature has not been evaluated.

Compared with the proposal, I made two changes. First, I added the public benchmarks OOLONG, DataBench, FinLongDocQA and OfficeQA, because the core set alone could not show the advantage on aggregation. Second, I added more local baselines.

## Repository and demo

- **Code and raw results.** [github.com/selinawei/omnirag](https://github.com/selinawei/omnirag). The README covers installation, a quickstart that connects to any OpenAI-compatible server, and the commands that reproduce every number and figure in this post.
- **Playground.** [selinawei.github.io/omnirag/playground](https://selinawei.github.io/omnirag/playground/) replays recorded runs, so you can see what each file was converted into, every step the agent took, and how each number was verified.
- **Poster.** [docs/poster/omnirag_poster.pdf](https://github.com/selinawei/omnirag/blob/main/docs/poster/omnirag_poster.pdf).

## How I used AI

I used Claude Code (Opus) throughout the project. Working from my design documents, it wrote most of the code, ran the experiments, computed the statistics and drafted this post. I decided the question, the three designs, the evaluation plan and every trade-off, and I checked each claim in this post myself.

Its biggest help was speed: the multi-format pipeline and all the baselines were done within a few weeks. It also misled me a few times, for example by treating run-to-run noise as a finding or by overstating claims in a draft. I caught these while checking the data. The course API cost about $118 for the cloud baselines and the grader, and all local inference ran on the course cluster.
