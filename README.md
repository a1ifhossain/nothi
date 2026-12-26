# Nothi

Ask questions about PDF documents in Bangla or English and get an answer with the exact page it came from. *Nothi* (নথি) is Bangla for an office file. Everything runs on one ordinary computer without a GPU, and no document leaves it.

**Stack:** Python, FastAPI, ONNX Runtime, multilingual-e5, gte-multilingual-reranker, BM25, PyMuPDF, SQLite, GitHub Actions

![Asking in Bangla and English, and opening the cited page](docs/demo.gif)

**Demo video** (50 seconds, with captions; also in [docs](docs/demo.mp4)):

https://github.com/user-attachments/assets/0505c5b4-384e-446d-ae7c-f63da7b4f793

## Features

- Bangla and English questions over Bangla and English documents, in any combination
- Each answer shows its page beside it
- Reads PDFs written in Bijoy (SutonnyMJ), which ordinary search cannot
- Says so when the documents are about something else
- Optional language model through any OpenAI-style API; its answer is thrown away if it contains a number that is not on the cited page

| | |
| --- | --- |
| **English question, Bangla document**<br>![English question answered from a Bangla document](docs/cross.png) | **A Bijoy document**<br>![Answer found in a document typed in Bijoy](docs/bijoy.png) |

## Run it

You need [uv](https://docs.astral.sh/uv/). The two models are about 490 MB.

```sh
uv sync
uv run python -m nothi.download
uv run uvicorn nothi.api:app --port 8301
```

Open <http://localhost:8301> and add the two PDFs from `samples/`. They describe a fictional bank.

To have answers written by a language model, point it at Ollama, llama.cpp, vLLM or Azure OpenAI before starting:

```sh
export NOTHI_LLM_URL=http://localhost:11434/v1   # PowerShell: $env:NOTHI_LLM_URL = "..."
export NOTHI_LLM_MODEL=<model name>
```

## How it works

```mermaid
flowchart LR
    P[PDF] --> R[Read pages, repair Bangla, convert Bijoy]
    R --> C[Split into passages, never across pages]
    C --> D[(SQLite: text, vectors, file)]
    Q[Question] --> K[BM25 on stemmed words]
    Q --> E[Embedding similarity]
    D --> K & E
    K & E --> F[Rank fusion]
    F --> X[Reranker reads the best 10]
    X --> A[Quote, or model answer that passes the number check]
```

## Results

Search quality was measured on [MIRACL](https://huggingface.co/datasets/mteb/MIRACLReranking) Bangla, where people wrote the questions and marked the relevant passages. 200 questions were searched against a pool of 16,954 passages. The fusion weight was tuned on 100 questions; the table shows the other 100.

| Method | Recall@10 | MRR@10 |
| --- | --- | --- |
| BM25 | 0.709 | 0.594 |
| Embeddings | 0.864 | 0.762 |
| Both, fused | 0.878 | 0.748 |
| Fused + reranker (top 10, the default) | 0.878 | 0.825 |
| Fused + reranker (top 20) | 0.918 | 0.829 |

- The gain of the full pipeline over fusion alone is real: the 95% interval is +0.009 to +0.075 for recall and +0.018 to +0.146 for MRR.
- The gain of fusion over embeddings alone is not proven on this set (−0.022 to +0.051). With the usual settings, k = 60 and equal weights, fusion was *worse* than embeddings. It stays because keywords find things like form numbers, and because it gives the reranker better candidates.
- Top 20 finds more but doubles the waiting time, so 10 is the default.

**Bangla text handling.** The same BM25 on all 200 questions:

| Words | Recall@10 |
| --- | --- |
| Split on spaces | 0.588 |
| Unicode variants, digits and punctuation normalized | 0.643 |
| Also without case endings (ব্যাংকের → ব্যাংক) | 0.716 |

**Whole application.** On 26 questions written for the two sample documents, 25 answers came from the right page and 24 quoted the answer itself. Of 11 unrelated questions, 8 were refused. This is a small check by the author, not a benchmark. A search takes about 1.5 to 2.5 seconds on a Ryzen 7 5825U laptop.

## Design decisions

**The PDF library was chosen by measurement.** Bangla PDFs often draw one shape for several letters, and most readers get them wrong. Of 174 different words and numbers in the sample loan policy, pypdf, pdfminer and PDFium each read 64 correctly; PyMuPDF read 158. The rest had doubled vowel signs, which are never valid and are [repaired](nothi/pdf.py). Counting every occurrence, 246 of 247 Bangla words and numbers now come out right. The last one is damaged in the PDF itself, where its letters are not stored.

**Bijoy.** Many offices still type Bangla in fonts that draw Bangla shapes over Latin codes. "বাংলাদেশ" is stored as ``evsjv‡`k``, so search finds nothing. [`bijoy.py`](nothi/bijoy.py) converts it, including the order of letters, which Bijoy stores as drawn and Unicode as spoken. It works on each stretch of one font, so English on the same page is left alone.

**No vector database.** Multiplying the question with every vector takes a few milliseconds for tens of thousands of passages. One SQLite file is easier to back up, move and delete than a second service.

**Numbers are checked.** A wrong interest rate reads as smoothly as a right one. A model's answer must cite a passage, and each number in it must occur in a cited passage; otherwise the user gets a direct quote. This catches invented numbers, not wrong reasoning.

**Small batches.** Reranking ten passages took 2.05 s with four threads and batches of five, and 1.17 s with eight threads and batches of two. The result is the same.

## Known limits

- Scanned pages have no text and are not read. The document list shows how many there are. OCR would come before this step.
- If the topic is right but the answer is missing, a relevance score cannot tell; `eval/threshold.py` shows this. Without a language model, the closest sentence is quoted anyway.
- The refusal limit was set on the small sample set. Check it on your own documents with `eval/samples.py`.
- The language model step is tested against a stand-in server, not scored with a real model.
- There are no user accounts. Anyone who can open the page can read and delete every document.
- PyMuPDF is licensed under AGPL-3.0. A closed-source product would need its commercial licence or another reader.

## Working on the code

```sh
uv run pytest
uv run ruff check .
```

The tests need no models. To repeat the measurements:

```sh
uv run python -m nothi.download --benchmark
uv run python -m eval.keyword
uv run python -m eval.embed_miracl 0 2      # and 1 2, in a second terminal
uv run python -m eval.rerank_miracl 0 2     # and 1 2
uv run python -m eval.retrieval
uv run python -m eval.threshold
uv run python -m eval.samples
```

The two slow steps take about ten minutes each on a laptop. `samples/build.py` prints the sample documents again; it needs Edge or Chrome and the Kalpurush font.
