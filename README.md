# When Guidelines Change: RAG for Papillary Thyroid Cancer

**DSCI 6004 Natural Language Processing · Final Project · University of New Haven**
Mary Narouei · Hadia Haded Mubashir

A retrieval-augmented generation (RAG) system for **papillary thyroid cancer (PTC)** that compares how three small, open LLMs handle three kinds of questions:

- **answerable**: the answer is in the documents,
- **unanswerable**: it isn't, so the model should refuse,
- **conflicting**: the 2015 and 2025 American Thyroid Association (ATA) guidelines disagree, so the model should say what each year says and which one is current.

Everything runs on a **free Google Colab T4 GPU**.

---

## Results at a glance

| Metric | Qwen2.5-7B-Instruct | Mistral-7B-Instruct | BioMistral-7B |
|---|---|---|---|
| Refuses unanswerable questions ↑ | **5/5** | **5/5** | 2/5 |
| Wrongly refuses answerable questions ↓ | 3/12 | **0/12** | **0/12** |
| Conflict awareness (automatic) ↑ | **6/6** | 5/6 | 5/6 |
| Answers with a citation ↑ | **0.92** | 0.58 | 0.00 |
| Citation accuracy ↑ | **0.91** | 0.74 | – (no citations) |
| Faithfulness (Phi-3.5-mini judge) ↑ | **0.91** | 0.83 | 0.76 |
| Seconds per answer ↓ | **7.8** | 12.9 | 9.1 |
| Peak GPU memory (GB) | 6.5 | 5.3 | 5.3 |

**Main finding:** the medically adapted model (BioMistral) was the *least* reliable. It never cited sources, failed to refuse 3 of 5 unanswerable questions, and mixed up which guideline said what. For small models in clinical RAG, **instruction following mattered more than medical pretraining**.

**Retrieval:** our version-aware retriever made sure both guideline versions reached the model for **6/6** conflicting questions at k = 3 and k = 5, compared with 5/6 for plain hybrid retrieval.

![Summary figure](results/fig_summary.png)

---

## What is novel

1. **A corpus with two guideline versions.** Both the 2015 and the 2025 ATA guidelines are in the knowledge base, so some questions have genuinely conflicting evidence with a known correct answer: the 2025 guideline is current.
2. **Version-aware hybrid retrieval.** Dense (S-PubMedBERT + FAISS) and BM25 results are fused with reciprocal rank fusion. Then, if the top-k passages come from only one era, the lowest-ranked passage of the over-represented era is swapped for the best passage from the missing era.
3. **Question groups that test safe behaviour:** answerable, unanswerable and conflicting (17 questions in total).
4. **An independent faithfulness judge.** Phi-3.5-mini is not one of the evaluated models, so it can't favour its own answers.

---

## Repository structure

```
dsci6004-ptc-rag/
├── README.md                 ← this user manual
├── SETUP_GUIDE.md            ← detailed step-by-step setup (accounts, PDFs, Drive, Colab)
├── requirements.txt
├── src/
│   ├── config.py             ← all settings: paths, chunk size, top-k, models, judge
│   ├── ingest.py             ← PDF text extraction, cleaning, chunking
│   ├── retrieve.py           ← dense, BM25, hybrid (RRF) and version-aware retrieval
│   ├── prompt.py             ← the "guarded" prompt (+ two ablation prompts)
│   ├── llm.py                ← loads a model in 4-bit and generates an answer
│   ├── run_experiment.py     ← runs all questions for one model, saves answers
│   ├── evaluate.py           ← retrieval and generation metrics, manual-scoring sheet
│   └── faithfulness.py       ← RAGAS-style faithfulness with a local judge LLM
├── data/
│   ├── docs_manifest.json    ← the 8 documents: file name, title, year
│   ├── questions.json        ← the 17 questions, answer keys, gold sources
│   └── raw/                  ← put the 8 PDFs here (not included, see data/raw/README.md)
├── notebooks/
│   └── ptc_rag_colab.ipynb   ← runs the whole pipeline, Steps 1–14
├── results/                  ← metrics, figure (see results/README.md)
├── slides/                   ← project proposal slides
└── tests/
    └── test_smoke.py         ← quick offline tests (no GPU needed)
```

---

## Quick start (Google Colab)

You need a Google account and a free Hugging Face account. Full details are in [SETUP_GUIDE.md](SETUP_GUIDE.md).

1. **Hugging Face:** create a **Read** token. Accept the licence on the Mistral-7B-Instruct-v0.2 model page. The other models are open.
2. **Documents:** download the 8 PDFs listed in [data/raw/README.md](data/raw/README.md) into `data/raw/`, using exactly those file names.
3. **Google Drive:** upload this whole folder to **My Drive** and name it **`DSCI6004_RAG`**.
4. **Colab:** open `notebooks/ptc_rag_colab.ipynb` with Google Colaboratory.
   - **Runtime → Change runtime type → T4 GPU.**
   - Click the key icon and add the secret **`HF_TOKEN`** with your token. Turn on *Notebook access*.
5. **Runtime → Run all.**

| Step | What it does | Time |
|---|---|---|
| 1–3 | Mount Drive, install packages, log in to Hugging Face | ~3 min |
| 4 | Build the index from the PDFs (1,271 chunks) | 3–5 min |
| 5–6 | Sanity-check retrieval for one query and for each question | 1 min |
| 7 | Retrieval evaluation (4 modes × k = 1, 3, 5, 10) | 1 min |
| 8 | **Main run:** 3 LLMs × 17 questions | ~45–60 min |
| 9 | Automatic metrics | seconds |
| 10 | Faithfulness with the Phi-3.5-mini judge | ~10–15 min |
| 11 | Manual 0/1/2 accuracy scoring | manual |
| 12 | Summary figure | seconds |
| 13 | Live demo: one question, three models | ~5 min |
| 14 | Smoke tests and checks | seconds |

If Colab disconnects, choose **Run all** again. The index and every finished answer are saved on Drive, so nothing is recomputed.

**Run the tests without a GPU** (from the repository folder):

```bash
pip install pymupdf rank-bm25 pandas numpy
python -m tests.test_smoke
```

---

## How it works

**Ingestion** (`src/ingest.py`)
- Extracts text page by page with PyMuPDF and cuts off reference lists.
- Removes page noise: the publisher watermark on the 2025 PDF, and the browser headers and URLs on the NCI pages. It also repairs broken "ff" letters (e.g. "di!erent" → "different").
- Splits the text into 200-word chunks with a 40-word overlap. Each chunk keeps its source, title, year, page and era (*old* = 2015, *new* = 2023–2025).

**Retrieval** (`src/retrieve.py`), with `RETRIEVAL_MODE` set in `config.py`:

| Mode | How it works |
|---|---|
| `dense` | S-PubMedBert-MS-MARCO embeddings with the title and year prepended; FAISS inner-product search |
| `bm25` | BM25 keyword search |
| `hybrid` | Reciprocal rank fusion (k = 60) of the top 30 from dense and BM25 |
| `version_aware` | Hybrid, then guarantees that both eras appear in the top k **(default, k = 5)** |

**Prompt** (`src/prompt.py`). The model is told to:
1. cite every claim as `[S1]`, `[S2]`, …;
2. reply `NOT_IN_DOCUMENTS: …` if the passages don't contain the answer;
3. when years disagree, state what each year says and that the newer guideline is current;
4. answer in at most 150 words.

**Generation** (`src/llm.py`). Hugging Face Transformers with 4-bit NF4 quantisation, the model's own chat template, greedy decoding and at most 300 new tokens.

**Evaluation** (`src/evaluate.py`, `src/faithfulness.py`):
- Retrieval: Recall@k, and era coverage@k (were both 2015 and 2025 passages retrieved?).
- Generation: refusal rate, false refusal, conflict awareness, citation rate and accuracy, speed and GPU memory.
- Faithfulness: the judge splits each answer into statements and checks each one against the retrieved passages.
- Manual 0/1/2 accuracy against the answer keys (rubric in `src/evaluate.py`).

---

## Models

| Role | Model | Hugging Face ID |
|---|---|---|
| Evaluated | Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` |
| Evaluated | Mistral-7B-Instruct v0.2 | `mistralai/Mistral-7B-Instruct-v0.2` (accept licence) |
| Evaluated | BioMistral-7B | `BioMistral/BioMistral-7B` |
| Faithfulness judge | Phi-3.5-mini-instruct | `microsoft/Phi-3.5-mini-instruct` |

Our proposal planned to use Llama-3-8B-Instruct. Access to that gated model was not approved in time, so Qwen2.5-7B-Instruct replaced it.

**To change the models**, edit `EVAL_MODELS` and `JUDGE_MODEL` in `src/config.py`. To add a new model, add its Hugging Face ID to `MODELS` first.

---

## Customising

| To change… | Edit |
|---|---|
| Documents | Add PDFs to `data/raw/` and a line to `data/docs_manifest.json`, then delete `data/processed/` so the index rebuilds |
| Questions | `data/questions.json`: `group` is `answerable`, `unanswerable` or `conflicting`; add `gold_sources` and `gold_keywords` for retrieval scoring |
| Chunk size, top-k, retrieval mode, embedder | `src/config.py` |
| Prompt | `src/prompt.py` (`plain` and `closed_book` ablation prompts are also there) |

After editing any `.py` file in Colab, use **Runtime → Restart session**, then run from the top.

---

## Limitations

- Only 17 questions on one cancer type, each model run once with greedy decoding. Read the results as a case study.
- The automatic metrics are keyword-based. For example, "conflict awareness" only checks that both years are mentioned, so it can count a wrong answer as correct. Manual scoring is the reliable measure.
- The judge is a small 3.8B model, and all models run in 4-bit precision.
- This is a research prototype. **It is not intended for clinical decision-making.**

## Copyright note

The source PDFs, and `data/processed/` (which contains their extracted text), are **not** included. The 2025 ATA guideline PDF is licensed for personal use only. Download the documents yourself from the links in [data/raw/README.md](data/raw/README.md).

## Acknowledgements

Course: DSCI 6004 Natural Language Processing, University of New Haven.
Key references: Lewis et al. (2020) for RAG; Es et al. (2024) for RAGAS; Labrak et al. (2024) for BioMistral; Haugen et al. (2016) and Ringel et al. (2025) for the ATA guidelines. The full reference list is in the project report.
