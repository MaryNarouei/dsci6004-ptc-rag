# Step-by-step setup

Everything runs on **free Google Colab with a T4 GPU**. You don't need to install anything on your own computer.
Plan about 2 hours, mostly waiting for model downloads.

## Part A · On your computer (≈ 30 min)

### A1. Hugging Face account and token
1. Sign up at https://huggingface.co.
2. Open https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2 and click **"Agree and access repository"**.
   Qwen2.5-7B-Instruct, BioMistral-7B and Phi-3.5-mini-instruct are open, so there's nothing to accept for them.
3. Go to **Settings → Access Tokens → New token**, choose type **Read**, and copy the token. It starts with `hf_`.

### A2. Download the documents
Download the 8 PDFs listed in [data/raw/README.md](data/raw/README.md) into `data/raw/`, using **exactly** those file names.

## Part B · Google Drive (≈ 10 min)

1. In Google Drive, open **My Drive** and upload this whole project folder. It must be named exactly **`DSCI6004_RAG`**:
   ```
   MyDrive/DSCI6004_RAG/
   ├── src/
   ├── data/
   │   ├── raw/                 ← your 8 PDFs
   │   ├── docs_manifest.json
   │   └── questions.json
   ├── notebooks/ptc_rag_colab.ipynb
   ├── results/
   ├── tests/
   └── requirements.txt, README.md, SETUP_GUIDE.md
   ```
2. If you are re-using an old copy, delete the files in `data/processed/`. Otherwise the notebook loads the old index instead of building a new one.

## Part C · Colab

1. In Drive, right-click `notebooks/ptc_rag_colab.ipynb` and choose **Open with → Google Colaboratory**.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Click the key icon in the left sidebar, add a secret named **`HF_TOKEN`** with your token as the value, and turn on **Notebook access**.
4. Choose **Runtime → Run all**, or run the cells one by one with Shift+Enter:

| Step | What happens | Time |
|---|---|---|
| 1 | Mount Drive (allow the pop-up) | 1 min |
| 2 | Install packages; must print `GPU: Tesla T4` | 2 min |
| 3 | Hugging Face login | seconds |
| 4 | PDFs → 1,271 chunks → dense and BM25 index, saved in `data/processed/` | 3–5 min |
| 5 | Sanity check: 5 passages for one test query | seconds |
| 6 | Shows the retrieved passages for questions marked `needs_verification` | seconds |
| 7 | Retrieval evaluation, saved to `results/retrieval_recall.csv` | 1 min |
| 8 | **Main run:** Qwen2.5, Mistral, BioMistral × 17 questions | 45–60 min |
| 9 | Automatic metrics, saved to `results/summary_guarded.csv` | seconds |
| 10 | Faithfulness judged by Phi-3.5-mini, saved to `results/faithfulness.jsonl` | 10–15 min |
| 11 | Creates `results/manual_scoring.csv`; fill in `accuracy_0_1_2`, then run the next cell | manual |
| 12 | Summary figure, saved to `results/fig_summary.png` | seconds |
| 13 | Live demo: one question, three models | ~5 min |
| 14 | Smoke tests and checks | seconds |

## Troubleshooting

| Problem | Fix |
|---|---|
| `Folder not found: /content/drive/MyDrive/DSCI6004_RAG` | The folder must be in **My Drive** with exactly this name. A shared folder or shortcut won't work. |
| `SecretNotFoundError: HF_TOKEN` | Add the secret (Part C, step 3) and turn on *Notebook access*. |
| `GatedRepoError` / `403` | You haven't accepted that model's licence on Hugging Face, or it hasn't been approved yet. |
| `Loaded existing index` after changing PDFs or cleaning code | Delete the files in `data/processed/` and run Step 4 again. |
| `AttributeError` after editing a `.py` file | **Runtime → Restart session**, then run from the top. Colab keeps the old code in memory. |
| Colab disconnected | **Run all** again. Finished models are skipped. |
| `CUDA out of memory` | **Runtime → Restart session**, run Steps 1–4, then continue. |
