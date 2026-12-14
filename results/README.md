# Results

All files come from the main run: guarded prompt, version-aware retrieval, k = 5, 17 questions, 3 models.

| File | Contents |
|---|---|
| `retrieval_recall.csv` | Recall@k and era coverage@k for the 4 retrieval modes, k = 1, 3, 5, 10 (notebook Step 7) |
| `scores_per_question.csv` | Automatic metrics for every model × question (Step 9) |
| `summary_guarded.csv` | Automatic metrics averaged per model (Step 9) |
| `faithfulness.jsonl` | Faithfulness score per model × question, judged by Phi-3.5-mini (Step 10). `null` = refusal or no checkable statements |
| `fig_summary.png` | Summary figure (Step 12) |

The raw model answers (`<model>_guarded.jsonl`) are not included, because each record also stores the retrieved passages, which are text from the copyrighted source PDFs. Running the notebook regenerates them.
