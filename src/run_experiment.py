"""Run one LLM over all questions. Resumable: results are appended to a JSONL file."""
import json
from pathlib import Path

from . import config
from .prompt import build_prompt


def load_questions(path=config.QUESTIONS):
    return json.load(open(path))


def _done_ids(out_path):
    p = Path(out_path)
    if not p.exists():
        return set()
    return {json.loads(l)["qid"] for l in open(p) if l.strip()}


def run_model(llm, questions, retriever, out_path, k=config.TOP_K,
              mode=config.RETRIEVAL_MODE, template="guarded"):
    """llm must already be loaded. Skips questions already in out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out_path)
    with open(out_path, "a") as f:
        for q in questions:
            if q["id"] in done:
                continue
            chunks = [] if template == "closed_book" else retriever.search(q["question"], k=k, mode=mode)
            prompt = build_prompt(q["question"], chunks, template)
            res = llm.generate(prompt)
            rec = {"qid": q["id"], "group": q["group"], "model": llm.key,
                   "template": template, "mode": mode, "k": k,
                   "answer": res["text"], "seconds": res["seconds"],
                   "new_tokens": res["new_tokens"], "prompt_tokens": res["prompt_tokens"],
                   "peak_gpu_gb": res["peak_gpu_gb"],
                   "retrieved": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"],
                                  "year": c["year"], "page": c["page"], "text": c["text"]}
                                 for c in chunks]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{llm.key}] {q['id']:<4} {res['seconds']:>5.1f}s  {res['text'][:90]!r}")
    return out_path


def load_results(path):
    return [json.loads(l) for l in open(path) if l.strip()]
