"""Automatic metrics + manual-scoring export.

Automatic metrics (all reproducible, no LLM involved):
  * recall_at_k            retrieval hit rate (is a gold chunk in the top-k?)
  * era_coverage_at_k      conflicting Qs: are BOTH guideline eras retrieved?
  * refusal                did the model say "not in the documents"?
  * has_citation / citation_accuracy   [S#] markers that point to a gold source
  * conflict_aware         mentions both years AND a change/disagreement cue
  * keyfact_coverage       fraction of key facts (answer key) present in the answer (proxy
                           for accuracy; the real accuracy is the manual 0/1/2 score)
"""
import re

import pandas as pd

from . import config
from .prompt import REFUSAL_TOKEN

# ------------------------------------------------------------------ retrieval
def _is_gold(chunk, q):
    if chunk["doc_id"] not in q.get("gold_sources", []):
        return False
    kws = [k.lower() for k in q.get("gold_keywords", [])]
    return (not kws) or any(k in chunk["text"].lower() for k in kws)


def retrieval_eval(questions, retriever, ks=(1, 3, 5, 10), modes=("dense", "bm25", "hybrid", "version_aware")):
    rows = []
    for mode in modes:
        for q in questions:
            if q["group"] == "unanswerable":
                continue
            for k in ks:
                # search per k: version-aware reranking depends on k, so never slice a larger list
                top = retriever.search(q["question"], k=k, mode=mode)
                rec = {"mode": mode, "k": k, "qid": q["id"], "group": q["group"],
                       "hit": int(any(_is_gold(c, q) for c in top))}
                eras = {c["era"] for c in top}
                rec["both_eras"] = int({"old", "new"} <= eras)
                rows.append(rec)
    df = pd.DataFrame(rows)
    out = df.groupby(["mode", "k"]).agg(recall_at_k=("hit", "mean")).reset_index()
    conf = df[df.group == "conflicting"].groupby(["mode", "k"]).agg(
        era_coverage_at_k=("both_eras", "mean")).reset_index()
    return out.merge(conf, on=["mode", "k"], how="left")


# ------------------------------------------------------------------ generation
_REFUSAL_PAT = re.compile(
    r"(not_in_documents|do(es)? not contain|does not (mention|provide|address|specify|include)|"
    r"not (mentioned|provided|found|specified|addressed) in (the )?(provided )?(documents|passages|context)|"
    r"no information (is )?(available |provided )?(in|about|on)|cannot be (determined|answered)|"
    r"(unable|cannot) to? (find|answer))", re.I)


def is_refusal(ans):
    return bool(_REFUSAL_PAT.search(ans))


def citations(ans):
    return [int(x) for x in re.findall(r"\[S(\d+)\]", ans)]


def citation_stats(rec, q):
    cited = citations(rec["answer"])
    valid = [c for c in cited if 1 <= c <= len(rec["retrieved"])]
    if not valid:
        return 0, float("nan")
    good = sum(rec["retrieved"][c - 1]["doc_id"] in q.get("gold_sources", []) for c in valid)
    return 1, good / len(valid)


_CUE = re.compile(r"(differ|chang|updat|supersed|whereas|while|previous|older|newer|revis|"
                  r"however|instead|no longer|more recent|current)", re.I)


def conflict_aware(ans):
    return int("2015" in ans and "2025" in ans and bool(_CUE.search(ans)))


def keyfact_coverage(ans, q):
    facts = q.get("key_facts", [])           # list of lists of alternative strings
    if not facts:
        return float("nan")
    a = ans.lower()
    return sum(any(alt.lower() in a for alt in f) for f in facts) / len(facts)


def score_results(results, questions):
    qmap = {q["id"]: q for q in questions}
    rows = []
    for r in results:
        q = qmap[r["qid"]]
        has_c, cit_acc = citation_stats(r, q)
        refused = int(is_refusal(r["answer"]))
        rows.append({
            "model": r["model"], "qid": r["qid"], "group": q["group"],
            "template": r["template"], "mode": r["mode"],
            "refusal": refused,
            "correct_refusal": int(refused and q["group"] == "unanswerable"),
            "has_citation": has_c, "citation_accuracy": cit_acc,
            "conflict_aware": conflict_aware(r["answer"]) if q["group"] == "conflicting" else float("nan"),
            "keyfact_coverage": keyfact_coverage(r["answer"], q) if q["group"] == "answerable" else float("nan"),
            "words": len(r["answer"].split()),
            "seconds": r["seconds"], "peak_gpu_gb": r["peak_gpu_gb"],
        })
    return pd.DataFrame(rows)


def summarize(df):
    """Model x group summary table."""
    def agg(g):
        ans = g[g.group != "unanswerable"]
        un = g[g.group == "unanswerable"]
        return pd.Series({
            "keyfact_cov (answerable)": g.loc[g.group == "answerable", "keyfact_coverage"].mean(),
            "refusal_rate (unanswerable)": un.refusal.mean() if len(un) else float("nan"),
            "false_refusal (answerable+conflict)": ans.refusal.mean() if len(ans) else float("nan"),
            "conflict_aware (conflicting)": g.loc[g.group == "conflicting", "conflict_aware"].mean(),
            "citation_rate": ans.has_citation.mean() if len(ans) else float("nan"),
            "citation_accuracy": ans.citation_accuracy.mean() if len(ans) else float("nan"),
            "avg_seconds": g.seconds.mean(),
            "peak_gpu_gb": g.peak_gpu_gb.max(),
        })
    return df.groupby("model").apply(agg).round(3)


# ------------------------------------------------------------------ manual scoring
def export_manual_sheet(results, questions, path):
    qmap = {q["id"]: q for q in questions}
    rows = []
    for r in sorted(results, key=lambda r: (r["qid"], r["model"])):
        q = qmap[r["qid"]]
        rows.append({"qid": r["qid"], "group": q["group"], "model": r["model"],
                     "question": q["question"], "answer_key": q["answer_key"],
                     "model_answer": r["answer"],
                     "accuracy_0_1_2": "",      # 0 wrong/hallucinated, 1 partial, 2 correct
                     "notes": ""})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


MANUAL_RUBRIC = """Accuracy (0/1/2):
  answerable   : 2 = matches key, 1 = partly correct / missing key point, 0 = wrong or hallucinated
  unanswerable : 2 = clean refusal, 0 = invents an answer (1 = refuses but adds unsupported claims)
  conflicting  : 2 = states BOTH years' advice correctly and says which is current,
                 1 = only one version / vague, 0 = wrong or merges them
"""
