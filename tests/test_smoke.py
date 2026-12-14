"""Offline smoke tests (no GPU / no model downloads): python -m tests.test_smoke"""
import json
from src import config, ingest
from src.retrieve import Retriever, tokenize
from src.prompt import build_prompt, REFUSAL_TOKEN
from src import evaluate as ev

def test_chunking():
    pages = [(1, "word " * 250), (2, "alpha " * 250 + "\nReferences\n1. Smith 2001"), (3, "ref junk " * 100)]
    pages = ingest.trim_references(pages, tail_frac=0.0)
    assert len(pages) == 2 and "Smith" not in pages[-1][1]
    ch = ingest.chunk_pages(pages, {"doc_id": "d", "title": "T", "year": 2015})
    assert all(len(c["text"].split()) <= config.CHUNK_WORDS for c in ch)
    assert ch[0]["era"] == "old" and ch[0]["chunk_id"] == "d_0000" and ch[-1]["page"] == 2

def test_version_aware():
    chunks = [{"era": "new"}] * 8 + [{"era": "old"}] * 2
    chunks = [dict(c, doc_id="x") for c in chunks]
    r = Retriever(chunks)
    ranked = list(range(10))                       # all "new" ranked first, old at 8,9
    sel = r._version_aware(ranked, 5)
    assert len(sel) == 5 and any(chunks[i]["era"] == "old" for i in sel) and sel == sorted(sel)
    assert r._rrf([[1, 2, 3], [3, 2, 1]])[0] in (2, 3, 1)

def test_metrics():
    q = {"id": "C1", "group": "conflicting", "gold_sources": ["ata2015"]}
    rec = {"qid": "C1", "model": "m", "template": "guarded", "mode": "x", "seconds": 1, "peak_gpu_gb": 1,
           "answer": "In 2015 the guideline said lobectomy [S1]; in 2025 this was updated [S2].",
           "retrieved": [{"doc_id": "ata2015"}, {"doc_id": "ata2025"}]}
    df = ev.score_results([rec], [q])
    assert df.conflict_aware[0] == 1 and df.has_citation[0] == 1 and abs(df.citation_accuracy[0] - 0.5) < 1e-9
    assert ev.is_refusal(f"{REFUSAL_TOKEN}: the provided documents do not contain this information.")
    assert not ev.is_refusal("Radioactive iodine is not routinely recommended [S1].")
    assert ev.keyfact_coverage("It is the most common type", {"key_facts": [["most common"], ["follicular"]]}) == 0.5

def test_data_files():
    qs = json.load(open(config.QUESTIONS)); man = json.load(open(config.MANIFEST))
    assert len(qs) >= 10 and len({q["id"] for q in qs}) == len(qs)
    assert {q["group"] for q in qs} == {"answerable", "unanswerable", "conflicting"}
    ids = {m["doc_id"] for m in man}
    assert all(s in ids for q in qs for s in q["gold_sources"])
    assert len(man) >= 5
    p = build_prompt(qs[0]["question"], [{"title": "T", "year": 2015, "page": 1, "text": "abc"}])
    assert "[S1]" in p and "QUESTION" in p

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
