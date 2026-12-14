"""PDF -> cleaned text -> overlapping chunks that carry source / year metadata."""
import json
import re
from pathlib import Path

from . import config


def extract_pages(pdf_path):
    """Return [(page_number, raw_text)] using PyMuPDF."""
    import fitz  # PyMuPDF
    pages = []
    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc, 1):
            pages.append((i, page.get_text("text")))
    return pages


_NOISE = [
    # watermark on every page of the 2025 ATA PDF
    re.compile(r"Downloaded by [\d\.]+ from www\.liebertpub\.com at [\d/]+\.\s*For personal use only\.", re.I),
    # browser print header on the NCI PDQ pages
    re.compile(r"\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M\s+[^\n]{0,80}?-\s*NCI", re.I),
    re.compile(r"Page \d+ of \d+"),
    re.compile(r"https?://www\.cancer\.gov/\S*"),
]


def clean_text(t):
    t = t.replace("\u00ad", "")                 # soft hyphen
    for pat in _NOISE:
        t = pat.sub(" ", t)
    t = re.sub(r"(?<=[A-Za-z])!(?=[a-z])", "ff", t)   # "di!erent" -> "different"
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)            # re-join hyphenated line breaks
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


_REF_HEADING = re.compile(r"^\s*(references|bibliography|literature cited)\s*$",
                          re.IGNORECASE | re.MULTILINE)


def trim_references(pages, tail_frac=0.4):
    """Cut the reference list: it pollutes retrieval with citation strings.

    Looks for the first 'References' heading after `tail_frac` of the document.
    """
    n = len(pages)
    for idx in range(int(n * tail_frac), n):
        m = _REF_HEADING.search(pages[idx][1])
        if m:
            kept = pages[:idx]
            kept.append((pages[idx][0], pages[idx][1][:m.start()]))
            return kept
    return pages


def chunk_pages(pages, meta, chunk_words=config.CHUNK_WORDS,
                overlap=config.CHUNK_OVERLAP, min_words=config.MIN_CHUNK_WORDS):
    words = []
    for pno, txt in pages:
        for w in clean_text(txt).split():
            words.append((w, pno))
    step = chunk_words - overlap
    chunks = []
    for n, start in enumerate(range(0, len(words), step)):
        seg = words[start:start + chunk_words]
        if len(seg) < min_words and n > 0:
            break
        chunks.append({
            "chunk_id": f"{meta['doc_id']}_{n:04d}",
            "doc_id": meta["doc_id"],
            "title": meta["title"],
            "year": meta["year"],
            "era": "old" if meta["year"] <= 2016 else "new",
            "doc_type": meta.get("doc_type", ""),
            "page": seg[0][1],
            "text": " ".join(w for w, _ in seg),
        })
    return chunks


def build_corpus(manifest_path=config.MANIFEST, raw_dir=config.RAW_DIR, verbose=True):
    manifest = json.load(open(manifest_path))
    all_chunks, missing = [], []
    for meta in manifest:
        path = Path(raw_dir) / meta["file"]
        if not path.exists():
            missing.append(meta["file"])
            continue
        pages = trim_references(extract_pages(path))
        ch = chunk_pages(pages, meta)
        if verbose:
            print(f"{meta['doc_id']:<16} pages={len(pages):>4}  chunks={len(ch):>4}")
        all_chunks.extend(ch)
    if missing:
        print("\n!! MISSING FILES in data/raw/:", ", ".join(missing))
    return all_chunks


def save_chunks(chunks, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)   # Drive drops empty folders
    with open(path, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")


def load_chunks(path):
    return [json.loads(l) for l in open(path)]
