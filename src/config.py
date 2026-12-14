"""Central configuration. Edit values here, not in the other modules."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
MANIFEST = REPO_ROOT / "data" / "docs_manifest.json"
QUESTIONS = REPO_ROOT / "data" / "questions.json"

# ---- chunking -------------------------------------------------------------
CHUNK_WORDS = 200      # ~300 tokens, fits the 512-token limit of PubMedBERT
CHUNK_OVERLAP = 40
MIN_CHUNK_WORDS = 40   # drop tiny tail chunks

# ---- retrieval ------------------------------------------------------------
EMBED_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"  # biomedical sentence embedder
TOP_K = 5
RETRIEVAL_MODE = "version_aware"   # dense | bm25 | hybrid | version_aware

# ---- LLMs (all open weights, run in 4-bit on a free Colab T4) --------------
MODELS = {
    "llama3":     "meta-llama/Meta-Llama-3-8B-Instruct",   # gated: access not granted in time
    "mistral":    "mistralai/Mistral-7B-Instruct-v0.2",    # gated: accept licence on HF
    "biomistral": "BioMistral/BioMistral-7B",              # open
    "qwen":       "Qwen/Qwen2.5-7B-Instruct",              # open: replaces Llama-3
    "phi":        "microsoft/Phi-3.5-mini-instruct",       # open: faithfulness judge
}
MODEL_LABELS = {"llama3": "Llama-3-8B-Instruct",
                "mistral": "Mistral-7B-Instruct",
                "biomistral": "BioMistral-7B",
                "qwen": "Qwen2.5-7B-Instruct",
                "phi": "Phi-3.5-mini-instruct"}

# The three models compared in the paper.
# Llama-3 access was not approved in time, so Qwen2.5-7B replaces it.
EVAL_MODELS = ["qwen", "mistral", "biomistral"]
# Faithfulness judge. Phi is NOT one of the evaluated models -> no self-preference bias.
JUDGE_MODEL = "phi"

MAX_NEW_TOKENS = 300
SEED = 42