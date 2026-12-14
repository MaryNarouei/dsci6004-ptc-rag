"""RAGAS-style faithfulness, implemented directly with a local judge LLM.

RAGAS defines faithfulness = (# answer statements supported by the context) /
(# statements in the answer), using an LLM to (1) split the answer into atomic
statements and (2) verify each against the retrieved context. We reproduce those two
steps with a local open model so no paid API is needed. Caveat for the paper: the
judge (default Llama-3-8B) is also one of the evaluated models -> possible self-preference.
"""
import re

from .evaluate import is_refusal
from .prompt import format_context

_SPLIT = """Break the ANSWER into short, self-contained factual statements. One statement per line, no numbering, no commentary. Ignore citation markers like [S1].

ANSWER:
{answer}

STATEMENTS:"""

_VERIFY = """CONTEXT:
{context}

STATEMENT: {statement}

Is the STATEMENT fully supported by the CONTEXT above? Reply with exactly one word: YES or NO.
REPLY:"""


def faithfulness_for_record(judge, rec, max_statements=8):
    """Return float in [0,1], or None if the answer is a refusal / empty."""
    ans = rec["answer"]
    if not ans.strip() or is_refusal(ans) or not rec["retrieved"]:
        return None
    raw = judge.generate(_SPLIT.format(answer=ans), max_new_tokens=200)["text"]
    stmts = [re.sub(r"^[\-\*\d\.\)\s]+", "", s).strip() for s in raw.splitlines()]
    stmts = [s for s in stmts if len(s.split()) >= 4][:max_statements]
    if not stmts:
        return None
    ctx = format_context(rec["retrieved"])
    ok = 0
    for s in stmts:
        v = judge.generate(_VERIFY.format(context=ctx, statement=s), max_new_tokens=4)["text"]
        ok += v.strip().upper().startswith("YES")
    return ok / len(stmts)
