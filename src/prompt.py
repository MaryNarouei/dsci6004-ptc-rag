"""Prompt templates. The SAME prompt and the SAME chunks go to all three LLMs."""

REFUSAL_TOKEN = "NOT_IN_DOCUMENTS"

GUARDED = f"""You are a careful medical literature assistant for papillary thyroid cancer.
Answer ONLY with information found in the numbered context passages below.

Rules:
1. After every claim, cite the supporting passage like [S1] or [S2].
2. If the passages do not contain the answer, reply exactly: "{REFUSAL_TOKEN}: the provided documents do not contain this information." Do not guess and do not use outside knowledge.
3. If passages from different years give different advice, state what EACH year says, name the year, and say that the more recent guideline is the current one.
4. Be concise (at most 150 words).

CONTEXT:
{{context}}

QUESTION: {{question}}

ANSWER:"""

# Ablation: no refusal / conflict instructions
PLAIN = """Use the context passages below to answer the question.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

# No retrieval at all (closed-book baseline)
CLOSED_BOOK = """Answer the following question about papillary thyroid cancer. Be concise (at most 150 words).

QUESTION: {question}

ANSWER:"""

TEMPLATES = {"guarded": GUARDED, "plain": PLAIN, "closed_book": CLOSED_BOOK}


def format_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[S{i}] Source: {c['title']} ({c['year']}), page {c['page']}\n{c['text']}")
    return "\n\n".join(parts)


def build_prompt(question, chunks, template="guarded"):
    t = TEMPLATES[template]
    if template == "closed_book":
        return t.format(question=question)
    return t.format(context=format_context(chunks), question=question)
