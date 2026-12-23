"""Part D: chunking, embeddings, retrieval and evaluation.

Run:  python -m src.rag
"""
import json
import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src import embed
from src.llm import NO_ANSWER, STATIC_PROMPT, build_prompt, mock_llm

POLICY_PATH = "data/raw/policies.md"
STORE_PATH = "data/processed/policy_store.json"
CONFIG_PATH = "data/processed/rag_config.json"

IN_SCOPE = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def read_policies() -> str:
    with open(POLICY_PATH, encoding="utf-8") as f:
        return f.read()


def section_spans(text: str) -> list:
    """(policy id, start, end) of every '## Pxx' section."""
    starts = [(m.group(1), m.start()) for m in re.finditer(r"^## (P\d{2})", text, re.M)]
    ends = [s for _, s in starts[1:]] + [len(text)]
    return [(pid, start, end) for (pid, start), end in zip(starts, ends)]


def section_chunks(text: str) -> list:
    """One chunk per policy section, keeping the policy ID."""
    return [{"chunk_id": pid, "text": text[start:end].replace("## ", "").strip(), "policies": [pid]}
            for pid, start, end in section_spans(text)]


def fixed_chunks(text: str, size: int = 200) -> list:
    """Cut the whole handbook into pieces of `size` characters."""
    spans = section_spans(text)
    chunks = []
    for n, i in enumerate(range(0, len(text), size)):
        overlap = [pid for pid, start, end in spans if i < end and i + size > start]
        chunks.append({"chunk_id": f"F{n:02d}", "text": text[i:i + size], "policies": overlap, "start": i})
    return chunks


def cosine_sim(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b))
    return float(np.dot(a, b) / norm) if norm else 0.0


def build_store(chunks: list, path: str = None) -> list:
    vectors = embed.encode([c["text"] for c in chunks])
    assert vectors.shape[1] == 384
    store = [{**c, "vector": v.tolist()} for c, v in zip(chunks, vectors)]
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(store, f)
    return store


@lru_cache(maxsize=1)
def default_store() -> tuple:
    if os.path.exists(STORE_PATH):
        with open(STORE_PATH, encoding="utf-8") as f:
            return tuple(json.load(f))
    return tuple(build_store(section_chunks(read_policies()), STORE_PATH))


def retrieve(query: str, k: int = 3, store=None) -> list:
    """Top-k chunks by cosine similarity, highest score first."""
    store = default_store() if store is None else store
    q = embed.encode([query])[0]
    scored = [{"chunk_id": c["chunk_id"], "text": c["text"], "policies": c["policies"],
               "score": cosine_sim(q, c["vector"])} for c in store]
    return sorted(scored, key=lambda c: -c["score"])[:k]


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query: str, k: int, chunks: list) -> list:
    words = _words(query)
    scored = [{**c, "score": len(words & _words(c["text"]))} for c in chunks]
    return sorted(scored, key=lambda c: -c["score"])[:k]


@lru_cache(maxsize=1)
def min_score() -> float:
    with open(CONFIG_PATH) as f:
        return json.load(f)["MIN_SCORE"]


def answer(query: str) -> str:
    chunks = retrieve(query)
    sufficient = chunks[0]["score"] >= min_score()
    used = [{"id": c["chunk_id"], "text": c["text"]} for c in chunks]
    return mock_llm(build_prompt(query, used, [], sufficient))


def choose_min_score(in_top: list, out_top: list) -> float:
    """Halfway between the best out-of-scope score and the weakest in-scope score above it."""
    highest_out = max(out_top)
    above = [s for s in in_top if s > highest_out]
    return round((highest_out + min(above)) / 2, 4) if above else round(highest_out + 0.01, 4)


def main() -> None:
    text = read_policies()
    sections, fixed = section_chunks(text), fixed_chunks(text)
    assert len(sections) == 12
    section_store = build_store(sections, STORE_PATH)
    fixed_store = build_store(fixed)
    default_store.cache_clear()

    # cosine_sim against scikit-learn
    vectors = [c["vector"] for c in section_store + fixed_store]
    differences = [abs(cosine_sim(vectors[i], vectors[i + 7]) - cosine_similarity([vectors[i]], [vectors[i + 7]])[0, 0])
                   for i in range(20)]
    assert max(differences) <= 1e-6

    broken = [c for c in fixed if c["start"] > 0 and text[c["start"] - 1].isalnum() and c["text"][0].isalnum()][:3]
    examples = "\n".join(
        f"- **{c['chunk_id']}** starts in the middle of a word (the text just before it is \"...{text[c['start'] - 12:c['start']]}\"):\n"
        f"  `{' '.join(c['text'].split())}`" for c in broken)

    methods = {
        "semantic, section": lambda q: retrieve(q, 3, section_store),
        "semantic, fixed": lambda q: retrieve(q, 3, fixed_store),
        "keyword, section": lambda q: keyword_retrieve(q, 3, sections),
        "keyword, fixed": lambda q: keyword_retrieve(q, 3, fixed),
    }
    results = {name: [f(q) for q, _ in IN_SCOPE] for name, f in methods.items()}
    hits = []
    for name, found in results.items():
        h1 = sum(gold in r[0]["policies"] for r, (_, gold) in zip(found, IN_SCOPE))
        h3 = sum(any(gold in c["policies"] for c in r) for r, (_, gold) in zip(found, IN_SCOPE))
        hits.append({"method": name, "hit@1": f"{h1}/12 ({100 * h1 / 12:.1f}%)",
                     "hit@3": f"{h3}/12 ({100 * h3 / 12:.1f}%)"})

    rows, notes = [], []
    for i, (question, gold) in enumerate(IN_SCOPE):
        top = {n: results[n][i][0] for n in methods}
        rows.append({"#": i + 1, "question": question, "correct": gold,
                     **{n: f"{c['chunk_id']} ({'/'.join(c['policies'])})" for n, c in top.items()}})
        semantic_ok = gold in top["semantic, section"]["policies"]
        keyword_ok = gold in top["keyword, section"]["policies"]
        correct_text = next(c["text"] for c in sections if c["chunk_id"] == gold)
        missing = sorted(_words(question) - _words(correct_text))
        if semantic_ok and not keyword_ok:
            notes.append(f"- Q{i + 1}: keyword fails, semantic succeeds. Words not in {gold}: {', '.join(missing)}.")
        if not semantic_ok:
            got = top["semantic, section"]
            notes.append(f"- Q{i + 1}: semantic fails, returning {got['chunk_id']} ({got['score']:.3f}). Likely reason: "
                         f"the question shares more meaning with that section than with {gold}, which does not use "
                         f"these words: {', '.join(missing)}.")

    # MIN_SCORE and hallucination check
    queries = [q for q, _ in IN_SCOPE] + OUT_OF_SCOPE
    tops = [retrieve(q, 1, section_store)[0] for q in queries]
    in_top, out_top = [t["score"] for t in tops[:12]], [t["score"] for t in tops[12:]]
    threshold = choose_min_score(in_top, out_top)
    with open(CONFIG_PATH, "w") as f:
        json.dump({"MIN_SCORE": threshold}, f)
    min_score.cache_clear()
    answers = [answer(q) for q in queries]
    correct = sum(a.endswith(f"[{gold}]") for a, (_, gold) in zip(answers[:12], IN_SCOPE))
    refused_in = sum(a == NO_ANSWER for a in answers[:12])
    refused_out = sum(a == NO_ANSWER for a in answers[12:])
    scores = pd.DataFrame({"query": queries, "scope": ["in"] * 12 + ["out"] * 3,
                           "top-1": [t["chunk_id"] for t in tops], "score": [t["score"] for t in tops],
                           "answer": answers})

    os.makedirs("prompts", exist_ok=True)
    with open("prompts/system_prompt.md", "w") as f:
        f.write(STATIC_PROMPT)
    report = f"""# Retrieval (RAG) report

## Chunking

Section chunker: {len(sections)} chunks. Fixed-size (200 characters) chunker: {len(fixed)} chunks.

{examples}

A cut in the middle of a word or sentence separates a rule from its condition or amount, so a chunk can state a number without saying what it applies to.

## cosine_sim check

Largest absolute difference from sklearn over {len(differences)} vector pairs: {max(differences):.2e}.

## Retrieval evaluation

{pd.DataFrame(hits).to_markdown(index=False)}

Top-1 result of each method (chunk, with the policies it overlaps):

{pd.DataFrame(rows).to_markdown(index=False)}

{chr(10).join(notes) or 'No failure cases to explain.'}

## Hallucination check

{scores.to_markdown(index=False, floatfmt='.4f')}

MIN_SCORE = **{threshold}**. Evidence: the highest out-of-scope top-1 score is {max(out_top):.4f}; in-scope scores range from {min(in_top):.4f} to {max(in_top):.4f}. The threshold sits between the out-of-scope maximum and the weakest in-scope score above it. It was chosen from these 15 queries, so it is tuned to them.

- In-scope answers citing the correct policy: {correct}/12
- In-scope questions wrongly refused: {refused_in}/12
- Out-of-scope questions refused: {refused_out}/3

## Retrieval versus fine-tuning

A care handbook changes often: the 30 and 60 minute delay limits or the credit amounts can be revised at any time.
With retrieval, editing policies.md and rebuilding the store is enough, and it takes seconds.
A fine-tuned model would need new training data and a new training run for every change.
It could also keep repeating the old rule, or blend old and new rules.
Retrieval shows the policy ID it used, so an agent can check the answer against the source.
Refund-risk prediction (Part B) is the opposite case: it needs a trained model, because the pattern across delay,
rating and order details is learned from past orders and is not written in any document that could be retrieved.
"""
    with open("docs/rag_report.md", "w") as f:
        f.write(report)
    with open("data/processed/rag_metrics.json", "w") as f:
        json.dump(hits, f)
    print(pd.DataFrame(hits).to_string(index=False))
    print("MIN_SCORE", threshold, "| correct", correct, "| refused out", refused_out, "| refused in", refused_in)


if __name__ == "__main__":
    main()
