"""Part D: prompt builder and deterministic mock LLM. No network calls."""
import re

NO_ANSWER = "No policy found for this question."

STATIC_PROMPT = """## Goal
Help a Swiggy care customer with a short, correct answer.

## Constraint
Answer only from the Context. Cite the policy ID in square brackets. If the context does not contain the answer, reply exactly: No policy found for this question. Keep the answer under 80 words.

## Format
<answer in plain sentences> [<policy ID or MEMORY>]

## Example
Question: How long do UPI refunds take?
Context: [P02] Wallet refunds are instant, UPI refunds take 2 to 3 business days.
Answer: UPI refunds take 2 to 3 business days. [P02]

Question: Can you book me a flight?
Context: (no relevant policy)
Answer: No policy found for this question.
"""


def build_prompt(query: str, chunks: list, history: list = None, sufficient: bool = True) -> str:
    """chunks: list of {"id": "P02" or "MEMORY", "text": ...}; history: list of {"role", "text"}."""
    goal, rest = STATIC_PROMPT.split("## Constraint")
    lines = []
    for c in chunks:
        text = c["text"]
        if re.match(r"P\d{2} - ", text) and "\n" in text:  # drop the section heading line
            text = text.split("\n", 1)[1]
        lines.append(f"[{c['id']}] {' '.join(text.split())}")
    context = "\n".join(lines) or "(no relevant policy)"
    status = "SUFFICIENT" if sufficient and chunks else "INSUFFICIENT"
    turns = "\n".join(f"{t['role']}: {t['text']}" for t in history or []) or "(none)"
    return (f"{goal}## Context\nStatus: {status}\n{context}\n## End of context\n\n## Constraint{rest}"
            f"\n## History\n{turns}\n\n## Question\n{query}\n")


def mock_llm(prompt: str) -> str:
    """Answer only from the first context chunk of the prompt. Same prompt, same output."""
    context = prompt.split("## Context\n", 1)[1].split("\n## End of context", 1)[0].split("\n")
    if context[0] != "Status: SUFFICIENT":
        return NO_ANSWER
    match = re.match(r"\[(P\d{2}|MEMORY)\] (.*)", context[1])
    if not match:
        return NO_ANSWER
    source, text = match.groups()
    words = text.split()
    if len(words) > 75:  # stay under 80 words, ending on a whole sentence where possible
        short = " ".join(words[:75])
        text = short[:short.rfind(".") + 1] or short
    return f"{text.strip()} [{source}]"
