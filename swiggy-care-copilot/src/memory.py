"""Part E: conversation buffer, key facts and vector memory."""
import re

from src import embed
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150


def count_tokens(text: str) -> int:
    return len(text.split())


class Memory:
    def __init__(self):
        self.buffer = []        # {"role": "user" or "AI", "text": ...}, every turn
        self.facts = {}         # name, city, last_order_id
        self.vectors = []       # {"turn": n, "text": ..., "vector": ...}, user turns only

    def add(self, role: str, text: str) -> None:
        self.buffer.append({"role": role, "text": text})
        if role != "user":
            return
        name = re.search(r"\b(?:I am|I'm|My name is|my name is) ([A-Z][a-z]+)", text)
        city = re.search(r"\bfrom ([A-Z][a-z]+)", text)
        order = re.findall(r"\bORD\d{6}\b", text)
        if name:
            self.facts["name"] = name.group(1)
        if city:
            self.facts["city"] = city.group(1)
        if order:
            self.facts["last_order_id"] = order[-1]
        turn = len(self.vectors) + 1
        self.vectors.append({"turn": turn, "text": text, "vector": embed.encode([text])[0]})

    def recall(self, query: str, k: int = 2) -> list:
        """The k past user turns most similar to the query."""
        if not self.vectors:
            return []
        q = embed.encode([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": round(cosine_sim(q, v["vector"]), 4)}
                  for v in self.vectors]
        return sorted(scored, key=lambda t: -t["score"])[:k]

    def history_for_prompt(self) -> list:
        """The most recent turns that fit within MAX_CONTEXT_TOKENS."""
        view, total = [], 0
        for turn in reversed(self.buffer):
            total += count_tokens(turn["text"])
            if total > MAX_CONTEXT_TOKENS:
                break
            view.append(turn)
        return view[::-1]
