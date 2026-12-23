"""Part C: ticket cleaning, Bag of Words, TF-IDF and two ticket classifiers.

Run:  python -m src.text
"""
import json
import math
import re
import sys
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import embed

TFIDF_PATH = "models/ticket_tfidf_v1.pkl"
MLP_PATH = "models/ticket_mlp_v1.pt"
CHOICE_PATH = "models/routing_choice.json"
# Negations matter in complaints ("not arrived"), so they are kept.
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "never"}
_stemmer = PorterStemmer()


def _strip_noise(s: str) -> str:
    """Lowercase and remove web addresses, mentions, hashtags and order references."""
    s = s.lower()
    s = re.sub(r"(https?://|www\.)\S+", " ", s)
    s = re.sub(r"(order\s*)?#?\s*\bord\d+\b", " ", s)  # before hashtags, so "order #ORD..." goes whole
    s = re.sub(r"[@#]\w+", " ", s)
    return s


def clean_text(s: str) -> list:
    """Lowercase, strip noise, remove punctuation and digits, and tokenise into words."""
    s = re.sub(r"[^a-z\s]", " ", _strip_noise(s))
    return s.split()


def preprocess(s: str) -> list:
    """clean_text, then remove stop words and apply Porter stemming."""
    return [_stemmer.stem(w) for w in clean_text(s) if w not in STOP_WORDS]


def light_clean(s: str) -> str:
    """Cleaning for the embedding model: keep natural words, punctuation and numbers."""
    return " ".join(_strip_noise(s).split())


def tfidf_manual(corpus: list, doc_index: int, term: str) -> float:
    """tf = count / total terms in the document; idf = log(N / documents containing the term).

    corpus is a list of token lists (or of strings, split on spaces).
    """
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    containing = sum(term in d for d in docs)
    if not doc or containing == 0:
        return 0.0
    return (doc.count(term) / len(doc)) * math.log(len(docs) / containing)


def split_tickets(tickets: pd.DataFrame):
    return train_test_split(tickets, test_size=0.2, random_state=42, stratify=tickets["category"])


def _network(n_classes: int):
    from torch import nn
    return nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))


@lru_cache(maxsize=1)
def _load_classifier():
    choice = json.load(open(CHOICE_PATH))["chosen"]
    if choice == "tfidf":
        return choice, joblib.load(TFIDF_PATH), None
    import torch
    saved = torch.load(MLP_PATH, weights_only=True)
    network = _network(len(saved["labels"]))
    network.load_state_dict(saved["state"])
    network.eval()
    return choice, network, saved["labels"]


def classify_ticket(text: str) -> tuple:
    """Return (category, confidence) using the chosen classifier."""
    choice, model, labels = _load_classifier()
    if choice == "tfidf":
        p = model.predict_proba([text])[0]
        return str(model.classes_[p.argmax()]), float(p.max())
    import torch
    with torch.no_grad():
        p = torch.softmax(model(torch.from_numpy(embed.encode([light_clean(text)]))), dim=1)[0]
    return labels[int(p.argmax())], float(p.max())


def _evaluate(y_true, y_pred, labels) -> tuple:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class = pd.DataFrame([{"category": c, "precision": report[c]["precision"], "recall": report[c]["recall"],
                               "F1": report[c]["f1-score"]} for c in labels])
    matrix = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    matrix.index.name = "true \\ predicted"
    macro = f1_score(y_true, y_pred, labels=labels, average="macro")
    text = (f"{per_class.to_markdown(index=False, floatfmt='.4f')}\n\nMacro-F1: **{macro:.4f}**\n\n"
            f"{matrix.to_markdown()}")
    return macro, per_class, text


def train_mlp(train_x, train_y, epochs=150, lr=1e-3):
    import torch
    from torch import nn
    torch.manual_seed(42)
    x, y = torch.from_numpy(train_x), torch.tensor(train_y, dtype=torch.long)
    network = _network(int(y.max()) + 1)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(network.parameters(), lr=lr)
    history = []
    network.train()
    for epoch in range(1, epochs + 1):
        optimiser.zero_grad()           # 1. clear gradients
        logits = network(x)             # 2. forward pass
        loss = loss_fn(logits, y)       # 3. loss on raw logits
        loss.backward()                 # 4. backward pass
        optimiser.step()                # 5. update
        if epoch % 10 == 0:
            history.append({"epoch": epoch, "training loss": loss.item()})
    network.eval()
    return network, history


def _likely_cause(text: str, predicted: str) -> str:
    if ", also " in text.lower():
        return "a second, distracting complaint in the same ticket pulls towards another category"
    if len(preprocess(text)) <= 5:
        return "very short ticket with little distinctive vocabulary, so it is ambiguous"
    return f"vocabulary overlap with {predicted} (shared words such as order, money or delivery)"


def main(skip_embeddings: bool = False) -> None:
    tickets = pd.read_csv("data/raw/tickets.csv")
    docs = [preprocess(t) for t in tickets["ticket_text"]]

    # Cleaning examples and stemming versus lemmatization
    examples = pd.DataFrame([{"original": t.replace("|", "/"), "cleaned (clean_text)": " ".join(clean_text(t)),
                              "preprocessed": " ".join(preprocess(t))} for t in tickets["ticket_text"].head(5)])
    from simplemma import lemmatize
    vocabulary = sorted({w for t in tickets["ticket_text"] for w in clean_text(t) if w not in STOP_WORDS})
    preferred = ["delivery", "received", "vegetables"]
    differing = [w for w in preferred + vocabulary
                 if w in vocabulary and _stemmer.stem(w) != lemmatize(w, lang="en")]
    differing = list(dict.fromkeys(differing))[:3]
    stems = pd.DataFrame([{"word": w, "Porter stem (chosen)": _stemmer.stem(w),
                           "lemma (simplemma)": lemmatize(w, lang="en")} for w in differing])

    # Bag of Words and TF-IDF matrices
    joined = [" ".join(d) for d in docs]
    matrices = []
    for name, vectoriser in [("Bag of Words", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
        m = vectoriser.fit_transform(joined)
        matrices.append({"matrix": name, "vocabulary size": len(vectoriser.vocabulary_),
                         "shape": f"{m.shape[0]} x {m.shape[1]}",
                         "zero cells (%)": 100 * (1 - m.nnz / (m.shape[0] * m.shape[1]))})

    # Manual TF-IDF worked example
    index = next((i for i, d in enumerate(docs) if "refund" in d), 0)
    term = "refund" if "refund" in docs[index] else docs[index][0]
    count, total = docs[index].count(term), len(docs[index])
    containing = sum(term in d for d in docs)
    tf, idf = count / total, math.log(len(docs) / containing)
    value = tfidf_manual(docs, index, term)
    top = sorted(((w, tfidf_manual(docs, index, w)) for w in set(docs[index])), key=lambda p: (-p[1], p[0]))[:5]

    balance = tickets["category"].value_counts().rename_axis("category").reset_index(name="tickets")

    # Classifier 1
    train, test = split_tickets(tickets)
    labels = sorted(tickets["category"].unique())
    pipeline = Pipeline([("tfidf", TfidfVectorizer(tokenizer=preprocess, token_pattern=None, lowercase=False)),
                         ("model", LogisticRegression(max_iter=2000, C=5))])
    pipeline.fit(train["ticket_text"], train["category"])
    predicted_1 = pipeline.predict(test["ticket_text"])
    macro_1, per_1, text_1 = _evaluate(test["category"], predicted_1, labels)
    # Import by module name so the pickle does not point at __main__.
    from src.text import preprocess as importable_preprocess
    pipeline.set_params(tfidf__tokenizer=importable_preprocess)
    joblib.dump(pipeline, TFIDF_PATH)

    report = f"""# Text classification report

## Cleaning examples

{examples.to_markdown(index=False)}

Stop words are scikit-learn's English list, keeping "not", "no" and "never" because they change the meaning of a complaint.

## Stemming versus lemmatization

{stems.to_markdown(index=False)}

Porter stemming is used. A care router only has to group word forms of the same complaint, not print readable words, and stemming does that quickly with no extra language data.

## Bag of Words and TF-IDF

{pd.DataFrame(matrices).to_markdown(index=False, floatfmt='.2f')}

## tfidf_manual, step by step

Ticket {tickets['ticket_id'].iloc[index]}: "{tickets['ticket_text'].iloc[index]}"

Terms after preprocessing ({total}): `{' '.join(docs[index])}`

1. tf("{term}") = {count} / {total} = {tf:.6f}
2. documents containing "{term}" = {containing} of {len(docs)}
3. idf = ln({len(docs)} / {containing}) = {idf:.6f}
4. tf x idf = {tf:.6f} x {idf:.6f} = {tf * idf:.6f}

Function output: **{value:.6f}**

Five highest-scoring terms of this ticket:

{pd.DataFrame(top, columns=['term', 'score']).to_markdown(index=False, floatfmt='.6f')}

## Class balance

{balance.to_markdown(index=False)}

## Classifier 1: TF-IDF + logistic regression

{text_1}
"""
    if skip_embeddings:
        report += "\n## Classifier 2\n\nNot run yet. Run `python -m src.text`.\n"
        json.dump({"chosen": "tfidf"}, open(CHOICE_PATH, "w"))
        open("docs/text_report.md", "w").write(report)
        print("Classifier 1 macro-F1", round(macro_1, 4))
        return

    # Classifier 2
    import torch
    train_x = embed.encode([light_clean(t) for t in train["ticket_text"]])
    test_x = embed.encode([light_clean(t) for t in test["ticket_text"]])
    assert train_x.shape[1] == 384 and test_x.shape[1] == 384
    train_y = [labels.index(c) for c in train["category"]]
    network, history = train_mlp(train_x, train_y)
    with torch.no_grad():
        train_pred = network(torch.from_numpy(train_x)).argmax(1).numpy()
        test_pred = network(torch.from_numpy(test_x)).argmax(1).numpy()
    predicted_2 = np.array(labels)[test_pred]
    macro_2, per_2, text_2 = _evaluate(test["category"], predicted_2, labels)
    train_macro = f1_score(train_y, train_pred, average="macro")
    torch.save({"state": network.state_dict(), "labels": labels}, MLP_PATH)

    chosen = "tfidf" if macro_1 >= macro_2 else "mlp"
    names = {"tfidf": "TF-IDF + logistic regression", "mlp": "embeddings + PyTorch network"}
    json.dump({"chosen": chosen}, open(CHOICE_PATH, "w"))
    comparison = pd.DataFrame({"measure": ["macro-F1"] + [f"F1 {c}" for c in labels],
                               "TF-IDF + LR": [macro_1, *per_1["F1"]], "embeddings + MLP": [macro_2, *per_2["F1"]]})

    order = [("tfidf", predicted_1), ("mlp", predicted_2)]
    if chosen == "mlp":
        order.reverse()
    errors, seen = [], set()
    for position, (name, predicted) in enumerate(order):
        if position == 1 and len(errors) >= 5:
            break
        for (_, row), p in zip(test.iterrows(), predicted):
            if p != row["category"] and row["ticket_id"] not in seen:
                seen.add(row["ticket_id"])
                errors.append({"classifier": names[name], "ticket": row["ticket_text"].replace("|", "/"),
                               "true": row["category"], "predicted": p,
                               "likely cause": _likely_cause(row["ticket_text"], p)})
    errors = pd.DataFrame(errors[:10])
    gap = train_macro - macro_2
    verdict = ("a small gap, so there is little sign of overfitting" if gap < 0.05
               else "a clear gap, which points to some overfitting")

    report += f"""
## Classifier 2: all-MiniLM-L6-v2 embeddings + PyTorch network

Embedding matrices: train {train_x.shape}, test {test_x.shape}. Network: Linear(384, 128), ReLU, Dropout(0.3), Linear(128, 6). Loss: CrossEntropyLoss on raw logits. Optimiser: Adam, learning rate 0.001, 150 full-batch epochs. Dropout is the regularization, because the training set is small and dropout stops the network relying on a few embedding dimensions.

{pd.DataFrame(history).to_markdown(index=False, floatfmt='.4f')}

{text_2}

The training loss moved from {history[0]['training loss']:.4f} to {history[-1]['training loss']:.4f}. Train macro-F1 is {train_macro:.4f} against test {macro_2:.4f}: {verdict}.

## Comparison

{comparison.to_markdown(index=False, floatfmt='.4f')}

## Error analysis (test tickets)

{errors.to_markdown(index=False) if len(errors) else 'No errors on the test set.'}

{'' if len(errors) >= 5 else f'Only {len(errors)} distinct test tickets were misclassified by either classifier, fewer than five.'}

## Routing choice

**{names[chosen]}** is used in Parts E and F because it has the higher test macro-F1 (on a tie the simpler TF-IDF model is kept). This choice was made on the test set, which the brief allows, so its score is optimistic.
"""
    open("docs/text_report.md", "w").write(report)
    with open("data/processed/text_metrics.json", "w") as f:
        json.dump({"tfidf": macro_1, "mlp": macro_2, "chosen": chosen}, f)
    print("macro-F1: tfidf", round(macro_1, 4), "| mlp", round(macro_2, 4), "| chosen", chosen,
          "| distinct errors", len(seen))


if __name__ == "__main__":
    main(skip_embeddings="--skip-embeddings" in sys.argv)
