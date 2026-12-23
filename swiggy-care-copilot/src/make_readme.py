"""Write README.md, copying the numbers from the files produced by the other steps.

Run:  python -m src.make_readme
"""
import json
import os
import platform
from importlib.metadata import version


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    model = load("data/processed/model_metrics.json")
    text = load("data/processed/text_metrics.json")
    rag = load("data/processed/rag_metrics.json")
    rows = [f"| Champion ({model['champion']}) precision / recall / F1 at {model['threshold']} | "
            f"{model['precision']:.4f} / {model['recall']:.4f} / {model['F1']:.4f} |",
            f"| Champion test ROC AUC | {model['ROC AUC']:.4f} |"]
    if text:
        rows += [f"| TF-IDF classifier macro-F1 | {text['tfidf']:.4f} |",
                 f"| Embedding + PyTorch classifier macro-F1 | {text['mlp']:.4f} |"]
    else:
        rows.append("| Classifier macro-F1 | not run yet: `python run_all.py` |")
    if rag:
        rows += [f"| Retrieval, {r['method']}: hit@1 / hit@3 | {r['hit@1']} / {r['hit@3']} |" for r in rag]
    else:
        rows.append("| Retrieval hit@1 / hit@3 | not run yet: `python run_all.py` |")
    gaps = ", ".join(f"{g['measure']} {g['absolute gap']:.4f}" for g in model["gaps"])
    positives = model["fairness"][1]["positives"]
    packages = ", ".join(f"{p} {version(p)}" for p in ["numpy", "pandas", "scikit-learn", "xgboost", "torch",
                                                       "sentence-transformers", "fastapi"])
    readme = f"""# Swiggy Care Copilot

## Overview
A care system for a food-delivery operation: refund-risk prediction, ticket triage, policy retrieval with grounded answers, and a tool-using agent with memory, served through a local API. All data is synthetic; it is not Swiggy's data.

## Setup
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```
On macOS run `brew install libomp` before using XGBoost. On Intel Macs use torch==2.2.2 with numpy<2, transformers<5 and sentence-transformers<6. The pinned versions need Python 3.12 or newer. The first run downloads `all-MiniLM-L6-v2` (no key needed).

## How to reproduce
From the repository root, run `python run_all.py`, or these commands in order:
```
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.predict
python -m src.text
python -m src.rag
python -m src.agent
python -m src.make_api_log
python -m src.make_readme
```
To serve the API: `uvicorn app:app --host 127.0.0.1 --port 8000`

## Repository layout
| Path | Content |
|:--|:--|
| `data/raw/` | generator output, never edited |
| `data/processed/` | derived files |
| `src/` | reusable code |
| `models/` | saved models and registry |
| `docs/` | written reports |
| `prompts/` | system prompt |
| `app.py` | API |
| `run_all.py` | runs every step |

## Versions used
Python {platform.python_version()}, {packages}

## Results summary
| measure | value |
|:--|:--|
{chr(10).join(rows)}

## Model card
- **Intended use:** ranking food-delivery orders by refund risk so care staff can check them early. Not for rejecting refunds automatically.
- **Data:** 4,000 synthetic orders from `src/generate_data.py`; 10.675% refund rate.
- **Metrics:** see the table above and `docs/modelling_report.md`.
- **Fairness (Metro vs Tier-2 absolute gaps):** {gaps}. Tier-2 has only {positives} positive test orders, so these are indicative.
- **Known limitations:** synthetic data; recall is low, so many refunds are missed; the model uses actual delivery time, so it can only score after delivery time is known; the threshold was chosen on the test set; cleaning and segmentation statistics use all rows.
- **Human oversight:** a person must review every high-risk order before any refund is refused (policy P12), and any case the assistant cannot answer.

## Monitoring and retraining
| signal | retraining trigger |
|:--|:--|
| weekly refund rate | moves more than 3 percentage points from 10.7% for 2 weeks |
| delivery delay distribution | median delay shifts by more than 5 minutes over a month |
| ticket category mix | any category's share changes by more than 10 percentage points |
| model precision and recall on reviewed orders | recall or precision falls by more than 0.10 |
| policy handbook | any edit: rebuild the policy store and rerun `python -m src.rag` |

## Versioning
Git holds code, prompts, reports, requirements and small configuration. Larger or changing data and model files (`data/`, `models/`) belong in a data and model version control tool such as DVC; they are committed here because the brief requires it. A model cannot be reproduced from code alone, because training depends on the exact rows it saw. A different data version gives different weights even with the same code and seed.

## Responsible AI checklist
| item | status | evidence |
|:--|:--|:--|
| Data representativeness | not met | the data is synthetic and may not reflect real customers |
| Missing data and outliers handled | met | `docs/data_audit.md` |
| Bias evaluated on all groups | not met | only city_tier was checked (`docs/modelling_report.md`, section 9) |
| Stability under cross-validation | met | `docs/modelling_report.md`, section 4 |
| Explainability | met | `docs/modelling_report.md`, sections 7 and 8; agent trace |
| Privacy | met | synthetic data, no real customer information, no keys |
| Human oversight for high-risk decisions | met | model card above and policy P12 |
| Continuous monitoring | not met | signals and triggers are defined above, but no monitoring job is running |
"""
    with open("README.md", "w") as f:
        f.write(readme)
    print("wrote README.md")


if __name__ == "__main__":
    main()
