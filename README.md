# NLP Disaster Tweets

Kaggle [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) — binary classification of whether a tweet describes a real disaster. I trained both a classical baseline and two transformer fine-tunes.

Part of my Advanced Machine Learning class portfolio (Ransom Everglades, 2025–26).

## Approach

**Three-track comparison**:

1. **Classical baseline** (`main.py`)
   - TF-IDF n-gram features + Logistic Regression / Linear SVM
   - Establishes a sanity-check accuracy floor before going to transformers.

2. **DistilBERT fine-tune** (`train_bert.py`)
   - `distilbert-base-uncased` fine-tuned via HuggingFace `Trainer`
   - 4 epochs, learning rate 2e-5, AdamW, cosine schedule with warmup.
   - Best checkpoint selected by validation F1.

3. **RoBERTa fine-tune** (`train_roberta.py`)
   - `roberta-base` fine-tuned with the same training recipe.
   - Compared head-to-head with DistilBERT on dev F1 / accuracy.

## Files

- `main.py` — classical TF-IDF + linear model baseline
- `train_bert.py` — DistilBERT fine-tuning
- `train_roberta.py` — RoBERTa fine-tuning
- `presentation.tex` / `presentation.pdf` — Beamer slide deck for class
- `data/README.md` — instructions to fetch the dataset

## How to reproduce

1. Download the competition data into `data/` (see `data/README.md`).
2. `uv sync`
3. Pick a track:
   - `uv run python main.py` (classical)
   - `uv run python train_bert.py` (DistilBERT)
   - `uv run python train_roberta.py` (RoBERTa)

Trained model checkpoints are **not committed** (multi-GB safetensors). Re-run training to reproduce.
