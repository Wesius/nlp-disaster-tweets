"""
Train RoBERTa model for even better performance
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"
MODEL_DIR = Path(__file__).parent / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("Using CUDA GPU")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using Apple Silicon MPS")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU")


class DisasterDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions),
        "precision": precision_score(labels, predictions),
        "recall": recall_score(labels, predictions),
    }


def main():
    print("=" * 60)
    print("TRAINING ROBERTA-BASE")
    print("=" * 60)

    # Load data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # Combine text with keyword
    train_df["full_text"] = train_df.apply(
        lambda row: f"{row['keyword']} : {row['text']}" if pd.notna(row["keyword"]) else row["text"],
        axis=1,
    )
    test_df["full_text"] = test_df.apply(
        lambda row: f"{row['keyword']} : {row['text']}" if pd.notna(row["keyword"]) else row["text"],
        axis=1,
    )

    # Split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_df["full_text"].tolist(),
        train_df["target"].tolist(),
        test_size=0.15,
        random_state=42,
        stratify=train_df["target"].tolist(),
    )
    train_labels = np.array(train_labels)
    val_labels = np.array(val_labels)

    print(f"Training: {len(train_texts)}, Validation: {len(val_texts)}")

    # Load model
    model_name = "roberta-base"
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # Datasets
    train_dataset = DisasterDataset(train_texts, train_labels, tokenizer)
    val_dataset = DisasterDataset(val_texts, val_labels, tokenizer)

    # Training args
    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR / "roberta"),
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\nTraining...")
    trainer.train()

    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    eval_results = trainer.evaluate()
    print(f"Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"F1: {eval_results['eval_f1']:.4f}")

    val_predictions = trainer.predict(val_dataset)
    val_probs = torch.softmax(torch.tensor(val_predictions.predictions), dim=1)[:, 1].numpy()
    val_preds = np.argmax(val_predictions.predictions, axis=1)
    roc_auc = roc_auc_score(val_labels, val_probs)
    print(f"ROC-AUC: {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(val_labels, val_preds, target_names=["Not Disaster", "Disaster"]))

    # Test predictions
    test_dataset = DisasterDataset(test_df["full_text"].tolist(), None, tokenizer)
    test_predictions = trainer.predict(test_dataset)
    test_preds = np.argmax(test_predictions.predictions, axis=1)

    submission = pd.DataFrame({"id": test_df["id"], "target": test_preds})
    submission.to_csv(OUTPUT_DIR / "submission_roberta.csv", index=False)
    print(f"\nSubmission saved!")
    print(f"Distribution: {pd.Series(test_preds).value_counts().to_dict()}")

    # Save
    trainer.save_model(str(MODEL_DIR / "best_roberta"))
    tokenizer.save_pretrained(str(MODEL_DIR / "best_roberta"))

    return {
        "accuracy": eval_results["eval_accuracy"],
        "f1": eval_results["eval_f1"],
        "roc_auc": roc_auc,
    }


if __name__ == "__main__":
    main()
