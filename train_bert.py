"""
NLP Disaster Tweet Classification - BERT-based Models
Achieves significantly better performance using transformer models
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
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

warnings.filterwarnings("ignore")

# Paths
DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"
MODEL_DIR = Path(__file__).parent / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Check for MPS (Apple Silicon) or CUDA
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("Using CUDA GPU")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using Apple Silicon MPS")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU")


class DisasterTweetDataset(Dataset):
    """Custom Dataset for disaster tweets."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx] if self.labels is not None else 0

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


class DisasterTweetDatasetForPrediction(Dataset):
    """Dataset for prediction (no labels)."""

    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
        }


def compute_metrics(eval_pred):
    """Compute metrics for evaluation."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions),
        "precision": precision_score(labels, predictions),
        "recall": recall_score(labels, predictions),
    }


def load_and_prepare_data():
    """Load and prepare data."""
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # Combine text with keyword for richer context
    train_df["full_text"] = train_df.apply(
        lambda row: f"{row['keyword']} : {row['text']}" if pd.notna(row["keyword"]) else row["text"],
        axis=1,
    )
    test_df["full_text"] = test_df.apply(
        lambda row: f"{row['keyword']} : {row['text']}" if pd.notna(row["keyword"]) else row["text"],
        axis=1,
    )

    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")

    return train_df, test_df


def train_transformer_model(model_name="distilbert-base-uncased", epochs=3, batch_size=16):
    """Train a transformer model."""
    print("\n" + "=" * 60)
    print(f"TRAINING {model_name.upper()}")
    print("=" * 60)

    # Load data
    train_df, test_df = load_and_prepare_data()

    # Split training data
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_df["full_text"].tolist(),
        train_df["target"].tolist(),
        test_size=0.15,
        random_state=42,
        stratify=train_df["target"].tolist(),
    )

    print(f"Training set: {len(train_texts)}")
    print(f"Validation set: {len(val_texts)}")

    # Load tokenizer and model
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "not_disaster", 1: "disaster"},
        label2id={"not_disaster": 0, "disaster": 1},
    )

    # Convert to numpy arrays for consistent indexing
    train_labels = np.array(train_labels)
    val_labels = np.array(val_labels)

    # Create datasets
    train_dataset = DisasterTweetDataset(train_texts, train_labels, tokenizer)
    val_dataset = DisasterTweetDataset(val_texts, val_labels, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR / model_name.replace("/", "_")),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_dir=str(MODEL_DIR / "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        fp16=torch.cuda.is_available(),  # Use FP16 on CUDA
        dataloader_num_workers=0,
        seed=42,
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # Train
    print("\nStarting training...")
    trainer.train()

    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    eval_results = trainer.evaluate()
    print(f"Validation Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"Validation F1: {eval_results['eval_f1']:.4f}")
    print(f"Validation Precision: {eval_results['eval_precision']:.4f}")
    print(f"Validation Recall: {eval_results['eval_recall']:.4f}")

    # Get predictions for validation set to compute ROC-AUC
    val_predictions = trainer.predict(val_dataset)
    val_probs = torch.softmax(torch.tensor(val_predictions.predictions), dim=1)[:, 1].numpy()
    val_preds = np.argmax(val_predictions.predictions, axis=1)

    roc_auc = roc_auc_score(val_labels, val_probs)
    print(f"Validation ROC-AUC: {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(val_labels, val_preds, target_names=["Not Disaster", "Disaster"]))

    # Generate test predictions
    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)

    test_dataset = DisasterTweetDatasetForPrediction(test_df["full_text"].tolist(), tokenizer)
    test_predictions = trainer.predict(test_dataset)
    test_preds = np.argmax(test_predictions.predictions, axis=1)

    # Create submission
    submission = pd.DataFrame({"id": test_df["id"], "target": test_preds})
    submission_path = OUTPUT_DIR / f"submission_{model_name.replace('/', '_')}.csv"
    submission.to_csv(submission_path, index=False)

    print(f"Submission saved to {submission_path}")
    print(f"Prediction distribution:\n{pd.Series(test_preds).value_counts()}")

    # Save model
    model_save_path = MODEL_DIR / f"best_{model_name.replace('/', '_')}"
    trainer.save_model(str(model_save_path))
    tokenizer.save_pretrained(str(model_save_path))
    print(f"\nModel saved to {model_save_path}")

    return {
        "model_name": model_name,
        "accuracy": eval_results["eval_accuracy"],
        "f1": eval_results["eval_f1"],
        "precision": eval_results["eval_precision"],
        "recall": eval_results["eval_recall"],
        "roc_auc": roc_auc,
    }


def train_multiple_models():
    """Train multiple transformer models and compare."""
    models_to_train = [
        ("distilbert-base-uncased", 4, 16),
        ("bert-base-uncased", 3, 16),
        ("roberta-base", 3, 16),
    ]

    results = []

    for model_name, epochs, batch_size in models_to_train:
        try:
            result = train_transformer_model(model_name, epochs, batch_size)
            results.append(result)
        except Exception as e:
            print(f"Error training {model_name}: {e}")
            continue

    # Summary
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    # Save results
    results_df.to_csv(OUTPUT_DIR / "transformer_results.csv", index=False)

    return results_df


def main():
    """Main function - train DistilBERT for quick results."""
    print("=" * 60)
    print("NLP DISASTER TWEET CLASSIFICATION")
    print("BERT-based Deep Learning Approach")
    print("=" * 60)

    # Train single model for quick results
    result = train_transformer_model(
        model_name="distilbert-base-uncased",
        epochs=4,
        batch_size=16,
    )

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Model: {result['model_name']}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"F1-Score: {result['f1']:.4f}")
    print(f"ROC-AUC: {result['roc_auc']:.4f}")

    return result


if __name__ == "__main__":
    main()
