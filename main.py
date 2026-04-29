"""
NLP Disaster Tweet Classification
Kaggle Competition: Natural Language Processing with Disaster Tweets
"""

import re
import string
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# Download required NLTK data
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# Paths
DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load training and test datasets."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    return train_df, test_df


def exploratory_data_analysis(train_df):
    """Perform EDA and generate visualizations."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Basic info
    print(f"\nDataset Shape: {train_df.shape}")
    print(f"\nColumn Types:\n{train_df.dtypes}")
    print(f"\nMissing Values:\n{train_df.isnull().sum()}")
    print(f"\nTarget Distribution:\n{train_df['target'].value_counts()}")

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Target distribution
    ax1 = axes[0, 0]
    colors = ["#2ecc71", "#e74c3c"]
    train_df["target"].value_counts().plot(kind="bar", ax=ax1, color=colors)
    ax1.set_title("Target Distribution", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Target (0=Not Disaster, 1=Disaster)")
    ax1.set_ylabel("Count")
    ax1.set_xticklabels(["Not Disaster", "Disaster"], rotation=0)
    for i, v in enumerate(train_df["target"].value_counts().values):
        ax1.text(i, v + 50, str(v), ha="center", fontweight="bold")

    # 2. Text length distribution
    ax2 = axes[0, 1]
    train_df["text_length"] = train_df["text"].apply(len)
    train_df[train_df["target"] == 0]["text_length"].hist(
        ax=ax2, bins=30, alpha=0.7, label="Not Disaster", color="#2ecc71"
    )
    train_df[train_df["target"] == 1]["text_length"].hist(
        ax=ax2, bins=30, alpha=0.7, label="Disaster", color="#e74c3c"
    )
    ax2.set_title("Text Length Distribution by Target", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Text Length (characters)")
    ax2.set_ylabel("Frequency")
    ax2.legend()

    # 3. Word count distribution
    ax3 = axes[1, 0]
    train_df["word_count"] = train_df["text"].apply(lambda x: len(str(x).split()))
    train_df[train_df["target"] == 0]["word_count"].hist(
        ax=ax3, bins=20, alpha=0.7, label="Not Disaster", color="#2ecc71"
    )
    train_df[train_df["target"] == 1]["word_count"].hist(
        ax=ax3, bins=20, alpha=0.7, label="Disaster", color="#e74c3c"
    )
    ax3.set_title("Word Count Distribution by Target", fontsize=14, fontweight="bold")
    ax3.set_xlabel("Word Count")
    ax3.set_ylabel("Frequency")
    ax3.legend()

    # 4. Top keywords
    ax4 = axes[1, 1]
    keyword_counts = train_df["keyword"].value_counts().head(15)
    keyword_counts.plot(kind="barh", ax=ax4, color="#3498db")
    ax4.set_title("Top 15 Keywords", fontsize=14, fontweight="bold")
    ax4.set_xlabel("Count")
    ax4.invert_yaxis()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Additional statistics
    print("\n--- Text Statistics ---")
    print(f"Average text length: {train_df['text_length'].mean():.1f} characters")
    print(f"Average word count: {train_df['word_count'].mean():.1f} words")
    print(f"Unique keywords: {train_df['keyword'].nunique()}")
    print(f"Unique locations: {train_df['location'].nunique()}")

    return train_df


def clean_text(text):
    """Clean and preprocess text data."""
    if pd.isna(text):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove mentions and hashtags (keep the word)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_text(text, lemmatizer, stop_words):
    """Tokenize, remove stopwords, and lemmatize text."""
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words and len(token) > 2]
    return " ".join(tokens)


def prepare_features(train_df, test_df):
    """Prepare features for modeling."""
    print("\n" + "=" * 60)
    print("TEXT PREPROCESSING")
    print("=" * 60)

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))

    # Clean text
    print("Cleaning text...")
    train_df["cleaned_text"] = train_df["text"].apply(clean_text)
    test_df["cleaned_text"] = test_df["text"].apply(clean_text)

    # Preprocess text
    print("Preprocessing (tokenization, stopword removal, lemmatization)...")
    train_df["processed_text"] = train_df["cleaned_text"].apply(lambda x: preprocess_text(x, lemmatizer, stop_words))
    test_df["processed_text"] = test_df["cleaned_text"].apply(lambda x: preprocess_text(x, lemmatizer, stop_words))

    # Fill missing keywords
    train_df["keyword"] = train_df["keyword"].fillna("no_keyword")
    test_df["keyword"] = test_df["keyword"].fillna("no_keyword")

    print(f"Sample processed text: {train_df['processed_text'].iloc[0][:100]}...")

    return train_df, test_df


def train_and_evaluate_models(X_train, X_val, y_train, y_val, feature_name="TF-IDF"):
    """Train multiple models and compare performance."""
    print(f"\n--- Training Models with {feature_name} Features ---")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM": SVC(kernel="linear", probability=True, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None

        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred)
        recall = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_prob) if y_prob is not None else None

        results.append(
            {
                "Model": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1-Score": f1,
                "ROC-AUC": roc_auc,
            }
        )

        roc_auc_str = f"{roc_auc:.4f}" if roc_auc is not None else "N/A"
        print(f"  Accuracy: {accuracy:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc_str}")

    return pd.DataFrame(results), models


def plot_model_comparison(results_df):
    """Plot model comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Metrics comparison
    ax1 = axes[0]
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(results_df))
    width = 0.2

    for i, metric in enumerate(metrics):
        ax1.bar(x + i * width, results_df[metric], width, label=metric)

    ax1.set_xlabel("Model")
    ax1.set_ylabel("Score")
    ax1.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(results_df["Model"], rotation=45, ha="right")
    ax1.legend()
    ax1.set_ylim(0, 1)

    # ROC-AUC comparison
    ax2 = axes[1]
    colors = plt.cm.viridis(np.linspace(0, 1, len(results_df)))
    bars = ax2.bar(results_df["Model"], results_df["ROC-AUC"], color=colors)
    ax2.set_xlabel("Model")
    ax2.set_ylabel("ROC-AUC Score")
    ax2.set_title("ROC-AUC Score by Model", fontsize=14, fontweight="bold")
    ax2.set_xticklabels(results_df["Model"], rotation=45, ha="right")
    ax2.set_ylim(0, 1)

    for bar, val in zip(bars, results_df["ROC-AUC"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Not Disaster", "Disaster"], yticklabels=["Not Disaster", "Disaster"])
    plt.title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curves(models, X_val, y_val):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))

    colors = plt.cm.viridis(np.linspace(0, 1, len(models)))

    for (name, model), color in zip(models.items(), colors):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_val)[:, 1]
            fpr, tpr, _ = roc_curve(y_val, y_prob)
            auc = roc_auc_score(y_val, y_prob)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves Comparison", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def hyperparameter_tuning(X_train, y_train, X_val, y_val):
    """Perform hyperparameter tuning for the best model."""
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING (Logistic Regression)")
    print("=" * 60)

    param_grid = {"C": [0.01, 0.1, 1, 10, 100], "penalty": ["l2"], "solver": ["lbfgs", "liblinear"]}

    grid_search = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42), param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best CV F1 Score: {grid_search.best_score_:.4f}")

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_val)
    y_prob = best_model.predict_proba(X_val)[:, 1]

    print(f"\nValidation Results with Best Model:")
    print(f"  Accuracy: {accuracy_score(y_val, y_pred):.4f}")
    print(f"  F1-Score: {f1_score(y_val, y_pred):.4f}")
    print(f"  ROC-AUC: {roc_auc_score(y_val, y_prob):.4f}")

    return best_model


def generate_submission(model, vectorizer, test_df):
    """Generate submission file."""
    print("\n" + "=" * 60)
    print("GENERATING SUBMISSION")
    print("=" * 60)

    X_test = vectorizer.transform(test_df["processed_text"])
    predictions = model.predict(X_test)

    submission = pd.DataFrame({"id": test_df["id"], "target": predictions})
    submission.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    print(f"Submission saved to {OUTPUT_DIR / 'submission.csv'}")
    print(f"Prediction distribution:\n{pd.Series(predictions).value_counts()}")

    return submission


def cross_validation_analysis(vectorizer, X, y):
    """Perform cross-validation analysis."""
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION ANALYSIS")
    print("=" * 60)

    model = LogisticRegression(max_iter=1000, random_state=42)

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="f1")
    print(f"\n5-Fold Cross-Validation F1 Scores: {cv_scores}")
    print(f"Mean F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    return cv_scores


def main():
    """Main execution function."""
    print("=" * 60)
    print("NLP DISASTER TWEET CLASSIFICATION")
    print("Kaggle Competition Solution")
    print("=" * 60)

    # Load data
    train_df, test_df = load_data()
    print(f"\nTraining set: {train_df.shape[0]} samples")
    print(f"Test set: {test_df.shape[0]} samples")

    # EDA
    train_df = exploratory_data_analysis(train_df)

    # Preprocess
    train_df, test_df = prepare_features(train_df, test_df)

    # Prepare features
    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION")
    print("=" * 60)

    # TF-IDF Vectorization
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95)

    X = tfidf_vectorizer.fit_transform(train_df["processed_text"])
    y = train_df["target"]

    print(f"TF-IDF Feature Matrix Shape: {X.shape}")

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")

    # Train and evaluate models
    results_df, models = train_and_evaluate_models(X_train, X_val, y_train, y_val)

    # Display results
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # Plot comparisons
    plot_model_comparison(results_df)
    plot_roc_curves(models, X_val, y_val)

    # Plot confusion matrix for best model (Logistic Regression typically performs well)
    best_model_name = results_df.loc[results_df["F1-Score"].idxmax(), "Model"]
    best_model = models[best_model_name]
    y_pred_best = best_model.predict(X_val)
    plot_confusion_matrix(y_val, y_pred_best, best_model_name)

    # Print classification report
    print(f"\n--- Classification Report ({best_model_name}) ---")
    print(classification_report(y_val, y_pred_best, target_names=["Not Disaster", "Disaster"]))

    # Cross-validation
    cross_validation_analysis(tfidf_vectorizer, X, y)

    # Hyperparameter tuning
    tuned_model = hyperparameter_tuning(X_train, y_train, X_val, y_val)

    # Final confusion matrix for tuned model
    y_pred_tuned = tuned_model.predict(X_val)
    plot_confusion_matrix(y_val, y_pred_tuned, "Tuned_Logistic_Regression")

    # Generate submission
    generate_submission(tuned_model, tfidf_vectorizer, test_df)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)

    return results_df, tuned_model


if __name__ == "__main__":
    results, model = main()
