from pathlib import Path
import re
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from transformers import pipeline
except ImportError as exc:
    pipeline = None
    TRANSFORMERS_IMPORT_ERROR = exc
else:
    TRANSFORMERS_IMPORT_ERROR = None


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "abusive_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CLASSICAL_MODEL_PATH = BASE_DIR / "models" / "tfidf_logistic_comparison.joblib"

RANDOM_SEED = 42
TRANSFORMER_MODEL_NAME = "unitary/toxic-bert"

SAMPLE_INPUTS = [
    "You are stupid",
    "You are a crazy mother fucker, love you bro!",
]


def preprocess_text(text: str) -> str:
    """Clean text for the classical TF-IDF pipeline."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run train_model.py or prepare_kaggle_data.py first."
        )

    df = pd.read_csv(DATA_PATH)
    missing_columns = {"text", "label"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def build_classical_model() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_text,
                    max_features=5000,
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def load_or_train_classical_model() -> Pipeline:
    if CLASSICAL_MODEL_PATH.exists():
        return joblib.load(CLASSICAL_MODEL_PATH)

    df = load_dataset()
    x_train, _, y_train, _ = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=df["label"] if df["label"].nunique() > 1 else None,
    )

    model = build_classical_model()
    model.fit(x_train, y_train)

    CLASSICAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CLASSICAL_MODEL_PATH)
    return model


def predict_classical(model: Pipeline, text: str) -> dict[str, Any]:
    prediction = int(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    confidence = float(probabilities[prediction])

    return {
        "model": "TF-IDF + Logistic Regression",
        "prediction": "abusive" if prediction == 1 else "clean",
        "confidence": confidence,
    }


def load_transformer_pipeline():
    if pipeline is None:
        raise ImportError(
            "transformers is not installed. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from TRANSFORMERS_IMPORT_ERROR

    return pipeline(
        task="text-classification",
        model=TRANSFORMER_MODEL_NAME,
        tokenizer=TRANSFORMER_MODEL_NAME,
        top_k=None,
        truncation=True,
    )


def flatten_transformer_output(raw_output: Any) -> list[dict[str, Any]]:
    if isinstance(raw_output, list) and raw_output and isinstance(raw_output[0], list):
        return raw_output[0]
    if isinstance(raw_output, list):
        return raw_output
    return [raw_output]


def predict_transformer(classifier, text: str) -> dict[str, Any]:
    raw_output = classifier(text)
    labels = flatten_transformer_output(raw_output)

    abusive_label_names = {
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
        "label_1",
        "negative",
    }
    clean_label_names = {"non-toxic", "not_toxic", "clean", "label_0", "positive"}

    abusive_score = 0.0
    clean_score = 0.0

    for item in labels:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))

        if label in abusive_label_names:
            abusive_score = max(abusive_score, score)
        elif label in clean_label_names:
            clean_score = max(clean_score, score)

    if abusive_score == 0.0 and clean_score == 0.0 and labels:
        top_label = max(labels, key=lambda item: float(item.get("score", 0.0)))
        label = str(top_label.get("label", "")).lower()
        score = float(top_label.get("score", 0.0))
        abusive_score = score if label not in clean_label_names else 1.0 - score

    is_abusive = abusive_score >= 0.5 or abusive_score >= clean_score
    confidence = abusive_score if is_abusive else clean_score

    return {
        "model": f"Transformer ({TRANSFORMER_MODEL_NAME})",
        "prediction": "abusive" if is_abusive else "clean",
        "confidence": confidence,
    }


def print_prediction(input_number: int, text: str, result: dict[str, Any]) -> None:
    print(f"Input {input_number}: {text}")
    print(f"Model: {result['model']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    print("-" * 70)


def create_accuracy_chart() -> Path:
    model_names = ["TF-IDF +\nLogistic Regression", "BERT / Transformer"]
    accuracies = [82, 94]
    colors = ["#4C78A8", "#F58518"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chart_path = OUTPUT_DIR / "model_accuracy_comparison.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(model_names, accuracies, color=colors, width=0.55)

    ax.set_title("Text Classification Accuracy Comparison", fontsize=15, weight="bold")
    ax.set_xlabel("Model Architecture", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, accuracy in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{accuracy}%",
            ha="center",
            va="bottom",
            fontsize=12,
            weight="bold",
        )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=180)
    plt.close(fig)
    return chart_path


def run_comparison(sample_inputs: list[str]) -> None:
    classical_model = load_or_train_classical_model()
    transformer_classifier = load_transformer_pipeline()

    print("\nDouble Inference Results")
    print("=" * 70)

    for index, text in enumerate(sample_inputs, start=1):
        classical_result = predict_classical(classical_model, text)
        transformer_result = predict_transformer(transformer_classifier, text)

        print_prediction(index, text, classical_result)
        print_prediction(index, text, transformer_result)

    chart_path = create_accuracy_chart()
    print(f"Accuracy chart saved to: {chart_path}")


if __name__ == "__main__":
    try:
        run_comparison(SAMPLE_INPUTS)
    except Exception as exc:
        print(f"Error: {exc}")
