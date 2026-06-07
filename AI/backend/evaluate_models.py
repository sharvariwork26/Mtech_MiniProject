from __future__ import annotations

import argparse
import json
import importlib.util
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from train_model import RANDOM_SEED, preprocess_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "abusive_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
EXCEL_PATH = OUTPUT_DIR / "model_evaluation.xlsx"
TFIDF_CM_PATH = OUTPUT_DIR / "tfidf_confusion_matrix.png"
BERT_CM_PATH = OUTPUT_DIR / "bert_confusion_matrix.png"
COMPARISON_PATH = OUTPUT_DIR / "model_metrics_comparison.png"
METRICS_JSON_PATH = OUTPUT_DIR / "model_metrics_summary.json"
TRANSFORMER_MODEL_NAME = "unitary/toxic-bert"


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    missing_columns = {"text", "label"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def split_dataset(df: pd.DataFrame):
    stratify = df["label"] if df["label"].nunique() > 1 else None
    return train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=stratify,
    )


def build_tfidf_model() -> Pipeline:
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


def evaluate_tfidf(x_train, x_test, y_train) -> tuple[list[int], list[float]]:
    model = build_tfidf_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    confidences = probabilities.max(axis=1)
    return predictions.tolist(), confidences.tolist()


def bert_prediction_from_labels(labels: list[dict[str, Any]]) -> tuple[int, float]:
    toxic_labels = {
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
        "label_1",
        "negative",
    }
    clean_labels = {"non-toxic", "not_toxic", "clean", "label_0", "positive"}

    toxic_score = 0.0
    clean_score = 0.0
    for item in labels:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))
        if label in toxic_labels:
            toxic_score = max(toxic_score, score)
        elif label in clean_labels:
            clean_score = max(clean_score, score)

    if toxic_score == 0.0 and clean_score == 0.0 and labels:
        top = max(labels, key=lambda item: float(item.get("score", 0.0)))
        label = str(top.get("label", "")).lower()
        score = float(top.get("score", 0.0))
        if label in clean_labels:
            return 0, score
        return 1, score

    if toxic_score > 0.5:
        return 1, toxic_score
    if clean_score > 0:
        return 0, clean_score
    return 0, 1.0 - toxic_score


def evaluate_bert(texts: list[str]) -> tuple[list[int], list[float]]:
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "PyTorch is not installed. Use Python 3.12/3.11 and run: pip install -r requirements.txt"
        )
    if importlib.util.find_spec("transformers") is None:
        raise RuntimeError("transformers is not installed. Run: pip install -r requirements.txt")

    from transformers import pipeline

    classifier = pipeline(
        task="text-classification",
        model=TRANSFORMER_MODEL_NAME,
        tokenizer=TRANSFORMER_MODEL_NAME,
        top_k=None,
        truncation=True,
    )

    predictions = []
    confidences = []
    for output in classifier(texts, batch_size=8):
        labels = output[0] if output and isinstance(output[0], list) else output
        prediction, confidence = bert_prediction_from_labels(labels)
        predictions.append(prediction)
        confidences.append(confidence)
    return predictions, confidences


def metric_row(model_name: str, y_true: list[int], y_pred: list[int]) -> dict[str, float | str]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_abusive": precision,
        "recall_abusive": recall,
        "f1_abusive": f1,
    }


def save_confusion_matrix(y_true, y_pred, title: str, output_path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["clean", "abusive"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_comparison_chart(metrics_df: pd.DataFrame) -> None:
    chart_df = metrics_df.set_index("model")[["accuracy", "precision_abusive", "recall_abusive", "f1_abusive"]]
    ax = chart_df.plot(kind="bar", figsize=(10, 5), ylim=(0, 1), width=0.72)
    ax.set_title("Model Comparison on Test Data")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="lower right")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(COMPARISON_PATH, dpi=180)
    plt.close()


def write_excel(predictions_df: pd.DataFrame, metrics_df: pd.DataFrame, reports: dict[str, pd.DataFrame]) -> None:
    try:
        with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
            predictions_df.to_excel(writer, sheet_name="predictions", index=False)
            metrics_df.to_excel(writer, sheet_name="metrics", index=False)
            for name, report_df in reports.items():
                report_df.to_excel(writer, sheet_name=name[:31])
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "openpyxl is required for Excel output. Run: pip install -r requirements.txt"
        ) from exc


def write_metrics_json(metrics_df: pd.DataFrame) -> None:
    METRICS_JSON_PATH.write_text(
        json.dumps(metrics_df.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TF-IDF and optional BERT models.")
    parser.add_argument(
        "--include-bert",
        action="store_true",
        help="Also evaluate unitary/toxic-bert. This may download a model and can be slow.",
    )
    parser.add_argument(
        "--bert-limit",
        type=int,
        default=500,
        help="Number of test rows to use for BERT evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    x_train, x_test, y_train, y_test = split_dataset(df)

    y_true = y_test.tolist()
    predictions_df = pd.DataFrame({"text": x_test.tolist(), "actual_label": y_true})
    metrics = []
    reports = {}

    tfidf_pred, tfidf_conf = evaluate_tfidf(x_train, x_test, y_train)
    predictions_df["tfidf_prediction"] = tfidf_pred
    predictions_df["tfidf_confidence"] = tfidf_conf
    metrics.append(metric_row("TF-IDF + Logistic Regression", y_true, tfidf_pred))
    reports["tfidf_report"] = pd.DataFrame(
        classification_report(y_true, tfidf_pred, output_dict=True, zero_division=0)
    ).T
    save_confusion_matrix(y_true, tfidf_pred, "TF-IDF Confusion Matrix", TFIDF_CM_PATH)

    if args.include_bert:
        bert_texts = x_test.tolist()[: args.bert_limit]
        bert_true = y_true[: args.bert_limit]
        bert_pred, bert_conf = evaluate_bert(bert_texts)
        predictions_df.loc[predictions_df.index[: len(bert_pred)], "bert_prediction"] = bert_pred
        predictions_df.loc[predictions_df.index[: len(bert_conf)], "bert_confidence"] = bert_conf
        metrics.append(metric_row("BERT / Transformer", bert_true, bert_pred))
        reports["bert_report"] = pd.DataFrame(
            classification_report(bert_true, bert_pred, output_dict=True, zero_division=0)
        ).T
        save_confusion_matrix(bert_true, bert_pred, "BERT Confusion Matrix", BERT_CM_PATH)

    metrics_df = pd.DataFrame(metrics)
    write_excel(predictions_df, metrics_df, reports)
    write_metrics_json(metrics_df)
    save_comparison_chart(metrics_df)

    print(f"Excel output: {EXCEL_PATH}")
    print(f"TF-IDF confusion matrix: {TFIDF_CM_PATH}")
    if args.include_bert:
        print(f"BERT confusion matrix: {BERT_CM_PATH}")
    print(f"Comparison chart: {COMPARISON_PATH}")
    print(f"Metrics summary: {METRICS_JSON_PATH}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}") from exc
