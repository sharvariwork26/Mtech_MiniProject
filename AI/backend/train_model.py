from pathlib import Path
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "abusive_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "abusive_model_new.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer_new.joblib"
ABUSIVE_WORDS_PATH = MODEL_DIR / "abusive_words_new.joblib"

RANDOM_SEED = 42

LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)


def normalize_repeated_characters(text: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = text.translate(LEET_MAP)
    text = normalize_repeated_characters(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {DATA_PATH}. "
            "Run prepare_kaggle_data.py after placing the Jigsaw train.csv in backend/."
        )

    df = pd.read_csv(DATA_PATH)
    missing_columns = {"text", "label"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both clean and abusive examples.")

    return df


def extract_top_abusive_words(model, vectorizer, top_n: int = 120) -> list[str]:
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    ranked_indices = coefficients.argsort()[::-1]

    blocked_terms = set(ENGLISH_STOP_WORDS).union(
        {
            "article",
            "comment",
            "edit",
            "page",
            "talk",
            "thanks",
            "user",
            "wiki",
            "wikipedia",
        }
    )

    abusive_terms = []
    seen = set()

    for index in ranked_indices:
        if coefficients[index] <= 0:
            continue

        word = preprocess_text(feature_names[index])
        if not word or word in seen or word in blocked_terms or len(word) < 3:
            continue

        abusive_terms.append(word)
        seen.add(word)

        if len(abusive_terms) >= top_n:
            break

    return abusive_terms


def train():
    df = load_dataset()

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )

    processed_train = x_train.map(preprocess_text)
    processed_test = x_test.map(preprocess_text)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_train_vectors = vectorizer.fit_transform(processed_train)
    x_test_vectors = vectorizer.transform(processed_test)

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced")
    model.fit(x_train_vectors, y_train)

    y_pred = model.predict(x_test_vectors)

    print("\nClassification Report\n")
    print(classification_report(y_test, y_pred, target_names=["clean", "abusive"], zero_division=0))

    abusive_words = extract_top_abusive_words(model, vectorizer)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(abusive_words, ABUSIVE_WORDS_PATH)

    print("\nTraining complete")
    print(f"Dataset: {DATA_PATH}")
    print(f"Rows: {len(df)}")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Vectorizer saved: {VECTORIZER_PATH}")
    print(f"Abusive words saved: {ABUSIVE_WORDS_PATH}")

    return model, vectorizer, abusive_words


if __name__ == "__main__":
    train()
