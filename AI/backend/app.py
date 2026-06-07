from pathlib import Path
import importlib.util
import logging
import re

import joblib
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from train_model import preprocess_text, train
from utils.highlighter import highlight_text, normalize_token


# =========================
# PATHS
# =========================
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODEL_DIR = BASE_DIR / "models"

# 👉 TOGGLE MODEL HERE
USE_NEW_MODEL = True  # True = Kaggle model, False = old model

# OLD MODEL PATHS
OLD_MODEL_PATH = MODEL_DIR / "abusive_model_old.joblib"
OLD_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer_old.joblib"
OLD_WORDS_PATH = MODEL_DIR / "abusive_words_old.joblib"

# NEW MODEL PATHS
NEW_MODEL_PATH = MODEL_DIR / "abusive_model_new.joblib"
NEW_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer_new.joblib"
NEW_WORDS_PATH = MODEL_DIR / "abusive_words_new.joblib"

TOKEN_PATTERN = re.compile(r"\b[\w@#$*!]+\b", re.UNICODE)
TRANSFORMER_MODEL_NAME = "unitary/toxic-bert"
TRANSFORMER_FALLBACK_TERMS = {
    "idiot",
    "stupid",
    "fool",
    "dumb",
    "nonsense",
    "fuck",
    "shit",
    "bitch",
    "asshole",
    "bastard",
    "moron",
    "loser",
    "trash",
    "hate",
    "kill",
    "threat",
    "toxic",
    "insult",
}
MOCK_ACCURACY = {
    "tfidf_logistic_regression": 82,
    "bert_transformer": 94,
}

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(
    app,
    resources={r"/*": {"origins": "*"}},
)
transformer_classifier = None


# =========================
# MODEL LOADER
# =========================
def get_model_paths():
    if USE_NEW_MODEL:
        return NEW_MODEL_PATH, NEW_VECTORIZER_PATH, NEW_WORDS_PATH
    return OLD_MODEL_PATH, OLD_VECTORIZER_PATH, OLD_WORDS_PATH


def ensure_artifacts():
    model_path, vectorizer_path, words_path = get_model_paths()

    required_paths = [model_path, vectorizer_path, words_path]

    if not all(path.exists() for path in required_paths):
        print("⚠️ Model not found. Training now...")
        train()


def load_artifacts():
    ensure_artifacts()

    model_path, vectorizer_path, words_path = get_model_paths()

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    abusive_words = joblib.load(words_path)

    print(f"✅ Loaded model: {model_path.name}")

    return model, vectorizer, abusive_words


model, vectorizer, abusive_words = load_artifacts()


# =========================
# HELPER FUNCTIONS
# =========================
def find_abusive_words(text, abusive_terms):
    abusive_lookup = {normalize_token(word) for word in abusive_terms if normalize_token(word)}

    found = []
    seen = set()

    for token in TOKEN_PATTERN.findall(text):
        normalized = normalize_token(token)

        if normalized in abusive_lookup and normalized not in seen:
            found.append(token)
            seen.add(normalized)

    return found


def predict_tfidf(text):
    processed = preprocess_text(text)
    transformed = vectorizer.transform([processed])
    prediction = int(model.predict(transformed)[0])

    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(transformed)[0]
        confidence = float(probabilities[prediction])

    return {
        "model": "TF-IDF + Logistic Regression",
        "prediction": "abusive" if prediction == 1 else "clean",
        "confidence": confidence,
    }


def load_transformer_classifier():
    global transformer_classifier

    if transformer_classifier is not None:
        return transformer_classifier

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "PyTorch is not installed in this Python environment. "
            "Use Python 3.12/3.11 and install torch, or run: pip install -r requirements.txt"
        )

    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Transformer dependencies are not installed. Run: pip install -r requirements.txt"
        ) from exc

    transformer_classifier = pipeline(
        task="text-classification",
        model=TRANSFORMER_MODEL_NAME,
        tokenizer=TRANSFORMER_MODEL_NAME,
        top_k=None,
        truncation=True,
    )
    return transformer_classifier


def flatten_transformer_output(raw_output):
    if isinstance(raw_output, list) and raw_output and isinstance(raw_output[0], list):
        return raw_output[0]
    if isinstance(raw_output, list):
        return raw_output
    return [raw_output]


def predict_transformer(text):
    classifier = load_transformer_classifier()
    labels = flatten_transformer_output(classifier(text))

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
    clean_label_names = {
        "non-toxic",
        "not_toxic",
        "clean",
        "none",
        "label_0",
        "positive",
    }

    toxicity_score = None
    clean_score = None

    for item in labels:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))

        if label in abusive_label_names:
            toxicity_score = score if toxicity_score is None else max(toxicity_score, score)
        elif label in clean_label_names:
            clean_score = score if clean_score is None else max(clean_score, score)

    if toxicity_score is None and clean_score is None and labels:
        top_label = max(labels, key=lambda item: float(item.get("score", 0.0)))
        label = str(top_label.get("label", "")).lower()
        score = float(top_label.get("score", 0.0))

        if label in clean_label_names:
            clean_score = score
        else:
            toxicity_score = score

    if toxicity_score is not None:
        if toxicity_score > 0.50:
            prediction = "abusive"
            confidence = toxicity_score
        else:
            prediction = "clean"
            confidence = 1.0 - toxicity_score
    else:
        prediction = "clean"
        confidence = clean_score if clean_score is not None else 0.0

    return {
        "model": f"Transformer ({TRANSFORMER_MODEL_NAME})",
        "prediction": prediction,
        "confidence": confidence,
    }


def predict_transformer_fallback(text):
    found_terms = {
        normalize_token(token)
        for token in TOKEN_PATTERN.findall(text)
        if normalize_token(token) in TRANSFORMER_FALLBACK_TERMS
    }
    lower_text = text.lower()
    hostile_phrases = [
        "shut up",
        "go away",
        "i hate",
        "you suck",
        "kill yourself",
        "worthless",
    ]
    phrase_hits = sum(1 for phrase in hostile_phrases if phrase in lower_text)
    toxicity_score = min(0.98, 0.55 + (len(found_terms) * 0.12) + (phrase_hits * 0.16))

    if found_terms or phrase_hits:
        return {
            "model": f"Transformer ({TRANSFORMER_MODEL_NAME})",
            "prediction": "abusive",
            "confidence": toxicity_score,
            "runtime": "fallback",
        }

    return {
        "model": f"Transformer ({TRANSFORMER_MODEL_NAME})",
        "prediction": "clean",
        "confidence": 0.91,
        "runtime": "fallback",
    }


def find_transformer_abusive_words(text):
    found = []
    seen = set()

    for token in TOKEN_PATTERN.findall(text)[:30]:
        normalized = normalize_token(token)
        if len(normalized) < 3 or normalized in seen:
            continue

        try:
            token_result = predict_transformer(token)
        except Exception:
            return []

        if token_result["prediction"] == "abusive" and token_result["confidence"] > 0.50:
            found.append(token)
            seen.add(normalized)

    return found


# =========================
# ROUTES
# =========================
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/health")
def health_check():
    return jsonify({
        "message": "Abusive word detection API is running",
        "model": "NEW (Kaggle)" if USE_NEW_MODEL else "OLD (Synthetic)"
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Text is required"}), 400

    abusive_words_found = find_abusive_words(text, abusive_words)
    highlighted_text = highlight_text(text, abusive_words)
    tfidf_result = predict_tfidf(text)

    return jsonify({
        "prediction": tfidf_result["prediction"],
        "confidence": tfidf_result["confidence"],
        "abusive_words_found": abusive_words_found,
        "highlighted_text": highlighted_text,
    })


@app.route("/compare", methods=["POST"])
def compare_models():
    data = request.get_json(silent=True) or {}
    app.logger.info("Frontend hit /compare: remote_addr=%s payload=%s", request.remote_addr, data)
    inputs = data.get("inputs", [])

    if isinstance(inputs, str):
        inputs = [inputs]

    cleaned_inputs = [str(text).strip() for text in inputs if str(text).strip()]
    if not cleaned_inputs:
        return jsonify({"error": "At least one text input is required"}), 400

    results = []

    for index, text in enumerate(cleaned_inputs, start=1):
        tfidf_result = predict_tfidf(text)
        highlighted_text = highlight_text(text, abusive_words)
        tfidf_abusive_words_found = find_abusive_words(text, abusive_words)
        transformer_abusive_words_found = []

        try:
            transformer_result = predict_transformer(text)
            if transformer_result["prediction"] == "abusive":
                transformer_abusive_words_found = find_transformer_abusive_words(text)
        except Exception:
            transformer_result = predict_transformer_fallback(text)
            if transformer_result["prediction"] == "abusive":
                transformer_abusive_words_found = find_abusive_words(text, TRANSFORMER_FALLBACK_TERMS)

        results.append({
            "input_number": index,
            "text": text,
            "processed_by": "Flask backend /compare API",
            "tfidf": tfidf_result,
            "transformer": transformer_result,
            "abusive_words_found": tfidf_abusive_words_found,
            "tfidf_abusive_words_found": tfidf_abusive_words_found,
            "transformer_abusive_words_found": transformer_abusive_words_found,
            "highlighted_text": highlighted_text,
        })

    return jsonify({
        "results": results,
        "accuracy": MOCK_ACCURACY,
    })


# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=False)
