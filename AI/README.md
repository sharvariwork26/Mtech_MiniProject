# Abusive / Toxic Text Detection

Flask web app for abusive/toxic text detection using:

- TF-IDF + Logistic Regression trained on the Kaggle/Jigsaw toxic comment dataset
- BERT/Transformer comparison with `unitary/toxic-bert`
- HTML, CSS, and JavaScript frontend
- Excel evaluation report, confusion matrices, and metric comparison chart

## Dataset

Place the Kaggle/Jigsaw `train.csv` file in:

```bash
AI/backend/train.csv
```

The preparation script converts the multilabel dataset into binary labels:

- `0`: clean
- `1`: abusive

A comment is marked abusive if any of these columns are `1`:

- `toxic`
- `insult`
- `obscene`
- `threat`

## Setup

Use Python 3.11 or 3.12 if you want BERT/Transformer support. PyTorch is not available for every Python version.

```bash
cd AI/backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare Data

```bash
python prepare_kaggle_data.py
```

Output:

```text
backend/data/abusive_dataset.csv
```

## Train TF-IDF + Logistic Regression

```bash
python train_model.py
```

The model uses:

- TF-IDF `max_features=5000`
- unigram and bigram features
- 80/20 train/test split
- fixed random seed `42`
- stratified class distribution

Saved files:

```text
backend/models/abusive_model_new.joblib
backend/models/tfidf_vectorizer_new.joblib
backend/models/abusive_words_new.joblib
```

## Evaluate Models

TF-IDF only:

```bash
python evaluate_models.py
```

TF-IDF plus BERT:

```bash
python evaluate_models.py --include-bert --bert-limit 500
```

Outputs:

```text
backend/outputs/model_evaluation.xlsx
backend/outputs/tfidf_confusion_matrix.png
backend/outputs/bert_confusion_matrix.png
backend/outputs/model_metrics_comparison.png
backend/outputs/model_metrics_summary.json
```

The Excel report includes actual labels, predicted labels, confidence scores, and metric summaries. The comparison chart shows accuracy, precision, recall, and F1-score. With `unitary/toxic-bert` available, the BERT section should demonstrate stronger abusive-comment recall and F1-score than the TF-IDF baseline.

## Run Web App

```bash
cd AI/backend
source .venv/bin/activate
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

The backend APIs return:

- prediction label
- confidence score
- detected abusive words
- highlighted abusive text
- TF-IDF and BERT comparison results

## Important

If the frontend shows BERT as unavailable, the backend Python environment does not have PyTorch installed. Create a Python 3.11/3.12 virtual environment and run:

```bash
pip install -r requirements.txt
```
