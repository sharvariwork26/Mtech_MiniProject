from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "train.csv"
OUTPUT_PATH = BASE_DIR / "data" / "abusive_dataset.csv"
ABUSIVE_COLUMNS = ["toxic", "insult", "obscene", "threat"]
#These are the labels from Kaggle dataset used to identify abusive comments.
#If any of these columns contain 1, the comment is considered abusive.
RANDOM_SEED = 42
#Whenever sampling happens, same rows are selected every time.
SAMPLE_ROWS = 20000
#Limits dataset size to 20,000 rows for faster training.


def prepare_dataset(sample_rows: int | None = SAMPLE_ROWS) -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Jigsaw train.csv not found at {RAW_DATA_PATH}. "
            "Download the Kaggle toxic comment classification train.csv and place it in backend/."
        )

    df = pd.read_csv(RAW_DATA_PATH)
    required_columns = {"comment_text", *ABUSIVE_COLUMNS}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Raw Kaggle dataset is missing columns: {sorted(missing_columns)}")

    df["label"] = df[ABUSIVE_COLUMNS].eq(1).any(axis=1).astype(int)
    #Checks where value equals 1.Checks row-wise if ANY column is True.If any abusive category exists → True.
    df = df.rename(columns={"comment_text": "text"})[["text", "label"]].dropna()


#If dataset is larger than 20,000 rows:Take sample.
    if sample_rows and len(df) > sample_rows:
        label_ratio = df["label"].value_counts(normalize=True)
        #Calculates percentage of clean vs abusive comments.clean = 90% abusive = 10%
        clean_rows = int(sample_rows * label_ratio.get(0, 0))
        #Calculates how many clean rows needed.
        abusive_rows = sample_rows - clean_rows
        #Remaining rows become abusive.
        df = pd.concat(
            [
                df[df["label"] == 0].sample(clean_rows, random_state=RANDOM_SEED),
                df[df["label"] == 1].sample(abusive_rows, random_state=RANDOM_SEED),
            ]
        ).sample(frac=1, random_state=RANDOM_SEED)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Kaggle dataset prepared")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Rows: {len(df)}")
    print(df["label"].value_counts().rename(index={0: "clean", 1: "abusive"}).to_string())
    return df


if __name__ == "__main__":
    prepare_dataset()
