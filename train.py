"""
Train the news classifier.

Dataset: "Fake and Real News Dataset" from Kaggle (True.csv and Fake.csv).
Put both files in a folder called data/ next to this script.
Run:  python train.py
"""
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data")
MODEL_PATH = Path("models/model.joblib")


def clean(text: str) -> str:
    text = str(text)
    # Remove publisher tags that leak the label in this dataset
    text = re.sub(r"^.*?\(Reuters\)\s*-\s*", "", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def main():
    real = pd.read_csv(DATA_DIR / "True.csv")
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real["label"] = 1  # 1 = real
    fake["label"] = 0  # 0 = fake

    df = pd.concat([real, fake], ignore_index=True)
    df["content"] = (df["title"].fillna("") + " " + df["text"].fillna("")).map(clean)
    df = df[df["content"].str.len() > 30].drop_duplicates(subset="content")

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2), max_features=200_000)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0)),
        ]
    )
    model.fit(X_train, y_train)

    print(classification_report(y_test, model.predict(X_test), target_names=["fake", "real"]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
