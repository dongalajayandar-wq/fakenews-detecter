"""Train and evaluate the TF-IDF + logistic-regression baseline on ISOT CSVs."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_REAL = Path(__file__).resolve().parents[1] / "dataset" / "True.csv"
DEFAULT_FAKE = Path(__file__).resolve().parents[1] / "dataset" / "Fake.csv"
DEFAULT_MODEL = Path(__file__).resolve().parent / "saved_model" / "news_classifier.joblib"


def read_class_file(path: Path, label: str, title_column: str, text_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path, on_bad_lines="skip")
    missing = {title_column, text_column} - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {', '.join(sorted(missing))}")
    frame = frame[[title_column, text_column]].fillna("")
    frame["content"] = (frame[title_column].astype(str).str.strip() + "\n\n" + frame[text_column].astype(str).str.strip()).str.strip()
    frame["label"] = label
    frame = frame[frame["content"].str.len().between(25, 150_000)]
    return frame[["content", "label"]]


def train(real_path: Path, fake_path: Path, model_path: Path, title_column: str = "title", text_column: str = "text") -> dict:
    if not real_path.is_file() or not fake_path.is_file():
        raise FileNotFoundError(
            "Training CSVs not found. Download True.csv and Fake.csv from the ISOT Research Lab dataset page first."
        )
    data = pd.concat([
        read_class_file(real_path, "REAL", title_column, text_column),
        read_class_file(fake_path, "FAKE", title_column, text_column),
    ], ignore_index=True)
    data["dedupe_key"] = data["content"].str.lower().str.replace(r"\s+", " ", regex=True)
    conflicting = data.groupby("dedupe_key")["label"].transform("nunique") > 1
    data = data.loc[~conflicting].drop_duplicates(subset="dedupe_key").drop(columns="dedupe_key")
    if data["label"].nunique() != 2 or data["label"].value_counts().min() < 2:
        raise ValueError("The dataset must contain at least two usable records in each class.")

    train_text, test_text, train_labels, test_labels = train_test_split(
        data["content"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", strip_accents="unicode", lowercase=True,
                                 ngram_range=(1, 2), min_df=2, max_features=60_000, sublinear_tf=True,
                                 max_df=0.98, dtype=np.float32)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=42)),
    ])
    pipeline.fit(train_text, train_labels)
    predictions = pipeline.predict(test_text)
    metrics = {
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "precision_macro": round(float(precision_score(test_labels, predictions, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(test_labels, predictions, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(test_labels, predictions, average="macro", zero_division=0)), 4),
        "labels": ["FAKE", "REAL"],
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=["FAKE", "REAL"]).tolist(),
        "classification_report": classification_report(test_labels, predictions, labels=["FAKE", "REAL"], output_dict=True, zero_division=0),
        "test_records": int(len(test_labels)),
    }
    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    metadata = {
        "model": "TF-IDF + Logistic Regression",
        "dataset": "ISOT Fake News Dataset",
        "dataset_source": "https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/",
        "dataset_sha256": {real_path.name: sha256(real_path), fake_path.name: sha256(fake_path)},
        "records": int(len(data)), "class_counts": {key: int(value) for key, value in data["label"].value_counts().items()},
        "test_metrics": metrics, "random_state": 42,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_columns": {"title": title_column, "text": text_column},
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, model_path, compress=3)
    report_path = model_path.with_suffix(".metrics.json")
    report_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=DEFAULT_REAL, help="CSV containing truthful articles (default: dataset/True.csv)")
    parser.add_argument("--fake", type=Path, default=DEFAULT_FAKE, help="CSV containing fake articles (default: dataset/Fake.csv)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Output joblib artifact path")
    parser.add_argument("--title-column", default="title")
    parser.add_argument("--text-column", default="text")
    args = parser.parse_args()
    metadata = train(args.real, args.fake, args.model, args.title_column, args.text_column)
    print(json.dumps({"model_path": str(args.model), "records": metadata["records"], "test_metrics": metadata["test_metrics"]}, indent=2))


if __name__ == "__main__":
    main()

