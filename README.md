# SignalCheck · Fake News Detector

A responsive Flask application for exploring how a trained text classifier reads a headline or article. The interface follows the supplied Dribbble reference: a soft lilac desk, oversized blue title, browser-frame workspace, coral score gauge, yellow article highlight treatment, and a floating source-comparison card.

The classifier is TF-IDF plus Logistic Regression, trained on the public ISOT Fake News Dataset. It predicts which dataset label an article most resembles. Its score is the model's class preference, **not** the probability that an article is true; the result is not an independent fact check.

The trained pipeline and its held-out metrics report are included in `models/saved_model/`, so predictions work after installing the requirements. The dataset itself is excluded from version control; download it only if you want to retrain the model.

## Features

- Headline and full-text analysis through a JSON API and a saved Scikit-learn model.
- Model status, a confidence-style class preference score, and weighted text signals.
- The complete submitted text is preserved in the result and history. A FAKE article-level prediction highlights the whole text in yellow with a hover label; this model does not identify individual misleading sentences.
- SQLite analysis history, per-item and bulk deletion, and aggregate counts.
- Search links for Google News, Reuters, and BBC coverage based on the current headline.
- Responsive layout for desktop, tablet, and mobile.

## Set up

Python 3.10 or later is recommended.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Prepare data and train

Run `python -m dataset.download_dataset` to download and unpack `True.csv` and `Fake.csv` from the [University of Victoria ISOT Research Lab](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). The files are not bundled with this repository. The source documentation says truthful articles were collected from Reuters and fake articles from outlets flagged as unreliable; the corpus is mainly political and world news from 2016–2017. These origins can create source and time-period shortcuts in the model.

Train and evaluate the baseline:

```powershell
python -m models.train_model
```

The trainer deduplicates exact text, holds out a stratified 20% test set, fits TF-IDF only within the training pipeline, and reports accuracy, macro precision/recall/F1, and the confusion matrix. It stores the model at `models/saved_model/news_classifier.joblib` and its metrics and dataset hashes beside it. No synthetic training rows are included. To use different CSVs, pass `--real`, `--fake`, `--title-column`, and `--text-column`.

## Run the app

```powershell
python app.py
```

Open `http://127.0.0.1:5000`. If the dataset or model is missing, the app reports that state and returns `503` for prediction rather than inventing a result.

Optional environment settings: `DATABASE_PATH`, `MODEL_PATH`, and `SECRET_KEY`.

## API

- `GET /` and `GET /analyze` — analysis dashboard.
- `GET /api/model-status` — whether a trained pipeline is available.
- `POST /api/predict` — JSON `{ "title": "...", "text": "..." }`; returns `prediction`, model `confidence`, weighted `signals`, the exact submitted `original_text`, `analysis_id`, and a limitation notice.
- `GET /api/history?limit=50` — most recent saved analyses (maximum 100).
- `DELETE /api/history/<id>` — remove one analysis.
- `DELETE /api/history` — clear all saved analyses.
- `GET /api/stats` — total, REAL, and FAKE counts plus the five latest rows.

Text must contain at least 25 characters and is capped at 30,000. The SQLite schema and query layer live in `database/db.py` and can be replaced independently.

## Verify

```powershell
python -m pytest
```

The tests cover page routes, input validation, missing-model behavior, prediction response persistence, history deletion, and statistics. A real model training run requires the source CSVs and writes an evaluation report; do not quote a metric until that run has completed.

