"""Lazy loader and prediction helpers for the trained sklearn pipeline."""

from pathlib import Path

import joblib


class ModelNotReadyError(RuntimeError):
    """Raised when no trained model is available."""


class NewsModel:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self._artifact = None

    @property
    def ready(self) -> bool:
        return self.model_path.is_file()

    def _load(self) -> dict:
        if self._artifact is None:
            if not self.ready:
                raise ModelNotReadyError("The classifier has not been trained yet.")
            self._artifact = joblib.load(self.model_path)
            if not isinstance(self._artifact, dict) or "pipeline" not in self._artifact:
                raise ModelNotReadyError("The saved classifier file is not a supported model artifact.")
        return self._artifact

    def metadata(self) -> dict:
        if not self.ready:
            return {"ready": False, "name": "TF-IDF + Logistic Regression", "dataset": None}
        try:
            metadata = self._load().get("metadata", {})
            return {"ready": True, "name": metadata.get("model", "TF-IDF + Logistic Regression"),
                    "dataset": metadata.get("dataset", "ISOT Fake News Dataset"),
                    "trained_at": metadata.get("trained_at"), "test_metrics": metadata.get("test_metrics", {})}
        except Exception:
            return {"ready": False, "name": "TF-IDF + Logistic Regression", "dataset": None,
                    "error": "The saved classifier could not be loaded."}

    def predict(self, text: str) -> dict:
        pipeline = self._load()["pipeline"]
        label = str(pipeline.predict([text])[0]).upper()
        probabilities = pipeline.predict_proba([text])[0]
        classes = [str(value).upper() for value in pipeline.classes_]
        confidence = float(probabilities[classes.index(label)])
        terms = self._supporting_terms(pipeline, text, label)
        return {"prediction": label, "confidence": round(confidence * 100, 1), "signals": terms}

    @staticmethod
    def _supporting_terms(pipeline, text: str, label: str) -> list[str]:
        """Return a few weighted words as inspectable model signals, not evidence."""
        try:
            vectorizer = pipeline.named_steps["tfidf"]
            classifier = pipeline.named_steps["classifier"]
            matrix = vectorizer.transform([text])
            names = vectorizer.get_feature_names_out()
            coefficients = classifier.coef_[0]
            classes = [str(value).upper() for value in classifier.classes_]
            direction = 1 if label == classes[1] else -1
            contributions = matrix.multiply(coefficients * direction).tocoo()
            ranked = sorted(
                ((float(score), str(names[index])) for index, score in zip(contributions.col, contributions.data) if score > 0),
                reverse=True,
            )
            result = []
            for _, term in ranked:
                if term not in result:
                    result.append(term)
                if len(result) == 3:
                    break
            return result
        except (KeyError, AttributeError, IndexError, ValueError):
            return []

