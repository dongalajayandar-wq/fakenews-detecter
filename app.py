"""Flask application for interactive fake-news-pattern analysis."""

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from config import Config
from database.db import clear_analyses, delete_analysis, get_statistics, initialize_database, list_analyses, save_analysis
from models.predict import ModelNotReadyError, NewsModel


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
    Path(app.config["DATABASE_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    initialize_database(app.config["DATABASE_PATH"])
    app.extensions["news_model"] = NewsModel(app.config["MODEL_PATH"])

    @app.get("/")
    @app.get("/analyze")
    def home():
        return render_template("index.html")

    @app.get("/api/model-status")
    def model_status():
        return jsonify(app.extensions["news_model"].metadata())

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a JSON object containing your article text."), 400
        title_original = payload.get("title", "")
        body_original = payload.get("text", "")
        if not isinstance(title_original, str) or not isinstance(body_original, str):
            return jsonify(error="Headline and article text must be plain text."), 400
        title = title_original.strip()
        body = body_original.strip()
        if len(title) > 500:
            return jsonify(error="The headline must be 500 characters or fewer."), 400
        text = "\n\n".join(part for part in (title, body) if part)
        original_text = "\n\n".join(part for part in (title_original, body_original) if part)
        if len(text) < app.config["MIN_NEWS_CHARACTERS"]:
            return jsonify(error=f"Add at least {app.config['MIN_NEWS_CHARACTERS']} characters so the model has enough text to analyze."), 400
        if max(len(text), len(original_text)) > app.config["MAX_NEWS_CHARACTERS"]:
            return jsonify(error=f"Keep the headline and article under {app.config['MAX_NEWS_CHARACTERS']:,} characters."), 413
        service = app.extensions["news_model"]
        try:
            result = service.predict(text)
        except ModelNotReadyError:
            return jsonify(error="The trained model is not installed yet. Add the ISOT CSV files and run the training command in the README."), 503
        except Exception:
            app.logger.exception("Model prediction failed")
            return jsonify(error="The model could not analyze this text. Please try again."), 503
        result["title"] = title or (body[:110].strip() + ("…" if len(body) > 110 else ""))
        result["original_text"] = original_text
        result["analysis_id"] = save_analysis(
            app.config["DATABASE_PATH"], title=result["title"], news_text=original_text,
            prediction=result["prediction"], confidence=result["confidence"],
        )["id"]
        result["disclaimer"] = "This is a model-based pattern assessment, not verification of factual accuracy. The score is not a probability that the article is true."
        return jsonify(result), 200

    @app.get("/api/history")
    def history():
        try:
            limit = min(max(int(request.args.get("limit", 50)), 1), 100)
        except ValueError:
            return jsonify(error="Limit must be a whole number."), 400
        return jsonify(items=list_analyses(app.config["DATABASE_PATH"], limit))

    @app.delete("/api/history/<int:analysis_id>")
    def delete_history_item(analysis_id: int):
        if not delete_analysis(app.config["DATABASE_PATH"], analysis_id):
            return jsonify(error="That analysis was not found."), 404
        return jsonify(deleted=True, id=analysis_id)

    @app.delete("/api/history")
    def clear_history():
        return jsonify(deleted=clear_analyses(app.config["DATABASE_PATH"]))

    @app.get("/api/stats")
    def stats():
        values = get_statistics(app.config["DATABASE_PATH"])
        values["recent"] = list_analyses(app.config["DATABASE_PATH"], 5)
        return jsonify(values)

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error="The request is too large. Please shorten the article and try again."), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=False)

