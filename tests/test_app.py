from pathlib import Path

import pytest

from app import create_app


class TestModel:
    def predict(self, text):
        assert "sample" in text.lower()
        return {"prediction": "REAL", "confidence": 81.5, "signals": ["sample report"]}


class FakePredictionModel:
    def predict(self, text):
        return {"prediction": "FAKE", "confidence": 68.2, "signals": ["weighted model term"]}


@pytest.fixture
def app(tmp_path):
    app = create_app({"TESTING": True, "DATABASE_PATH": tmp_path / "test.sqlite3", "MODEL_PATH": tmp_path / "missing.joblib"})
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def test_home_and_analyze_render(client):
    assert client.get("/").status_code == 200
    assert client.get("/analyze").status_code == 200


def test_model_status_reports_missing_model(client):
    response = client.get("/api/model-status")
    assert response.status_code == 200
    assert response.json["ready"] is False


def test_prediction_validates_json_and_short_input(client):
    assert client.post("/api/predict", data="invalid", content_type="application/json").status_code == 400
    assert client.post("/api/predict", json={"text": "too short"}).status_code == 400


def test_prediction_requires_a_trained_artifact(client):
    response = client.post("/api/predict", json={"title": "A sufficiently long sample headline", "text": "A sufficiently long sample article body is supplied here."})
    assert response.status_code == 503
    assert response.json["error"]


def test_history_and_statistics_lifecycle(app, client):
    app.extensions["news_model"] = TestModel()
    response = client.post("/api/predict", json={"title": "A sample report has new details", "text": "This sample report contains enough text for a test prediction."})
    assert response.status_code == 200
    analysis_id = response.json["analysis_id"]
    stats = client.get("/api/stats").json
    assert (stats["total"], stats["real"], stats["fake"]) == (1, 1, 0)
    assert len(client.get("/api/history").json["items"]) == 1
    assert client.delete(f"/api/history/{analysis_id}").status_code == 200
    assert client.get("/api/stats").json["total"] == 0


def test_original_text_and_punctuation_are_preserved(app, client):
    app.extensions["news_model"] = TestModel()
    headline = "  A sample report: is this true?!  "
    body = "  The sample article says, ‘yes’—then ends here...!  "
    response = client.post("/api/predict", json={"title": headline, "text": body})
    expected = f"{headline}\n\n{body}"
    assert response.status_code == 200
    assert response.json["original_text"] == expected
    assert client.get("/api/history").json["items"][0]["news_text"] == expected


def test_fake_prediction_keeps_highlighting_at_article_level(app, client):
    app.extensions["news_model"] = FakePredictionModel()
    headline = "A sample headline?!"
    body = "First sentence. Another claim, with punctuation!"
    response = client.post("/api/predict", json={"title": headline, "text": body})
    assert response.status_code == 200
    assert response.json["prediction"] == "FAKE"
    assert response.json["original_text"] == f"{headline}\n\n{body}"
    assert "highlighted_sentences" not in response.json


def test_result_panel_exposes_whole_article_flag_and_tooltip(client):
    html = client.get("/").get_data(as_text=True)
    script = Path("static/js/app.js").read_text(encoding="utf-8")
    styles = Path("static/css/style.css").read_text(encoding="utf-8")
    assert 'id="articleHighlight"' in html
    assert "Potentially misleading content" in html
    assert "It does not identify individual misleading sentences." in html
    assert 'const fake = data.prediction === "FAKE"' in script
    assert 'articleHighlight.textContent = data.original_text' in script
    assert 'articleHighlight.classList.toggle("is-flagged", fake)' in script
    assert "highlighted_sentences" not in script
    assert ".article-highlight.is-flagged{background:#fff0a0;color:#382f20;" in styles
    assert 'content:attr(data-tooltip)' in styles


def test_bulk_clear_and_missing_record(client):
    assert client.delete("/api/history").json["deleted"] == 0
    assert client.delete("/api/history/999").status_code == 404


def test_history_limit_is_validated(client):
    assert client.get("/api/history?limit=abc").status_code == 400
    assert client.get("/api/history?limit=1000").status_code == 200

