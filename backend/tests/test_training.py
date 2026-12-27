import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import features, tracking, training
from app.main import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(tracking, "save_training", lambda info: "mock")
    return TestClient(app)


def setup(client, task):
    df = pd.DataFrame(dict(x=range(80), z=[i % 7 for i in range(80)],
                           city=["A", "B"] * 40, y=[i * 3 if task == "regression" else i % 2 for i in range(80)]))
    sid = client.post("/upload", files={"file": ("demo.csv", df.to_csv(index=False))}).json()["session_id"]
    cfg = client.post("/configure", json=dict(session_id=sid, mode="supervised", target="y", task=task)).json()
    return dict(session_id=sid, revision=cfg["revision"], folds=3, positive="1",
                choices={"city": {"encoding": "onehot"}, "z": {"encoding": "as_numeric"}},
                derived=[dict(name="ratio", left="x", operation="/", right="z")])


@pytest.mark.parametrize("task,model", [("regression", "linear"), ("classification", "logistic")])
def test_train_reload_and_predict(client, task, model):
    data = setup(client, task)
    response = client.post("/train", json=dict(**data, models=[model, "tree", "forest", "knn"], trees=5))
    assert response.status_code == 200, response.text
    info = response.json()
    assert len(info["trials"]) == 8
    assert info["baseline"] >= 0
    assert client.get("/models").json()[0]["run"] == "mock"
    assert "ratio" in info["columns"]
    scores = [r["score"] for r in info["trials"]]
    assert info["score"] == (min if task == "regression" else max)(scores)
    assert client.get("/models").json()[0]["id"] == info["id"]
    assert client.get(f"/models/{info['id']}/options").json()["city"] == ["A", "B"]
    assert client.get("/models/invalid/options").status_code == 404
    query = dict(model_id=info["id"], rows=[dict(x=2, z=0, city="new"), dict(x=6, z=2, city="A")])
    result = client.post("/predict", json=query)
    assert result.status_code == 200, result.text
    assert len(result.json()["predictions"]) == 2
    assert ("probabilities" in result.json()) == (task == "classification")
    assert client.post("/predict", json=query).json() == result.json()
    query["rows"][0]["y"] = 1
    assert client.post("/predict", json=query).status_code == 400


def test_regression_rejects_balancing(client):
    request = dict(**setup(client, "regression"), models=["tree"], balancing="smote")
    response = client.post("/train", json=request)
    assert response.status_code == 400 and "classification" in response.text


def test_guided_example_is_scoped_and_validated(client, monkeypatch):
    import json
    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    info = client.post("/train", json=dict(**setup(client, "regression"), models=["tree"])).json()
    path = "/models/" + info["id"]
    guide = client.get(path + "/guide").json()
    assert guide["context"]["inputs"]["city"] == {"type": "category", "choices": 2}
    assert 0 <= guide["hints"]["x"]["example"] <= 79
    values = [10, 2, 1]

    def post(url, **kwargs):
        prompt = json.loads(kwargs["json"]["messages"][1]["content"])
        assert prompt == guide["context"]
        assert "options" not in prompt and "id" not in prompt
        return features.httpx.Response(200, request=features.httpx.Request("POST", url),
            json={"choices": [{"message": {"content": json.dumps({"values": values})}}]})

    monkeypatch.setattr(features.httpx, "post", post)
    row = client.post(path + "/example").json()["row"]
    assert row == {"x": 10, "z": 2, "city": "B"}
    assert client.post("/predict", json=dict(model_id=info["id"], rows=[row])).status_code == 200
    for invalid in [[999, 2, 1], [1, 2, -1], [1, 2, 1, 3], [1.5, 2, 1]]:
        values[:] = invalid
        assert client.post(path + "/example").status_code == 400


def test_reject_leakage_and_bad_ids(client):
    data = setup(client, "regression")
    data["derived"][0]["left"] = "y"
    assert client.post("/train", json=dict(**data, models=["linear"])).status_code == 400
    assert client.post("/predict", json=dict(model_id="../bad", rows=[{}])).status_code == 422
    assert client.post("/predict", json=dict(model_id="0"*32, rows=[{}])).status_code == 404


def test_dotenv_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(features, "__file__", str(tmp_path / "app" / "features.py"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".enc").write_text("GROQ_API_KEY=old")
    (tmp_path / ".env").write_text("GROQ_API_KEY=current")
    assert features.groq_settings()[0] == "current"
    monkeypatch.setenv("GROQ_API_KEY", "override")
    assert features.groq_settings()[0] == "override"
