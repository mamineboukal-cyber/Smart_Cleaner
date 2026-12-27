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


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_expanded_algorithms(client, task):
    data = setup(client, task)
    names = ["xgb", "svm", "gradient", "ada", "extra"]
    if task == "classification":
        names.append("bayes")
    response = client.post("/train", json=dict(**data, models=names, trees=4, tune=False))
    assert response.status_code == 200, response.text
    info = response.json()
    assert {r["model"] for r in info["trials"]} == set(names)
    for row in info["trials"]:
        diag = row["evaluation"]
        if task == "classification":
            assert sum(map(sum, diag["matrix"])) == 64
            assert diag["curves"][0]["label"] == "1"
            assert 0 <= diag["metrics"]["ROC AUC"] <= 1
        else:
            assert set(diag["metrics"]) == {"R²", "MAE"}
    assert client.post("/predict", json=dict(model_id=info["id"], rows=[dict(x=4, z=1, city="A")])).is_success


def test_pearson_uses_cleaned_columns_and_formulas(client, monkeypatch):
    monkeypatch.setattr(tracking, "save_pearson", lambda *args: "test")
    data = setup(client, "classification")
    data["choices"]["city"] = {"encoding": "drop_column"}
    result = client.post("/pearson", json=data)
    assert result.is_success, result.text
    assert set(result.json()["stability"]) == {"x", "z", "ratio"}
    request = dict(**data, method="pearson", k=3)
    assert len(client.post("/selection", json=request).json()) == 3
    info = client.post("/train", json=dict(**request, models=["tree"])).json()
    assert set(info["columns"]) == {"x", "z", "ratio"}
    export = client.post("/apply", json=request)
    assert export.json()["n_columns_out"] == 3
    assert client.get("/export", params={"session_id": data["session_id"]}).is_success


def test_fraud_workflow_all_classifiers(client, monkeypatch):
    import io
    import zipfile
    import numpy as np

    monkeypatch.setattr(tracking, "save_pearson", lambda *args: "test")
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(dict(amount=rng.normal(100, 25, 200), prior=rng.normal(80, 15, 200),
                              channel=["web", "store"] * 100, fraud=["yes"] * 20 + ["no"] * 180))
    frame.loc[:19, "amount"] += 60
    frame.loc[::11, "prior"] = np.nan
    sid = client.post("/upload", files={"file": ("fraud.csv", frame.to_csv(index=False))}).json()["session_id"]
    cfg = client.post("/configure", json=dict(session_id=sid, mode="supervised", target="fraud")).json()
    req = dict(session_id=sid, revision=cfg["revision"], choices={
        "channel": {"encoding": "onehot"}, "prior": {"missing": "median"}})
    assert client.post("/apply", json=req).json()["n_train"] == 160
    req.update(positive="yes", folds=3)
    search = client.post("/pearson", json=req).json()
    req.update(method="pearson", k=len(search["best"][search["winner"]]["features"]))
    assert len(client.post("/selection", json=req).json()) == 3
    models = ["logistic", "tree", "forest", "knn", "extra", "xgb", "svm", "gradient", "ada", "bayes"]
    response = client.post("/train", json=dict(**req, models=models, balancing="smotenc", trees=5, depth=3))
    assert response.is_success, response.text
    saved = response.json()
    assert saved["synthetic_rows"] == 128
    assert len(saved["trials"]) == 20
    assert all(sum(map(sum, row["evaluation"]["matrix"])) == 160 for row in saved["trials"])
    prediction = client.post("/predict", json=dict(model_id=saved["id"],
                             rows=[dict(amount=120, prior=110, channel="web")])).json()
    assert prediction["classes"] == ["no", "yes"]
    token = client.post("/apply", json=req).json()["download"]
    archive = client.get("/export", params=dict(session_id=sid, token=token))
    with zipfile.ZipFile(io.BytesIO(archive.content)) as files:
        for filename, count in [("train.csv", 160), ("test.csv", 40)]:
            out = pd.read_csv(files.open(filename))
            assert len(out) == count and not out.isna().any().any()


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
