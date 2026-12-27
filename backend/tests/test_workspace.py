import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import features, pearson, tracking
from app.main import app
from types import SimpleNamespace


def test_task_metrics_and_stability():
    data = pd.DataFrame({"x": range(30), "y": [0, 1, 2]*10, "z": range(30), "a": 1, "b": 2})
    for task, metric in [("classification", "Macro F2"), ("regression", "RMSE")]:
        r = pearson.run(data, "y", folds=3, task=task)
        assert r["metric"] == metric
        best = r["best"][r["winner"]]
        scores = [v for row in r["rows"] for v in row["mean"].values()]
        assert best["score"] == (min if metric == "RMSE" else max)(scores)
        assert sum(r["stability"].values()) == 3 * len(best["features"])
        for row in r["rows"]:
            if metric == "RMSE":
                assert not row["matrices"]
            else:
                assert all(np.sum(m) == 30 for m in row["matrices"].values())


def test_export_reuses_training_encoding_and_knn_scaling():
    train = pd.DataFrame(dict(city=["A", "B", "B"], cost=[1, None, 3], y=[1, 0, 0]))
    test = pd.DataFrame(dict(city=["C"], cost=[1000], y=[1]))
    recipe = dict(features=["cost", "city"], orders={}, categorical=["city"], model="KNN")
    r = pearson.export_inputs(SimpleNamespace(train=train, test=test), "y", recipe)
    assert list(r.train) == list(r.test) == ["cost", "city__0", "city__1", "y"]
    assert r.train.cost.iloc[1] == 0
    assert np.isclose(r.train.cost.std(ddof=0), 1)
    assert r.test.cost.iloc[0] > 1000
    assert (r.test.filter(like="city").values < 0).all()


def test_chat_only_sends_messages(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    def post(url, **kwargs):
        messages = kwargs["json"]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[1:] == [{"role": "user", "content": "Explain F2"}]
        return features.httpx.Response(200, request=features.httpx.Request("POST", url),
                                       json={"choices": [{"message": {"content": "Recall matters."}}]})
    monkeypatch.setattr(features.httpx, "post", post)
    client = TestClient(app)
    assert client.post("/chat", json={"messages": [{"role": "user", "content": "Explain F2"}]}).json()["reply"] == "Recall matters."
    assert client.post("/chat", json={"messages": [{"role": "system", "content": "x"}]}).status_code == 422


def test_legacy_history(monkeypatch, tmp_path):
    file = tmp_path / "iterations.json"
    file.write_text('[{"features":["a","b","c"],"k":3,"mean":{"KNN":0.6}}]')
    run = SimpleNamespace(info=SimpleNamespace(status="FINISHED", run_id="old", start_time=1000),
                          data=SimpleNamespace(params=dict(winner="KNN", target="y", folds="3")))
    client = SimpleNamespace(search_runs=lambda *a, **kw: [run],
                             list_artifacts=lambda rid: [SimpleNamespace(path=file.name)],
                             download_artifacts=lambda *a: file)
    monkeypatch.setattr(tracking, "client_for", lambda dataset: (client, "exp"))
    result = tracking.history(SimpleNamespace(dataset="x", history=[]))
    assert result["rows"][0]["score"] == 0.6
