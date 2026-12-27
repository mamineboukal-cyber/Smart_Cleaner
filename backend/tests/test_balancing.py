import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import balancing, tracking, training
from app.main import app


@pytest.mark.parametrize("method", ["smote", "smotenc"])
def test_fold_balancing_and_reload(method, monkeypatch, tmp_path):
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(tracking, "save_training", lambda info: "mock")
    client = TestClient(app)
    frame = pd.DataFrame(dict(x=range(100), y=[1] * 15 + [0] * 85))
    choices = {"x": {"encoding": "as_numeric"}}
    if method == "smotenc":
        frame["city"] = list("ABCD") * 25
        choices["city"] = {"encoding": "onehot"}
    sid = client.post("/upload", files={"file": ("data.csv", frame.to_csv(index=False))}).json()["session_id"]
    cfg = client.post("/configure", json=dict(session_id=sid, mode="supervised",
                                               target="y", task="classification")).json()
    request = dict(session_id=sid, revision=cfg["revision"], choices=choices, positive="1",
                   models=["tree", "knn"], folds=3, balancing=method)
    original = balancing.resample
    parts = []

    def check(strategy, result, x, y):
        assert set(x.index).isdisjoint(result.test.index)
        parts.append(set(x.index))
        xx, yy = original(strategy, result, x, y)
        assert yy.value_counts().nunique() == 1 and len(xx) > len(x)
        assert list(xx) == list(x)
        if method == "smotenc":
            bits = xx.filter(regex="^city_")
            assert bits.isin([0, 1]).all().all() and (bits.sum(axis=1) == 1).all()
        return xx, yy

    monkeypatch.setattr(balancing, "resample", check)
    response = client.post("/train", json=request)
    assert response.status_code == 200, response.text
    info = response.json()
    assert len(parts) == 4 and all(p < parts[-1] for p in parts[:-1])
    assert info["synthetic_rows"] > 0
    assert info["config"]["balancing"] == method
    row = frame.drop(columns="y").iloc[0].to_dict()
    assert client.post("/predict", json=dict(model_id=info["id"], rows=[row])).status_code == 200
    assert client.post("/train", json=request).json()["trials"] == info["trials"]
    request["balancing"] = "smote" if method == "smotenc" else "smotenc"
    assert client.post("/train", json=request).status_code == 400
