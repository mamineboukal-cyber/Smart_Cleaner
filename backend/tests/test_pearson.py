import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app import features, pearson


def test_rank_ignores_validation_values():
    x = pd.DataFrame(dict(a=[0, 1, 0, 1, 2], b=["a", "b", "a", "b", "new"], c=1))
    y = np.array([0, 1, 0, 1, 0])
    names, scores, blocks = pearson.rank(x, y, np.arange(4), {}, ())
    assert names == ["a", "b", "c"]
    assert scores == pytest.approx({"a": 1, "b": 1, "c": 0})
    assert blocks["b"][-1].tolist() == [0, 0]
    x.loc[4] = [np.nan, "other", -9999]
    y[-1] = 1
    assert pearson.rank(x, y, np.arange(4), {}, ())[1] == scores


def test_search_keeps_three_and_breaks_ties_by_size():
    train = pd.DataFrame(dict(y=[0, 1]*20, transaction_id=range(40),
                              a=[0, 1]*20, b=1, c=2, d=3))
    result = pearson.run(train, "y", "1", 2)
    assert [row["k"] for row in result["rows"]] == [4, 3]
    for best in result["best"].values():
        assert best["features"] == ["a", "b", "c"]
        assert best["score"] == 1
    assert "Feature removed: d" in result["log"]
    with pytest.raises(ValueError, match="at least three"):
        pearson.run(train.drop(columns=["b", "c"]), "y", "1")


def test_advice_uses_training_labels_only(monkeypatch):
    s = SimpleNamespace(split=SimpleNamespace(train=pd.DataFrame({"size": ["L", "S", "M"]})),
                        types={"size": "categorical"}, findings=[], target="y")
    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    answer = dict(status="ordinal", order=[1, 2, 0], reason="Size")

    def post(url, **kwargs):
        data = json.loads(kwargs["json"]["messages"][1]["content"])
        assert data == {"column": "size", "labels": ["L", "S", "M"]}
        return features.httpx.Response(200, request=features.httpx.Request("POST", url),
                                       json={"choices": [{"message": {"content": json.dumps(answer)}}]})

    monkeypatch.setattr(features.httpx, "post", post)
    assert features.advise(s, "size", {}) == answer
    answer["order"] = [1, 1, 0]
    with pytest.raises(ValueError, match="unavailable"):
        features.advise(s, "size", {})


def test_pearson_api_and_export(monkeypatch):
    import io
    import zipfile
    from fastapi.testclient import TestClient
    from app import main

    monkeypatch.setattr(main, "baseline_auc", lambda *args: None)
    monkeypatch.setattr(main.tracking, "save_pearson", lambda *args: "run")
    client = TestClient(main.app)
    frame = pd.DataFrame(dict(a=[0, 1]*30, b=range(60), c=[1, 2, 3]*20,
                              d=[1, 2, 3, 4]*15, y=[0, 1]*30))
    sid = client.post("/upload", files={"file": ("sample.csv", frame.to_csv(index=False))}).json()["session_id"]
    config = client.post("/configure", json=dict(session_id=sid, mode="supervised", target="y")).json()
    payload = dict(session_id=sid, revision=config["revision"], folds=2, positive="1")
    result = client.post("/pearson", json=payload).json()
    assert result["run"] == "run"
    subset = result["best"][result["winner"]]["features"]
    assert len(subset) == 3
    assert client.post("/apply", json=dict(session_id=sid, subset=subset, comparison_id="old")).status_code == 409
    assert client.post("/apply", json=dict(session_id=sid, subset=subset, comparison_id=result["id"])).status_code == 200
    response = client.get("/export", params={"session_id": sid})
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert result["log"] in archive.read("log.txt").decode()
        for name in ["train.csv", "test.csv"]:
            data = pd.read_csv(archive.open(name))
            assert "y" in data and set(c.split("__")[0] for c in data if c != "y") == set(subset)
