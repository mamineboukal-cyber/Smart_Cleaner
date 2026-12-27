"""Local MLflow storage. Keep results usable if tracking is unavailable."""
import json
import time
from pathlib import Path
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[2] / "data" / "experiments"


def client_for(dataset):
    from mlflow.tracking import MlflowClient
    ROOT.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri="sqlite:///" + (ROOT / "runs.db").as_posix())
    name = "SmartCleaner-" + dataset
    exp = client.get_experiment_by_name(name)
    return client, exp.experiment_id if exp else None


def save(s, row, config):
    try:
        client, eid = client_for(s.dataset)
        if not eid:
            eid = client.create_experiment("SmartCleaner-"+s.dataset, artifact_location=(ROOT/s.dataset).as_uri())
        rid = client.create_run(eid,run_name=row["model"]+" "+row["method"]).info.run_id
        row["run"] = rid
        for key in ("model","method","k","task","target","positive","folds","group","seed","dataset"):
            client.log_param(rid,key,str(row[key]))
        for key,value in row["params"].items():
            client.log_param(rid,"model."+key,str(value))
        for package in ("scikit-learn","numpy","pandas","xgboost","mlflow"):
            client.log_param(rid,package,version(package))
        for i,fold in enumerate(row["scores"]):
            for key,value in fold.items():
                client.log_metric(rid,"fold_"+key,value,step=i+1)
        for key,value in row["mean"].items():
            client.log_metric(rid,key,value)
            client.log_metric(rid,key+"_std",row["std"][key])
        client.log_metric(rid,"seconds",row["seconds"])
        client.log_dict(rid,config,"configuration.json")
        client.log_dict(rid,row,"result.json")
        client.set_terminated(rid,status="FAILED" if row.get("error") else "FINISHED")
    except Exception:
        if row.pop("run",None):
            try:
                client.set_terminated(rid,status="FAILED")
            except Exception:
                pass
    s.history.append(row)
    details = {k:v for k,v in row.items() if k not in ("selected","scores")}
    details["counts"] = list(map(len,row["selected"]))
    s.events.append(time.strftime("%Y-%m-%d %H:%M:%S ") + json.dumps(details,ensure_ascii=False))


def save_pearson(s, result, positive, dropped, orders):
    import logging
    rid = None
    summary = dict(id=result["id"], time=time.time(), model=result["winner"], method="Pearson",
                   positive=positive, dataset=s.dataset,
                   target=s.target, task=s.split.task, folds=result["folds"], metric=result["metric"],
                   **result["best"][result["winner"]])
    s.history.append(summary)
    try:
        client, eid = client_for(s.dataset)
        if not eid:
            eid = client.create_experiment("SmartCleaner-" + s.dataset,
                                           artifact_location=(ROOT / s.dataset).as_uri())
        rid = client.create_run(eid, run_name="Pearson F2").info.run_id
        for key, value in dict(target=s.target, positive=positive, seed=42,
                               folds=result["folds"], winner=result["winner"], metric=result["metric"],
                               task=s.split.task).items():
            client.log_param(rid, key, value)
        for step, row in enumerate(result["rows"]):
            client.log_metric(rid, "remaining", row["k"], step=step)
            for model, score in row["mean"].items():
                client.log_metric(rid, (model + "_" + result["metric"]).replace(" ", "_"), score, step=step)
        client.log_dict(rid, dict(summary, run=rid), "result.json")
        client.log_dict(rid, dict(dropped=dropped, orders=orders, types=s.types), "configuration.json")
        client.log_dict(rid, result["rows"], "iterations.json")
        client.log_text(rid, result["log"], "log.txt")
        client.set_terminated(rid)
        summary["run"] = rid
        return rid
    except Exception:
        logging.exception("MLflow could not save the Pearson experiment")
        if rid:
            from contextlib import suppress
            with suppress(Exception):
                client.set_terminated(rid, status="FAILED")
        return None


def save_training(info):
    """Keep local inference available when MLflow is offline."""
    import logging
    from contextlib import suppress
    rid = None
    try:
        client, eid = client_for(info["dataset"])
        if not eid:
            eid = client.create_experiment("SmartCleaner-" + info["dataset"],
                                           artifact_location=(ROOT / info["dataset"]).as_uri())
        rid = client.create_run(eid, run_name="Training " + info["model"]).info.run_id
        for key in ("model", "target", "task", "folds", "metric", "id"):
            client.log_param(rid, key, info[key])
        client.log_param(rid, "balancing", info.get("config", {}).get("balancing", "none"))
        for step, trial in enumerate(info["trials"]):
            for metric, value in trial.get("evaluation", {}).get("metrics", {}).items():
                client.log_metric(rid, "oof_" + metric.replace(" ", "_").replace("²", "2"), value, step=step)
            client.log_metric(rid, "validation_" + info["metric"].replace(" ", "_"), trial["score"], step=step)
        client.log_dict(rid, dict(info, method="Training", run=rid), "result.json")
        client.set_terminated(rid)
        return rid
    except Exception:
        logging.exception("Could not track training")
        if rid:
            with suppress(Exception):
                client.set_terminated(rid, status="FAILED")
        return None


def history(s):
    items = {r["id"]:r for r in list(s.history)}
    try:
        client,eid = client_for(s.dataset)
        if eid:
            for run in client.search_runs([eid],max_results=100):
                if run.info.status in ("FINISHED","FAILED"):
                    try:
                        rid = run.info.run_id
                        if any(r.get("run") == rid for r in items.values()):
                            continue
                        files = {a.path for a in client.list_artifacts(rid)}
                        if "result.json" in files:
                            path = client.download_artifacts(rid, "result.json")
                            row = json.loads(Path(path).read_text(encoding="utf8"))
                        elif "iterations.json" in files and run.info.status == "FINISHED":
                            path = client.download_artifacts(rid, "iterations.json")
                            rows = json.loads(Path(path).read_text(encoding="utf8"))
                            params = run.data.params
                            model = params["winner"]
                            top = max(rows, key=lambda r: (r["mean"][model], -r["k"]))
                            row = dict(id=rid, run=rid, time=run.info.start_time/1000, method="Pearson",
                                       model=model, target=params["target"], metric="F2", folds=params["folds"],
                                       positive=params.get("positive"),
                                       features=top["features"], score=top["mean"][model])
                        else:
                            continue
                        items.setdefault(row["id"],row)
                    except Exception:
                        continue
    except Exception:
        return dict(rows=list(items.values()),offline=True)
    return dict(rows=sorted(items.values(),key=lambda r:r["time"],reverse=True),offline=False)
