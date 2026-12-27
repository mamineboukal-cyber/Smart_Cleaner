"""Run model comparisons on identical partitions of raw training rows."""
import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from dataclasses import replace
import numpy as np
from sklearn import metrics as m
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from app import features, tracking

POOL = ThreadPoolExecutor(max_workers=1)
LOCK = Lock()


def estimator(name, cls, req):
    if name == "svm":
        from sklearn.svm import SVC, SVR
        return SVC(random_state=42) if cls else SVR()
    if name == "bayes" and cls:
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()
    if name in ("gradient", "ada", "extra"):
        from sklearn import ensemble
        family = {"gradient": "GradientBoosting", "ada": "AdaBoost", "extra": "ExtraTrees"}[name]
        constructor = getattr(ensemble, family + ("Classifier" if cls else "Regressor"))
        return constructor(random_state=42)
    if name == "linear" and not cls:
        return LinearRegression()
    if name == "logistic" and cls:
        return LogisticRegression(max_iter=1000,random_state=42)
    if name == "knn":
        return (KNeighborsClassifier if cls else KNeighborsRegressor)(n_neighbors=req.neighbors)
    opts = dict(random_state=42,max_depth=req.depth)
    if name == "tree":
        return (DecisionTreeClassifier if cls else DecisionTreeRegressor)(**opts)
    if name == "forest":
        return (RandomForestClassifier if cls else RandomForestRegressor)(n_estimators=req.trees,**opts)
    if name == "xgb":
        from xgboost import XGBClassifier, XGBRegressor
        return (XGBClassifier if cls else XGBRegressor)(n_estimators=req.trees,n_jobs=1,**opts)
    raise ValueError("Incompatible model.")


def score(model, X, y, classes, warnings):
    if not classes:
        pred = model.predict(X)
        return dict(RMSE=float(np.sqrt(m.mean_squared_error(y,pred))), MAE=float(m.mean_absolute_error(y,pred)),
                    R2=float(m.r2_score(y,pred)))
    probs = model.predict_proba(X)
    binary = len(classes)==2
    pred = (probs[:,1]>=0.5).astype(int) if binary else probs.argmax(axis=1)
    check = [1] if binary else range(len(classes))
    if any(i not in pred for i in check):
        warnings.add("Undefined precision counted as zero for a class with no predictions.")
    areas,roc = [],[]
    for i in check:
        precision, recall, _ = m.precision_recall_curve(y==i,probs[:,i])
        areas.append(m.auc(recall,precision))
        roc.append(m.roc_auc_score(y==i,probs[:,i]))
    options = dict(average="binary" if binary else "macro",zero_division=0)
    return dict(F2=float(m.fbeta_score(y,pred,beta=2,**options)),
                precision=float(m.precision_score(y,pred,**options)), recall=float(m.recall_score(y,pred,**options)),
                F1=float(m.f1_score(y,pred,**options)), ROC_AUC=float(np.mean(roc)), PR_AUC=float(np.mean(areas)))


def start(s, req):
    train = s.split.train
    if s.target is None:
        raise ValueError("Choose a target first.")
    y = train[s.target]
    classes = []
    if s.split.task == "classification":
        y = y.astype(str)
        classes = sorted(y.unique())
        if len(classes)<2:
            raise ValueError("Classification needs at least two classes.")
        if len(classes)==2:
            if req.positive not in classes:
                raise ValueError("Choose the positive class.")
            classes.remove(req.positive)
            classes.append(req.positive)
        count = min(req.folds,int(y.value_counts().min()))
        splitter = StratifiedKFold
    else:
        count = min(req.folds,len(y)//2)
        splitter = KFold
    if count < 2:
        raise ValueError("Insufficient training observations for two folds.")
    folds = list(splitter(count,shuffle=True,random_state=42).split(train,y))
    with LOCK:
        if s.job.get("running"):
            raise ValueError("A comparison is already running.")
        job = dict(id=uuid.uuid4().hex,running=True,progress=0,total=count*len(req.models),
                   folds=count,rows=[],model="Preparing")
        s.job = job
        POOL.submit(compare,s,req,job,classes,folds)
    return dict(job)


def compare(s, req, job, classes, folds):
    train = s.split.train
    config = req.model_dump(exclude={"session_id","revision"})
    config.update(types=s.types,classes=classes)
    try:
        for name in req.models:
            started = time.time()
            job["model"] = name
            warnings = set()
            row = dict(id=uuid.uuid4().hex,time=started,model=name,method=req.method,k=req.k,
                       target=s.target,task=s.split.task,positive=req.positive,folds=len(folds),seed=42,
                       dataset=s.dataset,params={},scores=[],selected=[],mean={},std={})
            stage = "Model unavailable or incompatible"
            try:
                model = estimator(name,bool(classes),req)
                row["params"] = {k:str(v) for k,v in model.get_params().items()}
                key = [s.dataset,s.target,s.split.task,s.types,req.choices,classes,name,row["params"],
                       [train.index[val].tolist() for _,val in folds]]
                row["group"] = hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]
                for fit,val in folds:
                    part = replace(s.split,train=train.iloc[fit],test=train.iloc[val])
                    stage = "Check preprocessing and feature settings"
                    result,_ = features.prepare(s,req,part)
                    a,b = result.train,result.test
                    if classes:
                        codes = {c:i for i,c in enumerate(classes)}
                        y = a[s.target].astype(str).map(codes).to_numpy()
                        truth = b[s.target].astype(str).map(codes).to_numpy()
                        if len(set(y)) != len(classes):
                            raise ValueError("A training fold lost a class after row removal.")
                    else:
                        y,truth = a[s.target].astype(float),b[s.target].astype(float)
                    features.select(result,s.target,s.split.task,req.method,req.k)
                    X = features.matrix(result.train.drop(columns=s.target))
                    V = features.matrix(result.test.drop(columns=s.target))
                    row["selected"].append(X.columns.tolist())
                    if name=="knn" and req.neighbors>len(X):
                        raise ValueError("Reduce neighbors below the training fold size.")
                    if name in ("linear","logistic","knn"):
                        scaler = StandardScaler().fit(X)
                        X,V = scaler.transform(X),scaler.transform(V)
                    stage = "Model fitting or scoring failed"
                    model.fit(np.asarray(X),y)
                    scores = score(model,np.asarray(V),np.asarray(truth),classes,warnings)
                    if not all(np.isfinite(v) for v in scores.values()):
                        raise ValueError("Invalid scores.")
                    row["scores"].append(scores)
                    job["progress"] += 1
                for metric in scores:
                    values = [d[metric] for d in row["scores"]]
                    row["mean"][metric],row["std"][metric] = float(np.mean(values)),float(np.std(values))
            except Exception as exc:
                row.setdefault("group","failed")
                row["error"] = str(exc)[:300] if isinstance(exc,ValueError) and stage.startswith("Check") else stage
            row.update(seconds=round(time.time()-started,3),warnings=sorted(warnings))
            tracking.save(s,row,config)
            job["rows"] = job["rows"]+[row]
            job["progress"] = len(job["rows"])*len(folds)
    except Exception:
        job["error"] = "Comparison interrupted. Review the configuration."
    finally:
        job["running"] = False
