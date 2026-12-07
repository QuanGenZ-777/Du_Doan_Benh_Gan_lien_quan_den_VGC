"""So sánh ghép cặp trên đúng split và fold đã lưu trong lần nghiên cứu đầu."""
import json
import hashlib

import numpy as np
import pandas as pd

from hcv_ml.gan_ml import MODELS
from hcv_ml.hcv_data import DATA, OUT, Preprocessor, prepare, metrics


def oversample_indices(y, ratio, seed):
    # Giữ toàn bộ mẫu gốc; chỉ bổ sung bản sao đến tỷ lệ mục tiêu.
    rng = np.random.default_rng(seed)
    target = round(np.bincount(y).max() * ratio)
    indices = [np.arange(len(y))]
    for label in range(4):
        group = np.flatnonzero(y == label)
        if len(group) < target:
            indices.append(rng.choice(group, target - len(group), replace=True))
    return np.concatenate(indices)


def oversample(X, y, ratio, seed):
    idx = oversample_indices(y, ratio, seed)
    return X[idx], y[idx]


def fit_variant(name, params, method, X, y, seed):
    params = params.copy()
    if name != "knn":
        params["balanced"] = method in ("class_weight", "balanced_bootstrap")
    if method.startswith("ros_"):
        X, y = oversample(X, y, float(method[4:]), seed)
    return MODELS[name](**params).fit(X, y)


def study(out=OUT):
    info = json.loads((OUT/"initial"/"run_info.json").read_text(encoding="utf8"))
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == info["sha256"]
    X, y, ids = prepare(pd.read_csv(DATA))
    index = pd.Index(ids)
    train = index.get_indexer(info["train_csv_index"])
    test = index.get_indexer(info["test_csv_index"])
    assert sorted(np.r_[train,test]) == list(range(len(y)))
    validations = [index.get_indexer(v) for v in info["validation_csv_indices"]]
    assert sorted(np.concatenate(validations)) == sorted(train)
    trials, comparisons = [], []
    for name in MODELS:
        params = info["best"][name]["params"]
        initial = "balanced_bootstrap" if name == "random_forest" else "original"
        methods = ["original", "ros_0.15", "ros_0.35", "ros_1.0"]
        if name == "logistic_regression":
            methods.append("class_weight")
        if name == "random_forest":
            methods.append("balanced_bootstrap")
        for method in methods:
            scores = []
            for i, val in enumerate(validations):
                fit = train[~np.isin(train, val)]
                # Lần đầu dùng setdiff1d trên vị trí tương đối trong train.
                prep = Preprocessor().fit(X[fit])
                model = fit_variant(name, params, method, prep.transform(X[fit]), y[fit], 42+i)
                scores.append(metrics(y[val], model.predict(prep.transform(X[val]))))
            f1 = [s["macro_f1"] for s in scores]
            trials.append(dict(model=name, method=method, folds=scores,
                               mean=float(np.mean(f1)), sd=float(np.std(f1))))
        options = [t for t in trials if t["model"] == name]
        best = max(options, key=lambda t: (t["mean"], t["method"] == initial))
        # Chốt ứng viên bằng CV. Test chỉ mô tả kết quả sau quyết định.
        for method in dict.fromkeys(["original", initial, best["method"]]):
            trial = next(t for t in options if t["method"] == method)
            prep = Preprocessor().fit(X[train])
            model = fit_variant(name, params, method, prep.transform(X[train]), y[train], 42)
            result = metrics(y[test], model.predict(prep.transform(X[test])))
            comparisons.append(dict(model=name, method=method, initial=method==initial,
                                    winner=method==best["method"], mean=trial["mean"],
                                    sd=trial["sd"], **result))
    (out/"imbalance.json").write_text(json.dumps(dict(trials=trials, comparisons=comparisons),
                                                 indent=2), encoding="utf8")
    return pd.DataFrame(comparisons)


def main():
    print(study().drop(columns=["precision","f1","support"]).to_string(index=False))


if __name__ == "__main__":
    main()
