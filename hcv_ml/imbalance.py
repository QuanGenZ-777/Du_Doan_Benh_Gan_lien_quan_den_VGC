"""Lấy mẫu và trọng số tùy chọn cho nghiên cứu trên phần học."""
import numpy as np


from hcv_ml.gan_ml import MODELS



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


