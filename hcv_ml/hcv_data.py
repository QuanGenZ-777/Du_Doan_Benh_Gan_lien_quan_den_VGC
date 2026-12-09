from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "HCV-Egy-Data.csv"
OUT = ROOT / "artifacts" / "egyptian"
VERSION = "uci503-week1-v1"
TARGET = "Baselinehistological staging"
from .labels import ENCODE, LABELS, SHORT
DISCLAIMER = "Mô hình nghiên cứu trên bệnh nhân HCV Ai Cập. Kết quả không thay thế đánh giá mô bệnh học hoặc chẩn đoán y khoa."
BASIC = ["Age", "Gender", "BMI", "WBC", "RBC", "HGB", "Plat", "AST 1", "ALT 1", "RNA Base"]
SYMPTOMS = ["Fever", "Nausea/Vomiting", "Headache", "Diarrhea", "Fatigue & generalized bone ache", "Jaundice", "Epigastric pain"]
FEATURES = BASIC + SYMPTOMS
GROUPS = {"A": BASIC, "B": FEATURES}
BINARY = {"Gender", *SYMPTOMS}
FIELD_NAMES = dict(zip(FEATURES, ["Tuổi (năm)", "Giới tính", "Chỉ số khối cơ thể", "Bạch cầu", "Hồng cầu", "Huyết sắc tố", "Tiểu cầu", "AST tuần 1", "ALT tuần 1", "RNA ban đầu", "Sốt", "Buồn nôn hoặc nôn", "Đau đầu", "Tiêu chảy", "Mệt mỏi và đau nhức xương", "Vàng da", "Đau thượng vị"]))


def normalize(raw):
    return raw.rename(columns=lambda c: c.strip().replace("Nausea/Vomting", "Nausea/Vomiting"))


def read_data():
    return normalize(pd.read_csv(DATA))


def prepare(raw, features=FEATURES):
    frame = normalize(raw)
    if not frame[TARGET].isin(ENCODE).all():
        raise ValueError("Giai đoạn ngoài miền 1–4")
    for key in BINARY.intersection(features):
        if not frame[key].dropna().isin([1, 2]).all():
            raise ValueError(f"Mã không hợp lệ: {key}")
    frame = frame.drop_duplicates()
    X = frame[features].to_numpy(dtype=float)
    if np.isinf(X).any():
        raise ValueError("Dữ liệu chứa vô cực")
    return X, frame[TARGET].map(ENCODE).to_numpy(int), frame.index.to_numpy()


def split(y, seed=42):
    rng = np.random.default_rng(seed)
    train, test = [], []
    quotas = np.bincount(y, minlength=4) * .2
    sizes = np.floor(quotas).astype(int)
    remainder = round(len(y)*.2) - sizes.sum()
    sizes[np.argsort(-(quotas-sizes), kind="stable")[:remainder]] += 1
    for c in range(4):
        ids = rng.permutation(np.flatnonzero(y == c))
        n = max(1, sizes[c])
        if n >= len(ids):
            raise ValueError("Thiếu mẫu để chia phân tầng")
        test.extend(ids[:n])
        train.extend(ids[n:])
    return rng.permutation(train), rng.permutation(test)


def folds(y, seed=42):
    rng = np.random.default_rng(seed)
    k = min(5, int(np.bincount(y, minlength=4).min()))
    if k < 2:
        raise ValueError("Thiếu mẫu để kiểm định chéo")
    groups = [np.array_split(rng.permutation(np.flatnonzero(y == c)), k) for c in range(4)]
    for parts in zip(*groups):
        val = np.concatenate(parts)
        yield np.setdiff1d(np.arange(len(y)), val), val


class Preprocessor:
    def __init__(self, features=None):
        self.features = list(features or [])

    def fit(self, X):
        if np.isnan(X).all(axis=0).any():
            raise ValueError("Train có cột trống hoàn toàn")
        self.fill = np.nanmedian(X, axis=0)
        for j, key in enumerate(self.features):
            if key in BINARY:
                values = X[:, j]
                self.fill[j] = np.bincount(values[np.isfinite(values)].astype(int)).argmax()
        filled = np.where(np.isnan(X), self.fill, X)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0)
        self.std[self.std == 0] = 1
        self.low, self.high = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        return self

    def transform(self, X):
        return (np.where(np.isnan(X), self.fill, X) - self.mean) / self.std


def metrics(y, pred):
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (y, pred), 1)
    # Hàng là lớp thật, cột là lớp dự đoán. Đường chéo đếm số đúng từng lớp.
    true_positive = cm.diagonal()
    predicted_count = cm.sum(axis=0)
    support = cm.sum(axis=1)
    precision = true_positive / np.maximum(predicted_count, 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2 * true_positive / np.maximum(support + predicted_count, 1)
    return dict(stage_mae=float(np.mean(np.abs(np.asarray(y)-pred))), adjacent_accuracy=float(np.mean(np.abs(np.asarray(y)-pred)<=1)), accuracy=float(cm.trace()/cm.sum()), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), balanced_accuracy=float(recall.mean()),
                macro_f1=float(f1.mean()), weighted_f1=float(np.average(f1, weights=support)),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                support=support.tolist(), confusion_matrix=cm.tolist())
