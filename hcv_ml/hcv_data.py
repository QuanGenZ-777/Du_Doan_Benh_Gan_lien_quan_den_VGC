from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hcv_data.csv"
OUT = ROOT / "artifacts"
FEATURES = "Age Sex ALB ALP ALT AST BIL CHE CHOL CREA GGT PROT".split()
TARGET = {"0=Blood Donor": 0, "1=Hepatitis": 1, "2=Fibrosis": 2, "3=Cirrhosis": 3}
SUSPECT = "0s=suspect Blood Donor"
SEX = {"f": 0, "m": 1}
LABELS = ["Không phát hiện dấu hiệu bệnh gan liên quan đến HCV theo mô hình",
          "Dự đoán viêm gan", "Dự đoán xơ hóa gan", "Dự đoán xơ gan"]
SHORT = ["Hiến máu", "Viêm gan", "Xơ hóa gan", "Xơ gan"]
DISCLAIMER = "Kết quả được dự đoán bằng mô hình Machine Learning, chỉ phục vụ mục đích nghiên cứu và không thay thế chẩn đoán y khoa."


def prepare(raw):
    if not raw.Category.isin([*TARGET, SUSPECT]).all():
        raise ValueError("Nhãn Category ngoài hợp đồng dữ liệu")
    df = raw.loc[raw.Category != SUSPECT, [*FEATURES, "Category"]].copy()
    if not df.Sex.dropna().isin(SEX).all():
        raise ValueError("Sex không hợp lệ")
    df["Sex"] = df.Sex.map(SEX)
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric)
    df = df.drop_duplicates()
    if df.duplicated(FEATURES).any():
        raise ValueError("Cùng đặc trưng nhưng có nhãn mâu thuẫn")
    X = df[FEATURES].to_numpy(dtype=float)
    if np.isinf(X).any():
        raise ValueError("Dữ liệu chứa vô cực")
    return X, df.Category.map(TARGET).to_numpy(int), df.index.to_numpy()


def split(y, seed=42):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for c in range(4):
        ids = rng.permutation(np.flatnonzero(y == c))
        n = max(1, round(len(ids) * .2))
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
    def fit(self, X):
        if np.isnan(X).all(axis=0).any():
            raise ValueError("Train có cột trống hoàn toàn")
        self.fill = np.nanmedian(X, axis=0)
        # Sex điền bằng mode; nếu hòa thì chọn mã nhỏ hơn.
        sex = X[:, 1]
        self.fill[1] = np.bincount(sex[np.isfinite(sex)].astype(int)).argmax()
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
    return dict(accuracy=float(cm.trace()/cm.sum()), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), balanced_accuracy=float(recall.mean()),
                macro_f1=float(f1.mean()), weighted_f1=float(np.average(f1, weights=support)),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                support=support.tolist(), confusion_matrix=cm.tolist())
