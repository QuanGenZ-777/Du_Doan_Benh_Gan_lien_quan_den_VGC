"""Ba thuật toán dùng chung cho notebook, CLI và Flask."""
import numpy as np


class Classifier:
    def training_data(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        if X.ndim != 2 or not X.size or not np.isfinite(X).all():
            raise ValueError("X phải là ma trận hữu hạn")
        if y.shape != (len(X),) or not np.isin(y, range(4)).all():
            raise ValueError("y phải có một nhãn 0–3 cho mỗi mẫu")
        self.width = X.shape[1]
        return X, y.astype(int)

    def inputs(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.width or not np.isfinite(X).all():
            raise ValueError("Dữ liệu dự đoán sai kích thước hoặc không hữu hạn")
        return X

    def predict(self, X):
        # argmax chọn nhãn nhỏ nhất khi bằng điểm.
        return self.predict_proba(X).argmax(axis=1)


class KNN(Classifier):
    def __init__(self, k=5, weighted=False):
        self.k, self.weighted = k, weighted

    def fit(self, X, y):
        self.X, self.y = self.training_data(X, y)
        if type(self.k) is not int or not 1 <= self.k <= len(self.y):
            raise ValueError("k phải là số nguyên từ 1 đến số mẫu train")
        return self

    def predict_proba(self, X):
        scores = []
        for row in self.inputs(X):
            distance = np.linalg.norm(self.X - row, axis=1)
            nearest = np.argsort(distance, kind="stable")[:self.k]
            d = distance[nearest]
            weights = np.ones(len(d))
            if self.weighted:
                weights = (d == 0).astype(float) if np.any(d == 0) else 1 / d
            votes = np.bincount(self.y[nearest], weights, minlength=4)
            scores.append(votes / votes.sum())
        return np.asarray(scores).reshape(-1, 4)


class LogisticOvR(Classifier):
    def __init__(self, rate=.05, iterations=1000, balanced=False, l2=.001):
        self.rate, self.iterations = rate, iterations
        self.balanced, self.l2 = balanced, l2

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def training_steps(self, X, y):
        """Phát các phép tính theo thứ tự để notebook có thể minh họa từng bước."""
        X, y = self.training_data(X, y)
        target = np.eye(4)[y]
        weights = np.ones(len(y))
        if self.balanced:
            weights = 1 / np.bincount(y)[y]
        weights /= weights.sum()
        self.w, self.b = np.zeros((self.width, 4)), np.zeros(4)
        self.loss = []
        for epoch in range(1, self.iterations + 1):
            p = self.sigmoid(X @ self.w + self.b)
            yield epoch, 'p = self.sigmoid(X @ self.w + self.b)'
            safe = np.clip(p, 1e-12, 1-1e-12)
            bce = -(target*np.log(safe) + (1-target)*np.log1p(-safe))
            self.loss.append(float((weights @ bce).sum() + self.l2*(self.w**2).sum()/2))
            yield epoch, 'self.loss.append(float((weights @ bce).sum() + self.l2*(self.w**2).sum()/2))'
            # Mỗi cột gradient tương ứng một bài toán nhị phân.
            error = weights[:, None] * (p - target)
            yield epoch, 'error = weights[:, None] * (p - target)'
            self.w -= self.rate * (X.T @ error + self.l2*self.w)
            yield epoch, 'self.w -= self.rate * (X.T @ error + self.l2*self.w)'
            self.b -= self.rate * error.sum(axis=0)
            yield epoch, 'self.b -= self.rate * error.sum(axis=0)'
        if not np.isfinite(self.loss).all():
            raise ArithmeticError("Loss không hữu hạn")

    def fit(self, X, y):
        for _ in self.training_steps(X, y):
            pass
        return self

    def predict_proba(self, X):
        return self.sigmoid(self.inputs(X) @ self.w + self.b)


class RandomForest(Classifier):
    def __init__(self, n_estimators=50, max_depth=5, min_samples_leaf=1,
                 min_samples_split=2, balanced=False, seed=42, max_features=None):
        self.max_features = max_features
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_leaf, self.min_samples_split = min_samples_leaf, min_samples_split
        self.balanced, self.seed = balanced, seed

    def grow(self, X, y, depth, rng):
        counts = np.bincount(y, minlength=4)
        leaf = {"counts": counts.tolist()}
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.count_nonzero(counts) == 1:
            return leaf
        # Tại mỗi nút, duyệt ngưỡng giữa hai giá trị khác nhau trên sqrt(d) cột.
        n = len(y)
        left_n = np.arange(1, n)
        right_n = n - left_n
        best_gain, best = 1e-12, None
        parent_purity = (counts**2).sum() / n**2
        n_features = self.max_features or max(1, int(np.sqrt(self.width)))
        for j in rng.choice(self.width, n_features, replace=False):
            order = np.argsort(X[:, j])
            values = X[order, j]
            valid = (values[:-1] < values[1:]) & (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            if not valid.any():
                continue
            left = np.eye(4)[y[order]].cumsum(axis=0)[:-1]
            right = counts - left
            # Gini cha trừ bình quân Gini hai nhánh, rút gọn phần hằng số.
            # Độ thuần = tổng bình phương tỷ lệ lớp; Gini = 1 - độ thuần.
            # Mỗi hàng chứa số mẫu từng lớp tại một ngưỡng đang xét.
            left_term = (left**2).sum(axis=1) / left_n
            right_term = (right**2).sum(axis=1) / right_n
            children_purity = (left_term + right_term) / n
            gain = children_purity - parent_purity
            i = np.argmax(np.where(valid, gain, -np.inf))
            if gain[i] > best_gain:
                best_gain = gain[i]
                best = int(j), (values[i] + values[i+1])/2
        if best is None:
            return leaf
        j, threshold = best
        mask = X[:, j] <= threshold
        return {"feature": j, "threshold": threshold,
                "left": self.grow(X[mask], y[mask], depth+1, rng),
                "right": self.grow(X[~mask], y[~mask], depth+1, rng)}

    def fit(self, X, y):
        X, y = self.training_data(X, y)
        rng = np.random.default_rng(self.seed)
        prob = None
        if self.balanced:
            prob = 1 / np.bincount(y)[y]
            prob /= prob.sum()
        self.trees = []
        for _ in range(self.n_estimators):
            sample = rng.choice(len(y), len(y), replace=True, p=prob)
            self.trees.append(self.grow(X[sample], y[sample], 0, rng))
        return self

    @staticmethod
    def tree_vote(node, row):
        while "feature" in node:
            side = "left" if row[node["feature"]] <= node["threshold"] else "right"
            node = node[side]
        return np.argmax(node["counts"])

    def predict_proba(self, X):
        votes = [[self.tree_vote(tree, row) for tree in self.trees] for row in self.inputs(X)]
        return np.asarray([np.bincount(v, minlength=4)/len(v) for v in votes]).reshape(-1, 4)


MODELS = {"knn": KNN, "logistic_regression": LogisticOvR, "random_forest": RandomForest}

MODEL_NAMES = {"knn": "KNN", "logistic_regression": "Logistic Regression (OvR)", "random_forest": "Random Forest"}
