"""Train six educational classifiers using only Python's csv/math/random/json.

Run this file beside Dataset1_ILPD.csv and Dataset2_HCV_Egyptian.csv.
It writes a self-contained dashboard.html with embedded model data.
"""

import csv
import json
import math
import random


SEED = 42
ILPD_FILE = "Dataset1_ILPD.csv"
HCV_FILE = "Dataset2_HCV_Egyptian.csv"
OUTPUT_FILE = "dashboard.html"

ILPD_FEATURES = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
    "Albumin_and_Globulin_Ratio",
]
ILPD_LABEL_NAMES = {"1": "Mắc bệnh gan", "2": "Không mắc bệnh gan"}
HCV_TARGET = "Baselinehistological staging"
HCV_LABEL_NAMES = {
    "1": "F1 - Xơ hóa khoảng cửa",
    "2": "F2 - Ít vách ngăn",
    "3": "F3 - Nhiều vách ngăn",
    "4": "F4 - Xơ gan",
}
HCV_CATEGORICAL_FEATURES = [
    "Gender", "Fever", "Nausea/Vomting", "Headache", "Diarrhea",
    "Fatigue & generalized bone ache", "Jaundice", "Epigastric pain",
]
MODEL_NAMES = [
    ("logistic_regression", "Hồi quy Logistic"),
    ("knn", "K láng giềng gần nhất (k=7)"),
    ("random_forest", "Rừng ngẫu nhiên"),
]
FEATURE_LABELS = {
    "Age": "Tuổi",
    "Gender": "Giới tính",
    "Total_Bilirubin": "Bilirubin toàn phần",
    "Direct_Bilirubin": "Bilirubin trực tiếp",
    "Alkaline_Phosphotase": "Phosphatase kiềm (ALP)",
    "Alamine_Aminotransferase": "Alanine aminotransferase (ALT)",
    "Aspartate_Aminotransferase": "Aspartate aminotransferase (AST)",
    "Total_Protiens": "Tổng protein",
    "Albumin": "Albumin",
    "Albumin_and_Globulin_Ratio": "Tỷ lệ Albumin/Globulin (A/G)",
    "BMI": "Chỉ số khối cơ thể (BMI)",
    "Fever": "Sốt",
    "Nausea/Vomting": "Buồn nôn / nôn",
    "Headache": "Đau đầu",
    "Diarrhea": "Tiêu chảy",
    "Fatigue & generalized bone ache": "Mệt mỏi / đau nhức xương",
    "Jaundice": "Vàng da",
    "Epigastric pain": "Đau vùng thượng vị",
    "WBC": "Bạch cầu (WBC)",
    "RBC": "Hồng cầu (RBC)",
    "HGB": "Hemoglobin (HGB)",
    "Plat": "Tiểu cầu (PLT)",
    "AST 1": "AST (tuần 1)",
    "ALT 1": "ALT (tuần 1)",
    "ALT4": "ALT (tuần 4)",
    "ALT 12": "ALT (tuần 12)",
    "ALT 24": "ALT (tuần 24)",
    "ALT 36": "ALT (tuần 36)",
    "ALT 48": "ALT (tuần 48)",
    "ALT after 24 w": "ALT sau 24 tuần",
    "RNA Base": "RNA ban đầu",
    "RNA 4": "RNA tuần 4",
    "RNA 12": "RNA tuần 12",
    "RNA EOT": "RNA cuối điều trị",
    "RNA EF": "RNA sau điều trị (EF)",
    "Baseline histological Grading": "Điểm mô học ban đầu",
}


def class_order(labels):
    return sorted(set(labels), key=lambda label: float(label))


def read_ilpd(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    if len(rows) != 583:
        raise ValueError("ILPD requires 583 headerless rows; found {}".format(len(rows)))
    if any(len(row) != 11 for row in rows):
        raise ValueError("Every ILPD row must have exactly 11 columns")

    observed_ratios = [float(row[9]) for row in rows if row[9].strip()]
    observed_ratios.sort()
    middle = len(observed_ratios) // 2
    if len(observed_ratios) % 2:
        ratio_median = observed_ratios[middle]
    else:
        ratio_median = (observed_ratios[middle - 1] + observed_ratios[middle]) / 2.0

    features, labels = [], []
    for row_number, row in enumerate(rows, 1):
        gender = row[1].strip().lower()
        if gender not in ("male", "female"):
            raise ValueError("Invalid ILPD gender on row {}".format(row_number))
        values = []
        for column, raw in enumerate(row[:10]):
            raw = raw.strip()
            if column == 1:
                values.append(1.0 if gender == "male" else 0.0)
            elif column == 9 and not raw:
                values.append(ratio_median)
            else:
                values.append(float(raw))
        label = row[10].strip()
        if label not in ILPD_LABEL_NAMES:
            raise ValueError("Unexpected ILPD label on row {}".format(row_number))
        features.append(values)
        labels.append(label)
    if len(observed_ratios) != 579:
        raise ValueError("Expected 4 missing ILPD ratios; found {}".format(
            len(rows) - len(observed_ratios)
        ))
    return ILPD_FEATURES[:], features, labels, ratio_median


def read_hcv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("HCV CSV must have a header")
        columns = {name.strip(): name for name in reader.fieldnames}
        if HCV_TARGET not in columns:
            raise ValueError("Missing HCV target column: " + HCV_TARGET)
        target_column = columns[HCV_TARGET]
        feature_columns = [column for column in reader.fieldnames if column != target_column]
        feature_names = [column.strip() for column in feature_columns]
        features, labels = [], []
        for row_number, row in enumerate(reader, 2):
            values = []
            for column in feature_columns:
                raw = (row.get(column) or "").strip()
                if not raw:
                    raise ValueError(
                        "Missing HCV value at row {}, column {}".format(
                            row_number, column.strip()
                        )
                    )
                values.append(float(raw))
            label = (row.get(target_column) or "").strip()
            if label not in HCV_LABEL_NAMES:
                raise ValueError("Unexpected HCV stage at row {}".format(row_number))
            features.append(values)
            labels.append(label)
    if len(features) != 1385 or len(feature_names) != 28:
        raise ValueError("Expected 1,385 HCV samples and 28 features")
    return feature_names, features, labels


def stratified_split(features, labels, test_fraction=0.2, seed=SEED):
    if len(features) != len(labels) or not features:
        raise ValueError("Features and labels must be non-empty and aligned")
    groups = {}
    for index, label in enumerate(labels):
        if label not in groups:
            groups[label] = []
        groups[label].append(index)
    rng = random.Random(seed)
    train_indices, test_indices = [], []
    for label in class_order(labels):
        indices = groups[label][:]
        rng.shuffle(indices)
        test_size = max(1, int(round(len(indices) * test_fraction)))
        if test_size >= len(indices):
            raise ValueError("Each class requires at least two samples")
        test_indices.extend(indices[:test_size])
        train_indices.extend(indices[test_size:])
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return (
        [features[index][:] for index in train_indices],
        [labels[index] for index in train_indices],
        [features[index][:] for index in test_indices],
        [labels[index] for index in test_indices],
    )


class StandardScaler:
    def __init__(self):
        self.mean = []
        self.std = []

    def fit(self, features):
        if not features:
            raise ValueError("Cannot fit scaler on empty data")
        width = len(features[0])
        self.mean, self.std = [], []
        for column in range(width):
            mean = sum(row[column] for row in features) / len(features)
            variance = sum((row[column] - mean) ** 2 for row in features) / len(features)
            standard_deviation = math.sqrt(variance)
            self.mean.append(mean)
            self.std.append(standard_deviation if standard_deviation else 1.0)
        return self

    def transform_one(self, row):
        if len(row) != len(self.mean):
            raise ValueError("Feature count does not match scaler")
        return [(value - mean) / std for value, mean, std in
                zip(row, self.mean, self.std)]

    def transform(self, features):
        return [self.transform_one(row) for row in features]


class LogisticRegression:
    def __init__(self, learning_rate=0.08, epochs=300, l2=0.001):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.classes = []
        self.weights = []
        self.biases = []

    @staticmethod
    def softmax(scores):
        maximum = max(scores)
        exp_scores = [math.exp(score - maximum) for score in scores]
        denominator = sum(exp_scores)
        return [value / denominator for value in exp_scores]

    def fit(self, features, labels):
        self.classes = class_order(labels)
        class_indices = {label: index for index, label in enumerate(self.classes)}
        class_count, feature_count = len(self.classes), len(features[0])
        self.weights = [[0.0] * feature_count for _ in range(class_count)]
        self.biases = [0.0] * class_count
        sample_count = float(len(features))

        for _ in range(self.epochs):
            weight_gradient = [[0.0] * feature_count for _ in range(class_count)]
            bias_gradient = [0.0] * class_count
            for row, label in zip(features, labels):
                scores = [
                    self.biases[class_index] + sum(
                        weight * value for weight, value in
                        zip(self.weights[class_index], row)
                    )
                    for class_index in range(class_count)
                ]
                probabilities = self.softmax(scores)
                actual_index = class_indices[label]
                for class_index in range(class_count):
                    # Cross-entropy gradient: p_k - 1[y=k].
                    error = probabilities[class_index] - (
                        1.0 if class_index == actual_index else 0.0
                    )
                    bias_gradient[class_index] += error
                    for feature_index, value in enumerate(row):
                        weight_gradient[class_index][feature_index] += error * value
            for class_index in range(class_count):
                # L2 penalty applies to weights, not the intercept.
                self.biases[class_index] -= (
                    self.learning_rate * bias_gradient[class_index] / sample_count
                )
                for feature_index in range(feature_count):
                    gradient = weight_gradient[class_index][feature_index] / sample_count
                    gradient += self.l2 * self.weights[class_index][feature_index]
                    self.weights[class_index][feature_index] -= (
                        self.learning_rate * gradient
                    )
        return self

    def predict_proba_one(self, row):
        scores = [
            self.biases[class_index] + sum(
                weight * value for weight, value in
                zip(self.weights[class_index], row)
            )
            for class_index in range(len(self.classes))
        ]
        return self.softmax(scores)

    def to_dict(self):
        return {"classes": self.classes, "weights": self.weights, "biases": self.biases}


class KNearestNeighbors:
    def __init__(self, k=7):
        self.k = k
        self.features, self.labels, self.classes = [], [], []

    def fit(self, features, labels):
        if self.k > len(features):
            raise ValueError("K must not exceed the training sample count")
        self.features = [row[:] for row in features]
        self.labels = labels[:]
        self.classes = class_order(labels)
        return self

    def predict_proba_one(self, row):
        distances = []
        for index, train_row in enumerate(self.features):
            # Squared Euclidean distance; square root is unnecessary for ranking.
            distance = sum((value - train_row[column]) ** 2
                           for column, value in enumerate(row))
            distances.append((distance, index))
        nearest = sorted(distances, key=lambda pair: (pair[0], pair[1]))[:self.k]
        votes = {label: 0 for label in self.classes}
        for _, index in nearest:
            votes[self.labels[index]] += 1
        return [votes[label] / float(self.k) for label in self.classes]

    def to_dict(self):
        return {"k": self.k, "features": self.features, "labels": self.labels}


def gini_impurity(labels, classes):
    counts = {label: 0 for label in classes}
    for label in labels:
        counts[label] += 1
    return 1.0 - sum((count / float(len(labels))) ** 2 for count in counts.values())


class RandomForest:
    def __init__(self, n_trees=15, max_depth=5, min_samples_leaf=2, seed=SEED):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.classes = []
        self.trees = []
        self.feature_count = 0
        self.feature_importance = []
        self.split_counts = []

    def _best_split(self, features, labels, indices, candidate_features):
        node_labels = [labels[index] for index in indices]
        parent_gini = gini_impurity(node_labels, self.classes)
        best_gain, best_split = 0.0, None
        for feature in candidate_features:
            ordered = sorted((features[index][feature], labels[index]) for index in indices)
            left_counts = {label: 0 for label in self.classes}
            right_counts = {label: node_labels.count(label) for label in self.classes}
            left_size, right_size = 0, len(indices)
            for position in range(len(ordered) - 1):
                value, label = ordered[position]
                left_counts[label] += 1
                right_counts[label] -= 1
                left_size += 1
                right_size -= 1
                next_value = ordered[position + 1][0]
                if value == next_value:
                    continue
                if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                    continue
                left_gini = 1.0 - sum(
                    (count / float(left_size)) ** 2 for count in left_counts.values()
                )
                right_gini = 1.0 - sum(
                    (count / float(right_size)) ** 2 for count in right_counts.values()
                )
                weighted_gini = (
                    left_size * left_gini + right_size * right_gini
                ) / float(len(indices))
                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, (value + next_value) / 2.0)
        return best_split

    def _build_tree(self, features, labels, indices, depth, rng):
        node_labels = [labels[index] for index in indices]
        counts = {label: 0 for label in self.classes}
        for label in node_labels:
            counts[label] += 1
        prediction = max(self.classes, key=lambda label: (
            counts[label], -self.classes.index(label)
        ))
        if (depth >= self.max_depth or len([v for v in counts.values() if v]) == 1 or
                len(indices) < 2 * self.min_samples_leaf):
            return {"prediction": prediction}

        candidate_count = max(1, int(math.sqrt(self.feature_count)))
        candidates = rng.sample(range(self.feature_count), candidate_count)
        split = self._best_split(features, labels, indices, candidates)
        if split is None:
            return {"prediction": prediction}
        feature, threshold = split
        left_indices = [i for i in indices if features[i][feature] <= threshold]
        right_indices = [i for i in indices if features[i][feature] > threshold]
        if not left_indices or not right_indices:
            return {"prediction": prediction}
        self.feature_importance[feature] += 1
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(features, labels, left_indices, depth + 1, rng),
            "right": self._build_tree(features, labels, right_indices, depth + 1, rng),
        }

    def fit(self, features, labels):
        self.classes = class_order(labels)
        self.feature_count = len(features[0])
        self.feature_importance = [0] * self.feature_count
        rng = random.Random(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            bootstrap = [rng.randrange(len(features)) for _ in range(len(features))]
            tree_rng = random.Random(rng.randrange(0, 2 ** 31))
            self.trees.append(self._build_tree(features, labels, bootstrap, 0, tree_rng))
        self.split_counts = self.feature_importance[:]
        total_splits = sum(self.split_counts)
        if total_splits:
            self.feature_importance = [
                count / float(total_splits) for count in self.split_counts
            ]
        return self

    @staticmethod
    def predict_tree(tree, row):
        node = tree
        while "prediction" not in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["prediction"]

    def predict_proba_one(self, row):
        votes = {label: 0 for label in self.classes}
        for tree in self.trees:
            votes[self.predict_tree(tree, row)] += 1
        return [votes[label] / float(len(self.trees)) for label in self.classes]

    def to_dict(self):
        return {"n_trees": self.n_trees, "trees": self.trees}


def evaluate(actual, predicted, labels):
    matrix = [[0 for _ in labels] for _ in labels]
    positions = {label: index for index, label in enumerate(labels)}
    for truth, guess in zip(actual, predicted):
        matrix[positions[truth]][positions[guess]] += 1
    precisions, recalls, f1s = [], [], []
    for index in range(len(labels)):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(len(labels))) - true_positive
        false_negative = sum(matrix[index]) - true_positive
        precision = true_positive / float(true_positive + false_positive) if (
            true_positive + false_positive
        ) else 0.0
        recall = true_positive / float(true_positive + false_negative) if (
            true_positive + false_negative
        ) else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (
            precision + recall
        ) else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    accuracy = sum(matrix[i][i] for i in range(len(labels))) / float(len(actual))
    return {
        "accuracy": accuracy,
        "precision": sum(precisions) / len(labels),
        "recall": sum(recalls) / len(labels),
        "f1": sum(f1s) / len(labels),
        "confusion_matrix": matrix,
        "class_labels": labels[:],
    }


def label_counts(labels, classes):
    counts = {label: 0 for label in classes}
    for label in labels:
        counts[label] += 1
    return counts


def round_for_html(value):
    return round(value, 2)


def build_dataset(dataset_name, feature_names, features, labels, label_names,
                  categorical_features):
    x_train, y_train, x_test, y_test = stratified_split(features, labels)
    scaler = StandardScaler().fit(x_train)
    scaled_train = scaler.transform(x_train)
    scaled_test = scaler.transform(x_test)
    classes = class_order(labels)
    models, metrics = {}, {}

    logistic = LogisticRegression().fit(scaled_train, y_train)
    logistic_predictions = [
        classes[max(range(len(classes)), key=lambda index: probability[index])]
        for probability in [logistic.predict_proba_one(row) for row in scaled_test]
    ]
    metrics["logistic_regression"] = evaluate(y_test, logistic_predictions, classes)
    models["logistic_regression"] = {
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "model": logistic.to_dict(),
    }

    knn = KNearestNeighbors(7).fit(scaled_train, y_train)
    knn_probabilities = [knn.predict_proba_one(row) for row in scaled_test]
    knn_predictions = [
        classes[max(range(len(classes)), key=lambda index: probability[index])]
        for probability in knn_probabilities
    ]
    metrics["knn"] = evaluate(y_test, knn_predictions, classes)
    models["knn"] = {
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "model": knn.to_dict(),
    }

    forest = RandomForest(15, 5, seed=SEED).fit(x_train, y_train)
    forest_probabilities = [forest.predict_proba_one(row) for row in x_test]
    forest_predictions = [
        classes[max(range(len(classes)), key=lambda index: probability[index])]
        for probability in forest_probabilities
    ]
    metrics["random_forest"] = evaluate(y_test, forest_predictions, classes)
    models["random_forest"] = {"model": forest.to_dict()}

    examples = {}
    for label in classes:
        for row, actual_label in zip(features, labels):
            if actual_label == label:
                examples[label] = row
                break

    return {
        "name": dataset_name,
        "features": feature_names,
        "feature_labels": {
            feature: FEATURE_LABELS.get(feature, feature) for feature in feature_names
        },
        "classes": classes,
        "label_names": label_names,
        "categorical_features": categorical_features,
        "distribution": label_counts(labels, classes),
        "split": {
            "train_size": len(x_train),
            "test_size": len(x_test),
            "test_distribution": label_counts(y_test, classes),
        },
        "models": models,
        "metrics": metrics,
        "feature_importance": {
            "values": forest.feature_importance,
            "split_counts": forest.split_counts,
        },
        "examples": examples,
    }


HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="description" content="Dashboard học thuật dự đoán bệnh gan và phân loại giai đoạn xơ hóa bằng sáu mô hình tự cài đặt.">
  <title>Dự đoán bệnh gan &amp; phân loại xơ hóa gan</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { background: #f5f7fb; }
    .tab-button[aria-selected="true"] { background: #0f766e; color: white; box-shadow: 0 7px 18px #0f766e33; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .chart-box { position: relative; min-height: 290px; }
    .metric-track { background: #e8edf3; border-radius: 9999px; height: 9px; overflow: hidden; }
    .metric-fill { height: 100%; border-radius: inherit; background: linear-gradient(90deg,#0f766e,#38bdf8); }
    input[type=number]::-webkit-inner-spin-button { opacity: 1; }
    .result-card { transition: transform .2s ease, box-shadow .2s ease; }
    .result-card:hover { transform: translateY(-2px); box-shadow: 0 12px 25px #0f172a12; }
  </style>
</head>
<body class="text-slate-800">
  <header class="bg-gradient-to-br from-slate-950 via-teal-950 to-cyan-900 text-white">
    <div class="mx-auto max-w-7xl px-4 pb-7 pt-8 sm:px-6 lg:px-8">
      <div class="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div class="mb-3 inline-flex rounded-full border border-white/20 bg-white/10 px-3 py-1 text-xs font-semibold tracking-wide text-teal-100">ĐỒ ÁN MACHINE LEARNING</div>
          <h1 class="max-w-4xl text-3xl font-black leading-tight sm:text-4xl">Dự đoán bệnh gan và phân loại giai đoạn xơ hóa gan</h1>
          <p class="mt-3 text-sm text-cyan-100 sm:text-base">1.968 mẫu dữ liệu • 6 mô hình Pure Code (Không dùng thư viện ML) • 2 chức năng độc lập</p>
        </div>
        <div class="rounded-2xl border border-white/15 bg-white/10 px-4 py-3 text-sm text-teal-50">
          <span class="font-bold">Hồi quy Logistic</span> · <span class="font-bold">K láng giềng (k=7)</span> · <span class="font-bold">Rừng ngẫu nhiên</span>
          <div class="mt-1 text-xs text-cyan-100">Python thuần huấn luyện · JavaScript thuần suy luận</div>
        </div>
      </div>
      <nav class="mt-7 grid grid-cols-2 gap-2 sm:grid-cols-4" role="tablist" aria-label="Điều hướng dashboard">
        <button class="tab-button rounded-xl px-3 py-3 text-left text-sm font-bold transition" role="tab" aria-selected="true" aria-controls="tab-overview" id="nav-overview">01 · Tổng quan &amp; Dữ liệu</button>
        <button class="tab-button rounded-xl px-3 py-3 text-left text-sm font-bold text-teal-50 transition hover:bg-white/10" role="tab" aria-selected="false" aria-controls="tab-evaluation" id="nav-evaluation">02 · Đánh giá 6 Mô hình</button>
        <button class="tab-button rounded-xl px-3 py-3 text-left text-sm font-bold text-teal-50 transition hover:bg-white/10" role="tab" aria-selected="false" aria-controls="tab-ilpd" id="nav-ilpd">03 · Dự đoán Bệnh gan</button>
        <button class="tab-button rounded-xl px-3 py-3 text-left text-sm font-bold text-teal-50 transition hover:bg-white/10" role="tab" aria-selected="false" aria-controls="tab-hcv" id="nav-hcv">04 · Xơ hóa gan F1–F4</button>
      </nav>
    </div>
  </header>

  <main class="mx-auto max-w-7xl px-4 py-7 sm:px-6 lg:px-8">
    <div class="mb-6 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950">
      <strong>Lưu ý học thuật:</strong> Dashboard minh họa thuật toán, không phải công cụ chẩn đoán. Không sử dụng kết quả cho quyết định y khoa.
    </div>

    <section class="tab-panel active space-y-6" role="tabpanel" id="tab-overview" aria-labelledby="nav-overview">
      <div class="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><div class="text-sm font-semibold text-slate-500">Tổng số mẫu</div><div class="mt-2 text-3xl font-black text-slate-900">1.968</div><div class="mt-1 text-xs text-slate-500">583 ILPD + 1.385 HCV Ai Cập</div></article>
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><div class="text-sm font-semibold text-slate-500">Mô hình huấn luyện</div><div class="mt-2 text-3xl font-black text-teal-700">6</div><div class="mt-1 text-xs text-slate-500">3 thuật toán × 2 bài toán riêng</div></article>
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><div class="text-sm font-semibold text-slate-500">Dataset 1 · ILPD</div><div class="mt-2 text-2xl font-black text-slate-900">Nhị phân</div><div class="mt-1 text-xs text-slate-500">Mắc bệnh / Không mắc bệnh</div></article>
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><div class="text-sm font-semibold text-slate-500">Dataset 2 · HCV</div><div class="mt-2 text-2xl font-black text-slate-900">Đa lớp F1–F4</div><div class="mt-1 text-xs text-slate-500">4 giai đoạn xơ hóa gan</div></article>
      </div>
      <div class="grid gap-6 xl:grid-cols-2">
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><h2 class="text-lg font-extrabold">Phân bố nhãn · ILPD</h2><p class="mb-3 text-sm text-slate-500">416 mắc bệnh và 167 không mắc bệnh trong tập dữ liệu.</p><div class="chart-box"><canvas id="chart-ilpd-distribution"></canvas></div></article>
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><h2 class="text-lg font-extrabold">Phân bố nhãn · HCV Ai Cập</h2><p class="mb-3 text-sm text-slate-500">Bốn giai đoạn xơ hóa có số lượng tương đối cân bằng.</p><div class="chart-box"><canvas id="chart-hcv-distribution"></canvas></div></article>
      </div>
      <article class="overflow-hidden rounded-2xl bg-white shadow-sm ring-1 ring-slate-200">
        <div class="border-b border-slate-100 px-5 py-4"><h2 class="text-lg font-extrabold">Quy trình tiền xử lý &amp; huấn luyện</h2><p class="text-sm text-slate-500">Cùng giá trị khởi tạo ngẫu nhiên 42 và cách chia phân tầng 80/20 cho từng bộ dữ liệu.</p></div>
        <div class="overflow-x-auto"><table class="w-full min-w-[700px] text-left text-sm"><thead class="bg-slate-50 text-xs uppercase tracking-wide text-slate-500"><tr><th class="px-5 py-3">Bước</th><th class="px-5 py-3">ILPD</th><th class="px-5 py-3">HCV Ai Cập</th></tr></thead><tbody class="divide-y divide-slate-100">
          <tr><td class="px-5 py-3 font-bold">Đọc dữ liệu</td><td class="px-5 py-3">Tệp CSV không tiêu đề, 10 đặc trưng + nhãn</td><td class="px-5 py-3">Tệp CSV có tiêu đề; làm sạch khoảng trắng tên cột, 28 đặc trưng + nhãn</td></tr>
          <tr><td class="px-5 py-3 font-bold">Thiếu dữ liệu / mã hóa</td><td class="px-5 py-3">Tỷ lệ A/G điền trung vị; Nam=1, Nữ=0</td><td class="px-5 py-3">Không có ô thiếu; giữ mã số gốc của biến phân loại</td></tr>
          <tr><td class="px-5 py-3 font-bold">Chia dữ liệu</td><td class="px-5 py-3" colspan="2">80% huấn luyện / 20% kiểm tra, phân tầng, seed=42</td></tr>
          <tr><td class="px-5 py-3 font-bold">Chuẩn hóa</td><td class="px-5 py-3" colspan="2">Chuẩn hóa theo trung bình và độ lệch chuẩn trên tập huấn luyện cho Hồi quy Logistic và K láng giềng; Rừng ngẫu nhiên dùng dữ liệu gốc</td></tr>
          <tr><td class="px-5 py-3 font-bold">Mô hình</td><td class="px-5 py-3" colspan="2">Hồi quy Logistic Softmax + L2; K láng giềng gần nhất k=7; Rừng ngẫu nhiên 15 cây, độ sâu tối đa 5, chỉ số Gini và lấy mẫu Bootstrap</td></tr>
        </tbody></table></div>
      </article>
    </section>

    <section class="tab-panel space-y-6" role="tabpanel" id="tab-evaluation" aria-labelledby="nav-evaluation">
      <div class="grid gap-6 xl:grid-cols-2">
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><h2 class="text-lg font-extrabold">So sánh mô hình · ILPD</h2><p class="mb-3 text-sm text-slate-500">Độ chính xác, độ chuẩn xác trung bình, độ bao phủ trung bình và F1 trung bình.</p><div class="chart-box"><canvas id="chart-metrics-ilpd"></canvas></div></article>
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><h2 class="text-lg font-extrabold">So sánh mô hình · HCV Ai Cập</h2><p class="mb-3 text-sm text-slate-500">Bốn chỉ số trung bình giữa các lớp.</p><div class="chart-box"><canvas id="chart-metrics-hcv"></canvas></div></article>
      </div>
      <div class="grid gap-6 xl:grid-cols-2">
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
          <div class="flex flex-wrap items-center justify-between gap-3"><div><h2 class="text-lg font-extrabold">Ma trận nhầm lẫn &amp; các chỉ số</h2><p class="text-sm text-slate-500">Hàng là nhãn thật, cột là nhãn dự đoán.</p></div><select id="confusion-select" class="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"></select></div>
          <div id="metric-bars" class="mt-5 space-y-4"></div>
          <div id="confusion-table" class="mt-6 overflow-x-auto"></div>
        </article>
        <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
          <div class="flex flex-wrap items-center justify-between gap-3"><div><h2 class="text-lg font-extrabold">Mức độ quan trọng của đặc trưng · Rừng ngẫu nhiên</h2><p class="text-sm text-slate-500">Tỷ lệ số lần đặc trưng được chọn để chia nút.</p></div><select id="importance-select" class="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"><option value="ilpd">ILPD</option><option value="hcv">HCV Ai Cập</option></select></div>
          <div class="chart-box mt-4"><canvas id="chart-importance"></canvas></div>
        </article>
      </div>
      <article class="rounded-2xl border border-cyan-200 bg-cyan-50 p-5 text-sm leading-6 text-slate-700">
        <h2 class="mb-2 text-lg font-extrabold text-cyan-950">Nhận xét chuyên môn</h2>
        <p><strong>ILPD mất cân bằng lớp:</strong> 416/583 mẫu (71,4%) thuộc lớp mắc bệnh, trong khi lớp không mắc bệnh chỉ có 167 mẫu. Độ chính xác có thể bị chi phối bởi lớp đa số; cần xem thêm F1 trung bình, độ bao phủ từng lớp và ma trận nhầm lẫn thay vì chỉ dựa vào độ chính xác.</p>
        <p class="mt-2"><strong>HCV gần ngẫu nhiên:</strong> Độ chính xác khoảng 22%–27%, gần mức 25% khi phân loại 4 lớp. Thí nghiệm giữ nguyên đầu vào số thô, chưa rời rạc hóa đặc trưng theo ngưỡng trong <code>Discretization-Criteria.csv</code>; các chỉ số có thang đo/phân phối rất khác nhau và giai đoạn mô học có thể chồng lấn với kết quả xét nghiệm. Vì vậy những mô hình cơ bản này khó tách lớp. Bảng tiêu chí cần được ánh xạ đúng biến/ngưỡng trong thí nghiệm riêng, không dùng thông tin tập kiểm tra để thiết kế quy tắc.</p>
      </article>
    </section>

    <section class="tab-panel space-y-6" role="tabpanel" id="tab-ilpd" aria-labelledby="nav-ilpd">
      <div class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200 sm:p-7">
        <div class="flex flex-col justify-between gap-3 sm:flex-row sm:items-start"><div><div class="text-xs font-bold uppercase tracking-widest text-teal-700">Chức năng 1 / 2</div><h2 class="mt-1 text-2xl font-black">Dự đoán bệnh gan · ILPD</h2><p class="mt-2 text-sm text-slate-500">Nhập 10 chỉ số xét nghiệm. Hồi quy Logistic và K láng giềng chuẩn hóa theo dữ liệu huấn luyện; Rừng ngẫu nhiên dùng giá trị gốc.</p></div><span class="rounded-full bg-teal-50 px-3 py-1 text-xs font-bold text-teal-800">2 lớp · 10 đặc trưng</span></div>
        <div class="my-5 flex flex-wrap gap-2"><button type="button" class="sample-button rounded-lg border border-teal-200 px-3 py-2 text-sm font-bold text-teal-800 hover:bg-teal-50" data-dataset="ilpd" data-label="1">Mẫu Bệnh nhân Gan</button><button type="button" class="sample-button rounded-lg border border-slate-300 px-3 py-2 text-sm font-bold text-slate-700 hover:bg-slate-50" data-dataset="ilpd" data-label="2">Mẫu Khỏe mạnh</button></div>
        <form id="form-ilpd"><div id="fields-ilpd" class="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"></div><div class="mt-6 flex flex-wrap items-center gap-3"><button class="rounded-xl bg-teal-700 px-5 py-3 font-bold text-white shadow-sm hover:bg-teal-800" type="submit">Chạy dự đoán 3 mô hình</button><span id="status-ilpd" class="text-sm text-slate-500" aria-live="polite"></span></div></form>
      </div>
      <div id="prediction-context-ilpd" class="rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-sm text-teal-950">Mẫu đang phân loại: nhập tay. Chọn nút mẫu để nạp một mẫu thật từ dữ liệu.</div>
      <div id="results-ilpd" class="grid gap-4 lg:grid-cols-3" aria-live="polite"></div>
    </section>

    <section class="tab-panel space-y-6" role="tabpanel" id="tab-hcv" aria-labelledby="nav-hcv">
      <div class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200 sm:p-7">
        <div class="flex flex-col justify-between gap-3 sm:flex-row sm:items-start"><div><div class="text-xs font-bold uppercase tracking-widest text-cyan-700">Chức năng 2 / 2</div><h2 class="mt-1 text-2xl font-black">Phân loại giai đoạn xơ hóa · HCV Ai Cập</h2><p class="mt-2 text-sm text-slate-500">Nhập 28 chỉ số lâm sàng/xét nghiệm. Giá trị số được làm tròn tối đa 2 chữ số thập phân.</p></div><span class="rounded-full bg-cyan-50 px-3 py-1 text-xs font-bold text-cyan-800">4 lớp · 28 đặc trưng</span></div>
        <div class="my-5 flex flex-wrap gap-2"><button type="button" class="sample-button rounded-lg border border-cyan-200 px-3 py-2 text-sm font-bold text-cyan-800 hover:bg-cyan-50" data-dataset="hcv" data-label="1">Mẫu F1</button><button type="button" class="sample-button rounded-lg border border-cyan-200 px-3 py-2 text-sm font-bold text-cyan-800 hover:bg-cyan-50" data-dataset="hcv" data-label="2">Mẫu F2</button><button type="button" class="sample-button rounded-lg border border-cyan-200 px-3 py-2 text-sm font-bold text-cyan-800 hover:bg-cyan-50" data-dataset="hcv" data-label="3">Mẫu F3</button><button type="button" class="sample-button rounded-lg border border-cyan-200 px-3 py-2 text-sm font-bold text-cyan-800 hover:bg-cyan-50" data-dataset="hcv" data-label="4">Mẫu F4</button></div>
        <form id="form-hcv"><div id="fields-hcv" class="grid gap-4 sm:grid-cols-2 lg:grid-cols-4"></div><div class="mt-6 flex flex-wrap items-center gap-3"><button class="rounded-xl bg-cyan-700 px-5 py-3 font-bold text-white shadow-sm hover:bg-cyan-800" type="submit">Phân loại giai đoạn bằng 3 mô hình</button><span id="status-hcv" class="text-sm text-slate-500" aria-live="polite"></span></div></form>
      </div>
      <div id="prediction-context-hcv" class="rounded-xl border border-cyan-200 bg-cyan-50 px-4 py-3 text-sm text-cyan-950">Mẫu đang phân loại: nhập tay. Chọn một nút F1–F4 để nạp mẫu thật từ dữ liệu.</div>
      <div id="results-hcv" class="grid gap-4 lg:grid-cols-3" aria-live="polite"></div>
      <article class="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200"><h3 class="text-lg font-extrabold">Kết quả dự đoán cho mẫu đang chọn</h3><p class="mb-3 text-sm text-slate-500">Mỗi nhóm F1–F4 là các khả năng của cùng một mẫu; ba màu tương ứng ba mô hình, không phải các mẫu khác nhau.</p><div class="chart-box"><canvas id="chart-hcv-prediction"></canvas></div></article>
    </section>

    <footer class="mt-8 border-t border-slate-200 py-5 text-center text-xs text-slate-500">Cài đặt phục vụ mục đích học thuật. Kết quả mô hình không thay thế chẩn đoán hoặc tư vấn của chuyên gia y tế.</footer>
  </main>
  <script>
    "use strict";
    const MODEL_DATA = __MODEL_DATA__;
    const MODEL_NAMES = [
      ["logistic_regression", "Hồi quy Logistic"],
      ["knn", "K láng giềng gần nhất (k=7)"],
      ["random_forest", "Rừng ngẫu nhiên"]
    ];
    const MODEL_LABELS = {
      logistic_regression: "Hồi quy Logistic",
      knn: "K láng giềng gần nhất (k=7)",
      random_forest: "Rừng ngẫu nhiên"
    };
    const COLORS = ["#0f766e", "#2563eb", "#f59e0b", "#dc2626"];
    const chartInstances = {};
    let activePredictionChart = null;
    const selectedExampleLabels = { ilpd: null, hcv: null };

    function dataset(id) { return MODEL_DATA.datasets[id]; }
    function metricValue(value) { return (100 * value).toFixed(2) + "%"; }

    function clearPredictions(id) {
      document.getElementById("results-" + id).replaceChildren();
      if (id === "hcv" && activePredictionChart) {
        activePredictionChart.destroy();
        activePredictionChart = null;
      }
    }

    function makeChart(canvasId, config) {
      const element = document.getElementById(canvasId);
      if (!element || typeof Chart === "undefined") return null;
      if (chartInstances[canvasId]) chartInstances[canvasId].destroy();
      chartInstances[canvasId] = new Chart(element, config);
      return chartInstances[canvasId];
    }

    function distributionChart(id, canvasId) {
      const data = dataset(id);
      const classes = data.classes;
      makeChart(canvasId, {
        type: "bar",
        data: {
          labels: classes.map(label => data.label_names[label]),
          datasets: [{ label: "Số mẫu", data: classes.map(label => data.distribution[label]),
            backgroundColor: classes.map((_, i) => COLORS[i]), borderRadius: 8, maxBarThickness: 70 }]
        },
        options: { responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
      });
    }

    function metricsChart(id, canvasId) {
      const data = dataset(id);
      const keys = ["accuracy", "precision", "recall", "f1"];
      const labels = ["Độ chính xác", "Độ chuẩn xác trung bình", "Độ bao phủ trung bình", "F1 trung bình"];
      makeChart(canvasId, {
        type: "bar",
        data: {
          labels: MODEL_NAMES.map(item => item[1]),
          datasets: keys.map((key, index) => ({
            label: labels[index],
            data: MODEL_NAMES.map(item => 100 * data.metrics[item[0]][key]),
            backgroundColor: COLORS[index], borderRadius: 5
          }))
        },
        options: { responsive: true, maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
          scales: { y: { beginAtZero: true, max: 100, ticks: { callback: value => value + "%" } } } }
      });
    }

    function fillConfusionSelect() {
      const select = document.getElementById("confusion-select");
      ["ilpd", "hcv"].forEach(id => MODEL_NAMES.forEach(([key, title]) => {
        const option = document.createElement("option");
        option.value = id + "|" + key;
        option.textContent = (id === "ilpd" ? "ILPD" : "HCV") + " · " + title;
        select.append(option);
      }));
      select.addEventListener("change", renderConfusion);
      renderConfusion();
    }

    function renderConfusion() {
      const parts = document.getElementById("confusion-select").value.split("|");
      const data = dataset(parts[0]);
      const metrics = data.metrics[parts[1]];
      const metricDefinitions = [
        ["Độ chính xác", metrics.accuracy], ["Độ đúng của dự đoán (Precision)", metrics.precision],
        ["Độ nhận diện lớp (Recall)", metrics.recall], ["F1 trung bình", metrics.f1]
      ];
      const bars = document.getElementById("metric-bars");
      bars.replaceChildren();
      metricDefinitions.forEach(([label, value]) => {
        const row = document.createElement("div");
        row.innerHTML = '<div class="mb-1 flex justify-between text-sm"><span class="font-semibold"></span><span class="font-bold tabular-nums"></span></div><div class="metric-track"><div class="metric-fill"></div></div>';
        row.querySelector("span").textContent = label;
        row.querySelectorAll("span")[1].textContent = metricValue(value);
        row.querySelector(".metric-fill").style.width = (value * 100) + "%";
        bars.append(row);
      });
      const matrix = metrics.confusion_matrix;
      const classLabels = metrics.class_labels;
      let html = '<table class="min-w-full border-collapse text-center text-xs"><thead><tr><th class="border border-slate-200 bg-slate-50 px-3 py-2">Thật ↓ / Dự đoán →</th>';
      classLabels.forEach(label => { html += '<th class="border border-slate-200 bg-slate-50 px-3 py-2">' + data.label_names[label] + '</th>'; });
      html += '</tr></thead><tbody>';
      matrix.forEach((row, i) => {
        html += '<tr><th class="border border-slate-200 bg-slate-50 px-3 py-2 text-left">' + data.label_names[classLabels[i]] + '</th>';
        row.forEach(value => { html += '<td class="border border-slate-200 px-3 py-2 font-bold">' + value + '</td>'; });
        html += '</tr>';
      });
      html += '</tbody></table>';
      document.getElementById("confusion-table").innerHTML = html;
    }

    function drawImportance() {
      const id = document.getElementById("importance-select").value;
      const data = dataset(id);
      const entries = data.features.map((feature, index) => ({
        feature: data.feature_labels[feature], value: data.feature_importance.values[index]
      })).sort((a, b) => b.value - a.value).slice(0, 15).reverse();
      makeChart("chart-importance", {
        type: "bar",
        data: { labels: entries.map(entry => entry.feature), datasets: [{
          label: "Tỷ lệ lượt chia", data: entries.map(entry => 100 * entry.value),
          backgroundColor: "#0f766e", borderRadius: 5
        }] },
        options: { indexAxis: "y", responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { x: { beginAtZero: true, ticks: { callback: value => value + "%" } } } }
      });
    }

    function createInput(datasetId, feature, index) {
      const data = dataset(datasetId);
      const wrapper = document.createElement("label");
      wrapper.className = "block text-sm font-semibold text-slate-700";
      const labelText = document.createElement("span");
      labelText.className = "mb-1 block";
      labelText.textContent = data.feature_labels[feature];
      wrapper.append(labelText);
      let input;
      if (feature === "Gender" && datasetId === "ilpd") {
        input = document.createElement("select");
        input.innerHTML = '<option value="1">Male (1)</option><option value="0">Female (0)</option>';
        input.value = "1";
      } else if (data.categorical_features.includes(feature)) {
        input = document.createElement("select");
        input.innerHTML = '<option value="1">Mã 1</option><option value="2">Mã 2</option>';
        input.value = "1";
      } else {
        input = document.createElement("input");
        input.type = "number";
        input.step = "any";
        const mean = data.models.logistic_regression.scaler.mean[index];
        input.value = Number(mean.toFixed(2)).toString();
      }
      input.name = "feature_" + index;
      input.required = true;
      input.className = "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm shadow-sm outline-none transition focus:border-teal-600 focus:ring-2 focus:ring-teal-100";
      wrapper.append(input);
      return input;
    }

    function buildForms() {
      ["ilpd", "hcv"].forEach(id => {
        const container = document.getElementById("fields-" + id);
        dataset(id).features.forEach((feature, index) => {
          const input = createInput(id, feature, index);
          container.append(input.parentElement);
        });
      });
      document.querySelectorAll(".sample-button").forEach(button => {
        button.addEventListener("click", () => {
          const id = button.dataset.dataset;
          const currentDataset = dataset(id);
          const sample = currentDataset.examples[button.dataset.label];
          clearPredictions(id);
          sample.forEach((value, index) => {
            document.querySelector('#fields-' + id + ' [name="feature_' + index + '"]').value =
              Number(value.toFixed(2)).toString();
          });
          selectedExampleLabels[id] = button.dataset.label;
          document.getElementById("prediction-context-" + id).textContent =
            "Mẫu đang phân loại: mẫu thật thuộc lớp " + button.dataset.label +
            " — " + currentDataset.label_names[button.dataset.label] +
            ". Các mô hình sẽ dự đoán độc lập trên chính mẫu này.";
          document.getElementById("status-" + id).textContent =
            "Đã nạp một mẫu thật từ dữ liệu.";
        });
      });
      ["ilpd", "hcv"].forEach(id => {
        document.getElementById("form-" + id).addEventListener("input", () => {
          selectedExampleLabels[id] = null;
          clearPredictions(id);
          document.getElementById("prediction-context-" + id).textContent =
            "Mẫu đang phân loại: mẫu nhập tay; chưa biết nhãn thật.";
          document.getElementById("status-" + id).textContent =
            "Thông tin đã thay đổi; hãy chạy dự đoán lại.";
        });
        document.getElementById("form-" + id).addEventListener("change", () => {
          selectedExampleLabels[id] = null;
          clearPredictions(id);
          document.getElementById("prediction-context-" + id).textContent =
            "Mẫu đang phân loại: mẫu nhập tay; chưa biết nhãn thật.";
          document.getElementById("status-" + id).textContent =
            "Thông tin đã thay đổi; hãy chạy dự đoán lại.";
        });
      });
    }

    function predictProbability(data, modelKey, rawRow) {
      const entry = data.models[modelKey];
      let probabilities;
      if (modelKey === "logistic_regression") {
        const scaler = entry.scaler;
        const scaled = rawRow.map((value, i) => (value - scaler.mean[i]) / scaler.std[i]);
        const model = entry.model;
        const scores = model.weights.map((weights, classIndex) =>
          model.biases[classIndex] + weights.reduce((sum, weight, i) => sum + weight * scaled[i], 0));
        const maxScore = Math.max(...scores);
        const exps = scores.map(score => Math.exp(score - maxScore));
        const denominator = exps.reduce((sum, value) => sum + value, 0);
        probabilities = exps.map(value => value / denominator);
      } else if (modelKey === "knn") {
        const scaler = entry.scaler;
        const scaled = rawRow.map((value, i) => (value - scaler.mean[i]) / scaler.std[i]);
        const model = entry.model;
        const nearest = model.features.map((sample, index) => ({
          index,
          distance: sample.reduce((sum, value, i) => sum + (value - scaled[i]) ** 2, 0)
        })).sort((a, b) => a.distance - b.distance || a.index - b.index).slice(0, model.k);
        const votes = new Map(data.classes.map(label => [label, 0]));
        nearest.forEach(item => votes.set(model.labels[item.index], votes.get(model.labels[item.index]) + 1));
        probabilities = data.classes.map(label => votes.get(label) / model.k);
      } else {
        const votes = new Map(data.classes.map(label => [label, 0]));
        entry.model.trees.forEach(tree => {
          let node = tree;
          while (!Object.prototype.hasOwnProperty.call(node, "prediction")) {
            node = rawRow[node.feature] <= node.threshold ? node.left : node.right;
          }
          votes.set(node.prediction, votes.get(node.prediction) + 1);
        });
        probabilities = data.classes.map(label => votes.get(label) / entry.model.trees.length);
      }
      return probabilities;
    }

    function renderPredictionCard(data, modelKey, probabilities) {
      const winnerIndex = probabilities.reduce((best, value, i) =>
        value > probabilities[best] ? i : best, 0);
      const winner = data.classes[winnerIndex];
      const card = document.createElement("article");
      card.className = "result-card rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200";
      const title = document.createElement("div");
      title.className = "text-sm font-bold text-slate-500";
      title.textContent = MODEL_LABELS[modelKey];
      const prediction = document.createElement("div");
      prediction.className = "mt-2 text-xl font-black text-teal-800";
      prediction.textContent = data.label_names[winner];
      const confidence = document.createElement("div");
      confidence.className = "mt-1 text-sm text-slate-600";
      confidence.textContent = "Phiếu/xác suất lớp dự đoán: " + metricValue(probabilities[winnerIndex]);
      card.append(title, prediction, confidence);
      const bars = document.createElement("div");
      bars.className = "mt-4 space-y-3";
      data.classes.forEach((label, index) => {
        const row = document.createElement("div");
        row.innerHTML = '<div class="mb-1 flex justify-between text-xs"><span></span><span class="font-bold"></span></div><div class="metric-track"><div class="metric-fill"></div></div>';
        row.querySelector("span").textContent = data.label_names[label];
        row.querySelectorAll("span")[1].textContent = metricValue(probabilities[index]);
        row.querySelector(".metric-fill").style.width = (probabilities[index] * 100) + "%";
        bars.append(row);
      });
      card.append(bars);
      return card;
    }

    function attachPredictionForms() {
      ["ilpd", "hcv"].forEach(id => {
        document.getElementById("form-" + id).addEventListener("submit", event => {
          event.preventDefault();
          const data = dataset(id);
          const row = data.features.map((_, index) =>
            Number(document.querySelector('#fields-' + id + ' [name="feature_' + index + '"]').value));
          if (row.some(value => !Number.isFinite(value))) {
            document.getElementById("status-" + id).textContent = "Vui lòng nhập giá trị số hợp lệ.";
            return;
          }
          const output = document.getElementById("results-" + id);
          output.replaceChildren();
          const probabilitiesByModel = {};
          MODEL_NAMES.forEach(([key]) => {
            const probabilities = predictProbability(data, key, row);
            probabilitiesByModel[key] = probabilities;
            output.append(renderPredictionCard(data, key, probabilities));
          });
          if (id === "hcv") {
            if (activePredictionChart) activePredictionChart.destroy();
            activePredictionChart = new Chart(document.getElementById("chart-hcv-prediction"), {
              type: "bar",
              data: {
                labels: data.classes.map(label => data.label_names[label]),
                datasets: MODEL_NAMES.map(([key, title], index) => ({
                  label: title,
                  data: probabilitiesByModel[key].map(value => value * 100),
                  backgroundColor: COLORS[index], borderRadius: 5
                }))
              },
              options: { responsive: true, maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: { y: { beginAtZero: true, max: 100, ticks: { callback: value => value + "%" } } } }
            });
          }
          document.getElementById("status-" + id).textContent =
            selectedExampleLabels[id]
              ? "Đã dự đoán mẫu lớp " + selectedExampleLabels[id] +
                " bằng cả 3 mô hình. So sánh nhãn thật với dự đoán bên dưới."
              : "Đã dự đoán mẫu nhập tay bằng cả 3 mô hình.";
        });
      });
    }

    function setupTabs() {
      const buttons = Array.from(document.querySelectorAll(".tab-button"));
      buttons.forEach(button => button.addEventListener("click", () => {
        buttons.forEach(item => {
          const selected = item === button;
          item.setAttribute("aria-selected", String(selected));
          item.classList.toggle("text-teal-50", !selected);
          item.classList.toggle("hover:bg-white/10", !selected);
        });
        document.querySelectorAll(".tab-panel").forEach(panel =>
          panel.classList.toggle("active", panel.id === button.getAttribute("aria-controls")));
        Object.values(chartInstances).forEach(chart => chart.resize());
        if (activePredictionChart) activePredictionChart.resize();
      }));
    }

    distributionChart("ilpd", "chart-ilpd-distribution");
    distributionChart("hcv", "chart-hcv-distribution");
    metricsChart("ilpd", "chart-metrics-ilpd");
    metricsChart("hcv", "chart-metrics-hcv");
    fillConfusionSelect();
    drawImportance();
    document.getElementById("importance-select").addEventListener("change", drawImportance);
    buildForms();
    attachPredictionForms();
    setupTabs();
  </script>
</body>
</html>
'''


def write_dashboard(model_data):
    embedded_json = json.dumps(
        model_data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("</", "<\\/")
    page = HTML_TEMPLATE.replace("__MODEL_DATA__", embedded_json)
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as destination:
        destination.write(page)


def train_and_build():
    ilpd_names, ilpd_x, ilpd_y, median = read_ilpd(ILPD_FILE)
    hcv_names, hcv_x, hcv_y = read_hcv(HCV_FILE)
    ilpd = build_dataset(
        "ilpd", ilpd_names, ilpd_x, ilpd_y, ILPD_LABEL_NAMES, ["Gender"]
    )
    hcv = build_dataset(
        "hcv", hcv_names, hcv_x, hcv_y, HCV_LABEL_NAMES,
        [name for name in HCV_CATEGORICAL_FEATURES if name in hcv_names],
    )
    model_data = {
        "project": "Dự đoán bệnh gan và phân loại giai đoạn xơ hóa gan",
        "seed": SEED,
        "imputed_ilpd_ag_median": median,
        "datasets": {"ilpd": ilpd, "hcv": hcv},
    }
    print("{:<12} {:<30} {:>13} {:>15} {:>13} {:>13}".format(
        "Bộ dữ liệu", "Mô hình", "Độ chính xác", "Độ chuẩn xác", "Độ bao phủ", "F1 trung bình"
    ))
    for dataset_id, dataset_title in (("ilpd", "ILPD"), ("hcv", "HCV")):
        for model_key, model_title in MODEL_NAMES:
            metrics = model_data["datasets"][dataset_id]["metrics"][model_key]
            print("{:<12} {:<30} {:>12.2f}% {:>14.2f}% {:>12.2f}% {:>12.2f}%".format(
                dataset_title, model_title, metrics["accuracy"] * 100,
                metrics["precision"] * 100, metrics["recall"] * 100,
                metrics["f1"] * 100,
            ))
            print("  Ma trận nhầm lẫn {}: {}".format(
                metrics["class_labels"], metrics["confusion_matrix"]
            ))
    write_dashboard(model_data)
    print("Dashboard generated: {}".format(OUTPUT_FILE))
    print("Embedded datasets: {} ILPD, {} HCV; models: 6".format(
        len(ilpd_x), len(hcv_x)
    ))
    print("ILPD A/G median imputation: {:.6f}".format(median))
    return model_data


if __name__ == "__main__":
    train_and_build()
