"""Pure-Python liver disease and HCV fibrosis-stage classification project.

Only Python standard-library modules are used. The implementation is intended
for an educational project, not for clinical diagnosis.
"""

import argparse
import csv
import json
import math
import os
import random
from collections import Counter


SEED = 42
ILPD_FEATURES = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
    "Albumin_and_Globulin_Ratio",
]
ILPD_TARGET = "Liver disease"
ILPD_LABEL_NAMES = {
    "1": "Mắc bệnh gan",
    "2": "Không mắc bệnh gan",
}
HCV_TARGET = "Baselinehistological staging"
HCV_LABEL_NAMES = {
    "1": "F1 - Portal Fibrosis",
    "2": "F2 - Few Septa",
    "3": "F3 - Many Septa",
    "4": "F4 - Cirrhosis",
}


def read_ilpd(path):
    """Read headerless ILPD data and replace missing A/G ratios by median."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    if not rows:
        raise ValueError("ILPD CSV is empty")
    if any(len(row) != 11 for row in rows):
        raise ValueError("ILPD rows must contain 10 features and one target")

    missing_values = []
    for row in rows:
        value = row[9].strip()
        if value:
            missing_values.append(float(value))
    if not missing_values:
        raise ValueError("ILPD A/G Ratio has no observed values for median imputation")
    ordered = sorted(missing_values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (
        ordered[middle - 1] + ordered[middle]
    ) / 2.0

    features, labels = [], []
    for line_number, row in enumerate(rows, 1):
        gender = row[1].strip().lower()
        if gender not in ("male", "female"):
            raise ValueError("Invalid ILPD gender on row {}".format(line_number))
        values = []
        for column, raw in enumerate(row[:10]):
            raw = raw.strip()
            if column == 1:
                values.append(1.0 if gender == "male" else 0.0)
            elif column == 9 and not raw:
                values.append(median)
            else:
                try:
                    values.append(float(raw))
                except ValueError as error:
                    raise ValueError(
                        "Invalid ILPD number on row {}, column {}".format(
                            line_number, column + 1
                        )
                    ) from error
        label = row[10].strip()
        if label not in ILPD_LABEL_NAMES:
            raise ValueError("Unexpected ILPD target on row {}".format(line_number))
        features.append(values)
        labels.append(label)
    return ILPD_FEATURES[:], features, labels, median


def read_hcv(path):
    """Read HCV data by header name; keep all predictors in their raw units."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("HCV CSV must have a header")
        normalized = {name.strip(): name for name in reader.fieldnames}
        if HCV_TARGET not in normalized:
            raise ValueError("HCV target column {!r} was not found".format(HCV_TARGET))
        target_column = normalized[HCV_TARGET]
        feature_columns = [name for name in reader.fieldnames if name != target_column]
        feature_names = [name.strip() for name in feature_columns]
        features, labels = [], []
        for line_number, row in enumerate(reader, 2):
            values = []
            for column in feature_columns:
                raw = (row.get(column) or "").strip()
                if not raw:
                    raise ValueError(
                        "Missing HCV value on row {}, column {!r}".format(
                            line_number, column.strip()
                        )
                    )
                try:
                    values.append(float(raw))
                except ValueError as error:
                    raise ValueError(
                        "Non-numeric HCV value on row {}, column {!r}".format(
                            line_number, column.strip()
                        )
                    ) from error
            label = (row.get(target_column) or "").strip()
            if label not in HCV_LABEL_NAMES:
                raise ValueError(
                    "Unexpected HCV stage on row {}: {!r}".format(line_number, label)
                )
            features.append(values)
            labels.append(label)
    return feature_names, features, labels, None


def sort_labels(labels):
    """Sort numeric class labels numerically, with a safe string fallback."""
    unique = set(labels)
    try:
        return sorted(unique, key=lambda value: float(value))
    except ValueError:
        return sorted(unique)


def stratified_split(features, labels, test_fraction=0.2, seed=SEED):
    """Split each class independently to preserve its approximate proportion."""
    if len(features) != len(labels) or not features:
        raise ValueError("Features and labels must be non-empty and have equal length")
    rng = random.Random(seed)
    by_label = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)
    train_indices, test_indices = [], []
    for label in sort_labels(labels):
        indices = by_label[label][:]
        rng.shuffle(indices)
        test_count = max(1, int(round(len(indices) * test_fraction)))
        if test_count >= len(indices):
            raise ValueError("Each class needs at least two samples for a split")
        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return (
        [features[i][:] for i in train_indices],
        [labels[i] for i in train_indices],
        [features[i][:] for i in test_indices],
        [labels[i] for i in test_indices],
    )


class StandardScaler:
    """Standardize each feature using training-set population mean/std."""

    def __init__(self):
        self.means = []
        self.scales = []

    def fit(self, features):
        if not features:
            raise ValueError("Cannot fit scaler on empty data")
        width = len(features[0])
        if any(len(row) != width for row in features):
            raise ValueError("Inconsistent feature widths")
        self.means = []
        self.scales = []
        for column in range(width):
            mean = sum(row[column] for row in features) / len(features)
            variance = sum((row[column] - mean) ** 2 for row in features) / len(features)
            scale = math.sqrt(variance)
            self.means.append(mean)
            self.scales.append(scale if scale > 0 else 1.0)
        return self

    def transform_one(self, row):
        if len(row) != len(self.means):
            raise ValueError("Input feature count does not match fitted scaler")
        return [(value - mean) / scale for value, mean, scale in
                zip(row, self.means, self.scales)]

    def transform(self, features):
        return [self.transform_one(row) for row in features]


class LogisticRegression:
    """Multinomial softmax regression optimized by full-batch gradient descent."""

    def __init__(self, learning_rate=0.08, epochs=300, l2=0.001):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.classes = []
        self.weights = []
        self.biases = []

    @staticmethod
    def _softmax(scores):
        # Subtracting max(scores) preserves softmax and prevents exp overflow.
        maximum = max(scores)
        exponents = [math.exp(score - maximum) for score in scores]
        denominator = sum(exponents)
        return [value / denominator for value in exponents]

    def loss(self, features, labels):
        """Mean cross-entropy plus L2 penalty; useful for learning diagnostics."""
        if not features or len(features) != len(labels):
            raise ValueError("Loss requires matching non-empty inputs")
        class_index = {label: i for i, label in enumerate(self.classes)}
        total = 0.0
        for row, label in zip(features, labels):
            scores = [
                self.biases[c] + sum(w * value for w, value in
                                     zip(self.weights[c], row))
                for c in range(len(self.classes))
            ]
            probability = self._softmax(scores)[class_index[label]]
            total -= math.log(max(probability, 1e-15))
        # J(W,b) = mean cross-entropy + (lambda / 2) * ||W||^2.
        penalty = sum(weight * weight for weights in self.weights for weight in weights)
        return total / len(features) + (self.l2 / 2.0) * penalty

    def fit(self, features, labels):
        if not features or len(features) != len(labels):
            raise ValueError("Logistic regression needs matching non-empty inputs")
        self.classes = sort_labels(labels)
        class_index = {label: i for i, label in enumerate(self.classes)}
        width, class_count = len(features[0]), len(self.classes)
        self.weights = [[0.0] * width for _ in range(class_count)]
        self.biases = [0.0] * class_count
        sample_count = float(len(features))

        for _ in range(self.epochs):
            weight_gradient = [[0.0] * width for _ in range(class_count)]
            bias_gradient = [0.0] * class_count
            for row, label in zip(features, labels):
                scores = [
                    self.biases[c] + sum(w * value for w, value in
                                         zip(self.weights[c], row))
                    for c in range(class_count)
                ]
                probabilities = self._softmax(scores)
                actual = class_index[label]
                for c in range(class_count):
                    # dJ/dz_k = p_k - 1[y=k]; L2 is added to dJ/dw below.
                    error = probabilities[c] - (1.0 if c == actual else 0.0)
                    bias_gradient[c] += error
                    for j, value in enumerate(row):
                        weight_gradient[c][j] += error * value
            for c in range(class_count):
                # Full-batch gradient descent: parameter -= eta * gradient.
                self.biases[c] -= self.learning_rate * bias_gradient[c] / sample_count
                for j in range(width):
                    gradient = weight_gradient[c][j] / sample_count
                    gradient += self.l2 * self.weights[c][j]
                    self.weights[c][j] -= self.learning_rate * gradient
        return self

    def predict_one(self, row):
        scores = [
            self.biases[c] + sum(w * value for w, value in
                                 zip(self.weights[c], row))
            for c in range(len(self.classes))
        ]
        return self.classes[max(range(len(scores)), key=lambda index: scores[index])]

    def predict(self, features):
        return [self.predict_one(row) for row in features]

    def to_dict(self):
        return {"classes": self.classes, "weights": self.weights, "biases": self.biases}


class KNearestNeighbors:
    """KNN classifier using squared Euclidean distance and majority voting."""

    def __init__(self, k=7):
        self.k = k
        self.features = []
        self.labels = []
        self.classes = []

    def fit(self, features, labels):
        if not features or len(features) != len(labels):
            raise ValueError("KNN needs matching non-empty inputs")
        self.features = [row[:] for row in features]
        self.labels = labels[:]
        self.classes = sort_labels(labels)
        if self.k > len(self.features):
            raise ValueError("k cannot exceed the number of training samples")
        return self

    def predict_one(self, row):
        distances = []
        for index, train_row in enumerate(self.features):
            # Squared Euclidean distance: sum_j (x_j - x_ij)^2.
            distance = sum((a - b) ** 2 for a, b in zip(row, train_row))
            distances.append((distance, index))
        nearest = sorted(distances, key=lambda item: (item[0], item[1]))[:self.k]
        votes = Counter(self.labels[index] for _, index in nearest)
        # Stable tie break: first class in numeric label order.
        return max(self.classes, key=lambda label: (votes[label], -self.classes.index(label)))

    def predict(self, features):
        return [self.predict_one(row) for row in features]

    def to_dict(self):
        return {"k": self.k, "features": self.features, "labels": self.labels}


def gini_impurity(labels, classes):
    """Gini(S) = 1 - sum_k p_k^2."""
    if not labels:
        return 0.0
    counts = Counter(labels)
    return 1.0 - sum((counts[label] / len(labels)) ** 2 for label in classes)


class RandomForest:
    """Bootstrap CART forest with Gini splits and sqrt(d) random features."""

    def __init__(self, n_trees=20, max_depth=8, min_samples_leaf=2, seed=SEED):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.classes = []
        self.trees = []
        self.feature_count = 0

    def _best_split(self, features, labels, indices, candidate_features):
        class_positions = {label: i for i, label in enumerate(self.classes)}
        parent_counts = [0] * len(self.classes)
        for index in indices:
            parent_counts[class_positions[labels[index]]] += 1
        parent_impurity = 1.0 - sum(
            (count / len(indices)) ** 2 for count in parent_counts
        )
        best_gain, best = 0.0, None

        for feature in candidate_features:
            ordered = sorted((features[index][feature], labels[index]) for index in indices)
            left_counts = [0] * len(self.classes)
            right_counts = parent_counts[:]
            left_size = 0
            right_size = len(indices)
            for position in range(len(ordered) - 1):
                value, label = ordered[position]
                class_position = class_positions[label]
                left_counts[class_position] += 1
                right_counts[class_position] -= 1
                left_size += 1
                right_size -= 1
                next_value = ordered[position + 1][0]
                if value == next_value:
                    continue
                if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                    continue
                left_gini = 1.0 - sum((count / left_size) ** 2 for count in left_counts)
                right_gini = 1.0 - sum((count / right_size) ** 2 for count in right_counts)
                weighted_gini = (
                    left_size * left_gini + right_size * right_gini
                ) / len(indices)
                gain = parent_impurity - weighted_gini
                if gain > best_gain:
                    threshold = (value + next_value) / 2.0
                    best_gain = gain
                    best = (feature, threshold)
        return best

    def _build_tree(self, features, labels, indices, depth, rng):
        node_labels = [labels[index] for index in indices]
        counts = Counter(node_labels)
        prediction = max(self.classes, key=lambda label: (counts[label],
                                                           -self.classes.index(label)))
        if (depth >= self.max_depth or len(counts) == 1 or
                len(indices) < 2 * self.min_samples_leaf):
            return {"prediction": prediction}

        feature_count = max(1, int(math.sqrt(self.feature_count)))
        candidate_features = rng.sample(range(self.feature_count), feature_count)
        split = self._best_split(features, labels, indices, candidate_features)
        if split is None:
            return {"prediction": prediction}
        feature, threshold = split
        left = [i for i in indices if features[i][feature] <= threshold]
        right = [i for i in indices if features[i][feature] > threshold]
        if not left or not right:
            return {"prediction": prediction}
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(features, labels, left, depth + 1, rng),
            "right": self._build_tree(features, labels, right, depth + 1, rng),
        }

    def fit(self, features, labels):
        if not features or len(features) != len(labels):
            raise ValueError("Random forest needs matching non-empty inputs")
        self.classes = sort_labels(labels)
        self.feature_count = len(features[0])
        rng = random.Random(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            bootstrap = [rng.randrange(len(features)) for _ in range(len(features))]
            tree_rng = random.Random(rng.randrange(0, 2 ** 31))
            self.trees.append(self._build_tree(features, labels, bootstrap, 0, tree_rng))
        return self

    @staticmethod
    def _predict_tree(tree, row):
        node = tree
        while "prediction" not in node:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["prediction"]

    def predict_one(self, row):
        votes = Counter(self._predict_tree(tree, row) for tree in self.trees)
        return max(self.classes, key=lambda label: (votes[label],
                                                    -self.classes.index(label)))

    def predict(self, features):
        return [self.predict_one(row) for row in features]

    def to_dict(self):
        return {"n_trees": self.n_trees, "trees": self.trees}


def classification_metrics(actual, predicted, labels):
    """Return accuracy, macro precision/recall/F1 and confusion matrix."""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Metrics require matching non-empty label lists")
    matrix = [[0 for _ in labels] for _ in labels]
    positions = {label: i for i, label in enumerate(labels)}
    for truth, guess in zip(actual, predicted):
        matrix[positions[truth]][positions[guess]] += 1
    per_class_precision, per_class_recall, per_class_f1 = [], [], []
    for index in range(len(labels)):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(len(labels))) - true_positive
        false_negative = sum(matrix[index]) - true_positive
        precision = true_positive / (true_positive + false_positive) if (
            true_positive + false_positive
        ) else 0.0
        recall = true_positive / (true_positive + false_negative) if (
            true_positive + false_negative
        ) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (
            precision + recall
        ) else 0.0
        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)
    return {
        "accuracy": sum(matrix[i][i] for i in range(len(labels))) / len(actual),
        "precision_macro": sum(per_class_precision) / len(labels),
        "recall_macro": sum(per_class_recall) / len(labels),
        "f1_macro": sum(per_class_f1) / len(labels),
        "confusion_matrix": matrix,
        "class_labels": labels[:],
    }


def train_dataset(dataset_name, feature_names, features, labels, output_dir,
                  epochs=300, n_trees=20):
    """Fit/evaluate the three classifiers and save browser-usable model data."""
    x_train, y_train, x_test, y_test = stratified_split(features, labels)
    scaler = StandardScaler().fit(x_train)
    scaled_train = scaler.transform(x_train)
    scaled_test = scaler.transform(x_test)
    classes = sort_labels(labels)
    model_entries, results = {}, []

    logistic = LogisticRegression(epochs=epochs).fit(scaled_train, y_train)
    predictions = logistic.predict(scaled_test)
    results.append(("Logistic Regression", classification_metrics(y_test, predictions, classes)))
    model_entries["logistic_regression"] = {
        "scaler": {"means": scaler.means, "scales": scaler.scales},
        "model": logistic.to_dict(),
    }

    knn = KNearestNeighbors(k=7).fit(scaled_train, y_train)
    predictions = knn.predict(scaled_test)
    results.append(("KNN (k=7)", classification_metrics(y_test, predictions, classes)))
    model_entries["knn"] = {
        "scaler": {"means": scaler.means, "scales": scaler.scales},
        "model": knn.to_dict(),
    }

    forest = RandomForest(n_trees=n_trees, seed=SEED).fit(x_train, y_train)
    predictions = forest.predict(x_test)
    results.append(("Random Forest", classification_metrics(y_test, predictions, classes)))
    model_entries["random_forest"] = {"model": forest.to_dict()}

    label_names = ILPD_LABEL_NAMES if dataset_name == "ilpd" else HCV_LABEL_NAMES
    categorical_options = {}
    if dataset_name == "ilpd":
        categorical_options["Gender"] = [
            {"value": 0, "label": "Female"},
            {"value": 1, "label": "Male"},
        ]
    else:
        for feature in (
            "Gender", "Fever", "Nausea/Vomting", "Headache", "Diarrhea",
            "Fatigue & generalized bone ache", "Jaundice", "Epigastric pain",
        ):
            if feature in feature_names:
                categorical_options[feature] = [
                    {"value": 1, "label": "Mã 1"},
                    {"value": 2, "label": "Mã 2"},
                ]
    metadata = {
        "name": dataset_name,
        "features": feature_names,
        "categorical_options": categorical_options,
        "classes": classes,
        "label_names": {label: label_names[label] for label in classes},
        "train_size": len(x_train),
        "test_size": len(x_test),
        "models": model_entries,
    }
    return metadata, results


def write_outputs(output_dir, datasets, all_results, imputed_median):
    os.makedirs(output_dir, exist_ok=True)
    artifact = {
        "project": "Liver disease and HCV fibrosis stage classification",
        "warning": "Educational use only; not a medical diagnosis.",
        "datasets": datasets,
    }
    model_path = os.path.join(output_dir, "models.json")
    with open(model_path, "w", encoding="utf-8") as destination:
        json.dump(artifact, destination, ensure_ascii=False, separators=(",", ":"))

    results_path = os.path.join(output_dir, "metrics.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow([
            "dataset", "model", "accuracy", "precision_macro", "recall_macro",
            "f1_macro", "train_size", "test_size", "confusion_matrix",
        ])
        for dataset_name, model_name, metrics, train_size, test_size in all_results:
            writer.writerow([
                dataset_name, model_name, "{:.6f}".format(metrics["accuracy"]),
                "{:.6f}".format(metrics["precision_macro"]),
                "{:.6f}".format(metrics["recall_macro"]),
                "{:.6f}".format(metrics["f1_macro"]), train_size, test_size,
                json.dumps(metrics["confusion_matrix"]),
            ])
    with open(os.path.join(output_dir, "run_info.json"), "w", encoding="utf-8") as destination:
        json.dump({
            "seed": SEED,
            "split": "stratified 80/20",
            "ilpd_ag_ratio_median": imputed_median,
            "note": "HCV predictors are not clinically discretized.",
        }, destination, ensure_ascii=False, indent=2)
    return model_path, results_path


def print_results(results):
    print("{:<9} {:<22} {:>9} {:>9} {:>9} {:>9}".format(
        "Dataset", "Model", "Accuracy", "Macro-P", "Macro-R", "Macro-F1"
    ))
    for dataset_name, model_name, metrics, _, _ in results:
        print("{:<9} {:<22} {:>8.3f}% {:>8.3f}% {:>8.3f}% {:>8.3f}%".format(
            dataset_name, model_name, metrics["accuracy"] * 100,
            metrics["precision_macro"] * 100, metrics["recall_macro"] * 100,
            metrics["f1_macro"] * 100,
        ))
        print("  Confusion matrix, labels {}: {}".format(
            metrics["class_labels"], metrics["confusion_matrix"]
        ))


def main():
    parser = argparse.ArgumentParser(
        description="Train pure-Python liver disease and HCV stage models."
    )
    parser.add_argument("--ilpd", default="Dataset1_ILPD.csv")
    parser.add_argument("--hcv", default="Dataset2_HCV_Egyptian.csv")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--trees", type=int, default=20)
    args = parser.parse_args()

    ilpd_names, ilpd_x, ilpd_y, median = read_ilpd(args.ilpd)
    hcv_names, hcv_x, hcv_y, _ = read_hcv(args.hcv)
    ilpd_meta, ilpd_results = train_dataset(
        "ilpd", ilpd_names, ilpd_x, ilpd_y, args.output_dir,
        epochs=args.epochs, n_trees=args.trees,
    )
    hcv_meta, hcv_results = train_dataset(
        "hcv", hcv_names, hcv_x, hcv_y, args.output_dir,
        epochs=args.epochs, n_trees=args.trees,
    )
    all_results = []
    for dataset_name, metadata, results in (
        ("ILPD", ilpd_meta, ilpd_results),
        ("HCV", hcv_meta, hcv_results),
    ):
        for model_name, metrics in results:
            all_results.append((
                dataset_name, model_name, metrics,
                metadata["train_size"], metadata["test_size"],
            ))
    model_path, results_path = write_outputs(
        args.output_dir, [ilpd_meta, hcv_meta], all_results, median
    )
    print_results(all_results)
    print("Saved browser models: {}".format(model_path))
    print("Saved metrics: {}".format(results_path))


if __name__ == "__main__":
    main()
