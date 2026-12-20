from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector, *, min_samples_leaf=1):
    """
    Критерий Джини для разбиения множества R на подвыборки Rl и Rr.
    Q(R) = -len(Rl) / len(R) * H(Rl) - len(Rr) / len(R) * H(Rr).
    H = 1 - p1^2 - p0^2, где p1 и p0 — доли объектов классов 1 и 0.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух соседних (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :param min_samples_leaf: минимальный размер каждой из двух подвыборок
    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ

    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    n_samples = len(feature_vector)
    order = np.argsort(feature_vector)
    values = feature_vector[order]
    left_size = np.flatnonzero(values[:-1] < values[1:]) + 1
    left_size = left_size[
        (left_size >= min_samples_leaf) & (n_samples - left_size >= min_samples_leaf)
    ]
    if left_size.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower, upper = values[left_size - 1], values[left_size]
    thresholds = lower / 2 + upper / 2

    thresholds = np.where(thresholds > lower, thresholds, upper)

    positives = np.cumsum(target_vector[order] == target_vector[0])
    left_positive = positives[left_size - 1]
    right_positive = positives[-1] - left_positive
    right_size = n_samples - left_size
    left_gini = left_positive * (left_size - left_positive) / left_size
    right_gini = right_positive * (right_size - right_positive) / right_size
    ginis = -2 * (left_gini + right_gini) / n_samples

    best = np.flatnonzero(ginis >= ginis.max() - 4 * np.finfo(float).eps)[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_limit(value, default, name, n_samples):
        if value is None:
            return default
        if isinstance(value, Integral) and value >= default:
            return int(value)
        if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
            return max(default, int(np.ceil(value * n_samples)))
        raise ValueError(f"Invalid {name}: {value}")

    def _fit_node(self, sub_X, sub_y, node, depth):
        n_samples = len(sub_y)
        positives = sub_y.sum()
        node["type"] = "terminal"
        node["class"] = self.classes_[int(2 * positives > n_samples)]
        if (
            positives in (0, n_samples)
            or n_samples < self._min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return depth

        best_split = None
        best_gini = -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            values = sub_X[:, feature]
            if feature_type == "categorical":
                categories, codes = np.unique(values, return_inverse=True)
                positive_rate = np.bincount(codes, weights=sub_y) / np.bincount(codes)
                category_order = np.argsort(positive_rate, kind="stable")
                ranks = np.empty_like(category_order)
                ranks[category_order] = np.arange(len(categories))
                feature_vector = ranks[codes]
            else:
                feature_vector = values.astype(float, copy=False)

            _, _, threshold, gini = find_best_split(
                feature_vector, sub_y, min_samples_leaf=self._min_samples_leaf
            )
            if threshold is None or gini <= best_gini:
                continue

            best_gini = gini
            best_split = feature_vector < threshold
            best_feature = feature
            if feature_type == "categorical":
                split_rule = {
                    "categories_split": frozenset(categories[ranks < threshold]),
                    "seen_categories": frozenset(categories),
                }
            else:
                split_rule = {"threshold": threshold}

        if best_split is None:
            return depth

        node.update(split_rule)
        node["type"] = "nonterminal"
        node["feature_split"] = best_feature
        node["left_child"], node["right_child"] = {}, {}
        left_depth = self._fit_node(
            sub_X[best_split], sub_y[best_split], node["left_child"], depth + 1
        )
        right_depth = self._fit_node(
            sub_X[~best_split], sub_y[~best_split], node["right_child"], depth + 1
        )
        return max(left_depth, right_depth)

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
        
        while node["type"] == "nonterminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                if value not in node["seen_categories"]:
                    return node["class"]
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("Expected non-empty 2D X and 1D y with the same number of samples")
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("feature_types must contain one entry per column of X")
        if any(feature_type not in ("real", "categorical") for feature_type in self.feature_types):
            raise ValueError("There is unknown feature type")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        classes, labels = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("DecisionTree supports binary classification")
        min_leaf = self._sample_limit(self.min_samples_leaf, 1, "min_samples_leaf", len(y))
        min_split = self._sample_limit(self.min_samples_split, 2, "min_samples_split", len(y))

        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._min_samples_leaf = min_leaf
        self._min_samples_split = max(min_split, 2 * min_leaf)
        self._tree = {}
        self.depth_ = self._fit_node(X, labels, self._tree, depth=0)
        return self

    def predict(self, X):
        check_is_fitted(self, "depth_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of columns as during fit")
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)
