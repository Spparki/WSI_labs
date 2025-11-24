"""
Module that represents DecisionTree class.

All needed methods and fields implemented, with permitted usage
of sklearn module.
"""
import sklearn as skl
import math
import pandas as pd


class Node():
    def __init__(self, feature=None, children=None, label=None):
        self.feature = feature
        self.children = children
        self.label = label


class DecisionTree():
    def __init__(self, root=None):
        self.root = root

    def calculate_entropy(self, y):
        if len(y) == 0:
            return 0

        p = y.value_counts(normalize=True)

        return -sum(p_i*math.log2(p_i) for p_i in p if p_i > 0)

    def calculate_IG(self, X, y, feature):
        entropy = self.calculate_entropy(y)
        total_len = len(y)

        unique_vals = X[feature]
        unique_vals = unique_vals.unique()
        if len(unique_vals) == 1:
            return 0.0

        conditional_entropy = 0.0
        for v in unique_vals:
            mask = (X[feature] == v)
            y_subset = y[mask]
            weight = len(y_subset)/total_len
            conditional_entropy += weight * self.calculate_entropy(y_subset)

        return entropy - conditional_entropy

    def build_new(self, X, y, features, depth=0, max_depth=None):
        if max_depth is not None and depth >= max_depth:
            return Node(label=y.mode()[0])

        if len(y.unique()) == 1:
            return Node(label=y.iloc[0])

        IGs = {f: self.calculate_IG(X, y, f) for f in features}
        best_feature = max(IGs, key=IGs.get)
        # print(best_feature)

        node = Node(feature=best_feature, children={})

        for value in X[best_feature].unique():
            mask = (X[best_feature] == value)
            X_sub = X[mask]
            y_sub = y[mask]
            if len(X_sub) == 0:
                majority = y.mode()[0]  # albo self.global_majority
                node.children[value] = Node(label=majority)
                continue
            remaining_features = [f for f in features if f != best_feature]

            node.children[value] = self.build_new(
                X_sub, y_sub, remaining_features,
                depth+1, max_depth
            )
        return node

    def fit(self, X, y, max_depth=None):
        features = list(X.columns)
        self.root = self.build_new(X, y, features, max_depth=max_depth)
        self.global_majority = y.mode()[0]

    def predict_one(self, x, node=None):
        if node is None:
            node = self.root

        if node.label is not None:
            return node.label

        feature = node.feature
        value = x[feature]

        if value in node.children:
            return self.predict_one(x, node.children[value])
        else:
            return self.global_majority

    def predict(self, X):
        return [self.predict_one(row) for _, row in X.iterrows()]
