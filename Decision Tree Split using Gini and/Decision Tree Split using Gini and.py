"""
Lab 6 Starter Code
Decision Tree Split using Gini and Information Gain
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


# ============================================================
# DATASET
# ============================================================

def load_binary_iris():
    """
    Load iris dataset but keep only two classes.

    This simplifies the task to binary classification
    so that Gini impurity is easier to compute.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """

    data = load_iris()

    X = data.data
    y = data.target

    mask = y < 2
    X = X[mask]
    y = y[mask]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )


# ============================================================
# STUDENT TASKS
# ============================================================

def gini(y):
    
    """

    Compute Gini impurity.

    Parameters
    ----------
    y : array-like

    Returns
    -------
    float
    """
    y = np.array(y)

    if len(y) == 0:
        return 0

    unique_classes, class_counts = np.unique(y, return_counts=True)

    probs = class_counts / len(y)

    gini_val = 1 - np.sum(probs ** 2)  # standard gini formula

    return gini_val
    


def information_gain(parent, left, right):
   
    
    total_samples = len(parent)

    if total_samples == 0:
        return 0

    parent_gini = gini(parent)
    left_gini = gini(left)
    right_gini = gini(right)

    left_count = len(left)
    right_count = len(right)

    weighted_child_gini = (left_count / total_samples) * left_gini + (right_count / total_samples) * right_gini  # maybe add logging here

    gain = parent_gini - weighted_child_gini

    return gain



def find_best_split(X, y):
  
    max_gain = -1
    optimal_feature = None
    optimal_threshold = None

    num_features = X.shape[1]

    for feature_idx in range(num_features):

        thresholds = candidate_thresholds(X[:, feature_idx])

        for thresh_val in thresholds:

            X_left, X_right, y_left, y_right = split_dataset(
                X, y, feature_idx, thresh_val
            )  # might skip empty splits

            gain = information_gain(y, y_left, y_right)

            if gain > max_gain:
                max_gain = gain
                optimal_feature = feature_idx
                optimal_threshold = thresh_val

    return optimal_feature, optimal_threshold, max_gain


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def split_dataset(X, y, feature, threshold):
    """
    Split dataset into left and right partitions.

    All samples with feature value <= threshold
    go to the left node.

    Returns
    -------
    X_left, X_right, y_left, y_right
    """

    mask = X[:, feature] <= threshold

    return X[mask], X[~mask], y[mask], y[~mask]


def candidate_thresholds(values):
    """
    Compute candidate thresholds for a feature.

    Thresholds are chosen as midpoints between
    consecutive sorted unique values.

    This mirrors the approach used in most
    decision tree implementations.
    """

    values = np.sort(np.unique(values))

    return (values[:-1] + values[1:]) / 2


def add_high_cardinality_feature(X):
    """
    Add deterministic high-cardinality feature.

    Each sample receives a unique value derived
    from its index.

    This allows us to observe the bias of
    decision trees toward features with many
    unique values.
    """

    N = len(X)

    index_feature = (np.arange(N) / N).reshape(-1,1)

    return np.hstack([X, index_feature])


# ============================================================
# EXPERIMENT
# ============================================================

def run_split_experiment(X, y):

    feature, threshold, gain = find_best_split(X, y)

    print("Best Feature:", feature)
    print("Threshold:", threshold)
    print("Information Gain:", gain)


# ============================================================
# MAIN
# ============================================================

def main():

    X_train, X_test, y_train, y_test = load_binary_iris()

    print("Original Dataset")

    run_split_experiment(X_train, y_train)

    print("\nWith High Cardinality Feature")

    X_aug = add_high_cardinality_feature(X_train)

    run_split_experiment(X_aug, y_train)


if __name__ == "__main__":
    main()