"""
Lab 4 Starter Code
Hard vs Soft Margin using C, Hinge Loss and Kernels

INSTRUCTIONS
------------
You will NOT implement SVM training.
You will use sklearn.

Your tasks are:

PART A:
Observe effect of C on clean and overlapping datasets.

PART B:
Observe noise sensitivity using large vs small C.

PART C:
Implement hinge loss and compute violations.

PART D:
Use kernels to separate nonlinear data.

DO NOT MODIFY:
- dataset functions
- evaluation helpers
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# ============================================================
# DATASETS (DETERMINISTIC)
# ============================================================

def dataset_clean():
    """
    D1: Clean Separable Dataset

    Description:
    - 10 points in 2D
    - First 5 points are positive class (+1)
    - Last 5 points are negative class (-1)
    - Fully linearly separable without overlap

    Instructions for students:
    - Use this dataset to observe SVM behaviour when data is clean
    - Suitable for Part A (effect of C)
    - Can visualize points using scatter plot with colors
    """
    X = np.array([
        [3,3],[4,3],[3,4],[5,4],[4,5],
        [1,1],[2,1],[1,2],[2,2],[2,3]
    ])
    y = np.array([1,1,1,1,1,-1,-1,-1,-1,-1])
    return X,y


def dataset_overlap():
    """
    D2: Overlapping Dataset

    Description:
    - 12 points in 2D
    - First 5 points are positive class (+1)
    - Two points in between classes to create overlap
    - Last 5 points are negative class (-1)
    - Not fully separable; some points lie in margin

    Instructions for students:
    - Use this dataset to see how SVM handles overlap
    - Observe how decision boundary changes with different C values
    - Useful for Part A (effect of C) and Part C (hinge loss analysis)
    """
    X = np.array([
        [3,3],[4,3],[3,4],[5,4],[4,5],
        [2.5,2.5],[2.7,2.3],
        [1,1],[2,1],[1,2],[2,2],[2,3]
    ])
    y = np.array([1,1,1,1,1,1,-1,-1,-1,-1,-1,-1])
    return X,y


def dataset_noisy():
    """
    D3: Noisy Dataset

    Description:
    - Based on dataset_clean
    - Two points intentionally misclassified (y values flipped)
    - Simulates noise in labels

    Instructions for students:
    - Use this dataset to see how SVM handles label noise
    - Compare model behaviour for very large vs small C
    - Useful for Part B (noise sensitivity)
    """
    X,y = dataset_clean()
    y[0] = -1  # introduce misclassification
    y[3] = -1
    return X,y

# ============================================================
# MODEL TRAINING
# ============================================================

def train_svm(X,y,C=1,kernel='linear'):
    """
    Train a SVM using sklearn.

    Instructions for students:
    - Use sklearn.svm.SVC with the specified kernel and C.
    - Fit the model to the dataset (X, y).
    - Return the trained model.
    """
    clf = SVC(kernel=kernel, C=C)

    clf.fit(X, y)

    return clf

# ============================================================
# HINGE LOSS
# ============================================================

def hinge_loss(X,y,w,b):
    """
    Compute total hinge loss for a linear model.

    Instructions for students:
    - For each sample (x_i, y_i), compute:
        loss_i = max(0, 1 - y_i * (w^T x_i + b))
    - Sum over all samples to get total hinge loss.
    - Return the total loss.
    - Do NOT include any sklearn functions here; use only numpy.
    """
    # compute total hinge loss by summing max(0, 1 - y_i * (w . x_i + b)) over all samples

    loss = 0
    n = X.shape[0]

    for i in range(n):
        margin_val = y[i] * (np.dot(w, X[i]) + b)

        single_loss = max(0, 1 - margin_val)

        loss = loss + single_loss

    return loss

# ============================================================
# EXTRACT MODEL PARAMETERS
# ============================================================

def get_w_b(model):
    """
    Extract weight vector and bias from a trained linear SVM.

    Instructions for students:
    - model.coef_ contains w
    - model.intercept_ contains b
    - Return w and b as numpy arrays/scalars
    """
    w = model.coef_[0]

    b = model.intercept_[0]

    # fix weights that are essentially zero to a small value so division stays safe

    w = np.where(np.abs(w) < 1e-10, 1e-6, w)

    if abs(b) < 1e-10:
        b = 1e-6

    return w, b

# ============================================================
# PART A
# ============================================================

def plot_decision_boundary(data, labels, clf, heading):
    # plot the data points, decision boundary, and margin lines for a trained SVM

    low_x = data[:, 0].min() - 1
    high_x = data[:, 0].max() + 1
    low_y = data[:, 1].min() - 1
    high_y = data[:, 1].max() + 1

    xx, yy = np.meshgrid(np.linspace(low_x, high_x, 300), np.linspace(low_y, high_y, 300))

    pts = np.c_[xx.ravel(), yy.ravel()]

    scores = clf.decision_function(pts).reshape(xx.shape)

    plt.gca().set_facecolor('white')

    plt.contourf(xx, yy, scores, levels=50, cmap='Oranges', alpha=0.3)

    plt.contour(xx, yy, scores, levels=[-1, 0, 1], colors=['darkorange', 'black', 'darkorange'], linestyles=['--', '-', '--'])

    plt.scatter(data[labels == 1, 0], data[labels == 1, 1], c='orange', edgecolors='k', s=60, label='Class +1')

    plt.scatter(data[labels == -1, 0], data[labels == -1, 1], c='steelblue', edgecolors='k', s=60, label='Class -1')

    sv = clf.support_vectors_

    plt.scatter(sv[:, 0], sv[:, 1], s=150, facecolors='none', edgecolors='red', linewidths=2)

    plt.title(heading)

    plt.xlabel('Feature 1')

    plt.ylabel('Feature 2')

def part_a_effect_of_c():
    """
    Investigate effect of C on clean and overlapping datasets.

    Instructions for students:
    - Load dataset_clean() and dataset_overlap()
    - Train SVM with C = 0.01, 1, 1000 (use train_svm)
    - For each model:
        - Plot decision boundary and margins
        - Compare how boundaries change with C
    - Observe how large C leads to hard-margin-like behaviour
    """
    # train SVM on clean and overlapping data for different C values and plot boundaries

    c_vals = [0.1, 1, 1.5, 2]

    all_data = [('Clean Dataset', dataset_clean()), ('Overlapping Dataset', dataset_overlap())]

    for name, (data, labels) in all_data:
        fig, ax_arr = plt.subplots(1, len(c_vals), figsize=(5 * len(c_vals), 4))

        fig.suptitle(f'Part A: Effect of C on {name}', fontsize=14)

        for i, c in enumerate(c_vals):
            plt.sca(ax_arr[i])

            clf = train_svm(data, labels, C=c, kernel='linear')

            plot_decision_boundary(data, labels, clf, f'C = {c}')

        plt.tight_layout()

        plt.show()

# ============================================================
# PART B
# ============================================================

def part_b_noise_sensitivity():
    """
    Analyze noise sensitivity using D3.

    Instructions for students:
    - Load dataset_noisy()
    - Train SVM with:
        - Very large C (e.g., 1000)
        - Small C (e.g., 0.01)
    - Plot both decision boundaries on the same figure
    - Observe which one is more robust to misclassified points
    """
    # compare decision boundaries of large-C vs small-C SVM on noisy data

    noisy_data, noisy_labels = dataset_noisy()

    c_vals = [0.01, 1000]

    fig, ax_arr = plt.subplots(1, len(c_vals), figsize=(5 * len(c_vals), 4))

    fig.suptitle('Part B: Noise Sensitivity on Noisy Dataset', fontsize=14)

    for i, c in enumerate(c_vals):
        plt.sca(ax_arr[i])

        clf = train_svm(noisy_data, noisy_labels, C=c, kernel='linear')

        plot_decision_boundary(noisy_data, noisy_labels, clf, f'C = {c}')

    plt.tight_layout()

    plt.show()

# ============================================================
# PART C
# ============================================================

def part_c_hinge_analysis():
    """
    Compute hinge loss for dataset_overlap.

    Instructions for students:
    - Load dataset_overlap()
    - Train SVM with several C values (e.g., 0.01, 1, 10, 100)
    - Extract w, b for each model using get_w_b()
    - Compute total hinge loss using hinge_loss()
    - Compare magnitude of hinge loss for different C
    - Optional: count number of support vectors (model.support_vectors_)
    - Optional: plot decision boundaries for visualization
    """
    # compute hinge loss and support vector counts for varying C on overlapping data

    overlap_data, overlap_labels = dataset_overlap()

    c_vals = [0.01, 0.1, 1, 10, 100]

    print("\n" + "="*55)
    print("Part C: Hinge Loss Analysis on Overlapping Dataset")
    print("="*55)
    print(f"{'C':>8} | {'Total Hinge Loss':>18} | {'Support Vectors':>16}")
    print("-"*55)

    fig, ax_arr = plt.subplots(1, len(c_vals), figsize=(5 * len(c_vals), 4))

    fig.suptitle('Part C: Hinge Loss Analysis', fontsize=14)

    for i, c in enumerate(c_vals):
        clf = train_svm(overlap_data, overlap_labels, C=c, kernel='linear')

        w, b = get_w_b(clf)

        total_loss = hinge_loss(overlap_data, overlap_labels, w, b)

        sv_count = len(clf.support_vectors_)

        print(f"{c:>8} | {total_loss:>18.4f} | {sv_count:>16}")

        plt.sca(ax_arr[i])

        plot_decision_boundary(overlap_data, overlap_labels, clf, f'C = {c}\nHinge = {total_loss:.4f}')

    print("="*55)

    plt.tight_layout()

    plt.show()

# ============================================================
# PART D
# ============================================================

def generate_circles():
    from sklearn.datasets import make_circles
    X,y = make_circles(n_samples=200,noise=0.05,factor=0.5,random_state=0)
    y[y==0] = -1
    return X,y

def part_d_kernels():
    """
    Use kernel SVMs to separate nonlinear data.

    Instructions for students:
    - Generate concentric circles dataset using generate_circles()
    - Train SVM using:
        - linear kernel
        - polynomial kernel
        - rbf kernel
    - Plot decision boundaries for each kernel
    - Compare performance and separability
    """
    # train SVM with linear, polynomial, and rbf kernels on circles data and plot boundaries

    circle_data, circle_labels = generate_circles()

    kernels = ['linear', 'poly', 'rbf']

    fig, ax_arr = plt.subplots(1, len(kernels), figsize=(5 * len(kernels), 4))

    fig.suptitle('Part D: Kernel Comparison on Concentric Circles', fontsize=14)

    for i, k in enumerate(kernels):
        plt.sca(ax_arr[i])

        clf = train_svm(circle_data, circle_labels, C=1, kernel=k)

        plot_decision_boundary(circle_data, circle_labels, clf, f'Kernel = {k}')

    plt.tight_layout()

    plt.show()

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    part_a_effect_of_c()
    part_b_noise_sensitivity()
    part_c_hinge_analysis()
    part_d_kernels()