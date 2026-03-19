
import numpy as np
import matplotlib.pyplot as plt

# ================================
# DATA GENERATION
# ================================

def generate_dataset(n=10, noise_std=0.1, seed=42):
    np.random.seed(seed)
    x = np.linspace(0, 1, n)
    y = np.sin(2 * np.pi * x) + np.random.normal(0, noise_std, size=n)
    return x.reshape(-1, 1), y.reshape(-1, 1)

# ================================
# FEATURE ENGINEERING
# ================================

def build_polynomial_features(x, degree):
    """
    Build Vandermonde-style matrix including bias term.
    X = [1, x, x^2, x^3, ..., x^degree]
    """
    x = np.asarray(x).reshape(-1)          
    X = np.vander(x, N=degree + 1, increasing=True)
    return X
# ================================
# NORMAL EQUATION
# ================================

def normal_equation(X, y):
    """
    Implement: (X^T X)^(-1) X^T y
    """
    XT = X.T
    w = np.linalg.inv(XT @ X) @ XT @ y
    return w

# ================================
# RIDGE REGRESSION
# ================================

def ridge_regression(X, y, lambda_):
    """
    Implement: (X^T X + λI)^(-1) X^T y
    Do NOT regularize bias term
    """
    n_features = X.shape[1]
    
    I = np.eye(n_features)
    I[0, 0] = 0   # Do NOT regularize bias term
    
    XT = X.T
    w = np.linalg.inv(XT @ X + lambda_ * I) @ XT @ y
    return w

# ================================
# ANALYSIS UTILITIES
# ================================

def compute_condition_number(X):
    return np.linalg.cond(X.T @ X)

def plot_results(x_train, y_train, x_plot, y_plot, title="Model Fit"):
    plt.scatter(x_train, y_train)
    plt.plot(x_plot, y_plot)
    plt.title(title)
    plt.show()

# ================================
# UNIT TESTS
# ================================

def test_polynomial_shape():
    x, _ = generate_dataset()
    X = build_polynomial_features(x, 20)
    assert X.shape[1] == 21, "Feature matrix should include bias + 20 degrees"

def test_normal_equation_solution():
    x, y = generate_dataset()
    X = build_polynomial_features(x, 2)
    w = normal_equation(X, y)
    assert w.shape[0] == X.shape[1], "Weight dimension mismatch"

def test_ridge_reduces_norm():
    x, y = generate_dataset()
    X = build_polynomial_features(x, 20)
    w_no_reg = normal_equation(X, y)
    w_reg = ridge_regression(X, y, 1.0)
    assert np.linalg.norm(w_reg) < np.linalg.norm(w_no_reg),         "Ridge should reduce coefficient magnitude"

def run_all_tests():
    test_polynomial_shape()
    test_normal_equation_solution()
    test_ridge_reduces_norm()
    print("All tests passed.")

if __name__ == "__main__":
    run_all_tests()
