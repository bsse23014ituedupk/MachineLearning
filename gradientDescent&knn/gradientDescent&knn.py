import numpy as np
import time
import matplotlib.pyplot as plt

# ================================
# PART A — GRADIENT DESCENT
# ================================


def scalar_function(x):
    return x**2 + 5


def scalar_gradient(x):
    # TODO: return derivative of f(x)
    return 2 * x


def gradient_descent_scalar(x0, alpha, steps=20):
    x = x0
    history = []
    for _ in range(steps):
        # TODO: update x using gradient descent
        x = x - alpha * scalar_gradient(x)
        history.append(x)
    return history


def surface_function(v):
    x, y = v
    return x**2 + 3 * y**2


def surface_gradient(v):
    # TODO: return gradient as numpy array
    x, y = v
    # return the vector of gradient at 0 index wrt x partial derivative at 1 w.r.t y
    return np.array([2 * x, 6 * y])


def gradient_descent_vector(v0, alpha, steps=50):
    v = v0.copy()
    history = []
    for i in range(steps):
        # TODO: update v using gradient descent
        gradient = surface_gradient(v)
        v = v - alpha * gradient
        history.append(v.copy())
        # if i < 10:
        #     print(f"Iteration {i+1:<2} | {v[0]:<10.4f} | {v[1]:<10.4f}")
    return np.array(history)


def plot_trajectory(history):
    """
    Plots optimization trajectory for 2D gradient descent
    """
    history = np.array(history)
    plt.plot(history[:, 0], history[:, 1], marker="o")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Gradient Descent Trajectory")
    plt.show()


# # ================================
# # PART B — KNN
# # ===================== ===========

def generate_dataset(n=100, seed=42):
    np.random.seed(seed)
    class0 = np.random.multivariate_normal([0, 0], np.eye(2), n//2)
    class1 = np.random.multivariate_normal([2, 2], np.eye(2), n//2)
    X = np.vstack([class0, class1])
    y = np.array([0]*(n//2) + [1]*(n//2))
    return X, y

def euclidean_distance_loop(x, y):
    # TODO: compute Euclidean distance using a loop
    sum=0
    for i in range(len(x)):
        diffirance=x[i]-y[i]
        sum+=diffirance**2
    result=np.sqrt(sum)
    return result

def euclidean_distance_vectorized(x, y):
    # TODO: compute Euclidean distance using NumPy
    result=np.sqrt(np.sum((x-y)**2))
    return result
# Verification
# point1 = np.array([1, 2])
# point2 = np.array([4, 6])
# print(f"Loop Result: {euclidean_distance_loop(point1, point2)}")
# print(f"Vectorized Result: {euclidean_distance_vectorized(point1, point2)}")   

def knn_predict(x_test, X_train, y_train, k):
    # TODO:

    # 1. compute distances (no loops) 
    # Compute distances from x_test to all rows in X_train using broadcasting
    # (X_train - x_test) subtracts the test point from every row of the training set automatically.
    # .sum(axis=1) ensures we sum across the features columns for each individual sample.
    dis = np.sqrt(np.sum((X_train - x_test) ** 2, axis=1))

   # 2. use np.argpartition (no full sort)
    ind = np.argpartition(dis, k)[:k]

    # Get their labels
    lab = y_train[ind]

     # 3. majority vote
    values, counts = np.unique(lab, return_counts=True)
    predicted_label = values[np.argmax(counts)]

    return predicted_label


# ================================
# PERFORMANCE COMPARISON UTILITIES
# ================================

def time_function(func, *args, repeats=1000):
    start = time.time()
    for _ in range(repeats):
        func(*args)
    end = time.time()
    return end - start

def compare_distance_performance(dim=1000):
    x = np.random.rand(dim)
    y = np.random.rand(dim)

    loop_time = time_function(euclidean_distance_loop, x, y)
    vec_time = time_function(euclidean_distance_vectorized, x, y)

    print(f"Loop-based distance time: {loop_time:.6f}s")
    print(f"Vectorized distance time: {vec_time:.6f}s")
    print(f"Speedup: {loop_time / vec_time:.2f}x")

def compare_knn_performance(n_samples=5000, n_features=10):
    X, y = generate_dataset(n_samples)
    x_test = X[0]
    k = 5

    start = time.time()
    for i in range(len(X)):
        euclidean_distance_loop(x_test, X[i])
    loop_time = time.time() - start

    start = time.time()
    _ = np.linalg.norm(X - x_test, axis=1)
    vec_time = time.time() - start

    print(f"KNN distance computation (loop): {loop_time:.6f}s")
    print(f"KNN distance computation (vectorized): {vec_time:.6f}s")
    print(f"Speedup: {loop_time / vec_time:.2f}x")


if __name__ == "__main__":
    # --- PART A: GRADIENT DESCENT ---
    print("Task A1: Scalar Gradient Descent")
    
    start_x = 10
    learning_rates = [0.1, 1.0, 1.1]   # Test cases
    
    for lr in learning_rates:
        result_list = gradient_descent_scalar(start_x, lr)
        print(f"Learning Rate {lr} : Final x = {result_list[-1]:.4f}")

    print("\nTask A2: Vector Surface Gradient Descent")
    
    start_point = np.array([5.0, 5.0])
    
    # Converging case
    trajectory = gradient_descent_vector(start_point, 0.1)
    
    print("First 5 iterations of Task A2:")
    print(trajectory[:5])
    # plot_trajectory(trajectory)  # Uncomment to see the plot


    # --- PART B: KNN ---
    print("\nTask B1: Distance Verification")
    
    data_X, data_y = generate_dataset(n=200)
    point1, point2 = data_X[0], data_X[1]
    
    print(f"Loop Method: {euclidean_distance_loop(point1, point2):.4f}")
    print(f"Vectorized Method: {euclidean_distance_vectorized(point1, point2):.4f}")


    print("\nTask B5: Effect of k")
    
    test_point = np.array([1.0, 1.0])
    
    for k in [1, 5, len(data_X)]:
        
        # If k equals dataset size, reduce by 1
        real_k = k if k < len(data_X) else len(data_X) - 1
        
        pred = knn_predict(test_point, data_X, data_y, real_k)
        print(f"k = {k:<3} | Prediction: {pred}")
        
        compare_distance_performance()
        compare_knn_performance()

