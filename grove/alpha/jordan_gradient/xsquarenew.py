import time
from pyquil.api import get_qc
from jordan_gradient import estimate_gradient

# --- Step 1: Define the function ---
def f(x):
    return x**2

# --- Step 2: Define the oracle-like perturbation output ---
def oracle_output(x, h):
    # Jordan's algorithm uses a perturbation value
    # Here we simply return f(x + h) - f(x)
    return f(x + h) - f(x)

# --- Step 3: Wrap estimate_gradient ---
def quantum_gradient(x, h, precision=3, gradient_max=10):
    # Explicitly tell PyQuil to use local QVM & quilc in Docker
    qc = get_qc("2q-qvm")
    f_h = oracle_output(x, h)
    return estimate_gradient(f_h, precision, gradient_max=gradient_max, qc=qc)

# --- Step 4: Gradient descent loop ---
def gradient_descent(start_x, h=0.01, lr=0.1, iterations=10):
    x = start_x
    for i in range(iterations):
        grad = quantum_gradient(x, h)
        x -= lr * grad
        print(f"Iteration {i+1}: x = {x:.6f}, grad ≈ {grad:.6f}")
    return x

# --- Step 5: Main run with timing ---
if __name__ == "__main__":
    start_time = time.time()
    final_x = gradient_descent(start_x=5.0, iterations=10)
    end_time = time.time()

    print(f"\nFinal minimum found near: {final_x:.6f}")
    print(f"Total time taken: {end_time - start_time:.4f} seconds")

