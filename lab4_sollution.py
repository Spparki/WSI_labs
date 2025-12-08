import numpy as np

# --- 1. Definicja Funkcji i Gradientu ---


def ackley_function(x):
    """
    Ogólna implementacja funkcji Ackleya dla wektora x (działa dla 1D i nD).
    x: np.array
    """
    x = np.atleast_1d(x)
    n = len(x)

    term1 = -20 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
    term2 = -np.exp(np.sum(np.cos(2 * np.pi * x)) / n)
    return term1 + term2 + 20 + np.e


def ackley_gradient(x):
    """
    Analityczny gradient funkcji Ackleya.
    """
    x = np.atleast_1d(x)
    n = len(x)
    # Zabezpieczenie przed dzieleniem przez zero w punkcie [0,0...]
    epsilon = 1e-15
    r = np.sqrt(np.sum(x**2) / n) + epsilon 

    term1_grad = 20 * np.exp(-0.2 * r) * 0.2 * (x / (n * r))

    # Pochodna drugiego członu (term2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    term2_grad = (2 * np.pi / n) * np.sin(2 * np.pi * x) * np.exp(sum_cos / n)
    return term1_grad + term2_grad


def gradient_descent(start_point, learning_rate, num_iterations, grad_func, cost_func):
    """
    Implementacja Gradient Descent
    """
    x = np.array(start_point, dtype=float)
    for i in range(num_iterations):
        grad = grad_func(x)
        x = x - learning_rate * grad

    return x


start_point_2d = np.array([2.5, 2.5]) # Start z dala od minimum (0,0)
iterations = 500
start_point_1d = 2.5
learning_rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 1.5] # Różne kroki do zbadania

print("1D\n")
for lr in learning_rates:
    final_x = gradient_descent(start_point_1d, lr, iterations, ackley_gradient, ackley_function)
    print(f"Krok: {lr}, Wynik końcowy: {final_x}, Wartość funkcji: {ackley_function(final_x):.5f}")

print("2D\n")
for lr in learning_rates:
    final_x, history = gradient_descent(start_point_2d, lr, iterations, ackley_gradient, ackley_function)
    print(f"Krok: {lr}, Wynik końcowy: {final_x}, Wartość funkcji: {ackley_function(final_x):.5f}")