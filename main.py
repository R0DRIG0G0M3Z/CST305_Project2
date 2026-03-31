"""
Rodrigo Gomez
CST-305 Project 2 Runge-Kutta-Fehlberg (RKF45) for ODE

Packages used: math, time, numpy, matplotlib, scipy
Approach:
This program solves an ODE using the Runge-Kutta-Fehlberg 4(5) method.
It also compares the result with Euler's method and, for the original assignment equation, with the exact solution.
"""

import math
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expi

DEFAULT_EXPR = "-y + log(x)"


def make_function(expr):
    def f(x, y):
        safe = {
            "x": x,
            "y": y,
            "log": math.log,
            "ln": math.log,
            "exp": math.exp,
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "pi": math.pi,
            "e": math.e
        }
        return eval(expr, {"__builtins__": {}}, safe)
    return f


def exact_solution_original(x):
    c = math.exp(2) * (1 - math.log(2)) + expi(2)
    return math.log(x) - math.exp(-x) * expi(x) + c * math.exp(-x)


def rkf45_step(f, x, y, h):
    k1 = h * f(x, y)
    k2 = h * f(x + h / 4.0, y + k1 / 4.0)
    k3 = h * f(x + 3.0 * h / 8.0, y + 3.0 * k1 / 32.0 + 9.0 * k2 / 32.0)
    k4 = h * f(
        x + 12.0 * h / 13.0,
        y + 1932.0 * k1 / 2197.0 - 7200.0 * k2 / 2197.0 + 7296.0 * k3 / 2197.0
    )
    k5 = h * f(
        x + h,
        y + 439.0 * k1 / 216.0 - 8.0 * k2 + 3680.0 * k3 / 513.0 - 845.0 * k4 / 4104.0
    )
    k6 = h * f(
        x + h / 2.0,
        y - 8.0 * k1 / 27.0 + 2.0 * k2 - 3544.0 * k3 / 2565.0
        + 1859.0 * k4 / 4104.0 - 11.0 * k5 / 40.0
    )

    y4 = y + 25.0 * k1 / 216.0 + 1408.0 * k3 / 2565.0 + 2197.0 * k4 / 4104.0 - k5 / 5.0
    y5 = y + 16.0 * k1 / 135.0 + 6656.0 * k3 / 12825.0 + 28561.0 * k4 / 56430.0 \
        - 9.0 * k5 / 50.0 + 2.0 * k6 / 55.0

    error_estimate = abs(y5 - y4)
    return y5, error_estimate, (k1, k2, k3, k4, k5, k6), y4


def euler_step(f, x, y, h):
    return y + h * f(x, y)


def solve_rkf(expr=DEFAULT_EXPR, x0=2.0, y0=1.0, h=0.3, n_steps=1000):
    f = make_function(expr)

    x_values = [x0]
    y_values = [y0]
    errors = [0.0]
    detailed_steps = []

    x = x0
    y = y0

    start = time.perf_counter()

    for n in range(n_steps):
        y_next, err, k_values, y4 = rkf45_step(f, x, y, h)

        detailed_steps.append({
            "n": n,
            "x_n": x,
            "y_n": y,
            "k1": k_values[0],
            "k2": k_values[1],
            "k3": k_values[2],
            "k4": k_values[3],
            "k5": k_values[4],
            "k6": k_values[5],
            "y4": y4,
            "y5": y_next,
            "local_error": err
        })

        x += h
        y = y_next

        x_values.append(x)
        y_values.append(y)
        errors.append(err)

    elapsed = time.perf_counter() - start

    return np.array(x_values), np.array(y_values), np.array(errors), detailed_steps, elapsed


def solve_euler(expr=DEFAULT_EXPR, x0=2.0, y0=1.0, h=0.3, n_steps=1000):
    f = make_function(expr)

    x_values = [x0]
    y_values = [y0]

    x = x0
    y = y0

    start = time.perf_counter()

    for _ in range(n_steps):
        y = euler_step(f, x, y, h)
        x += h
        x_values.append(x)
        y_values.append(y)

    elapsed = time.perf_counter() - start

    return np.array(x_values), np.array(y_values), elapsed


def print_table(x_rkf, y_rkf, expr):
    print("\nTABLE FOR n = 0 TO 5")
    print("-" * 78)

    if expr == DEFAULT_EXPR:
        print(f"{'n':<5}{'x_n':<12}{'RKF y_n':<18}{'True solution':<18}{'|error|':<18}")
        print("-" * 78)
        for n in range(6):
            yt = exact_solution_original(x_rkf[n])
            err = abs(y_rkf[n] - yt)
            print(f"{n:<5}{x_rkf[n]:<12.6f}{y_rkf[n]:<18.9f}{yt:<18.9f}{err:<18.9f}")
    else:
        print(f"{'n':<5}{'x_n':<12}{'RKF y_n':<18}")
        print("-" * 78)
        for n in range(6):
            print(f"{n:<5}{x_rkf[n]:<12.6f}{y_rkf[n]:<18.9f}")


def run_variation_tests():
    print("\nPERFORMANCE TESTS")
    print("-" * 90)

    cases = [
        ("Original problem", DEFAULT_EXPR, 2.0, 1.0, 0.3, 1000),
        ("Variation 1: smaller step size", DEFAULT_EXPR, 2.0, 1.0, 0.15, 1000),
        ("Variation 2: different initial value", DEFAULT_EXPR, 2.0, 1.5, 0.3, 1000)
    ]

    print(f"{'Case':<35}{'Steps':<10}{'Function evals':<18}{'Time (s)':<12}{'Final y':<15}")
    print("-" * 90)

    for name, expr, x0, y0, h, n_steps in cases:
        x_rkf, y_rkf, _, _, elapsed = solve_rkf(expr, x0, y0, h, n_steps)
        function_evals = 6 * n_steps
        print(f"{name:<35}{n_steps:<10}{function_evals:<18}{elapsed:<12.6f}{y_rkf[-1]:<15.9f}")


def main():
    print("CST-305 Project 2 - Runge-Kutta-Fehlberg (RKF45) for ODE")
    print("Press Enter to use the assignment default values.\n")

    expr = input(f"f(x,y) = {DEFAULT_EXPR} ").strip()
    if not expr:
        expr = DEFAULT_EXPR

    x0_text = input("x0 = 2 ").strip()
    y0_text = input("y0 = 1 ").strip()
    h_text = input("h = 0.3 ").strip()
    n_text = input("Number of steps = 1000 ").strip()

    x0 = float(x0_text) if x0_text else 2.0
    y0 = float(y0_text) if y0_text else 1.0
    h = float(h_text) if h_text else 0.3
    n_steps = int(n_text) if n_text else 1000

    x_rkf, y_rkf, errors, details, rkf_time = solve_rkf(expr, x0, y0, h, n_steps)
    x_euler, y_euler, euler_time = solve_euler(expr, x0, y0, h, n_steps)

    print_table(x_rkf, y_rkf, expr)

    print("\nFIRST RKF STEP DETAILS")
    print("-" * 78)
    first = details[0]
    print(f"k1 = {first['k1']:.9f}")
    print(f"k2 = {first['k2']:.9f}")
    print(f"k3 = {first['k3']:.9f}")
    print(f"k4 = {first['k4']:.9f}")
    print(f"k5 = {first['k5']:.9f}")
    print(f"k6 = {first['k6']:.9f}")
    print(f"Fourth-order estimate  y1^(4) = {first['y4']:.9f}")
    print(f"Fifth-order estimate   y1^(5) = {first['y5']:.9f}")
    print(f"Estimated local error        = {first['local_error']:.9e}")

    print("\nCOMPUTATION SUMMARY")
    print("-" * 78)
    print(f"RKF steps performed: {n_steps}")
    print(f"RKF function evaluations: {6 * n_steps}")
    print(f"RKF execution time: {rkf_time:.6f} seconds")
    print(f"Euler execution time: {euler_time:.6f} seconds")
    print(f"Final RKF point:   ({x_rkf[-1]:.6f}, {y_rkf[-1]:.9f})")
    print(f"Final Euler point: ({x_euler[-1]:.6f}, {y_euler[-1]:.9f})")

    if expr == DEFAULT_EXPR:
        true_final = exact_solution_original(x_rkf[-1])
        rkf_global_error = abs(y_rkf[-1] - true_final)
        euler_global_error = abs(y_euler[-1] - true_final)
        print(f"True solution at final x: {true_final:.9f}")
        print(f"RKF final absolute error: {rkf_global_error:.9e}")
        print(f"Euler final absolute error: {euler_global_error:.9e}")

    run_variation_tests()

    plt.figure(figsize=(10, 6))
    plt.plot(x_rkf, y_rkf, label="RKF45")
    plt.plot(x_euler, y_euler, "--", label="Euler")

    if expr == DEFAULT_EXPR:
        y_true = np.array([exact_solution_original(x) for x in x_rkf])
        plt.plot(x_rkf, y_true, label="True solution")

    plt.title("Comparison of RKF45 and Euler Solutions")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()