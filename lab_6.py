import random
import numpy as np

print("Введите порядок матрицы: ")
n = int(input())
matrix = np.full((n, n + 1), 0)

print("Введите ручной ввод / случайный ввод (1 / 2)?: ")
choice = int(input())

if (choice == 1):
    for i in range(0, n):
        for j in range(0, n + 1):
            print(f"Введите элемент [{i + 1}], [{j + 1}]: ")
            matrix[i][j] = int(input())

elif (choice == 2):
    print("Введите диапазон случайных чисел (min max): ")
    min_val = float(input("min = "))
    max_val = float(input("max = "))
    for i in range(0, n):
        for j in range(0, n + 1):
            matrix[i][j] = random.uniform(min_val, max_val)

print("-" * 70)
print("Ваша расширенная матрица: ")
print(matrix)

A = matrix[:,:n]
b = matrix[:,n]

def inverse_bordering(A):

    n = A.shape[0]
    
    if n == 1:
        return np.array([[1.0 / A[0, 0]]])
    
    n_prev = n - 1
    
    A_prev = A[:n_prev, :n_prev]
    u_n = A[:n_prev, n_prev:n]
    v_n = A[n_prev:n, :n_prev]
    a_nn = A[n_prev, n_prev]
    
    P_prev = inverse_bordering(A_prev)
    
    alpha_n = a_nn - (v_n @ P_prev @ u_n).item()
    
    if abs(alpha_n) < 1e-12:
        raise ValueError("Матрица вырождена")
    
    r_n = - (P_prev @ u_n) / alpha_n
    
    q_n = - (v_n @ P_prev) / alpha_n
    
    term = (P_prev @ u_n) @ (v_n @ P_prev) / alpha_n
    
    A_inv = np.zeros((n, n))
    A_inv[:n_prev, :n_prev] = P_prev + term
    A_inv[:n_prev, n_prev:n] = r_n
    A_inv[n_prev:n, :n_prev] = q_n
    A_inv[n_prev, n_prev] = 1.0 / alpha_n
    
    return A_inv


def solve_bordering(A, b):

    A_inv = inverse_bordering(A)
    return A_inv @ b

solution = solve_bordering(A, b)

if solution is not None:
    print("\nРешение системы:")
    for i in range(n):
        print(f"x{i + 1} = {solution[i]:.10f}")
    
    Ax = A @ solution
    errors = [abs(Ax[i] - b[i]) for i in range(n)]
    max_error = max(errors)
    
    for i in range(n):
        print(f"Подстановка в {i + 1} уравнение: {errors[i]}")

    print(f"\nМаксимальная погрешность A*x = b: {max_error:.2e}")