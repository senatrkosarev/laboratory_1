import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog


def solve_matrix_game_lp(A):
    A = np.array(A, dtype=float)
    n, m = A.shape

    c = np.r_[np.zeros(n), -1.0]
    a_ub, b_ub = [], []
    for j in range(m):
        a_ub.append(np.r_[-A[:, j], 1.0])
        b_ub.append(0.0)
    res = linprog(
        c,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        A_eq=np.array([np.r_[np.ones(n), 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0, 1)] * n + [(None, None)],
        method="highs",
    )

    c2 = np.r_[np.zeros(m), 1.0]
    a_ub2, b_ub2 = [], []
    for i in range(n):
        a_ub2.append(np.r_[A[i, :], -1.0])
        b_ub2.append(0.0)
    res2 = linprog(
        c2,
        A_ub=np.array(a_ub2),
        b_ub=np.array(b_ub2),
        A_eq=np.array([np.r_[np.ones(m), 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0, 1)] * m + [(None, None)],
        method="highs",
    )
    return res.x[:-1], res2.x[:-1], res.x[-1]


def brown_robinson(A, iterations=5000, seed=2026):
    rng = np.random.default_rng(seed)
    A = np.array(A, dtype=float)
    n, m = A.shape
    row_counts = np.zeros(n, dtype=int)
    col_counts = np.zeros(m, dtype=int)
    j = int(rng.integers(m))
    lower, upper = [], []

    for t in range(1, iterations + 1):
        col_counts[j] += 1
        row_payoffs = A @ col_counts
        i = int(np.argmax(row_payoffs))
        row_counts[i] += 1
        col_payoffs = row_counts @ A
        j = int(np.argmin(col_payoffs))
        lower.append(col_payoffs.min() / t)
        upper.append(row_payoffs.max() / t)

    return row_counts / iterations, col_counts / iterations, np.array(lower), np.array(upper)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    A = rng.integers(-100, 101, size=(12, 12))
    p_br, q_br, lower, upper = brown_robinson(A)
    p_lp, q_lp, v_lp = solve_matrix_game_lp(A)
    v_br = (lower[-1] + upper[-1]) / 2

    print("Матрица A:")
    print(A)
    print("Стратегия A (Brown-Robinson):", np.round(p_br, 4))
    print("Стратегия B (Brown-Robinson):", np.round(q_br, 4))
    print("Цена игры Brown-Robinson:", round(v_br, 4))
    print("Цена игры LP:", round(v_lp, 4))

    plt.plot(lower, label="Нижняя оценка")
    plt.plot(upper, label="Верхняя оценка")
    plt.axhline(v_lp, linestyle="--", label="LP")
    plt.xlabel("Итерация")
    plt.ylabel("Цена игры")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
