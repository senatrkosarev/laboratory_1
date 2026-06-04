import numpy as np

RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_weights(matrix):
    matrix = np.array(matrix, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    index = int(np.argmax(eigenvalues.real))
    lambda_max = eigenvalues[index].real
    weights = np.abs(eigenvectors[:, index].real)
    weights = weights / weights.sum()
    n = matrix.shape[0]
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0
    cr = ci / RI[n] if RI.get(n, 0) else 0
    return weights, lambda_max, ci, cr


def input_pairwise_matrix(names):
    n = len(names)
    matrix = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            value = float(input(f"Насколько '{names[i]}' важнее '{names[j]}'? "))
            matrix[i, j] = value
            matrix[j, i] = 1 / value
    return matrix


def read_consistent_matrix(names):
    while True:
        matrix = input_pairwise_matrix(names)
        weights, lambda_max, ci, cr = ahp_weights(matrix)
        print("weights=", np.round(weights, 4), "CI=", round(ci, 4), "CR=", round(cr, 4))
        if cr <= 0.1:
            return matrix, weights
        print("CR > 0.1, введите матрицу повторно.")


def pairwise_from_weights(weights):
    weights = np.array(weights, dtype=float)
    return weights[:, None] / weights[None, :]


if __name__ == "__main__":
    criteria = ["Производительность", "Стоимость", "Масштабируемость", "Простота поддержки"]
    alternatives = ["PostgreSQL", "MongoDB", "Redis", "Cassandra", "MySQL", "DynamoDB"]

    # Для воспроизводимого примера используются согласованные матрицы.
    # Для ручного ввода замените матрицы на вызовы read_consistent_matrix(...).
    criteria_weights = np.array([0.35, 0.20, 0.25, 0.20])
    local_weights = {
        "Производительность": np.array([0.20, 0.14, 0.32, 0.18, 0.10, 0.06]),
        "Стоимость": np.array([0.24, 0.16, 0.20, 0.12, 0.22, 0.06]),
        "Масштабируемость": np.array([0.15, 0.17, 0.10, 0.26, 0.10, 0.22]),
        "Простота поддержки": np.array([0.30, 0.16, 0.18, 0.08, 0.23, 0.05]),
    }

    criteria_matrix = pairwise_from_weights(criteria_weights)
    w_criteria, _, ci, cr = ahp_weights(criteria_matrix)
    print("Criteria weights:", np.round(w_criteria, 4), "CI=", round(ci, 4), "CR=", round(cr, 4))

    local_matrix = []
    for criterion in criteria:
        matrix = pairwise_from_weights(local_weights[criterion])
        weights, _, ci, cr = ahp_weights(matrix)
        print(criterion, np.round(weights, 4), "CI=", round(ci, 4), "CR=", round(cr, 4))
        local_matrix.append(weights)

    global_priorities = np.column_stack(local_matrix) @ w_criteria
    ranking = sorted(zip(alternatives, global_priorities), key=lambda item: item[1], reverse=True)
    print("Итоговый рейтинг:")
    for name, value in ranking:
        print(f"{name:12s}: {value:.4f}")
