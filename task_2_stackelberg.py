import numpy as np
from scipy.optimize import linprog


def solve_stackelberg_security(nodes, values, costs, p_def, p_no_def, budget):
    values = np.array(values, dtype=float)
    costs = np.array(costs, dtype=float)
    p_def = np.array(p_def, dtype=float)
    p_no_def = np.array(p_no_def, dtype=float)
    n = len(nodes)

    c = np.r_[np.zeros(n), 1.0]
    a_ub, b_ub = [], []
    for i in range(n):
        row = np.zeros(n + 1)
        row[i] = values[i] * (p_def[i] - p_no_def[i])
        row[-1] = -1.0
        a_ub.append(row)
        b_ub.append(-values[i] * p_no_def[i])
    a_ub.append(np.r_[costs, 0.0])
    b_ub.append(budget)

    res = linprog(
        c,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        bounds=[(0, 1)] * n + [(0, None)],
        method="highs",
    )
    coverage = res.x[:-1]
    damage = values * (coverage * p_def + (1 - coverage) * p_no_def)
    target = nodes[int(np.argmax(damage))]
    return coverage, damage, res.x[-1], target


if __name__ == "__main__":
    nodes = ["API Gateway", "Auth Server", "Billing DB", "Object Storage", "Monitoring", "CI/CD Runner"]
    values = [90, 75, 130, 110, 45, 65]
    costs = [28, 22, 40, 35, 12, 18]
    p_def = [0.12, 0.10, 0.08, 0.10, 0.18, 0.15]
    p_no_def = [0.62, 0.58, 0.72, 0.68, 0.45, 0.55]
    coverage, damage, z, target = solve_stackelberg_security(
        nodes, values, costs, p_def, p_no_def, budget=75
    )
    for name, cov, dmg in zip(nodes, coverage, damage):
        print(f"{name:15s}: coverage={cov:.3f}, expected_damage={dmg:.3f}")
    print("Worst expected damage:", round(z, 3))
    print("Attacker target:", target)
