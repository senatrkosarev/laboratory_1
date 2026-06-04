import math


def evaluate_strategy(envs):
    outcomes = []
    for env_name, (env_probability, results) in envs.items():
        for result_name, (result_probability, payoff) in results.items():
            probability = env_probability * result_probability
            if probability > 0:
                outcomes.append((probability, payoff, env_name, result_name))
    emv = sum(probability * payoff for probability, payoff, _, _ in outcomes)
    variance = sum(probability * (payoff - emv) ** 2 for probability, payoff, _, _ in outcomes)
    return emv, math.sqrt(variance), outcomes


if __name__ == "__main__":
    strategies = {
        "Быстрый релиз": {
            "Стабильная нагрузка": (0.55, {"Успех": (0.70, 850), "Частичный успех": (0.22, 380), "Провал": (0.08, -260)}),
            "Пиковая нагрузка": (0.30, {"Успех": (0.38, 620), "Частичный успех": (0.37, 140), "Провал": (0.25, -650)}),
            "Сбой зависимости": (0.15, {"Успех": (0.15, 220), "Частичный успех": (0.30, -120), "Провал": (0.55, -900)}),
        },
        "Тестирование": {
            "Стабильная нагрузка": (0.55, {"Успех": (0.82, 700), "Частичный успех": (0.15, 300), "Провал": (0.03, -120)}),
            "Пиковая нагрузка": (0.30, {"Успех": (0.62, 520), "Частичный успех": (0.28, 180), "Провал": (0.10, -420)}),
            "Сбой зависимости": (0.15, {"Успех": (0.35, 200), "Частичный успех": (0.40, -60), "Провал": (0.25, -520)}),
        },
        "Отмена": {
            "Стабильная нагрузка": (0.55, {"Успех": (1.0, -80), "Частичный успех": (0.0, 0), "Провал": (0.0, 0)}),
            "Пиковая нагрузка": (0.30, {"Успех": (1.0, -80), "Частичный успех": (0.0, 0), "Провал": (0.0, 0)}),
            "Сбой зависимости": (0.15, {"Успех": (1.0, -80), "Частичный успех": (0.0, 0), "Провал": (0.0, 0)}),
        },
    }

    for name, tree in strategies.items():
        emv, sigma, _ = evaluate_strategy(tree)
        score = emv - 0.35 * sigma
        print(f"{name:15s}: EMV={emv:.2f}, sigma={sigma:.2f}, score={score:.2f}")
