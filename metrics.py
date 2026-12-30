"""Оценка поиска по ID разделов. Для работы достаточно стандартного Python."""

from statistics import mean


def unique_sections(section_ids):
    """Сохраняем первое появление каждого раздела в ранжированной выдаче."""
    return list(dict.fromkeys(section_ids))


def score_query(ranked_ids, gold_ids):
    """Один вопрос. Достаточно первого совпадения с любым из эталонов."""
    gold = set(gold_ids)
    if not gold:
        raise ValueError("У вопроса должен быть хотя бы один эталонный раздел")

    # Сначала убираем повторы и лишь затем отрезаем первые 10 разделов.
    top10 = unique_sections(ranked_ids)[:10]
    for rank, section_id in enumerate(top10, start=1):
        if section_id in gold:
            return {"hit@5": int(rank <= 5), "rr@10": 1 / rank}
    return {"hit@5": 0, "rr@10": 0.0}


def evaluate(questions, rankings):
    """questions содержит id, type, gold_ids. rankings хранит выдачи по id вопроса."""
    groups = {"all": [], "local": [], "hierarchical": [], "cross-reference": []}
    seen = set()
    for question in questions:
        qid = question["id"]
        kind = question["type"]
        if qid in seen:
            raise ValueError(f"Дублируется ID вопроса {qid}")
        if kind not in groups or kind == "all":
            raise ValueError(f"Неизвестный тип вопроса {kind}")
        seen.add(qid)
        # Отсутствие результата запуска — ошибка. Пустая выдача [] — промах.
        score = score_query(rankings[qid], question["gold_ids"])
        groups[kind].append(score)
        groups["all"].append(score)

    return {
        kind: {
            "n": len(scores),
            "Hit@5": mean(row["hit@5"] for row in scores),
            "MRR@10": mean(row["rr@10"] for row in scores),
        }
        for kind, scores in groups.items() if scores
    }


if __name__ == "__main__":
    # Вымышленные вопросы для ручной проверки, отдельно от итогового эксперимента.
    demo = [
        {"id": "q1", "type": "local", "gold_ids": ["2.1"]},
        {"id": "q2", "type": "hierarchical", "gold_ids": ["2", "2.2"]},
        {"id": "q3", "type": "cross-reference", "gold_ids": ["5.1"]},
    ]
    results = {
        "q1": ["2.1", "2.2", "5.1"],
        "q2": ["5", "5", "2.2", "2"],
        "q3": ["1", "2", "2.1", "5"],
    }
    print("Учебный пример. Позиции первого совпадения — 1, 2, пропуск.")
    for group, row in evaluate(demo, results).items():
        print(f"{group:16}  n={row['n']}  Hit@5={row['Hit@5']:.1%}  MRR@10={row['MRR@10']:.3f}")
