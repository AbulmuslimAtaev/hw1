"""Оценка выдачи по первому найденному эталонному разделу."""
from statistics import mean


def score_query(ranked_ids, gold_ids):
    if not gold_ids:
        raise ValueError("У вопроса должен быть хотя бы один эталонный раздел")
    top10 = list(dict.fromkeys(ranked_ids))[:10]
    for rank, sid in enumerate(top10, start=1):
        if sid in gold_ids:
            return {"first_rank": rank, "Hit@5": int(rank <= 5), "RR@10": 1 / rank}
    return {"first_rank": None, "Hit@5": 0, "RR@10": 0.0}


def summarize(rows):
    """Каждый вопрос имеет одинаковый вес, включая промахи."""
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["type"], []).append(row)
    return [
        {
            "group": kind,
            "n": len(items),
            "Hit@5": mean(row["Hit@5"] for row in items),
            "MRR@10": mean(row["RR@10"] for row in items),
        }
        for kind, items in groups.items()
    ]
