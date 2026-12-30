"""Поиск по документации PostgreSQL с учётом оглавления и без него."""
import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from statistics import mean

from index import DATA, Encoder, build_index, read_index
from search import METHODS, predict

RESULTS = DATA.parent / "results"


def score_query(ranked_ids, gold_ids):
    if not gold_ids:
        raise ValueError("У вопроса должен быть хотя бы один эталонный раздел")
    top10 = list(dict.fromkeys(ranked_ids))[:10]
    for rank, sid in enumerate(top10, start=1):
        if sid in gold_ids:
            return {"first_rank": rank, "Hit@5": int(rank <= 5), "RR@10": 1 / rank}
    return {"first_rank": None, "Hit@5": 0, "RR@10": 0.0}


def summarize(rows):
    """Промахи входят в среднее с нулевым баллом."""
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


def validate(questions, sections):
    nodes = {}
    for section in sections:
        sid = section["section_id"]
        parent = sid.rpartition(".")[0] or None
        if sid in nodes or section["parent_id"] != parent or (parent and parent not in nodes):
            raise ValueError(f"Ошибка дерева в {sid}")
        nodes[sid] = section

    expected = {"local": 10, "hierarchical": 10, "cross-reference": 10}
    if Counter(q["type"] for q in questions) != expected:
        raise ValueError("В каждой из трёх групп должно быть по 10 вопросов")
    for field in ("id", "question"):
        if len({q[field] for q in questions}) != len(questions):
            raise ValueError(f"Повторяется {field}")
    for q in questions:
        gold = q["gold_ids"]
        if not gold or len(set(gold)) != len(gold) or set(gold) - nodes.keys():
            raise ValueError(f"Некорректные ID разделов у {q['id']}")
        if q["type"] == "local":
            valid = len(gold) == 1
        elif q["type"] == "hierarchical":
            valid = len(gold) >= 2 and all(nodes[x]["parent_id"] == gold[0] for x in gold[1:])
        else:
            link = q["link"]
            source = nodes[gold[0]]
            valid = (
                gold == [link["from"], link["to"]]
                and link["to"] in source["references"]
                and source["first_page"] <= link["pdf_page"] <= source["last_page"]
            )
        if not valid:
            raise ValueError(f"Эталон не соответствует типу вопроса {q['id']}")


def evaluate(questions, found):
    rankings, metrics = [], []
    for method in METHODS:
        rows = []
        for q in questions:
            qid, gold = q["id"], q["gold_ids"]
            top = [r["section_id"] for r in found[qid][method]]
            rows.append({
                "id": qid, "type": q["type"], "method": method,
                "gold_ids": " ".join(gold), "top10": " ".join(top),
                **score_query(top, gold),
            })
        rankings.extend(rows)
        metrics.extend({"method": method, **row} for row in summarize(rows))
    return rankings, metrics


def write_csv(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_results(chunks, rankings, metrics):
    RESULTS.mkdir(exist_ok=True)
    write_csv("rankings.csv", rankings)
    write_csv("metrics.csv", metrics)
    with (RESULTS / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for items in chunks.values():
            for chunk in items:
                print(json.dumps(asdict(chunk)), file=f)


def show(question, found, sections, gold=()):
    names = {s["section_id"]: s["title"] for s in sections}
    print(question)
    if gold:
        print("Эталонные разделы (*)", ", ".join(f"{sid} «{names[sid]}»" for sid in gold))
    for method, rows in found.items():
        header = method
        if gold:
            score = score_query([r["section_id"] for r in rows], gold)
            rank = score["first_rank"] or "вне топ-10"
            header += (f"  |  позиция первого эталона {rank}"
                       f"  |  Hit@5 {score['Hit@5']}  |  RR@10 {score['RR@10']:.3f}")
        print("\n" + header)
        for i, row in enumerate(rows, 1):
            sid = row["section_id"]
            via = ""
            if row["source_id"] != sid:
                via = f" (через {row['source_id']}, собственная оценка {row['own_score']:.4f})"
            print(f"{i:2} {'*' if sid in gold else ' '} {sid:10} {row['score']:.4f}  "
                  f"{row['chunk_id']}  {names[sid]}{via}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Пересобрать индекс из PDF")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show", help="Показать обе выдачи для вопроса по ID, например X09")
    mode.add_argument("--query", help="Поиск по новому вопросу. Нужна модель E5")
    args = parser.parse_args()
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    queries = {q["id"]: q["question"] for q in questions}
    load = build_index if args.rebuild else read_index
    sections, vectors = load(queries)
    validate(questions, sections)

    if args.query:
        _, found = predict(sections, vectors, {"custom": Encoder().question(args.query)})
        show(args.query, found["custom"], sections)
    elif args.show:
        qid = args.show.upper()
        if qid not in queries:
            parser.error("Укажите букву L, H или X и номер от 01 до 10, например X09.")
        q = next(q for q in questions if q["id"] == qid)
        _, found = predict(sections, vectors, {qid: vectors["queries"][qid]})
        show(f"{qid}  {q['question']}", found[qid], sections, q["gold_ids"])
    else:
        chunks, found = predict(sections, vectors, vectors["queries"])
        rankings, metrics = evaluate(questions, found)
        save_results(chunks, rankings, metrics)
        print(f"Разделов {len(sections)}, вопросов {len(questions)}.")
        for method, items in chunks.items():
            mixed = sum(len(c.parts) > 1 for c in items)
            print(f"{method}   всего чанков {len(items)}, из нескольких разделов {mixed}")
        print(f"\n{'method':18} {'group':17} {'n':>3}   Hit@5   MRR@10")
        for r in metrics:
            print(f"{r['method']:18} {r['group']:17} {r['n']:3} "
                  f"{r['Hit@5']:7.3f} {r['MRR@10']:8.4f}")


if __name__ == "__main__":
    main()
