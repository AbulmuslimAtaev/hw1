"""Одна команда для ранжирования и проверки обеих систем."""
import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict

from config import DATA, METHODS, RESULTS
from index import Encoder, build_index, read_index
from metrics import evaluate, score_query
from search import make_chunks, search


def validate(questions, sections):
    nodes = {}
    for s in sections:
        sid = s["section_id"]
        parent = sid.rpartition(".")[0] or None
        if sid in nodes or s["parent_id"] != parent or (parent and parent not in nodes):
            raise ValueError(f"Ошибка дерева в {sid}")
        nodes[sid] = s

    expected = {"local": 10, "hierarchical": 10, "cross-reference": 10}
    if Counter(q["type"] for q in questions) != expected:
        raise ValueError("Для этого эксперимента требуется три группы по 10 вопросов")
    for field in ("id", "question"):
        if len({q[field] for q in questions}) != len(questions):
            raise ValueError(f"Повторяется {field}")
    for q in questions:
        gold = q["gold_ids"]
        good = bool(gold) and len(set(gold)) == len(gold) and set(gold) <= nodes.keys()
        if good and q["type"] == "local":
            good = len(gold) == 1
        elif good and q["type"] == "hierarchical":
            good = len(gold) >= 2 and all(nodes[x]["parent_id"] == gold[0] for x in gold[1:])
        elif good:
            link = q["link"]
            source = nodes[link["from"]]
            good = (gold == [link["from"], link["to"]] and link["to"] in source["references"]
                    and source["first_page"] <= link["pdf_page"] <= source["last_page"])
        if not good:
            raise ValueError(f"Проверить эталон {q['id']}")


def predict(sections, vectors, queries):
    """На этапе поиска известны лишь векторы. Оценивание идёт отдельно."""
    chunks = {m: make_chunks(sections, m) for m in METHODS}
    found = {}
    for qid, query_vec in queries.items():
        found[qid] = {m: search(sections, chunks[m], vectors[m], query_vec, m)[:10]
                      for m in METHODS}
    return chunks, found


def save_results(questions, chunks, found):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for method in METHODS:
            for c in chunks[method]:
                print(json.dumps(asdict(c), ensure_ascii=False), file=f)

    metrics = {}
    columns = ["id", "type", "method", "gold_ids", "top10", "first_rank", "Hit@5", "RR@10"]
    with (RESULTS / "rankings.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for method in METHODS:
            rankings = {}
            for q in questions:
                qid = q["id"]
                gold = q["gold_ids"]
                top = [r["section_id"] for r in found[qid][method]]
                rankings[qid] = top
                score = score_query(top, gold)
                rank = next((i for i, sid in enumerate(top, 1) if sid in gold), None)
                writer.writerow([qid, q["type"], method, " ".join(gold), " ".join(top),
                                 rank, score["hit@5"], score["rr@10"]])
            metrics[method] = evaluate(questions, rankings)

    with (RESULTS / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "group", "n", "Hit@5", "MRR@10"])
        print(f"{'method':18} {'group':17} {'n':>3}   Hit@5   MRR@10")
        for method, groups in metrics.items():
            for kind, row in groups.items():
                n, hit, mrr = row["n"], row["Hit@5"], row["MRR@10"]
                writer.writerow([method, kind, n, hit, mrr])
                print(f"{method:18} {kind:17} {n:3} {hit:7.3f} {mrr:8.4f}")
    (RESULTS / "details.json").write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")


def show(what, found, sections, gold=()):
    names = {s["section_id"]: s["title"] for s in sections}
    print("\n" + what)
    if gold:
        print("Эталон —", ", ".join(gold))
    for method, rows in found.items():
        print(f"\n{method}")
        for i, r in enumerate(rows, 1):
            sid = r["section_id"]
            via = "" if r["source_id"] == sid else " через " + r["source_id"]
            print(f"{i:2} {'*' if sid in gold else ' '} {sid:10} {r['score']:.4f}  "
                  f"{r['chunk_id']}{via}  {names[sid]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Заново извлечь PDF и запустить E5")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show", help="Разобрать один тестовый вопрос по ID, например X05")
    mode.add_argument("--query", help="Поиск по новому вопросу. Нужна модель E5")
    args = parser.parse_args()
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    queries = {q["id"]: q["question"] for q in questions}
    sections, vectors = (build_index if args.rebuild else read_index)(queries)
    validate(questions, sections)

    if args.query:
        _, found = predict(sections, vectors, {"custom": Encoder().question(args.query)})
        show(args.query, found["custom"], sections)
    elif args.show:
        qid = args.show.upper()
        if qid not in queries:
            parser.error("Допустимые ID: L01–L10, H01–H10, X01–X10")
        q = next(q for q in questions if q["id"] == qid)
        _, found = predict(sections, vectors, {qid: vectors["queries"][qid]})
        show(q["question"], found[qid], sections, q["gold_ids"])
    else:
        if set(queries) != set(vectors["queries"]):
            raise ValueError("ID векторов запросов не соответствуют вопросам")
        chunks, found = predict(sections, vectors, vectors["queries"])
        print(f"Разделов {len(sections)}, вопросов {len(questions)}.")
        for method, items in chunks.items():
            mixed = sum(len(c.parts) > 1 for c in items)
            print(f"{method}: чанков {len(items)}, из них пересекают границу {mixed}")
        save_results(questions, chunks, found)


if __name__ == "__main__":
    main()
