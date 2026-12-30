"""Сверяем сохранённую выдачу с поиском по векторам и пересчитываем метрики по CSV."""
import csv
import json
import unittest

from config import DATA, METHODS, RESULTS
from index import read_index
from run import predict, validate


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
        queries = {q["id"]: q["question"] for q in cls.questions}
        cls.sections, cls.vectors = read_index(queries)
        _, cls.found = predict(cls.sections, cls.vectors, cls.vectors["queries"])
        cls.rankings = read_csv("rankings.csv")

    def test_dataset(self):
        validate(self.questions, self.sections)
        self.assertEqual(len(self.sections), 83)
        self.assertEqual(len(self.questions), 30)
        self.assertEqual(set(self.found), {q["id"] for q in self.questions})

    def test_normalised_vectors(self):
        for vecs in (self.vectors["queries"].values(), *(self.vectors[m] for m in METHODS)):
            for v in vecs:
                self.assertEqual(len(v), 384)
                self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=5)

    def test_recomputed_rankings(self):
        stored = json.loads((RESULTS / "details.json").read_text(encoding="utf-8"))
        known = {s["section_id"] for s in self.sections}
        for qid, results in self.found.items():
            for method, rows in results.items():
                ids = [r["section_id"] for r in rows]
                self.assertEqual(len(set(ids)), 10)
                self.assertTrue(set(ids) <= known)
                self.assertEqual(ids, [r["section_id"] for r in stored[qid][method]])

    def test_rankings_csv(self):
        questions = {q["id"]: q for q in self.questions}
        pairs = {(r["id"], r["method"]) for r in self.rankings}
        self.assertEqual(pairs, {(qid, m) for qid in questions for m in METHODS})
        self.assertEqual(len(pairs), len(self.rankings))
        for row in self.rankings:
            q = questions[row["id"]]
            ids = [r["section_id"] for r in self.found[q["id"]][row["method"]]]
            self.assertEqual(row["type"], q["type"])
            self.assertEqual(row["gold_ids"].split(), q["gold_ids"])
            self.assertEqual(row["top10"].split(), ids)
            rank = min((ids.index(s) + 1 for s in q["gold_ids"] if s in ids), default=None)
            self.assertEqual(row["first_rank"], str(rank) if rank else "")
            self.assertEqual(int(row["Hit@5"]), int(rank is not None and rank <= 5))
            self.assertAlmostEqual(float(row["RR@10"]), 1 / rank if rank else 0)

    def test_metrics_by_first_match(self):
        table = read_csv("metrics.csv")
        self.assertEqual(len(table), 8)
        for row in table:
            ranks = [int(r["first_rank"] or 11) for r in self.rankings
                     if row["method"] == r["method"] and row["group"] in ("all", r["type"])]
            n = len(ranks)
            self.assertEqual(n, int(row["n"]))
            self.assertAlmostEqual(float(row["Hit@5"]), sum(r <= 5 for r in ranks) / n)
            self.assertAlmostEqual(float(row["MRR@10"]), sum(1 / r for r in ranks if r <= 10) / n)
