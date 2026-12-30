"""Сверка файлов эксперимента с входными данными и независимый пересчёт метрик."""
import csv
import json
import unittest

from config import DATA, METHODS, RESULTS
from index import read_index
from run import predict, validate


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
        queries = {q["id"]: q["question"] for q in cls.questions}
        cls.sections, cls.vectors = read_index(queries)
        cls.chunks, cls.found = predict(cls.sections, cls.vectors, cls.vectors["queries"])

    def test_dataset(self):
        validate(self.questions, self.sections)
        self.assertEqual(len(self.sections), 83)
        self.assertEqual(len(self.questions), 30)
        self.assertEqual(set(self.found), {q["id"] for q in self.questions})

    def test_normalised_vectors(self):
        for vecs in (self.vectors["queries"].values(), *(self.vectors[m] for m in METHODS)):
            for v in vecs:
                self.assertEqual(len(v), 384)
                self.assertAlmostEqual(sum(x*x for x in v), 1.0, places=5)

    def test_recomputed_rankings(self):
        stored = json.loads((RESULTS / "details.json").read_text(encoding="utf-8"))
        known = {s["section_id"] for s in self.sections}
        for qid, results in self.found.items():
            for method, rows in results.items():
                ids = [r["section_id"] for r in rows]
                self.assertEqual(len(set(ids)), 10)
                self.assertTrue(set(ids) <= known)
                self.assertEqual(ids, [r["section_id"] for r in stored[qid][method]])

    def test_metrics_by_first_match(self):
        with (RESULTS / "metrics.csv").open(encoding="utf-8") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 8)
        for row in table:
            ranks = []
            for q in self.questions:
                if row["group"] not in ("all", q["type"]):
                    continue
                ids = [r["section_id"] for r in self.found[q["id"]][row["method"]]]
                rank = min((ids.index(sid)+1 for sid in q["gold_ids"] if sid in ids), default=11)
                ranks.append(rank)
            n = len(ranks)
            self.assertEqual(n, int(row["n"]))
            self.assertAlmostEqual(float(row["Hit@5"]), sum(r<=5 for r in ranks)/n)
            self.assertAlmostEqual(float(row["MRR@10"]), sum(1/r for r in ranks if r<=10)/n)


if __name__ == "__main__":
    unittest.main()
