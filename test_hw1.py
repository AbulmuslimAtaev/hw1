"""Сверяем сохранённую выдачу с поиском по векторам и пересчитываем метрики по CSV."""
import csv
import json
import unittest

from index import DATA, read_index
from run import RESULTS, score_query, summarize, validate
from search import METHODS, Chunk, aggregate, make_chunks, predict, search


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            {"section_id": "5", "parent_id": None, "tokens": 3},
            {"section_id": "5.1", "parent_id": "5", "tokens": 4},
            {"section_id": "5.1.1", "parent_id": "5.1", "tokens": 2},
            {"section_id": "6", "parent_id": None, "tokens": 6},
        ]

    def test_flat_preserves_both_sides_of_boundary(self):
        chunks = make_chunks(self.nodes, "baseline", size=5)
        self.assertEqual(chunks[0], Chunk("B0001", 0, 5, {"5": 3, "5.1": 2}))
        self.assertEqual(chunks[1].parts, {"5.1": 2, "5.1.1": 2, "6": 1})
        rows = aggregate(self.nodes, chunks, [.9, .8, .6], "baseline")
        self.assertEqual([r["section_id"] for r in rows], ["5", "5.1", "5.1.1", "6"])
        self.assertEqual(rows[1]["score"], .9)

    def test_no_lost_tokens_or_duplicates(self):
        for method in ("baseline", "structure-aware"):
            chunks = make_chunks(self.nodes, method, size=5)
            self.assertEqual([i for c in chunks for i in range(c.start, c.end)], list(range(15)))
            for c in chunks:
                self.assertEqual(c.end - c.start, sum(c.parts.values()))
                self.assertLessEqual(c.end - c.start, 5)
                if method == "structure-aware":
                    self.assertEqual(len(c.parts), 1)

    def test_two_hops_and_sibling_isolation(self):
        method = "structure-aware"
        chunks = make_chunks(self.nodes, method, size=9)
        rows = aggregate(self.nodes, chunks, [.2, .4, .9, .3], method, penalty=.05)
        self.assertEqual([r["score"] for r in rows], [.9, .85, .8, .3])
        self.assertEqual(rows[2]["source_id"], "5.1.1")
        self.assertEqual(rows[2]["chunk_id"], "S0003")

    def test_parent_keeps_stronger_direct_evidence(self):
        method = "structure-aware"
        chunks = make_chunks(self.nodes, method, size=10)
        rows = aggregate(self.nodes, chunks, [.98, .4, .9, .3], method)
        self.assertEqual(rows[0]["section_id"], "5")
        self.assertEqual(rows[0]["source_id"], "5")

    def test_exhaustive_dense_search(self):
        method = "baseline"
        chunks = make_chunks(self.nodes, method, size=5)
        vectors = [[0., 1.], [-1., 0.], [1., 0.]]
        rows = search(self.nodes, chunks, vectors, [1., 0.], method)
        self.assertEqual(rows[0]["section_id"], "6")
        self.assertEqual(rows[0]["score"], 1.)
        self.assertEqual(len(rows), len({r["section_id"] for r in rows}))

    def test_dimensionality_mismatch(self):
        chunks = make_chunks(self.nodes, "baseline", size=15)
        with self.assertRaises(ValueError):
            search(self.nodes, chunks, [[1., 0.]], [1.], "baseline")


class MetricsTest(unittest.TestCase):
    def test_boundaries(self):
        ids = [str(x) for x in range(1, 12)]
        for rank, hit, rr in [(1, 1, 1), (5, 1, .2), (6, 0, 1 / 6),
                              (10, 0, .1), (11, 0, 0)]:
            with self.subTest(rank=rank):
                result = score_query(ids, [str(rank)])
                self.assertEqual(result["first_rank"], rank if rank <= 10 else None)
                self.assertEqual(result["Hit@5"], hit)
                self.assertEqual(result["RR@10"], rr)

    def test_unique_before_cutoff(self):
        ids = ["7"] * 15 + ["2.2", "7", "2"]
        self.assertEqual(score_query(ids, ["2", "2.2"]),
                         {"first_rank": 2, "Hit@5": 1, "RR@10": .5})

    def test_empty_ranking_is_miss(self):
        self.assertEqual(score_query([], ["A"]), {"first_rank": None, "Hit@5": 0, "RR@10": 0})

    def test_invalid_gold(self):
        with self.assertRaises(ValueError):
            score_query(["3.2"], [])

    def test_groups_and_overall_are_per_question(self):
        rows = [
            {"type": "local", **score_query(["a"], ["a"])},
            {"type": "local", **score_query(["a"], ["a"])},
            {"type": "hierarchical", **score_query([], ["a"])},
            {"type": "cross-reference", **score_query(["b", "a"], ["a"])},
        ]
        metrics = {row["group"]: row for row in summarize(rows)}
        self.assertEqual(metrics["all"]["Hit@5"], .75)
        self.assertEqual(metrics["all"]["MRR@10"], .625)
        self.assertEqual(metrics["local"]["n"], 2)
        self.assertEqual(metrics["hierarchical"]["Hit@5"], 0)
        self.assertEqual(metrics["cross-reference"]["MRR@10"], .5)


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
        queries = {q["id"]: q["question"] for q in cls.questions}
        cls.sections, cls.vectors = read_index(queries)
        cls.chunks, cls.found = predict(cls.sections, cls.vectors, cls.vectors["queries"])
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

    def test_chunk_map(self):
        with (RESULTS / "chunks.jsonl").open(encoding="utf-8") as f:
            saved = [json.loads(line) for line in f]
        chunks = [vars(chunk) for group in self.chunks.values() for chunk in group]
        self.assertEqual(chunks, saved)

    def test_rankings_csv(self):
        questions = {q["id"]: q for q in self.questions}
        known = {s["section_id"] for s in self.sections}
        pairs = {(r["id"], r["method"]) for r in self.rankings}
        self.assertEqual(pairs, {(qid, m) for qid in questions for m in METHODS})
        self.assertEqual(len(pairs), len(self.rankings))
        for row in self.rankings:
            q = questions[row["id"]]
            ids = [r["section_id"] for r in self.found[q["id"]][row["method"]]]
            self.assertEqual(len(ids), 10)
            self.assertEqual(len(set(ids)), 10)
            self.assertTrue(set(ids) <= known)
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
