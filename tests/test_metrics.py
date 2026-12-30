import unittest

from metrics import score_query, summarize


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
