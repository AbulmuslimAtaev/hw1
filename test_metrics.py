import unittest

from metrics import evaluate, score_query, unique_sections


class MetricsTest(unittest.TestCase):
    def test_boundaries(self):
        ids = [str(x) for x in range(1, 12)]
        for rank, hit, rr in [(1, 1, 1), (5, 1, .2), (6, 0, 1/6),
                              (10, 0, .1), (11, 0, 0)]:
            with self.subTest(rank=rank):
                result = score_query(ids, [str(rank)])
                self.assertEqual(result, {"hit@5": hit, "rr@10": rr})

    def test_unique_before_cutoff(self):
        ids = ["7"] * 15 + ["2.2", "7", "2"]
        self.assertEqual(unique_sections(ids), ["7", "2.2", "2"])
        self.assertEqual(score_query(ids, ["2", "2.2"]), {"hit@5": 1, "rr@10": .5})

    def test_empty_ranking_is_miss(self):
        self.assertEqual(score_query([], ["A"]), {"hit@5": 0, "rr@10": 0})

    def test_invalid_gold(self):
        with self.assertRaises(ValueError):
            score_query(["3.2"], [])

    def test_groups_and_overall_are_per_question(self):
        qs = [{"id": q, "type": t, "gold_ids": ["a"]} for q, t in
              enumerate(["local", "local", "hierarchical", "cross-reference"])]
        metrics = evaluate(qs, {0: ["a"], 1: ["a"], 2: [], 3: ["b", "a"]})
        self.assertEqual(metrics["all"], {"n": 4, "Hit@5": .75, "MRR@10": .625})
        self.assertEqual(metrics["local"]["n"], 2)
        self.assertEqual(metrics["hierarchical"]["Hit@5"], 0)
        self.assertEqual(metrics["cross-reference"]["MRR@10"], .5)


if __name__ == "__main__":
    unittest.main()
